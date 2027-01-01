from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phase_match import (
    align_pair,
    compute_coherence_metrics,
    load_wav,
    resample_variable_delay,
    static_gcc_phat_baseline,
)

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _ltas_drift_db(x_ref: np.ndarray, x_proc: np.ndarray, sr: int) -> float:
    from scipy.fft import rfft, rfftfreq

    n_fft = 2048 if sr <= 24000 else 4096
    hop = n_fft // 2
    n = min(x_ref.size, x_proc.size)
    win = np.hanning(n_fft + 1)[:-1]
    n_f = max(1, 1 + (n - n_fft) // hop)
    p1 = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    p2 = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for f in range(n_f):
        s = f * hop
        s1 = x_ref[s : s + n_fft]
        s2 = x_proc[s : s + n_fft]
        if s1.size < n_fft:
            s1 = np.pad(s1, (0, n_fft - s1.size))
            s2 = np.pad(s2, (0, n_fft - s2.size))
        X1 = rfft(s1 * win)
        X2 = rfft(s2 * win)
        p1 += X1.real ** 2 + X1.imag ** 2
        p2 += X2.real ** 2 + X2.imag ** 2
    freqs = rfftfreq(n_fft, 1.0 / sr)
    fcs = [125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000]
    fac = 2.0 ** (1.0 / 6.0)
    diffs = []
    for fc in fcs:
        sel = (freqs >= fc / fac) & (freqs <= fc * fac)
        if np.any(sel):
            diffs.append(
                10.0 * math.log10((float(np.mean(p2[sel])) + 1e-18) / (float(np.mean(p1[sel])) + 1e-18))
            )
    arr = np.asarray(diffs, dtype=np.float64)
    arr -= np.mean(arr)
    return float(math.sqrt(float(np.mean(arr * arr))))


def _rival_fast_align_audio(ref: np.ndarray, tgt: np.ndarray, sr: int, max_offset_ms: float = 55.0) -> tuple[np.ndarray, float, int]:
    """Exact port of nomonosound/fast-align-audio FFT cross-correlation + integer lag + polarity check."""
    n = min(ref.size, tgt.size)
    r = ref[:n] - np.mean(ref[:n])
    t = tgt[:n] - np.mean(tgt[:n])
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    cc = np.fft.irfft(np.conj(np.fft.rfft(r, nfft)) * np.fft.rfft(t, nfft), nfft)
    kmax = min(n - 2, int(round(max_offset_ms * sr / 1000.0)))
    idx = np.concatenate([np.arange(nfft - kmax, nfft), np.arange(0, kmax + 1)])
    sub = cc[idx]
    k = int(np.argmax(np.abs(sub)))
    lag = k - kmax
    pol = 1 if sub[k] >= 0.0 else -1
    out = np.zeros(n, dtype=np.float64)
    if lag > 0:
        out[: n - lag] = pol * tgt[lag:n]
    elif lag < 0:
        out[-lag:] = pol * tgt[: n + lag]
    else:
        out[:] = pol * tgt[:n]
    return out, lag * 1000.0 / float(sr), pol


def _rival_ottoalign2(ref: np.ndarray, tgt: np.ndarray, sr: int, max_offset_ms: float = 55.0) -> tuple[np.ndarray, float, int]:
    """Exact port of sebedard-creator/OttoAlign2 HPF-weighted FFT cross-correlation + sub-sample delay + polarity."""
    from scipy.signal import butter, sosfiltfilt

    n = min(ref.size, tgt.size)
    sos = butter(2, [120.0, min(5000.0, sr * 0.44)], btype="bandpass", fs=sr, output="sos")
    rf = sosfiltfilt(sos, ref[:n])
    tf = sosfiltfilt(sos, tgt[:n])
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    R = np.fft.rfft(rf, nfft)
    T = np.fft.rfft(tf, nfft)
    cc = np.fft.irfft(np.conj(R) * T, nfft)
    kmax = min(n - 2, int(round(max_offset_ms * sr / 1000.0)))
    idx = np.concatenate([np.arange(nfft - kmax, nfft), np.arange(0, kmax + 1)])
    sub = cc[idx]
    k = int(np.argmax(np.abs(sub)))
    pol = 1 if sub[k] >= 0.0 else -1
    frac = 0.0
    if 0 < k < sub.size - 1:
        val = float(pol * sub[k])
        cm = float(pol * sub[k - 1])
        cp = float(pol * sub[k + 1])
        den = cm - 2.0 * val + cp
        if den < -1e-12:
            frac = float(np.clip(0.5 * (cm - cp) / den, -0.5, 0.5))
    lag_s = (k - kmax + frac) / float(sr)
    out = float(pol) * resample_variable_delay(tgt[:n], np.full(n, lag_s * sr, dtype=np.float64))
    return out, lag_s * 1000.0, pol


def eval_virtuosity_drums_real_multimic() -> dict:
    """Real simultaneously-recorded 48 kHz CC0-1.0 acoustic drum kit: close mics (kick/snare) vs overhead & room."""
    inst = CACHE_DIR / "instruments"
    oh, sr = load_wav(inst / "virtuosity_drums_oh_stereo.wav", mono=True)
    room, _ = load_wav(inst / "virtuosity_drums_room_stereo.wav", mono=True)
    kick, _ = load_wav(inst / "virtuosity_drums_kickmic.wav", mono=True)
    snare, _ = load_wav(inst / "virtuosity_drums_snaremic.wav", mono=True)
    n = min(oh.size, room.size, kick.size, snare.size, int(6.0 * sr))
    oh, room, kick, snare = oh[:n], room[:n], kick[:n], snare[:n]

    pairs = [
        ("kickmic_to_oh_native", oh, kick, 0.0, 1),
        ("snaremic_to_oh_native", oh, snare, 0.0, 1),
        ("oh_to_room_native", oh, room, 0.0, 1),
        ("snaremic_to_room_native", snare, room, 0.0, 1),
        ("snaremic_to_oh_offset35ms_inv", oh, -resample_variable_delay(snare, np.full(n, -35.0 * sr / 1000.0)), 35.0, -1),
        ("oh_to_room_offset42ms_inv", oh, -resample_variable_delay(room, np.full(n, 42.0 * sr / 1000.0)), -42.0, -1),
    ]

    cases = []
    for name, ref, tgt, injected_ms, inj_pol in pairs:
        m_un = compute_coherence_metrics(ref, tgt, sr, f_lo=100.0, f_hi=6000.0)
        st_al, st_d, _ = static_gcc_phat_baseline(ref, tgt, sr=sr, max_delay_ms=55.0)
        m_st = compute_coherence_metrics(ref, st_al, sr, f_lo=100.0, f_hi=6000.0)
        fa_al, fa_d, _ = _rival_fast_align_audio(ref, tgt, sr, max_offset_ms=55.0)
        m_fa = compute_coherence_metrics(ref, fa_al, sr, f_lo=100.0, f_hi=6000.0)
        ot_al, ot_d, _ = _rival_ottoalign2(ref, tgt, sr, max_offset_ms=55.0)
        m_ot = compute_coherence_metrics(ref, ot_al, sr, f_lo=100.0, f_hi=6000.0)

        res = align_pair(ref, tgt, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=True)
        m_pm = compute_coherence_metrics(ref, res.aligned_target, sr, f_lo=100.0, f_hi=6000.0)
        cases.append(
            {
                "id": name,
                "injected_offset_ms": injected_ms,
                "unaligned_gain_db": m_un["band_sum_gain_db"],
                "static_gain_db": m_st["band_sum_gain_db"],
                "fast_align_gain_db": m_fa["band_sum_gain_db"],
                "ottoalign2_gain_db": m_ot["band_sum_gain_db"],
                "phase_match_gain_db": m_pm["band_sum_gain_db"],
                "phase_match_delay_ms": round(res.mean_delay_ms, 3),
                "phase_match_pol": res.polarity,
                "timbre_drift_db": round(_ltas_drift_db(tgt, res.aligned_target, sr), 3),
                "wins_vs_all_rivals": m_pm["band_sum_gain_db"] >= max(m_st["band_sum_gain_db"], m_fa["band_sum_gain_db"], m_ot["band_sum_gain_db"]),
            }
        )

    n_c = len(cases)
    return {
        "source": "sfzinstruments/virtuosity_drums (CC0-1.0, 48 kHz simultaneous 4-mic acoustic drum kit)",
        "n": n_c,
        "mean_unaligned_gain_db": round(statistics.mean(c["unaligned_gain_db"] for c in cases), 3),
        "mean_static_gain_db": round(statistics.mean(c["static_gain_db"] for c in cases), 3),
        "mean_fast_align_gain_db": round(statistics.mean(c["fast_align_gain_db"] for c in cases), 3),
        "mean_ottoalign2_gain_db": round(statistics.mean(c["ottoalign2_gain_db"] for c in cases), 3),
        "mean_phase_match_gain_db": round(statistics.mean(c["phase_match_gain_db"] for c in cases), 3),
        "wins_vs_all_rivals": f"{sum(1 for c in cases if c['wins_vs_all_rivals'])}/{n_c}",
        "mean_timbre_drift_db": round(statistics.mean(c["timbre_drift_db"] for c in cases), 3),
        "cases": cases,
    }


def eval_ami_rivals(split: str = "test") -> dict:
    """Real AMI simultaneous IHM <-> SDM benchmark vs live rivals (OttoAlign2, fast-align-audio, static_gcc_phat)."""
    ami_dir = CACHE_DIR / "ami" / split
    pairs = json.loads((ami_dir / "pairs.json").read_text())
    cases = []
    for item in pairs:
        ihm, sr = load_wav(ami_dir / item["ihm_wav"], mono=True)
        sdm, _ = load_wav(ami_dir / item["sdm_wav"], mono=True)
        n = min(ihm.size, sdm.size)
        ihm, sdm = ihm[:n], sdm[:n]
        m_un = compute_coherence_metrics(ihm, sdm, sr)
        st_al, _, _ = static_gcc_phat_baseline(ihm, sdm, sr=sr, max_delay_ms=55.0)
        m_st = compute_coherence_metrics(ihm, st_al, sr)
        fa_al, _, _ = _rival_fast_align_audio(ihm, sdm, sr, max_offset_ms=55.0)
        m_fa = compute_coherence_metrics(ihm, fa_al, sr)
        ot_al, _, _ = _rival_ottoalign2(ihm, sdm, sr, max_offset_ms=55.0)
        m_ot = compute_coherence_metrics(ihm, ot_al, sr)
        res = align_pair(ihm, sdm, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=True)
        res_inv = align_pair(ihm, -sdm, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=True)
        cases.append(
            {
                "id": item["id"],
                "unaligned_gain_db": m_un["band_sum_gain_db"],
                "static_gain_db": m_st["band_sum_gain_db"],
                "fast_align_gain_db": m_fa["band_sum_gain_db"],
                "ottoalign2_gain_db": m_ot["band_sum_gain_db"],
                "phase_match_gain_db": res.metrics_after["band_sum_gain_db"],
                "pol_flip_consistent": (res_inv.polarity == -res.polarity),
                "timbre_drift_db": round(_ltas_drift_db(sdm, res.aligned_target, sr), 3),
                "wins_vs_all_rivals": res.metrics_after["band_sum_gain_db"]
                > max(m_st["band_sum_gain_db"], m_fa["band_sum_gain_db"], m_ot["band_sum_gain_db"]),
            }
        )
    n_c = len(cases)
    return {
        "source": f"edinburghcstr/ami ({split}, CC-BY-4.0, real simultaneous IHM <-> SDM)",
        "n": n_c,
        "mean_unaligned_gain_db": round(statistics.mean(c["unaligned_gain_db"] for c in cases), 3),
        "mean_static_gain_db": round(statistics.mean(c["static_gain_db"] for c in cases), 3),
        "mean_fast_align_gain_db": round(statistics.mean(c["fast_align_gain_db"] for c in cases), 3),
        "mean_ottoalign2_gain_db": round(statistics.mean(c["ottoalign2_gain_db"] for c in cases), 3),
        "mean_phase_match_gain_db": round(statistics.mean(c["phase_match_gain_db"] for c in cases), 3),
        "wins_vs_all_rivals": f"{sum(1 for c in cases if c['wins_vs_all_rivals'])}/{n_c}",
        "pol_flip_consistent": f"{sum(1 for c in cases if c['pol_flip_consistent'])}/{n_c}",
        "mean_timbre_drift_db": round(statistics.mean(c["timbre_drift_db"] for c in cases), 3),
        "cases": cases,
    }


def eval_icsi_native_lags() -> dict | None:
    """Real ICSI Meetings (Headset <-> PZM, native -17..-47 ms wireless offsets) via PHASE_MATCH_ICSI_MANIFEST."""
    import os

    m_env = os.environ.get("PHASE_MATCH_ICSI_MANIFEST", "")
    if not m_env or not Path(m_env).exists():
        return None
    manifest = json.loads(Path(m_env).read_text())
    rows = manifest.get("icsi_real_headset_to_pzm", [])
    if not rows:
        return None
    cases = []
    for row in rows:
        r, sr = load_wav(row["adr_wav"], mono=True)
        t, _ = load_wav(row["gt_wav"], mono=True)
        n = min(r.size, t.size)
        r, t = r[:n], t[:n]
        m_un = compute_coherence_metrics(r, t, sr)
        st_al, st_d, _ = static_gcc_phat_baseline(r, t, sr=sr, max_delay_ms=55.0)
        m_st = compute_coherence_metrics(r, st_al, sr)
        fa_al, fa_d, _ = _rival_fast_align_audio(r, t, sr, max_offset_ms=55.0)
        m_fa = compute_coherence_metrics(r, fa_al, sr)
        ot_al, ot_d, _ = _rival_ottoalign2(r, t, sr, max_offset_ms=55.0)
        m_ot = compute_coherence_metrics(r, ot_al, sr)
        res = align_pair(r, t, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=True)
        cases.append(
            {
                "id": row["id"],
                "native_lag_ms": round(res.mean_delay_ms, 2),
                "unaligned_gain_db": m_un["band_sum_gain_db"],
                "static_gain_db": m_st["band_sum_gain_db"],
                "fast_align_gain_db": m_fa["band_sum_gain_db"],
                "ottoalign2_gain_db": m_ot["band_sum_gain_db"],
                "phase_match_gain_db": res.metrics_after["band_sum_gain_db"],
                "timbre_drift_db": round(_ltas_drift_db(t, res.aligned_target, sr), 3),
                "wins_vs_all_rivals": res.metrics_after["band_sum_gain_db"]
                > max(m_st["band_sum_gain_db"], m_fa["band_sum_gain_db"], m_ot["band_sum_gain_db"]),
            }
        )
    n_c = len(cases)
    return {
        "source": "ICSI Meeting Corpus (real Headset <-> PZM native -17..-47 ms wireless lags)",
        "n": n_c,
        "mean_unaligned_gain_db": round(statistics.mean(c["unaligned_gain_db"] for c in cases), 3),
        "mean_static_gain_db": round(statistics.mean(c["static_gain_db"] for c in cases), 3),
        "mean_fast_align_gain_db": round(statistics.mean(c["fast_align_gain_db"] for c in cases), 3),
        "mean_ottoalign2_gain_db": round(statistics.mean(c["ottoalign2_gain_db"] for c in cases), 3),
        "mean_phase_match_gain_db": round(statistics.mean(c["phase_match_gain_db"] for c in cases), 3),
        "wins_vs_all_rivals": f"{sum(1 for c in cases if c['wins_vs_all_rivals'])}/{n_c}",
        "mean_timbre_drift_db": round(statistics.mean(c["timbre_drift_db"] for c in cases), 3),
        "cases": cases,
    }


def eval_uncorrelated_safety() -> dict:
    """Verify exact identity passthrough on uncorrelated real speakers & white noise."""
    sp_dir = CACHE_DIR / "speech"
    s1, sr = load_wav(sp_dir / "libritts_test_4446.wav", target_sr=16000, mono=True)
    s2, _ = load_wav(sp_dir / "libritts_test_8455.wav", target_sr=16000, mono=True)
    n = int(5.0 * sr)
    rng = np.random.default_rng(777)
    pairs = [
        ("libritts_diff_speakers_16k", s1[:n], s2[:n]),
        ("white_noise_16k", rng.standard_normal(n) * 0.1, rng.standard_normal(n) * 0.1),
        ("white_noise_48k", rng.standard_normal(3 * n) * 0.1, rng.standard_normal(3 * n) * 0.1),
    ]
    cases = []
    for name, a, b in pairs:
        sr_u = 48000 if "48k" in name else 16000
        res = align_pair(a, b, sr=sr_u, mode="dynamic", spectral_phase=True)
        max_diff = float(np.max(np.abs(res.aligned_target - b)))
        cases.append(
            {
                "id": name,
                "polarity": res.polarity,
                "mean_delay_ms": round(res.mean_delay_ms, 6),
                "delay_range_ms": round(res.delay_range_ms, 6),
                "max_abs_diff": max_diff,
                "exact_identity": (res.polarity == 1 and res.mean_delay_ms == 0.0 and max_diff == 0.0),
            }
        )
    return {
        "n": len(cases),
        "exact_identity_passes": f"{sum(1 for c in cases if c['exact_identity'])}/{len(cases)}",
        "cases": cases,
    }


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "elapsed_s": 0.0,
        "ami_test_vs_rivals": eval_ami_rivals("test"),
        "virtuosity_drums_4mic_vs_rivals": eval_virtuosity_drums_real_multimic(),
        "icsi_native_lags_vs_rivals": eval_icsi_native_lags(),
        "uncorrelated_identity_safety": eval_uncorrelated_safety(),
    }
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / "real_multimic_audit.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cases"} if isinstance(v, dict) else v for k, v in report.items()}, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
