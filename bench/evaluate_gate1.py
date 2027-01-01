from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phase_match import (
    align_pair,
    align_stereo_azimuth,
    compute_coherence_metrics,
    load_wav,
    resample_variable_delay,
    static_gcc_phat_baseline,
)

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _ltas_drift_db(x_ref: np.ndarray, x_proc: np.ndarray, sr: int) -> float:
    """Measure 1/3-octave magnitude-spectrum RMSE (dB) over 125..4500 Hz to verify pure-allpass timbre invariance."""
    n_fft = 2048 if sr <= 24000 else 4096
    hop = n_fft // 2
    n = min(x_ref.size, x_proc.size)
    win = np.hanning(n_fft + 1)[:-1]
    n_f = max(1, 1 + (n - n_fft) // hop)
    p1 = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    p2 = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for f in range(n_f):
        s = f * hop
        seg1 = x_ref[s : s + n_fft]
        seg2 = x_proc[s : s + n_fft]
        if seg1.size < n_fft:
            seg1 = np.pad(seg1, (0, n_fft - seg1.size))
            seg2 = np.pad(seg2, (0, n_fft - seg2.size))
        X1 = rfft(seg1 * win)
        X2 = rfft(seg2 * win)
        p1 += X1.real ** 2 + X1.imag ** 2
        p2 += X2.real ** 2 + X2.imag ** 2
    freqs = rfftfreq(n_fft, 1.0 / sr)
    fcs = [125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000]
    fac = 2.0 ** (1.0 / 6.0)
    diffs = []
    for fc in fcs:
        sel = (freqs >= fc / fac) & (freqs <= fc * fac)
        if np.any(sel):
            d1 = 10.0 * math.log10(float(np.mean(p1[sel])) + 1e-18)
            d2 = 10.0 * math.log10(float(np.mean(p2[sel])) + 1e-18)
            diffs.append(d2 - d1)
    arr = np.asarray(diffs, dtype=np.float64)
    arr -= np.mean(arr)  # ignore constant overall gain
    return float(math.sqrt(float(np.mean(arr * arr))))


def eval_track_a_ami(split: str) -> dict:
    """Track A: Real simultaneously recorded AMI Close (IHM) + Distant Array (SDM) moving speakers (CC-BY 4.0)."""
    ami_dir = CACHE_DIR / "ami" / split
    pairs = json.loads((ami_dir / "pairs.json").read_text())
    cases = []

    for item in pairs:
        close_x, sr = load_wav(ami_dir / item["ihm_wav"], mono=True)
        dist_x, sr_d = load_wav(ami_dir / item["sdm_wav"], mono=True)
        assert sr == sr_d
        n = min(close_x.size, dist_x.size)
        close_x, dist_x = close_x[:n], dist_x[:n]

        m_un = compute_coherence_metrics(close_x, dist_x, sr, f_lo=150.0, f_hi=4500.0)
        stat_al, stat_d_ms, stat_pol = static_gcc_phat_baseline(close_x, dist_x, sr=sr, max_delay_ms=55.0)
        m_stat = compute_coherence_metrics(close_x, stat_al, sr, f_lo=150.0, f_hi=4500.0)

        res_sp = align_pair(close_x, dist_x, sr=sr, mode="static", spectral_phase=True)
        res_dyn = align_pair(close_x, dist_x, sr=sr, mode="dynamic", spectral_phase=True)
        timbre_db = _ltas_drift_db(dist_x, res_dyn.aligned_target, sr)

        cases.append(
            {
                "id": item["id"],
                "meeting_id": item["meeting_id"],
                "speaker_id": item["speaker_id"],
                "duration_s": item["duration_s"],
                "unaligned_band_gain_db": m_un["band_sum_gain_db"],
                "static_band_gain_db": m_stat["band_sum_gain_db"],
                "static_phase_band_gain_db": res_sp.metrics_after["band_sum_gain_db"],
                "dynamic_band_gain_db": res_dyn.metrics_after["band_sum_gain_db"],
                "unaligned_phase_cos": m_un["phase_cos"],
                "static_phase_cos": m_stat["phase_cos"],
                "dynamic_phase_cos": res_dyn.metrics_after["phase_cos"],
                "unaligned_comb_db": m_un["comb_notch_db"],
                "static_comb_db": m_stat["comb_notch_db"],
                "dynamic_comb_db": res_dyn.metrics_after["comb_notch_db"],
                "mean_delay_ms": round(res_dyn.mean_delay_ms, 3),
                "delay_range_ms": round(res_dyn.delay_range_ms, 3),
                "polarity": res_dyn.polarity,
                "timbre_drift_db": round(timbre_db, 3),
                "solve_ms": round(res_dyn.solve_time_ms, 1),
            }
        )

    n = len(cases)
    wins_vs_un = sum(1 for c in cases if c["dynamic_band_gain_db"] > c["unaligned_band_gain_db"])
    wins_vs_stat = sum(1 for c in cases if c["dynamic_band_gain_db"] > c["static_band_gain_db"])
    wins_cos_vs_stat = sum(1 for c in cases if c["dynamic_phase_cos"] > c["static_phase_cos"])
    return {
        "n": n,
        "mean_unaligned_band_gain_db": round(statistics.mean(c["unaligned_band_gain_db"] for c in cases), 3),
        "mean_static_band_gain_db": round(statistics.mean(c["static_band_gain_db"] for c in cases), 3),
        "mean_static_phase_band_gain_db": round(statistics.mean(c["static_phase_band_gain_db"] for c in cases), 3),
        "mean_dynamic_band_gain_db": round(statistics.mean(c["dynamic_band_gain_db"] for c in cases), 3),
        "mean_unaligned_phase_cos": round(statistics.mean(c["unaligned_phase_cos"] for c in cases), 4),
        "mean_static_phase_cos": round(statistics.mean(c["static_phase_cos"] for c in cases), 4),
        "mean_dynamic_phase_cos": round(statistics.mean(c["dynamic_phase_cos"] for c in cases), 4),
        "mean_static_comb_db": round(statistics.mean(c["static_comb_db"] for c in cases), 3),
        "mean_dynamic_comb_db": round(statistics.mean(c["dynamic_comb_db"] for c in cases), 3),
        "wins_gain_vs_unaligned": f"{wins_vs_un}/{n}",
        "wins_gain_vs_static": f"{wins_vs_stat}/{n}",
        "wins_cos_vs_static": f"{wins_cos_vs_stat}/{n}",
        "mean_timbre_drift_db": round(statistics.mean(c["timbre_drift_db"] for c in cases), 3),
        "cases": cases,
    }


def _make_boom_lav_pair(
    dry_speech: np.ndarray,
    sr: int,
    tau_fn,
    hpf_hz: float,
    hpf_order: int,
    polarity: int,
    snr_db: float,
    room_ir: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize realistic physically-modeled moving Boom + Lav pair with exact GT delay trajectory."""
    rng = np.random.default_rng(seed)
    n = dry_speech.size
    t = np.arange(n, dtype=np.float64) / float(sr)
    true_tau_ms = tau_fn(t)

    # Lav (ref): mild chest boost around 200 Hz + light room ambience
    ref = dry_speech.copy()
    ref_rms = math.sqrt(float(np.mean(ref * ref)) + 1e-18)
    ref = ref + rng.standard_normal(n) * (ref_rms * (10.0 ** (-(snr_db + 6.0) / 20.0)))

    # Boom (tgt): continuous moving propagation delay + polarity + Boom HPF phase rotation + early room reflections + ambient floor
    boom_direct = float(polarity) * resample_variable_delay(dry_speech, -true_tau_ms * sr / 1000.0)
    if hpf_hz > 0:
        sos = butter(hpf_order, hpf_hz, btype="highpass", fs=sr, output="sos")
        boom_direct = sosfilt(sos, boom_direct)

    # Add realistic room reverb tail (DRR ~ +4..+6 dB typical indoor dialogue boom)
    ir = room_ir.copy()
    pk = int(np.argmax(np.abs(ir)))
    ir_tail = ir[pk + int(0.005 * sr) : pk + int(0.45 * sr)]
    if ir_tail.size > 32:
        rev = fftconvolve(boom_direct, ir_tail, mode="full")[:n]
        rev_rms = math.sqrt(float(np.mean(rev * rev)) + 1e-18)
        dir_rms = math.sqrt(float(np.mean(boom_direct * boom_direct)) + 1e-18)
        boom = boom_direct + rev * (dir_rms * (10.0 ** (-5.5 / 20.0)) / rev_rms)
    else:
        boom = boom_direct

    b_rms = math.sqrt(float(np.mean(boom * boom)) + 1e-18)
    # Colored pink-ish location ambient noise on boom
    wn = rng.standard_normal(n)
    W = rfft(wn)
    f = rfftfreq(n, 1.0 / sr)
    W *= 1.0 / np.maximum(f, 40.0) ** 0.6
    W[0] = 0.0
    amb = np.fft.irfft(W, n=n)
    amb /= math.sqrt(float(np.mean(amb * amb)) + 1e-18)
    boom = boom + amb * (b_rms * (10.0 ** (-snr_db / 20.0)))
    return ref, boom, true_tau_ms


def eval_track_b_moving_boom_lav(split: str) -> dict:
    """Track B: 48 kHz & 16 kHz moving-actor Boom + Lav with exact ground-truth tau(t), HPF phase, and polarity."""
    rir_dir = CACHE_DIR / "rirs"
    sp_dir = CACHE_DIR / "speech"
    room_ir48, _ = load_wav(rir_dir / "openrir_office_mono.wav", target_sr=48000, mono=True)
    room_ir16, _ = load_wav(rir_dir / "openrir_office_mono.wav", target_sr=16000, mono=True)

    # Disjoint CC-BY-4.0 speech sources: dev uses LibriTTS-R dev.clean (spk 1673, 251) + AMI dev IHM;
    # test uses LibriTTS-R test.clean (spk 4446, 8455) + AMI test IHM
    ami_dir = CACHE_DIR / "ami" / split
    ami_pairs = json.loads((ami_dir / "pairs.json").read_text())
    sources: list[tuple[str, np.ndarray, int, np.ndarray]] = []
    if split == "dev":
        for tag, fn in [("libritts_1673_48k", "libritts_dev_1673.wav"), ("libritts_251_48k", "libritts_dev_251.wav")]:
            sp, _ = load_wav(sp_dir / fn, target_sr=48000, mono=True)
            sources.append((tag, sp[: int(8 * 48000)], 48000, room_ir48))
        for item in ami_pairs[:2]:
            x, _ = load_wav(ami_dir / item["ihm_wav"], target_sr=16000, mono=True)
            sources.append((f"{item['id']}_16k", x, 16000, room_ir16))
    else:
        for tag, fn in [("libritts_4446_48k", "libritts_test_4446.wav"), ("libritts_8455_48k", "libritts_test_8455.wav")]:
            sp, _ = load_wav(sp_dir / fn, target_sr=48000, mono=True)
            sources.append((tag, sp[: int(8 * 48000)], 48000, room_ir48))
        for item in ami_pairs[:2]:
            x, _ = load_wav(ami_dir / item["ihm_wav"], target_sr=16000, mono=True)
            sources.append((f"{item['id']}_16k", x, 16000, room_ir16))

    scenarios = [
        ("linear_walk", lambda t: 1.5 + 1.15 * t, 100.0, 2, 1, 24.0),
        ("pacing_sine_inv", lambda t: 5.5 + 3.8 * np.sin(2.0 * math.pi * 0.22 * t - 0.5), 120.0, 4, -1, 22.0),
        ("head_turn_burst", lambda t: 2.2 + 5.5 / (1.0 + np.exp(-2.8 * (t - 3.2))) - 3.0 / (1.0 + np.exp(-2.5 * (t - 6.0))), 90.0, 2, 1, 20.0),
        ("reverse_approach_noisy", lambda t: 11.5 - 1.25 * t, 110.0, 4, -1, 16.0),
        ("stationary_hpf_inv", lambda t: np.full_like(t, 4.35), 140.0, 4, -1, 24.0),
    ]

    cases = []
    seed = 100 if split == "dev" else 200
    for src_name, dry, sr, ir in sources:
        for sc_name, tau_fn, hpf_hz, hpf_ord, pol_true, snr_db in scenarios:
            seed += 1
            ref, boom, true_tau_ms = _make_boom_lav_pair(dry, sr, tau_fn, hpf_hz, hpf_ord, pol_true, snr_db, ir, seed)
            t = np.arange(ref.size, dtype=np.float64) / float(sr)

            m_un = compute_coherence_metrics(ref, boom, sr, f_lo=150.0, f_hi=4500.0)
            stat_al, stat_d_ms, stat_pol = static_gcc_phat_baseline(ref, boom, sr=sr, max_delay_ms=25.0)
            m_stat = compute_coherence_metrics(ref, stat_al, sr, f_lo=150.0, f_hi=4500.0)

            res = align_pair(ref, boom, sr=sr, mode="dynamic", spectral_phase=True)
            true_at_f = np.interp(res.delay_times_s, t, true_tau_ms)
            act = res.confidence > 0.12 * float(np.max(res.confidence) + 1e-12)
            rmse_ms = math.sqrt(float(np.mean((res.delay_ms[act] - true_at_f[act]) ** 2)))
            stat_rmse_ms = math.sqrt(float(np.mean((stat_d_ms - true_at_f[act]) ** 2)))
            timbre_db = _ltas_drift_db(boom, res.aligned_target, sr)

            cases.append(
                {
                    "id": f"{src_name}__{sc_name}",
                    "sr": sr,
                    "true_pol": pol_true,
                    "est_pol": res.polarity,
                    "pol_ok": res.polarity == pol_true,
                    "static_rmse_ms": round(stat_rmse_ms, 4),
                    "dynamic_rmse_ms": round(rmse_ms, 4),
                    "unaligned_band_gain_db": m_un["band_sum_gain_db"],
                    "static_band_gain_db": m_stat["band_sum_gain_db"],
                    "dynamic_band_gain_db": res.metrics_after["band_sum_gain_db"],
                    "unaligned_comb_db": m_un["comb_notch_db"],
                    "static_comb_db": m_stat["comb_notch_db"],
                    "dynamic_comb_db": res.metrics_after["comb_notch_db"],
                    "timbre_drift_db": round(timbre_db, 3),
                    "solve_ms": round(res.solve_time_ms, 1),
                }
            )

    moving = [c for c in cases if "stationary" not in c["id"]]
    n = len(cases)
    pol_acc = sum(1 for c in cases if c["pol_ok"]) / n * 100.0
    comb_red_pct = (
        1.0
        - statistics.mean(c["dynamic_comb_db"] for c in moving)
        / max(statistics.mean(c["static_comb_db"] for c in moving), 1e-6)
    ) * 100.0
    return {
        "n_total": n,
        "n_moving": len(moving),
        "polarity_acc_pct": round(pol_acc, 1),
        "moving_static_rmse_ms": round(statistics.mean(c["static_rmse_ms"] for c in moving), 4),
        "moving_dynamic_rmse_ms": round(statistics.mean(c["dynamic_rmse_ms"] for c in moving), 4),
        "moving_unaligned_gain_db": round(statistics.mean(c["unaligned_band_gain_db"] for c in moving), 3),
        "moving_static_gain_db": round(statistics.mean(c["static_band_gain_db"] for c in moving), 3),
        "moving_dynamic_gain_db": round(statistics.mean(c["dynamic_band_gain_db"] for c in moving), 3),
        "moving_gain_over_static_db": round(
            statistics.mean(c["dynamic_band_gain_db"] - c["static_band_gain_db"] for c in moving), 3
        ),
        "moving_static_comb_db": round(statistics.mean(c["static_comb_db"] for c in moving), 3),
        "moving_dynamic_comb_db": round(statistics.mean(c["dynamic_comb_db"] for c in moving), 3),
        "moving_comb_reduction_pct": round(comb_red_pct, 1),
        "all_mean_timbre_drift_db": round(statistics.mean(c["timbre_drift_db"] for c in cases), 3),
        "cases": cases,
    }


def eval_track_c_stereo_azimuth(split: str) -> dict:
    """Track C: 48 kHz real stereo recordings (CC0-1.0 instruments + CC-BY-4.0 openrir-ccby) with drifting tape azimuth."""
    rir_dir = CACHE_DIR / "rirs"
    inst_dir = CACHE_DIR / "instruments"
    st_ir, _ = load_wav(rir_dir / "openrir_office_stereo.wav", target_sr=48000, mono=False)
    pk = int(np.argmax(np.abs(st_ir[:, 0])))
    ir_l = st_ir[pk : pk + int(0.25 * 48000), 0]
    ir_r = st_ir[pk : pk + int(0.25 * 48000), 1]

    if split == "dev":
        files = [("recorder", "vcsl_recorder.wav"), ("pipe_organ", "vcsl_pipe_organ.wav")]
    else:
        files = [
            ("drums", "virtuosity_drums_oh_stereo.wav"),
            ("concert_harp", "vcsl_concert_harp.wav"),
            ("harpsichord", "vcsl_harpsichord.wav"),
            ("marimba", "vcsl_marimba.wav"),
        ]

    drifts = [
        ("linear_skew", lambda t, dur: -0.55 + 1.0 * (t / dur), 1),
        ("warped_sine", lambda t, dur: 0.15 + 0.40 * np.sin(2.0 * math.pi * 0.28 * t), 1),
        ("skew_plus_inv", lambda t, dur: 0.42 - 0.70 * (t / dur), -1),
    ]

    cases = []
    for name, fname in files:
        dry, sr = load_wav(inst_dir / fname, target_sr=48000, mono=True)
        # Ensure at least 4.5s and cap at 7.0s
        while dry.size < int(4.5 * sr):
            dry = np.concatenate([dry, dry])
        dry = dry[: int(6.5 * sr)]
        # Build realistic stereo master: coherent center image + true stereo ORTF early/reverb spread (-8 dB)
        rev_l = fftconvolve(dry, ir_l, mode="full")[: dry.size]
        rev_r = fftconvolve(dry, ir_r, mode="full")[: dry.size]
        d_rms = math.sqrt(float(np.mean(dry * dry)) + 1e-18)
        r_rms = math.sqrt(float(np.mean(rev_l * rev_l)) + 1e-18)
        scale_r = d_rms * (10.0 ** (-8.5 / 20.0)) / r_rms
        master_l = dry + rev_l * scale_r
        master_r = dry + rev_r * scale_r

        # Ground-truth un-skewed stereo master mono HF sum metric
        m_gt = compute_coherence_metrics(master_l, master_r, sr, f_lo=200.0, f_hi=10000.0)
        n = master_l.size
        dur = n / float(sr)
        t = np.arange(n, dtype=np.float64) / float(sr)

        for dname, dfn, pol in drifts:
            true_tau_ms = dfn(t, dur)
            skewed_r = float(pol) * resample_variable_delay(master_r, -true_tau_ms * sr / 1000.0)
            stereo_in = np.stack([master_l, skewed_r], axis=1)

            m_un = compute_coherence_metrics(master_l, skewed_r, sr, f_lo=200.0, f_hi=10000.0)
            stat_r, stat_d_ms, _ = static_gcc_phat_baseline(master_l, skewed_r, sr=sr, max_delay_ms=3.0, f_lo=200.0, f_hi=10000.0)
            m_stat = compute_coherence_metrics(master_l, stat_r, sr, f_lo=200.0, f_hi=10000.0)

            fixed, res = align_stereo_azimuth(stereo_in, sr=sr, max_delay_ms=3.0, spectral_phase=True)
            true_at_f = np.interp(res.delay_times_s, t, true_tau_ms)
            act = res.confidence > 0.12 * float(np.max(res.confidence) + 1e-12)
            rmse_ms = math.sqrt(float(np.mean((res.delay_ms[act] - true_at_f[act]) ** 2)))
            hf_loss_before = m_gt["hf_sum_gain_db"] - m_un["hf_sum_gain_db"]
            hf_loss_after = max(0.0, m_gt["hf_sum_gain_db"] - res.metrics_after["hf_sum_gain_db"])
            hf_recovery_pct = (1.0 - hf_loss_after / max(hf_loss_before, 1e-6)) * 100.0

            cases.append(
                {
                    "id": f"{name}__{dname}",
                    "pol_ok": res.polarity == pol,
                    "rmse_ms": round(rmse_ms, 5),
                    "gt_hf_gain_db": m_gt["hf_sum_gain_db"],
                    "unaligned_hf_gain_db": m_un["hf_sum_gain_db"],
                    "static_hf_gain_db": m_stat["hf_sum_gain_db"],
                    "restored_hf_gain_db": res.metrics_after["hf_sum_gain_db"],
                    "residual_hf_loss_db": round(hf_loss_after, 3),
                    "hf_recovery_pct": round(hf_recovery_pct, 1),
                    "solve_ms": round(res.solve_time_ms, 1),
                }
            )

    n = len(cases)
    return {
        "n": n,
        "polarity_acc_pct": round(sum(1 for c in cases if c["pol_ok"]) / n * 100.0, 1),
        "mean_rmse_ms": round(statistics.mean(c["rmse_ms"] for c in cases), 5),
        "mean_unaligned_hf_gain_db": round(statistics.mean(c["unaligned_hf_gain_db"] for c in cases), 3),
        "mean_static_hf_gain_db": round(statistics.mean(c["static_hf_gain_db"] for c in cases), 3),
        "mean_restored_hf_gain_db": round(statistics.mean(c["restored_hf_gain_db"] for c in cases), 3),
        "mean_gt_hf_gain_db": round(statistics.mean(c["gt_hf_gain_db"] for c in cases), 3),
        "mean_residual_hf_loss_db": round(statistics.mean(c["residual_hf_loss_db"] for c in cases), 3),
        "mean_hf_recovery_pct": round(statistics.mean(c["hf_recovery_pct"] for c in cases), 1),
        "cases": cases,
    }


def bench_speed_10s() -> dict[str, float]:
    sp_dir = CACHE_DIR / "speech"
    m1, sr = load_wav(sp_dir / "libritts_test_4446.wav", target_sr=48000, mono=True)
    while m1.size < int(10.0 * sr):
        m1 = np.concatenate([m1, m1])
    x = m1[: int(10.0 * sr)]
    t = np.arange(x.size, dtype=np.float64) / float(sr)
    y = resample_variable_delay(x, -(3.0 + 2.5 * np.sin(2.0 * math.pi * 0.2 * t)) * sr / 1000.0)
    # Warm sinc table once, then measure 10 s @ 48 kHz dynamic and azimuth
    align_pair(x[:sr], y[:sr], sr=sr, mode="dynamic")
    r_dyn = align_pair(x, y, sr=sr, mode="dynamic")
    y_az = resample_variable_delay(x, -(-0.4 + 0.8 * t / 10.0) * sr / 1000.0)
    _, r_az = align_stereo_azimuth(np.stack([x, y_az], axis=1), sr=sr)
    return {
        "dynamic_10s_48k_ms": round(r_dyn.solve_time_ms, 1),
        "azimuth_10s_48k_ms": round(r_az.solve_time_ms, 1),
    }


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    print(f"=== Running Gate 1 evaluation on split={split} ===")
    t0 = time.perf_counter()
    res_a = eval_track_a_ami(split)
    res_b = eval_track_b_moving_boom_lav(split)
    res_c = eval_track_c_stereo_azimuth(split)
    speed = bench_speed_10s()

    report = {
        "split": split,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "speed": speed,
        "track_a_ami_real": res_a,
        "track_b_moving_boom_lav": res_b,
        "track_c_stereo_azimuth": res_c,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / f"gate1_{split}.json"
    out_p.write_text(json.dumps(report, indent=2))

    print(f"\n--- Track A: Real AMI Simultaneous Close + Distant ({split}, n={res_a['n']}) ---")
    print(
        f"  Band Sum Gain (dB): unaligned={res_a['mean_unaligned_band_gain_db']:+.3f} -> "
        f"static={res_a['mean_static_band_gain_db']:+.3f} -> "
        f"static+phase={res_a['mean_static_phase_band_gain_db']:+.3f} -> "
        f"phase_match={res_a['mean_dynamic_band_gain_db']:+.3f}"
    )
    print(
        f"  Phase Cos: un={res_a['mean_unaligned_phase_cos']:.4f} | static={res_a['mean_static_phase_cos']:.4f} | "
        f"phase_match={res_a['mean_dynamic_phase_cos']:.4f} | wins gain vs static={res_a['wins_gain_vs_static']} "
        f"| wins cos vs static={res_a['wins_cos_vs_static']} | timbre={res_a['mean_timbre_drift_db']:.3f} dB"
    )
    for c in res_a["cases"]:
        print(
            f"    {c['id']:28s} d={c['mean_delay_ms']:+6.2f}ms (rng {c['delay_range_ms']:4.2f}) pol={c['polarity']:+d} "
            f"gain: un={c['unaligned_band_gain_db']:+5.2f} st={c['static_band_gain_db']:+5.2f} dyn={c['dynamic_band_gain_db']:+5.2f}"
        )

    print(f"\n--- Track B: Moving Boom + Lav ({split}, n={res_b['n_total']}, moving={res_b['n_moving']}) ---")
    print(
        f"  Polarity: {res_b['polarity_acc_pct']:.1f}% | Moving RMSE: static={res_b['moving_static_rmse_ms']:.4f} ms -> "
        f"phase_match={res_b['moving_dynamic_rmse_ms']:.4f} ms"
    )
    print(
        f"  Moving Sum Gain (dB): un={res_b['moving_unaligned_gain_db']:+.3f} -> "
        f"static={res_b['moving_static_gain_db']:+.3f} -> phase_match={res_b['moving_dynamic_gain_db']:+.3f} "
        f"(+{res_b['moving_gain_over_static_db']:.3f} dB over static)"
    )
    print(
        f"  Moving Comb Notch (dB): static={res_b['moving_static_comb_db']:.3f} -> "
        f"phase_match={res_b['moving_dynamic_comb_db']:.3f} (-{res_b['moving_comb_reduction_pct']:.1f}%) | "
        f"Timbre drift={res_b['all_mean_timbre_drift_db']:.3f} dB"
    )

    print(f"\n--- Track C: 48 kHz Stereo Tape Azimuth Drift ({split}, n={res_c['n']}) ---")
    print(
        f"  Polarity: {res_c['polarity_acc_pct']:.1f}% | RMSE={res_c['mean_rmse_ms']:.5f} ms | "
        f"2-12kHz HF Sum Gain: un={res_c['mean_unaligned_hf_gain_db']:+.3f} -> "
        f"static={res_c['mean_static_hf_gain_db']:+.3f} -> restored={res_c['mean_restored_hf_gain_db']:+.3f} "
        f"(GT={res_c['mean_gt_hf_gain_db']:+.3f}, residual loss={res_c['mean_residual_hf_loss_db']:.3f} dB, "
        f"recovery={res_c['mean_hf_recovery_pct']:.1f}%)"
    )
    print(f"\n--- Speed (10 s @ 48 kHz CPU) ---: {speed}")
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
