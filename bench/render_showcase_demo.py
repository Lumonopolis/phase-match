from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phase_match import (
    align_multimic,
    align_pair,
    align_stereo_azimuth,
    load_wav,
    resample_variable_delay,
    save_wav,
)

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
ASSETS_DIR = ROOT / "docs" / "assets"


def _soft_chime(freq_hz: float, dur_s: float, sr: int, amp: float = 0.065) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.sin(math.pi * np.arange(n) / max(n - 1, 1)) ** 1.5
    return amp * env * np.sin(2.0 * math.pi * freq_hz * t)


def _fade(x: np.ndarray, sr: int, ms: float = 18.0) -> np.ndarray:
    y = x.copy()
    nf = min(y.size // 4, int(round(ms * sr / 1000.0)))
    if nf > 2:
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(nf) / float(nf)))
        y[:nf] *= ramp
        y[-nf:] *= ramp[::-1]
    return y


def _norm_rms(x: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    r = math.sqrt(float(np.mean(x * x)) + 1e-18)
    y = x * (target_rms / r)
    pk = float(np.max(np.abs(y)))
    if pk > 0.92:
        y = y * (0.92 / pk)
    return y


def _trim_active(x: np.ndarray, sr: int, thr_ratio: float = 0.04) -> np.ndarray:
    hop = max(1, int(0.02 * sr))
    pk = float(np.max(np.abs(x))) + 1e-12
    for pos in range(0, max(1, x.size - hop), hop):
        if float(np.sqrt(np.mean(x[pos : pos + hop] ** 2))) > thr_ratio * pk:
            return x[max(0, pos - int(0.05 * sr)) :]
    return x


def _equal_blend(a: np.ndarray, b: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    ra = math.sqrt(float(np.mean(a * a)) + 1e-18)
    rb = math.sqrt(float(np.mean(b * b)) + 1e-18)
    s = 0.5 * (a / ra + b / rb) * target_rms
    pk = float(np.max(np.abs(s)))
    if pk > 0.94:
        s = s * (0.94 / pk)
    return s


def _equal_blend_multi(tracks: list[np.ndarray], target_rms: float = 0.14) -> np.ndarray:
    normed = [x / math.sqrt(float(np.mean(x * x)) + 1e-18) for x in tracks]
    s = (np.sum(normed, axis=0) / float(len(tracks))) * target_rms
    pk = float(np.max(np.abs(s)))
    if pk > 0.94:
        s = s * (0.94 / pk)
    return s


def _time_varying_allpass(x: np.ndarray, sr: int, f_start: float = 280.0, f_end: float = 1750.0, r: float = 0.85) -> np.ndarray:
    n = x.size
    y = np.zeros(n, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    ratio = f_end / f_start
    for i in range(n):
        frac = i / max(n - 1, 1)
        f0 = f_start * (ratio ** frac)
        w0 = 2.0 * math.pi * f0 / sr
        a1 = -2.0 * r * math.cos(w0)
        a2 = r * r
        xi = float(x[i])
        yi = a2 * xi + a1 * x1 + x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        y[i] = yi
    return y


def _crossfade_switch(raw_sig: np.ndarray, aligned_sig: np.ndarray, switch_idx: int, sr: int) -> np.ndarray:
    """Mid-sentence seamless A->B switch with subtle 25 ms crossfade + crisp soft cue blip."""
    n = min(raw_sig.size, aligned_sig.size)
    out = np.empty(n, dtype=np.float64)
    xf = int(0.025 * sr)
    s0 = max(xf, min(n - xf, switch_idx))
    out[:s0] = raw_sig[:s0]
    w = 0.5 * (1.0 - np.cos(math.pi * np.arange(xf) / float(xf)))
    out[s0 : s0 + xf] = (1.0 - w) * raw_sig[s0 : s0 + xf] + w * aligned_sig[s0 : s0 + xf]
    out[s0 + xf :] = aligned_sig[s0 + xf : n]
    return out


def make_cut1_boom_lav_mid_sentence(sr: int = 48000) -> tuple[np.ndarray, dict]:
    """Cut 1 (~11.5 s): Moving Boom + Lav + Head-Turn Phase Sweep (LibriTTS-R + openrir-ccby, CC-BY-4.0) — Raw -> Aligned."""
    sp, _ = load_wav(CACHE_DIR / "speech" / "libritts_preset_3570.wav", target_sr=sr, mono=True)
    sp = _trim_active(sp, sr)
    while sp.size < int(11.5 * sr):
        sp = np.concatenate([sp, sp])
    dry = _norm_rms(sp[: int(11.5 * sr)].copy(), 0.14)

    ir, _ = load_wav(CACHE_DIR / "rirs" / "openrir_office_mono.wav", target_sr=sr, mono=True)
    pk = int(np.argmax(np.abs(ir)))
    ir_tail = ir[pk + int(0.005 * sr) : pk + int(0.35 * sr)]

    n = dry.size
    t = np.arange(n, dtype=np.float64) / float(sr)
    true_tau_ms = 5.2 + 3.6 * np.sin(2.0 * math.pi * 0.22 * t - 0.7)
    rng = np.random.default_rng(20261)

    lav = dry + rng.standard_normal(n) * 0.0015
    boom_dir = -resample_variable_delay(dry, -true_tau_ms * sr / 1000.0)
    boom_dir = _time_varying_allpass(boom_dir, sr, f_start=260.0, f_end=1650.0, r=0.84)
    sos = butter(4, 120.0, btype="highpass", fs=sr, output="sos")
    boom_dir = sosfilt(sos, boom_dir)
    rev = fftconvolve(boom_dir, ir_tail, mode="full")[:n]
    rev *= (math.sqrt(float(np.mean(boom_dir ** 2))) * 10.0 ** (-6.5 / 20.0)) / (
        math.sqrt(float(np.mean(rev ** 2))) + 1e-18
    )
    boom = boom_dir + rev + rng.standard_normal(n) * 0.0035

    res = align_pair(lav, boom, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=True)
    raw_mix = _equal_blend(lav, boom)
    al_mix = _equal_blend(lav, res.aligned_target)

    # Switch cleanly at 5.2 s (right into the second clause!)
    sw = int(5.2 * sr)
    clip = _fade(_crossfade_switch(raw_mix, al_mix, sw, sr), sr)
    info = {
        "duration_s": round(n / sr, 2),
        "switch_s": round(sw / sr, 2),
        "polarity": res.polarity,
        "gain_before_db": res.metrics_before["band_sum_gain_db"],
        "gain_after_db": res.metrics_after["band_sum_gain_db"],
        "comb_before_db": res.metrics_before["comb_notch_db"],
        "comb_after_db": res.metrics_after["comb_notch_db"],
        "dynamic_phase_drift_deg": res.extra["dynamic_phase_drift_deg"],
    }
    return clip, info


def make_cut2_multimic_2actor(sr: int = 48000) -> tuple[np.ndarray, np.ndarray, dict]:
    """Cut 2 (~11.5 s): 2-Actor Boom + 2 Lavs Crosstalk Scene (LibriTTS-R + AMI, CC-BY-4.0) — Raw vs Multi-Mic Aligned."""
    ami_test = CACHE_DIR / "ami" / "test"
    sp1, _ = load_wav(CACHE_DIR / "speech" / "libritts_preset_3570.wav", target_sr=sr, mono=True)
    sp2, _ = load_wav(ami_test / "test_04_ES2004c_MEE014_ihm.wav", target_sr=sr, mono=True)
    sp1 = _trim_active(sp1, sr)

    dur = 5.4
    n = int(dur * sr)
    off = min(int(21.40 * sr), max(0, sp1.size - n))
    a1_src = _norm_rms(sp1[off : off + n].copy(), 0.14)
    a2_src = _norm_rms(sp2[:n].copy(), 0.14)

    t = np.arange(n, dtype=np.float64) / float(sr)
    # Actor 1 speaks 0.0..2.9s, Actor 2 speaks 2.5..5.4s (overlapping handoff!)
    g1 = np.clip(1.0 - (t - 2.65) / 0.30, 0.0, 1.0)
    g2 = np.clip((t - 2.45) / 0.30, 0.0, 1.0)
    s1 = a1_src * g1
    s2 = a2_src * g2

    tau1 = 2.6 + 1.8 * np.sin(2.0 * math.pi * 0.25 * t)
    tau2 = 8.4 - 2.2 * np.cos(2.0 * math.pi * 0.22 * t)
    bleed = 10.0 ** (-9.5 / 20.0)
    bleed_sh = np.full(n, -1.9 * sr / 1000.0, dtype=np.float64)
    rng = np.random.default_rng(20262)

    boom = (
        resample_variable_delay(s1, -tau1 * sr / 1000.0)
        + resample_variable_delay(s2, -tau2 * sr / 1000.0)
        + rng.standard_normal(n) * 0.0025
    )
    lav1 = s1 + bleed * resample_variable_delay(s2, bleed_sh) + rng.standard_normal(n) * 0.0015
    lav2 = -s2 + bleed * resample_variable_delay(s1, bleed_sh) + rng.standard_normal(n) * 0.0015

    res = align_multimic(boom, [lav1, lav2], sr=sr, strategy="lavs_to_boom", dynamic_phase=True)
    raw_mix = _fade(_equal_blend_multi([boom, lav1, lav2], 0.15), sr)
    al_mix = _fade(_equal_blend_multi([res.aligned_boom, res.aligned_lavs[0], res.aligned_lavs[1]], 0.15), sr)
    info = {
        "each_dur_s": dur,
        "lav_polarities": [r.polarity for r in res.lav_results],
        "crosstalk_rejected_pct": res.crosstalk_rejected_pct,
        "mix_gain_before_db": res.mix_gain_before_db,
        "mix_gain_after_db": res.mix_gain_after_db,
    }
    return raw_mix, al_mix, info


def make_cut3_azimuth_mid_groove(sr: int = 48000) -> tuple[np.ndarray, dict]:
    """Cut 3 (~10.0 s): Drifting 48 kHz Stereo Tape Drums Mono Check (Virtuosity Drums CC0-1.0 + openrir-ccby CC-BY-4.0)."""
    drums, _ = load_wav(CACHE_DIR / "instruments" / "virtuosity_drums_oh_stereo.wav", target_sr=sr, mono=True)
    while drums.size < int(10.0 * sr):
        drums = np.concatenate([drums, drums])
    dry = _norm_rms(drums[: int(10.0 * sr)], 0.14)

    ortf, _ = load_wav(CACHE_DIR / "rirs" / "openrir_office_stereo.wav", target_sr=sr, mono=False)
    pk = int(np.argmax(np.abs(ortf[:, 0])))
    ir_l = ortf[pk : pk + int(0.22 * sr), 0]
    ir_r = ortf[pk : pk + int(0.22 * sr), 1]
    rev_l = fftconvolve(dry, ir_l, mode="full")[: dry.size]
    rev_r = fftconvolve(dry, ir_r, mode="full")[: dry.size]
    sc = (0.14 * 10.0 ** (-8.5 / 20.0)) / (math.sqrt(float(np.mean(rev_l ** 2))) + 1e-18)
    master_l = dry + rev_l * sc
    master_r = dry + rev_r * sc

    t = np.arange(dry.size, dtype=np.float64) / float(sr)
    tau_az = -0.55 + 1.05 * (t / (dry.size / float(sr)))
    skewed_r = resample_variable_delay(master_r, -tau_az * sr / 1000.0)
    fixed, res = align_stereo_azimuth(np.stack([master_l, skewed_r], axis=1), sr=sr, max_delay_ms=3.0)

    mono_bad = _equal_blend(master_l, skewed_r, 0.15)
    mono_good = _equal_blend(fixed[:, 0], fixed[:, 1], 0.15)
    sw = int(4.6 * sr)
    clip = _fade(_crossfade_switch(mono_bad, mono_good, sw, sr), sr)
    info = {
        "duration_s": round(dry.size / sr, 2),
        "switch_s": round(sw / sr, 2),
        "hf_before_db": res.metrics_before["hf_sum_gain_db"],
        "hf_after_db": res.metrics_after["hf_sum_gain_db"],
    }
    return clip, info


def main() -> None:
    sr = 48000
    gap = np.zeros(int(0.30 * sr), dtype=np.float64)
    sec_gap = np.zeros(int(0.55 * sr), dtype=np.float64)
    chime_sec = np.concatenate([_soft_chime(440.0, 0.10, sr), np.zeros(int(0.04 * sr)), _soft_chime(660.0, 0.13, sr)])
    chime_ab = _soft_chime(587.33, 0.08, sr)

    cut1, info1 = make_cut1_boom_lav_mid_sentence(sr)
    cut2_raw, cut2_al, info2 = make_cut2_multimic_2actor(sr)
    cut3, info3 = make_cut3_azimuth_mid_groove(sr)

    parts = [
        # Cut 1: Moving Boom+Lav + Head-Turn Phase Sweep (mid-sentence switch Raw -> phase-match at ~5.8s)
        chime_sec, gap, cut1,
        sec_gap,
        # Cut 2: 2-Actor Boom + 2 Lavs Crosstalk Scene (Raw 3-mic mix -> phase-match Multi-Mic)
        chime_sec, gap, cut2_raw,
        gap, chime_ab, gap, cut2_al,
        sec_gap,
        # Cut 3: Drifting Stereo Tape Drums Mono Check (mid-groove switch Skewed -> Restored)
        chime_sec, gap, cut3,
    ]
    full = np.concatenate(parts)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    wav_tmp = ASSETS_DIR / "showcase-demo.wav"
    mp3_out = ASSETS_DIR / "showcase-demo.mp3"
    save_wav(wav_tmp, full, sample_rate=sr, bit_depth=24)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_tmp), "-c:a", "libmp3lame", "-b:a", "192k", str(mp3_out)],
        check=True,
        capture_output=True,
    )
    wav_tmp.unlink()

    t_cur = 0.0
    def _advance(arrs: list[np.ndarray]) -> float:
        nonlocal t_cur
        for a in arrs:
            t_cur += a.size / float(sr)
        return t_cur

    c1_s = _advance([chime_sec, gap])
    c1_e = _advance([cut1])
    c2r_s = _advance([sec_gap, chime_sec, gap])
    c2r_e = _advance([cut2_raw])
    c2a_s = _advance([gap, chime_ab, gap])
    c2a_e = _advance([cut2_al])
    c3_s = _advance([sec_gap, chime_sec, gap])
    c3_e = _advance([cut3])

    print(f"Rendered {mp3_out} ({full.size / sr:.1f}s, {mp3_out.stat().st_size // 1024} kB)")
    print(f"  {c1_s:05.1f}s - {c1_e:05.1f}s : Cut 1 Moving Boom+Lav + Head-Turn (Raw -> Aligned switch at {c1_s + info1['switch_s']:05.1f}s)")
    print(f"  {c2r_s:05.1f}s - {c2r_e:05.1f}s : Cut 2 2-Actor Boom + 2 Lavs Crosstalk (Raw 3-Mic Mix)")
    print(f"  {c2a_s:05.1f}s - {c2a_e:05.1f}s : Cut 2 2-Actor Boom + 2 Lavs Crosstalk (phase-match Multi-Mic Aligned)")
    print(f"  {c3_s:05.1f}s - {c3_e:05.1f}s : Cut 3 Drifting Stereo Tape Drums Mono (Skewed -> Restored switch at {c3_s + info3['switch_s']:05.1f}s)")
    print(json.dumps({"cut1": info1, "cut2": info2, "cut3": info3}, indent=2))


if __name__ == "__main__":
    main()
