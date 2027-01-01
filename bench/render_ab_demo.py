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
    align_pair,
    align_stereo_azimuth,
    compute_coherence_metrics,
    load_wav,
    resample_audio,
    resample_variable_delay,
    save_wav,
    static_gcc_phat_baseline,
)

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
ASSETS_DIR = ROOT / "docs" / "assets"


def _soft_beep(freq_hz: float, dur_s: float, sr: int, amp: float = 0.07) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.sin(math.pi * np.arange(n) / max(n - 1, 1)) ** 1.5
    return amp * env * np.sin(2.0 * math.pi * freq_hz * t)


def _fade(x: np.ndarray, sr: int, ms: float = 20.0) -> np.ndarray:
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


def _equal_blend(a: np.ndarray, b: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    """Blend two channels at equal pre-sum RMS WITHOUT re-normalizing the sum so phase cancellation/boost is audible!"""
    ra = math.sqrt(float(np.mean(a * a)) + 1e-18)
    rb = math.sqrt(float(np.mean(b * b)) + 1e-18)
    an = a / ra
    bn = b / rb
    # Unit-power incoherent sum has RMS = sqrt(0.5^2 + 0.5^2) = 0.7071; scale so coherent sum sits near target_rms
    s = 0.5 * (an + bn) * target_rms
    pk = float(np.max(np.abs(s)))
    if pk > 0.94:
        s = s * (0.94 / pk)
    return s


def _make_scene2_moving_boom_lav(sr: int = 48000) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Held-out 48 kHz LibriTTS-R speech (CC-BY-4.0) + openrir-ccby room IR: actor walks 1.5 -> 9.2 -> 2.8 ms + 120 Hz HPF + polarity flip."""
    sp, _ = load_wav(CACHE_DIR / "speech" / "libritts_preset_3570.wav", target_sr=sr, mono=True)
    nz = np.where(np.abs(sp) > 0.01 * np.max(np.abs(sp)))[0]
    sp = sp[int(nz[0]) :] if nz.size > 0 else sp
    dry = sp[: int(6.0 * sr)].copy()
    dry = _norm_rms(dry, 0.14)

    ir, _ = load_wav(CACHE_DIR / "rirs" / "openrir_office_mono.wav", target_sr=sr, mono=True)
    pk = int(np.argmax(np.abs(ir)))
    ir_tail = ir[pk + int(0.005 * sr) : pk + int(0.40 * sr)]

    n = dry.size
    t = np.arange(n, dtype=np.float64) / float(sr)
    true_tau_ms = 5.35 + 3.85 * np.sin(2.0 * math.pi * 0.26 * t - 0.8)
    rng = np.random.default_rng(2026)

    lav = dry + rng.standard_normal(n) * 0.0015
    boom_dir = -resample_variable_delay(dry, -true_tau_ms * sr / 1000.0)
    sos = butter(4, 120.0, btype="highpass", fs=sr, output="sos")
    boom_dir = sosfilt(sos, boom_dir)
    rev = fftconvolve(boom_dir, ir_tail, mode="full")[:n]
    rev *= (math.sqrt(float(np.mean(boom_dir ** 2))) * 10.0 ** (-6.0 / 20.0)) / (math.sqrt(float(np.mean(rev ** 2))) + 1e-18)
    boom = boom_dir + rev + rng.standard_normal(n) * 0.004

    stat_boom, _, _ = static_gcc_phat_baseline(lav, boom, sr=sr, max_delay_ms=25.0)
    res = align_pair(lav, boom, sr=sr, mode="dynamic", spectral_phase=True)

    un_sum = _equal_blend(lav, boom)
    st_sum = _equal_blend(lav, stat_boom)
    al_sum = _equal_blend(lav, res.aligned_target)

    true_at_f = np.interp(res.delay_times_s, t, true_tau_ms)
    act = res.confidence > 0.15 * float(np.max(res.confidence) + 1e-12)
    rmse = math.sqrt(float(np.mean((res.delay_ms[act] - true_at_f[act]) ** 2)))
    info = {
        "rmse_ms": round(rmse, 4),
        "polarity": res.polarity,
        "unaligned_gain_db": res.metrics_before["band_sum_gain_db"],
        "static_gain_db": compute_coherence_metrics(lav, stat_boom, sr)["band_sum_gain_db"],
        "aligned_gain_db": res.metrics_after["band_sum_gain_db"],
    }
    return un_sum, st_sum, al_sum, info


def _make_scene1_real_ami(sr_out: int = 48000) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Real held-out AMI simultaneous close (IHM) + distant array (SDM) meeting clip with strongest phase rescue."""
    test_json = json.loads((ROOT / "bench/results/gate1_test.json").read_text())
    ami_cases = test_json["track_a_ami_real"]["cases"]
    # Pick held-out AMI clip with strongest unaligned->aligned coherent gain improvement
    best = max(ami_cases, key=lambda c: (c["dynamic_band_gain_db"] - c["unaligned_band_gain_db"]) + 0.5 * (c["dynamic_band_gain_db"] - c["static_band_gain_db"]))
    ami_dir = CACHE_DIR / "ami" / "test"
    ihm, sr = load_wav(ami_dir / f"{best['id']}_ihm.wav", mono=True)
    sdm, _ = load_wav(ami_dir / f"{best['id']}_sdm.wav", mono=True)
    n = min(ihm.size, sdm.size, int(5.5 * sr))
    ihm, sdm = ihm[:n], sdm[:n]

    stat_sdm, _, _ = static_gcc_phat_baseline(ihm, sdm, sr=sr, max_delay_ms=25.0)
    res = align_pair(ihm, sdm, sr=sr, mode="dynamic", spectral_phase=True)

    un_sum = resample_audio(_equal_blend(ihm, sdm), sr, sr_out)
    st_sum = resample_audio(_equal_blend(ihm, stat_sdm), sr, sr_out)
    al_sum = resample_audio(_equal_blend(ihm, res.aligned_target), sr, sr_out)
    info = {
        "ami_id": best["id"],
        "mean_delay_ms": round(res.mean_delay_ms, 2),
        "unaligned_gain_db": res.metrics_before["band_sum_gain_db"],
        "static_gain_db": compute_coherence_metrics(ihm, stat_sdm, sr)["band_sum_gain_db"],
        "aligned_gain_db": res.metrics_after["band_sum_gain_db"],
    }
    return un_sum, st_sum, al_sum, info


def _make_scene3_stereo_azimuth(sr: int = 48000) -> tuple[np.ndarray, np.ndarray, dict]:
    """48 kHz real Virtuosity Drums (CC0-1.0) + openrir-ccby stereo ambience (CC-BY-4.0) with drifting tape azimuth (-0.55 -> +0.45 ms)."""
    drums, _ = load_wav(CACHE_DIR / "instruments" / "virtuosity_drums_oh_stereo.wav", target_sr=sr, mono=True)
    while drums.size < int(5.0 * sr):
        drums = np.concatenate([drums, drums])
    dry = _norm_rms(drums[: int(5.0 * sr)], 0.14)

    ortf, _ = load_wav(CACHE_DIR / "rirs" / "openrir_office_stereo.wav", target_sr=sr, mono=False)
    pk = int(np.argmax(np.abs(ortf[:, 0])))
    ir_l = ortf[pk : pk + int(0.22 * sr), 0]
    ir_r = ortf[pk : pk + int(0.22 * sr), 1]
    rev_l = fftconvolve(dry, ir_l, mode="full")[: dry.size]
    rev_r = fftconvolve(dry, ir_r, mode="full")[: dry.size]
    scale = (0.14 * 10.0 ** (-8.5 / 20.0)) / (math.sqrt(float(np.mean(rev_l ** 2))) + 1e-18)
    master_l = dry + rev_l * scale
    master_r = dry + rev_r * scale

    t = np.arange(dry.size, dtype=np.float64) / float(sr)
    true_tau_ms = -0.55 + 1.0 * (t / (dry.size / float(sr)))
    skewed_r = resample_variable_delay(master_r, -true_tau_ms * sr / 1000.0)
    fixed, res = align_stereo_azimuth(np.stack([master_l, skewed_r], axis=1), sr=sr, max_delay_ms=3.0)

    # Mono sum exposes tape azimuth HF collapse immediately even on a phone speaker!
    mono_bad = _equal_blend(master_l, skewed_r)
    mono_good = _equal_blend(fixed[:, 0], fixed[:, 1])
    info = {
        "unaligned_hf_gain_db": res.metrics_before["hf_sum_gain_db"],
        "restored_hf_gain_db": res.metrics_after["hf_sum_gain_db"],
    }
    return mono_bad, mono_good, info


def main() -> None:
    sr = 48000
    gap = np.zeros(int(0.35 * sr), dtype=np.float64)
    sec_gap = np.zeros(int(0.65 * sr), dtype=np.float64)
    chime_scene = np.concatenate([_soft_beep(440.0, 0.12, sr), np.zeros(int(0.05 * sr)), _soft_beep(660.0, 0.15, sr)])
    chime_ab = _soft_beep(523.25, 0.09, sr)

    s1_un, s1_st, s1_al, info1 = _make_scene1_real_ami(sr)
    s2_un, s2_st, s2_al, info2 = _make_scene2_moving_boom_lav(sr)
    s3_bad, s3_good, info3 = _make_scene3_stereo_azimuth(sr)

    parts = [
        # Scene 1: Real AMI Simultaneous Close+Distant (Unaligned -> Static -> phase-match)
        chime_scene, gap, _fade(s1_un, sr),
        gap, chime_ab, gap, _fade(s1_st, sr),
        gap, chime_ab, gap, _fade(s1_al, sr),
        sec_gap,
        # Scene 2: Moving Actor Boom+Lav Walk 48kHz (Unaligned -> Static -> phase-match)
        chime_scene, gap, _fade(s2_un, sr),
        gap, chime_ab, gap, _fade(s2_st, sr),
        gap, chime_ab, gap, _fade(s2_al, sr),
        sec_gap,
        # Scene 3: Drifting Stereo Tape Azimuth 48kHz Drums Mono Check (Skewed -> Restored)
        chime_scene, gap, _fade(s3_bad, sr),
        gap, chime_ab, gap, _fade(s3_good, sr),
    ]

    full = np.concatenate(parts)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    wav_tmp = ASSETS_DIR / "ab-demo.wav"
    mp3_out = ASSETS_DIR / "ab-demo.mp3"
    save_wav(wav_tmp, full, sample_rate=sr, bit_depth=24)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_tmp), "-c:a", "libmp3lame", "-b:a", "192k", str(mp3_out)],
        check=True,
        capture_output=True,
    )
    wav_tmp.unlink()

    # Compute exact timestamps for listening verification
    t_cur = 0.0
    labels = [
        ("Scene 1 (Real AMI) Unaligned Sum", [chime_scene, gap], s1_un),
        ("Scene 1 (Real AMI) Static Align", [gap, chime_ab, gap], s1_st),
        ("Scene 1 (Real AMI) phase-match Dynamic+Phase", [gap, chime_ab, gap], s1_al),
        ("Scene 2 (Moving Boom+Lav) Unaligned Sum", [sec_gap, chime_scene, gap], s2_un),
        ("Scene 2 (Moving Boom+Lav) Static Align", [gap, chime_ab, gap], s2_st),
        ("Scene 2 (Moving Boom+Lav) phase-match Dynamic+Phase", [gap, chime_ab, gap], s2_al),
        ("Scene 3 (Stereo Tape Azimuth Mono) Skewed Tape", [sec_gap, chime_scene, gap], s3_bad),
        ("Scene 3 (Stereo Tape Azimuth Mono) phase-match Restored", [gap, chime_ab, gap], s3_good),
    ]
    timeline = []
    for lbl, pre, seg in labels:
        for p in pre:
            t_cur += p.size / float(sr)
        t_start = t_cur
        t_cur += seg.size / float(sr)
        timeline.append(f"  {t_start:05.1f}s - {t_cur:05.1f}s : {lbl}")

    print(f"Rendered {mp3_out} ({full.size / sr:.1f}s, {mp3_out.stat().st_size // 1024} kB)")
    print("Timeline:\n" + "\n".join(timeline))
    print("Scene info:", json.dumps({"scene1_ami": info1, "scene2_boom_lav": info2, "scene3_azimuth": info3}, indent=2))


if __name__ == "__main__":
    main()
