from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

from bench.evaluate_gate1 import _ltas_drift_db
from phase_match import (
    align_multimic,
    align_pair,
    compute_coherence_metrics,
    load_wav,
    resample_variable_delay,
    static_gcc_phat_baseline,
)

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _apply_tv_allpass_phase(x: np.ndarray, sr: int, f_start_hz: float, f_end_hz: float, q: float = 0.85) -> np.ndarray:
    """Apply a physically smooth time-varying 2nd-order allpass phase shift (head turn / shotgun off-axis)."""
    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    win = np.sqrt(np.hanning(n_fft + 1)[:-1])
    xp = np.pad(x, (n_fft, n_fft), mode="constant")
    n_frames = 1 + (xp.size - n_fft) // hop
    freqs = rfftfreq(n_fft, 1.0 / sr)
    w = 2.0 * math.pi * freqs / float(sr)
    ejw = np.exp(-1j * w)
    ej2w = ejw * ejw

    out_p = np.zeros(xp.size, dtype=np.float64)
    w_acc = np.zeros(xp.size, dtype=np.float64)
    w2 = win * win
    for f in range(n_frames):
        frac = f / max(n_frames - 1, 1)
        # Smooth logistic/linear sweep across utterance simulating actor turning head 90 deg
        fc = f_start_hz * ((f_end_hz / f_start_hz) ** frac)
        w0 = 2.0 * math.pi * fc / float(sr)
        alpha = math.sin(w0) / (2.0 * q)
        b0 = 1.0 - alpha
        b1 = -2.0 * math.cos(w0)
        b2 = 1.0 + alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * math.cos(w0)
        a2 = 1.0 - alpha
        H = (b0 + b1 * ejw + b2 * ej2w) / (a0 + a1 * ejw + a2 * ej2w)
        s = f * hop
        X = rfft(xp[s : s + n_fft] * win)
        y_f = irfft(X * H, n=n_fft) * win
        out_p[s : s + n_fft] += y_f
        w_acc[s : s + n_fft] += w2
    return out_p[n_fft : n_fft + x.size] / np.maximum(w_acc[n_fft : n_fft + x.size], 1e-12)


def _apply_moving_wall_bounce(x: np.ndarray, sr: int, r_start_ms: float, r_end_ms: float, refl_gain: float = 0.58) -> np.ndarray:
    """Direct path + moving acoustic early wall reflection (walking past glass/concrete surface)."""
    n = x.size
    t = np.arange(n, dtype=np.float64) / float(sr)
    tau_r_ms = r_start_ms + (r_end_ms - r_start_ms) * (t / max(t[-1], 1e-6))
    refl = resample_variable_delay(x, -tau_r_ms * sr / 1000.0)
    # Mild wall absorption LP above 5 kHz
    sos = butter(2, min(5500.0, sr * 0.42), btype="lowpass", fs=sr, output="sos")
    refl = sosfilt(sos, refl)
    y = x + refl_gain * refl
    return y / math.sqrt(1.0 + refl_gain * refl_gain)


def _trim_active(x: np.ndarray, sr: int, dur_s: float) -> np.ndarray:
    """Slice active speech starting from the first audible onset (never leading dead silence)."""
    nz = np.where(np.abs(x) > 0.02 * float(np.max(np.abs(x)) + 1e-12))[0]
    start = int(nz[0]) if nz.size > 0 else 0
    seg = x[start : start + int(round(dur_s * sr))]
    if seg.size < int(round(dur_s * sr)):
        seg = np.pad(seg, (0, int(round(dur_s * sr)) - seg.size))
    return seg


def eval_track_d1_dynamic_phase(split: str) -> dict:
    """Track D1: Time-varying spectral phase drift (head turns, off-axis shotgun, moving wall bounces)."""
    oa = CACHE_DIR / "openair"
    room_ir48, _ = load_wav(oa / "typing_omni.wav", target_sr=48000, mono=True)
    room_ir16, _ = load_wav(oa / "typing_omni.wav", target_sr=16000, mono=True)
    ami_dir = CACHE_DIR / "ami" / split
    ami_pairs = json.loads((ami_dir / "pairs.json").read_text())

    sp48, _ = load_wav(oa / "adult_female_speech.wav", target_sr=48000, mono=True)
    nz = np.where(np.abs(sp48) > 0.01 * np.max(np.abs(sp48)))[0]
    sp48 = sp48[int(nz[0]) :] if nz.size > 0 else sp48

    sources: list[tuple[str, np.ndarray, int, np.ndarray]] = []
    if split == "dev":
        m1, _ = load_wav(oa / "macbeth_1.wav", target_sr=48000, mono=True)
        sources.append(("female_a_48k", sp48[: int(7.5 * 48000)], 48000, room_ir48))
        sources.append(("macbeth1_48k", _trim_active(m1, 48000, 7.5), 48000, room_ir48))
        for item in ami_pairs[:2]:
            x, _ = load_wav(ami_dir / item["ihm_wav"], target_sr=16000, mono=True)
            sources.append((f"{item['id']}_16k", x[: int(7.5 * 16000)], 16000, room_ir16))
    else:
        m2, _ = load_wav(oa / "macbeth_2.wav", target_sr=48000, mono=True)
        off = min(int(12 * 48000), max(0, sp48.size - int(7.5 * 48000)))
        sources.append(("female_b_48k", sp48[off : off + int(7.5 * 48000)], 48000, room_ir48))
        sources.append(("macbeth2_48k", _trim_active(m2, 48000, 7.5), 48000, room_ir48))
        for item in ami_pairs[:2]:
            x, _ = load_wav(ami_dir / item["ihm_wav"], target_sr=16000, mono=True)
            sources.append((f"{item['id']}_16k", x[: int(7.5 * 16000)], 16000, room_ir16))

    scenarios = [
        ("head_turn_allpass_sweep", lambda t: 2.0 + 0.9 * t, "ap_sweep", 1, 22.0),
        ("moving_wall_bounce", lambda t: 4.5 + 2.8 * np.sin(2.0 * math.pi * 0.2 * t), "wall_bounce", -1, 20.0),
        ("dual_allpass_head_turn", lambda t: 9.0 - 0.85 * t, "dual_ap", -1, 22.0),
    ]

    cases = []
    seed = 500 if split == "dev" else 600
    for src_name, dry, sr, ir in sources:
        for sc_name, tau_fn, pkind, pol_true, snr_db in scenarios:
            seed += 1
            rng = np.random.default_rng(seed)
            n = dry.size
            t = np.arange(n, dtype=np.float64) / float(sr)
            true_tau_ms = tau_fn(t)

            ref = dry + rng.standard_normal(n) * (math.sqrt(float(np.mean(dry * dry)) + 1e-18) * 10.0 ** (-(snr_db + 8.0) / 20.0))
            boom_dir = float(pol_true) * resample_variable_delay(dry, -true_tau_ms * sr / 1000.0)
            if pkind == "ap_sweep":
                boom_dir = _apply_tv_allpass_phase(boom_dir, sr, 240.0, 1900.0, q=0.75)
            elif pkind == "wall_bounce":
                boom_dir = _apply_moving_wall_bounce(boom_dir, sr, 0.9, 3.2, refl_gain=0.58)
            else:
                boom_dir = _apply_tv_allpass_phase(boom_dir, sr, 220.0, 1400.0, q=0.7)
                boom_dir = _apply_tv_allpass_phase(boom_dir, sr, 1800.0, 420.0, q=0.9)

            # Mild boom HPF + room tail + noise
            sos = butter(2, 100.0, btype="highpass", fs=sr, output="sos")
            boom_dir = sosfilt(sos, boom_dir)
            pk = int(np.argmax(np.abs(ir)))
            ir_t = ir[pk + int(0.005 * sr) : pk + int(0.35 * sr)]
            rev = fftconvolve(boom_dir, ir_t, mode="full")[:n]
            d_rms = math.sqrt(float(np.mean(boom_dir * boom_dir)) + 1e-18)
            r_rms = math.sqrt(float(np.mean(rev * rev)) + 1e-18)
            boom = boom_dir + rev * (d_rms * 10.0 ** (-6.5 / 20.0) / r_rms)
            b_rms = math.sqrt(float(np.mean(boom * boom)) + 1e-18)
            boom = boom + rng.standard_normal(n) * (b_rms * 10.0 ** (-snr_db / 20.0))

            m_un = compute_coherence_metrics(ref, boom, sr, f_lo=150.0, f_hi=4500.0)
            stat_al, _, _ = static_gcc_phat_baseline(ref, boom, sr=sr, max_delay_ms=25.0)
            m_stat = compute_coherence_metrics(ref, stat_al, sr, f_lo=150.0, f_hi=4500.0)

            res_v1 = align_pair(ref, boom, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=False)
            res_v2 = align_pair(ref, boom, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=True)
            timbre_v2 = _ltas_drift_db(boom, res_v2.aligned_target, sr)

            cases.append(
                {
                    "id": f"{src_name}__{sc_name}",
                    "sr": sr,
                    "unaligned_gain_db": m_un["band_sum_gain_db"],
                    "static_gain_db": m_stat["band_sum_gain_db"],
                    "v1_global_phase_gain_db": res_v1.metrics_after["band_sum_gain_db"],
                    "v2_dynamic_phase_gain_db": res_v2.metrics_after["band_sum_gain_db"],
                    "v1_phase_cos": res_v1.metrics_after["phase_cos"],
                    "v2_phase_cos": res_v2.metrics_after["phase_cos"],
                    "v1_comb_db": res_v1.metrics_after["comb_notch_db"],
                    "v2_comb_db": res_v2.metrics_after["comb_notch_db"],
                    "phase_drift_deg": res_v2.extra.get("dynamic_phase_drift_deg", 0.0),
                    "timbre_drift_db": round(timbre_v2, 3),
                    "win_vs_v1": res_v2.metrics_after["band_sum_gain_db"] > res_v1.metrics_after["band_sum_gain_db"],
                }
            )

    n_c = len(cases)
    wins = sum(1 for c in cases if c["win_vs_v1"])
    return {
        "n": n_c,
        "mean_unaligned_gain_db": round(statistics.mean(c["unaligned_gain_db"] for c in cases), 3),
        "mean_static_gain_db": round(statistics.mean(c["static_gain_db"] for c in cases), 3),
        "mean_v1_global_gain_db": round(statistics.mean(c["v1_global_phase_gain_db"] for c in cases), 3),
        "mean_v2_dynamic_gain_db": round(statistics.mean(c["v2_dynamic_phase_gain_db"] for c in cases), 3),
        "gain_over_v1_db": round(
            statistics.mean(c["v2_dynamic_phase_gain_db"] - c["v1_global_phase_gain_db"] for c in cases), 3
        ),
        "mean_v1_comb_db": round(statistics.mean(c["v1_comb_db"] for c in cases), 3),
        "mean_v2_comb_db": round(statistics.mean(c["v2_comb_db"] for c in cases), 3),
        "mean_v1_phase_cos": round(statistics.mean(c["v1_phase_cos"] for c in cases), 4),
        "mean_v2_phase_cos": round(statistics.mean(c["v2_phase_cos"] for c in cases), 4),
        "mean_timbre_drift_db": round(statistics.mean(c["timbre_drift_db"] for c in cases), 3),
        "wins_vs_v1": f"{wins}/{n_c}",
        "cases": cases,
    }


def _place_turns(speech: np.ndarray, total_len: int, windows_s: list[tuple[float, float]], sr: int) -> np.ndarray:
    """Place active speaking turns of an actor onto a shared scene timeline with smooth 30 ms fades."""
    out = np.zeros(total_len, dtype=np.float64)
    cursor = 0
    fade = int(0.030 * sr)
    for t0, t1 in windows_s:
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(total_len, int(round(t1 * sr)))
        seg_len = s1 - s0
        if seg_len <= 2 * fade:
            continue
        if cursor + seg_len > speech.size:
            cursor = 0
        seg = speech[cursor : cursor + seg_len].copy()
        cursor += seg_len
        if seg.size < seg_len:
            seg = np.pad(seg, (0, seg_len - seg.size))
        w = np.ones(seg_len, dtype=np.float64)
        ramp = 0.5 - 0.5 * np.cos(math.pi * np.arange(fade) / float(fade))
        w[:fade] = ramp
        w[-fade:] = ramp[::-1]
        out[s0:s1] += seg * w
    return out


def eval_track_d2_multimic_crosstalk(split: str) -> dict:
    """Track D2: 1 Boom + 2/3 Actor Lavs with realistic inter-actor crosstalk bleed (-9..-12 dB) & overlaps."""
    oa = CACHE_DIR / "openair"
    room_ir16, _ = load_wav(oa / "typing_omni.wav", target_sr=16000, mono=True)
    room_ir48, _ = load_wav(oa / "typing_omni.wav", target_sr=48000, mono=True)
    ami_dir = CACHE_DIR / "ami" / split
    ami_pairs = json.loads((ami_dir / "pairs.json").read_text())

    # Collect disjoint speakers for multi-actor dialogues
    spk_wavs: list[tuple[str, np.ndarray]] = []
    seen_spks: set[str] = set()
    for item in ami_pairs:
        if item["speaker_id"] not in seen_spks:
            x, _ = load_wav(ami_dir / item["ihm_wav"], target_sr=16000, mono=True)
            x = x / (math.sqrt(float(np.mean(x * x)) + 1e-18)) * 0.12
            spk_wavs.append((item["speaker_id"], x))
            seen_spks.add(item["speaker_id"])

    # Also build one 48 kHz 2-actor scene from OpenAIR Macbeth + Adult Female Speech (disjoint halves!)
    sp48, _ = load_wav(oa / "adult_female_speech.wav", target_sr=48000, mono=True)
    nz = np.where(np.abs(sp48) > 0.01 * np.max(np.abs(sp48)))[0]
    sp48 = sp48[int(nz[0]) :] if nz.size > 0 else sp48
    if split == "dev":
        m_act, _ = load_wav(oa / "macbeth_1.wav", target_sr=48000, mono=True)
        a_48 = sp48[: int(8 * 48000)]
    else:
        m_act, _ = load_wav(oa / "macbeth_2.wav", target_sr=48000, mono=True)
        off = min(int(12 * 48000), max(0, sp48.size - int(8 * 48000)))
        a_48 = sp48[off : off + int(8 * 48000)]
    a_48 = a_48 / (math.sqrt(float(np.mean(a_48 * a_48)) + 1e-18)) * 0.12
    b_48 = _trim_active(m_act, 48000, 8.0)
    b_48 = b_48 / (math.sqrt(float(np.mean(b_48 * b_48)) + 1e-18)) * 0.12

    scenes: list[tuple[str, int, list[np.ndarray], list[list[tuple[float, float]]], list, np.ndarray]] = [
        (
            f"{split}_48k_2actor_scene",
            48000,
            [a_48, b_48],
            [[(0.2, 3.0), (5.0, 8.2)], [(2.6, 5.5), (7.8, 9.6)]],
            [lambda t: 2.2 + 0.6 * t, lambda t: 13.5 - 0.5 * t],
            room_ir48,
        ),
    ]
    # Add 2-actor and 3-actor 16 kHz AMI multi-speaker scenes
    for s_idx in range(min(3, max(1, len(spk_wavs) - 1))):
        s0 = spk_wavs[s_idx % len(spk_wavs)][1]
        s1 = spk_wavs[(s_idx + 1) % len(spk_wavs)][1]
        scenes.append(
            (
                f"{split}_ami_2actor_{s_idx+1}",
                16000,
                [s0, s1],
                [[(0.2, 2.9), (4.8, 7.6)], [(2.4, 5.3), (7.2, 9.6)]],
                [lambda t, k=s_idx: 2.5 + 0.55 * t + 0.4 * k, lambda t, k=s_idx: 12.8 - 0.45 * t - 0.3 * k],
                room_ir16,
            )
        )
    if len(spk_wavs) >= 3:
        scenes.append(
            (
                f"{split}_ami_3actor_roundtable",
                16000,
                [spk_wavs[0][1], spk_wavs[1][1], spk_wavs[2][1]],
                [[(0.2, 2.6), (6.8, 9.4)], [(2.3, 4.9)], [(4.6, 7.2), (9.0, 10.6)]],
                [lambda t: 2.0 + 0.5 * t, lambda t: 10.5 + 0.3 * t, lambda t: 16.5 - 0.5 * t],
                room_ir16,
            )
        )

    cases = []
    seed = 700 if split == "dev" else 800
    for sc_name, sr, raw_actors, turn_wins, tau_fns, ir in scenes:
        seed += 1
        rng = np.random.default_rng(seed)
        dur_s = 10.0 if len(raw_actors) == 2 else 11.0
        n = int(round(dur_s * sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        n_act = len(raw_actors)

        clean_actors = [_place_turns(raw_actors[i], n, turn_wins[i], sr) for i in range(n_act)]
        true_taus = [tau_fns[i](t) for i in range(n_act)]

        # Construct realistic lav tracks: close actor + realistic -9.5 dB acoustic bleed from other actors!
        lavs: list[np.ndarray] = []
        bleed_gain = 10.0 ** (-9.5 / 20.0)
        for i in range(n_act):
            lv = clean_actors[i].copy()
            for j in range(n_act):
                if j == i:
                    continue
                # Inter-actor acoustic bleed arrives ~3.5 ms delayed
                lv += bleed_gain * resample_variable_delay(clean_actors[j], np.full(n, -3.5 * sr / 1000.0))
            lv += rng.standard_normal(n) * 0.0025
            lavs.append(lv)

        # Shared overhead boom hears every actor at their OWN moving propagation delay + HPF + room tail!
        boom_dir = np.zeros(n, dtype=np.float64)
        for i in range(n_act):
            pol_i = -1 if (i % 2 == 1) else 1
            boom_dir += float(pol_i) * resample_variable_delay(clean_actors[i], -true_taus[i] * sr / 1000.0)
        sos = butter(2, 100.0, btype="highpass", fs=sr, output="sos")
        boom_dir = sosfilt(sos, boom_dir)
        pk = int(np.argmax(np.abs(ir)))
        ir_t = ir[pk + int(0.005 * sr) : pk + int(0.35 * sr)]
        rev = fftconvolve(boom_dir, ir_t, mode="full")[:n]
        d_rms = math.sqrt(float(np.mean(boom_dir * boom_dir)) + 1e-18)
        r_rms = math.sqrt(float(np.mean(rev * rev)) + 1e-18)
        boom = boom_dir + rev * (d_rms * 10.0 ** (-6.0 / 20.0) / r_rms)
        boom += rng.standard_normal(n) * (d_rms * 10.0 ** (-22.0 / 20.0))

        # 1. Naive pairwise baseline (v1 align_pair(boom, lav_i) WITHOUT crosstalk dominance guard!)
        naive_rmses = []
        naive_act_gains = []
        naive_lavs = []
        for i in range(n_act):
            rn = align_pair(boom, lavs[i], sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=True)
            naive_lavs.append(rn.aligned_target)
            true_at_f = np.interp(rn.delay_times_s, t, -true_taus[i])
            act_i = np.interp(rn.delay_times_s, t, np.abs(clean_actors[i])) > 0.02
            if not np.any(act_i):
                act_i = np.ones_like(true_at_f, dtype=bool)
            naive_rmses.append(math.sqrt(float(np.mean((rn.delay_ms[act_i] - true_at_f[act_i]) ** 2))))
            # Measure coherent sum gain strictly during Actor i's own active speech turns!
            turn_mask = np.zeros(n, dtype=bool)
            for t0_w, t1_w in turn_wins[i]:
                turn_mask[int(t0_w * sr) : int(t1_w * sr)] = True
            naive_act_gains.append(compute_coherence_metrics(boom[turn_mask], rn.aligned_target[turn_mask], sr)["band_sum_gain_db"])

        # 2. v2 Crosstalk-Immune align_multimic (lavs_to_boom)
        res_mm = align_multimic(boom, lavs, sr=sr, strategy="lavs_to_boom", spectral_phase=True, dynamic_phase=True)
        mm_rmses = []
        mm_act_gains = []
        for i, ri in enumerate(res_mm.lav_results):
            true_at_f = np.interp(ri.delay_times_s, t, -true_taus[i])
            act_i = np.interp(ri.delay_times_s, t, np.abs(clean_actors[i])) > 0.02
            if not np.any(act_i):
                act_i = np.ones_like(true_at_f, dtype=bool)
            mm_rmses.append(math.sqrt(float(np.mean((ri.delay_ms[act_i] - true_at_f[act_i]) ** 2))))
            turn_mask = np.zeros(n, dtype=bool)
            for t0_w, t1_w in turn_wins[i]:
                turn_mask[int(t0_w * sr) : int(t1_w * sr)] = True
            mm_act_gains.append(compute_coherence_metrics(boom[turn_mask], ri.aligned_target[turn_mask], sr)["band_sum_gain_db"])

        # Measure naive mix gain on identical metric
        def _mix_gain(b_s: np.ndarray, l_s: list[np.ndarray]) -> float:
            trs = [b_s] + l_s
            nrm = [tr / math.sqrt(float(np.mean(tr * tr)) + 1e-18) for tr in trs]
            mx = np.sum(nrm, axis=0)
            return round(10.0 * math.log10((float(np.mean(mx * mx)) + 1e-18) / (sum(float(np.mean(tr * tr)) for tr in nrm) + 1e-18)), 3)

        naive_gain = _mix_gain(boom, naive_lavs)
        res_b2l = align_multimic(boom, lavs, sr=sr, strategy="boom_to_lavs", spectral_phase=True, dynamic_phase=True)

        cases.append(
            {
                "id": sc_name,
                "sr": sr,
                "n_lavs": n_act,
                "naive_mean_rmse_ms": round(statistics.mean(naive_rmses), 4),
                "multimic_mean_rmse_ms": round(statistics.mean(mm_rmses), 4),
                "naive_active_actor_gain_db": round(statistics.mean(naive_act_gains), 3),
                "multimic_active_actor_gain_db": round(statistics.mean(mm_act_gains), 3),
                "unaligned_mix_gain_db": res_mm.mix_gain_before_db,
                "naive_mix_gain_db": naive_gain,
                "multimic_mix_gain_db": res_mm.mix_gain_after_db,
                "boom_to_lavs_mix_gain_db": res_b2l.mix_gain_after_db,
                "xtalk_rejected_pct": res_mm.crosstalk_rejected_pct,
                "solve_ms": round(res_mm.solve_time_ms, 1),
                "win_rmse_vs_naive": statistics.mean(mm_rmses) < statistics.mean(naive_rmses),
            }
        )

    n_c = len(cases)
    wins = sum(1 for c in cases if c["win_rmse_vs_naive"])
    return {
        "n_scenes": n_c,
        "mean_naive_rmse_ms": round(statistics.mean(c["naive_mean_rmse_ms"] for c in cases), 4),
        "mean_multimic_rmse_ms": round(statistics.mean(c["multimic_mean_rmse_ms"] for c in cases), 4),
        "mean_naive_active_actor_gain_db": round(statistics.mean(c["naive_active_actor_gain_db"] for c in cases), 3),
        "mean_multimic_active_actor_gain_db": round(statistics.mean(c["multimic_active_actor_gain_db"] for c in cases), 3),
        "mean_unaligned_mix_gain_db": round(statistics.mean(c["unaligned_mix_gain_db"] for c in cases), 3),
        "mean_naive_mix_gain_db": round(statistics.mean(c["naive_mix_gain_db"] for c in cases), 3),
        "mean_multimic_mix_gain_db": round(statistics.mean(c["multimic_mix_gain_db"] for c in cases), 3),
        "mean_boom_to_lavs_mix_gain_db": round(statistics.mean(c["boom_to_lavs_mix_gain_db"] for c in cases), 3),
        "wins_rmse_vs_naive": f"{wins}/{n_c}",
        "cases": cases,
    }


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    t0 = time.perf_counter()
    d1 = eval_track_d1_dynamic_phase(split)
    d2 = eval_track_d2_multimic_crosstalk(split)
    report = {
        "split": split,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "track_d1_dynamic_phase": d1,
        "track_d2_multimic_crosstalk": d2,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / f"v2_{split}.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== PHASE-MATCH V2 BENCHMARK ({split}) ===")
    print(
        f"Track D1 (Dynamic Spectral Phase, n={d1['n']}): "
        f"Unaligned {d1['mean_unaligned_gain_db']:+.3f} -> Static {d1['mean_static_gain_db']:+.3f} -> "
        f"v1 Global {d1['mean_v1_global_gain_db']:+.3f} -> v2 Dynamic {d1['mean_v2_dynamic_gain_db']:+.3f} dB "
        f"({d1['gain_over_v1_db']:+.3f} dB over v1, wins={d1['wins_vs_v1']}, "
        f"Comb {d1['mean_v1_comb_db']:.3f}->{d1['mean_v2_comb_db']:.3f} dB, Timbre={d1['mean_timbre_drift_db']:.3f} dB)"
    )
    print(
        f"Track D2 (1 Boom + N Lavs Crosstalk, n={d2['n_scenes']}): "
        f"RMSE Naive {d2['mean_naive_rmse_ms']:.4f} ms -> MultiMic {d2['mean_multimic_rmse_ms']:.4f} ms "
        f"(wins={d2['wins_rmse_vs_naive']}) | Active-Actor Gain Naive {d2['mean_naive_active_actor_gain_db']:+.3f} -> "
        f"MultiMic {d2['mean_multimic_active_actor_gain_db']:+.3f} dB | Mix Un {d2['mean_unaligned_mix_gain_db']:+.3f} -> "
        f"Lavs2Boom {d2['mean_multimic_mix_gain_db']:+.3f} dB / Boom2Lavs {d2['mean_boom_to_lavs_mix_gain_db']:+.3f} dB"
    )
    for c in d2["cases"]:
        print(
            f"  {c['id']:<26s} ({c['n_lavs']} lavs) RMSE {c['naive_mean_rmse_ms']:.3f}->{c['multimic_mean_rmse_ms']:.3f} ms "
            f"| ActGain {c['naive_active_actor_gain_db']:+.3f}->{c['multimic_active_actor_gain_db']:+.3f} dB "
            f"| xtalk_rej={c['xtalk_rejected_pct']}"
        )
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
