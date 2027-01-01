from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, sosfilt

from phase_match import (
    align_pair,
    align_stereo_azimuth,
    load_wav,
    load_wav_with_meta,
    make_bext_chunk,
    parse_bext_time_reference,
    resample_variable_delay,
    rescale_bext_chunk,
    save_wav,
    static_gcc_phat_baseline,
)
from phase_match.cli import main as cli_main


def _make_speech_like(dur_s: float, sr: int, seed: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    phase = 2.0 * math.pi * np.cumsum(130.0 + 28.0 * np.sin(2.0 * math.pi * 0.85 * t)) / float(sr)
    src = sum((1.0 / (k ** 1.05)) * np.sin(k * phase + rng.uniform(0, 6.28)) for k in range(1, 18))
    src += 0.15 * rng.standard_normal(n)  # fricative/consonant broadband energy
    env = np.zeros(n, dtype=np.float64)
    pos = int(0.15 * sr)
    while pos < n - int(0.25 * sr):
        syll = int(rng.uniform(0.18, 0.36) * sr)
        end = min(n - int(0.18 * sr), pos + syll)
        w = np.maximum(0.0, np.sin(math.pi * np.arange(end - pos) / max(end - pos - 1, 1))) ** 1.1
        env[pos:end] = w * rng.uniform(0.6, 1.0)
        pos = end + int(rng.uniform(0.06, 0.25) * sr)
    y = src * env
    y /= float(np.sqrt(np.mean(y * y))) + 1e-12
    return y * 0.14


def test_dynamic_moving_boom_lav_tracks_sweep_and_polarity() -> None:
    sr = 48000
    dur = 5.0
    ref = _make_speech_like(dur, sr, seed=11)
    n = ref.size
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Continuous moving walk: 1.5 ms -> 8.5 ms -> 3.0 ms + inverted polarity + 110 Hz 4th-order HPF phase shift!
    true_tau_ms = 5.0 + 3.5 * np.sin(2.0 * math.pi * 0.22 * t - 0.6)
    # Apply physical delay tgt(t) = -ref(t - true_tau(t)) -> resample_variable_delay with -true_tau
    tgt_delayed = -resample_variable_delay(ref, -true_tau_ms * sr / 1000.0)
    sos = butter(4, 110.0, btype="highpass", fs=sr, output="sos")
    tgt = sosfilt(sos, tgt_delayed) + np.random.default_rng(2).standard_normal(n) * 0.004

    res = align_pair(ref, tgt, sr=sr, mode="dynamic", spectral_phase=True)
    assert res.polarity == -1

    # Compare estimated delay trajectory against true_tau_ms on active speech frames
    true_at_frames = np.interp(res.delay_times_s, t, true_tau_ms)
    act = res.confidence > 0.15 * float(np.max(res.confidence) + 1e-12)
    rmse_ms = math.sqrt(float(np.mean((res.delay_ms[act] - true_at_frames[act]) ** 2)))
    assert rmse_ms < 0.08, f"Dynamic trajectory RMSE too high: {rmse_ms:.4f} ms"

    # Must crush static baseline on coherent sum gain
    stat_aligned, _, _ = static_gcc_phat_baseline(ref, tgt, sr=sr)
    from phase_match import compute_coherence_metrics

    m_stat = compute_coherence_metrics(ref, stat_aligned, sr)
    assert res.metrics_after["band_sum_gain_db"] > m_stat["band_sum_gain_db"] + 1.0
    assert res.metrics_after["band_sum_gain_db"] > 2.2
    assert res.metrics_after["comb_notch_db"] < 1.2

    # Allpass solo timbre preservation: aligned_target magnitude spectrum must match tgt within <= 0.25 dB (200..4500 Hz)
    n_fft = 4096
    freqs = rfftfreq(n_fft, 1.0 / sr)
    sel = (freqs >= 200.0) & (freqs <= 4500.0)
    h_mag_db = 20.0 * np.log10(np.abs(rfft(res.allpass_fir, n=n_fft))[sel] + 1e-12)
    assert float(np.std(h_mag_db)) < 0.18, f"Allpass FIR magnitude ripple too large: {np.std(h_mag_db):.3f} dB"


def test_actor_walks_during_1p2s_silence_bridges_cleanly() -> None:
    """Torture test: actor walks 2.0 ms -> 9.0 ms DURING a 1.2 s silent pause between two lines."""
    sr = 16000
    line1 = _make_speech_like(2.0, sr, seed=41)
    pause = np.zeros(int(1.2 * sr), dtype=np.float64)
    line2 = _make_speech_like(2.0, sr, seed=42)
    ref = np.concatenate([line1, pause, line2])
    n = ref.size
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Smooth S-curve walk centered right in the 1.2 s silent gap (t=2.0..3.2s)
    true_tau_ms = 2.0 + 7.0 / (1.0 + np.exp(-5.0 * (t - 2.6)))
    tgt = resample_variable_delay(ref, -true_tau_ms * sr / 1000.0) + np.random.default_rng(9).standard_normal(n) * 0.003

    res = align_pair(ref, tgt, sr=sr, mode="dynamic", spectral_phase=True)
    assert res.polarity == 1
    true_at_f = np.interp(res.delay_times_s, t, true_tau_ms)
    act = res.confidence > 0.15 * float(np.max(res.confidence) + 1e-12)
    rmse_ms = math.sqrt(float(np.mean((res.delay_ms[act] - true_at_f[act]) ** 2)))
    assert rmse_ms < 0.08, f"Silence-bridge RMSE too high: {rmse_ms:.4f} ms"
    assert res.metrics_after["band_sum_gain_db"] > 2.5
    # Verify smooth velocity across the silent gap (zero teleport jumps!)
    assert res.extra["max_slope_ms_s"] < 15.0


def test_stereo_azimuth_drift_recovers_high_frequencies() -> None:
    sr = 48000
    dur = 4.5
    rng = np.random.default_rng(77)
    base = _make_speech_like(dur, sr, seed=33) + rng.standard_normal(int(dur * sr)) * 0.02
    n = base.size
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Realistic stereo with drifting tape azimuth skew -0.45 ms -> +0.45 ms
    true_tau_ms = -0.45 + 0.90 * (t / dur)
    left = base.copy()
    right = resample_variable_delay(base, -true_tau_ms * sr / 1000.0)
    stereo = np.stack([left, right], axis=1)

    fixed, res = align_stereo_azimuth(stereo, sr=sr, max_delay_ms=3.0, spectral_phase=True)
    assert fixed.shape == stereo.shape
    true_at_frames = np.interp(res.delay_times_s, t, true_tau_ms)
    act = res.confidence > 0.15 * float(np.max(res.confidence) + 1e-12)
    rmse_ms = math.sqrt(float(np.mean((res.delay_ms[act] - true_at_frames[act]) ** 2)))
    assert rmse_ms < 0.025, f"Azimuth RMSE too high: {rmse_ms:.4f} ms"
    assert res.metrics_after["hf_sum_gain_db"] > res.metrics_before["hf_sum_gain_db"] + 2.0
    assert res.metrics_after["hf_sum_gain_db"] > 2.5


def test_cli_align_and_azimuth_exports_and_error_paths(tmp_path: Path) -> None:
    sr = 16000
    ref = _make_speech_like(2.5, sr, seed=5)
    tgt = resample_variable_delay(ref, np.full(ref.size, -3.5 * sr / 1000.0))
    rp = tmp_path / "ref.wav"
    tp = tmp_path / "tgt.wav"
    save_wav(rp, ref, sample_rate=sr, bit_depth=24)
    save_wav(tp, tgt, sample_rate=sr, bit_depth=24)

    out_al = tmp_path / "aligned.wav"
    out_sum = tmp_path / "sum.wav"
    out_ir = tmp_path / "allpass.wav"
    out_traj = tmp_path / "traj.json"
    out_csv = tmp_path / "traj.csv"
    assert (
        cli_main(
            [
                "align",
                str(rp),
                str(tp),
                "-o",
                str(out_al),
                "--sum",
                str(out_sum),
                "--allpass-ir",
                str(out_ir),
                "--trajectory",
                str(out_traj),
                "--sr",
                "16000",
            ]
        )
        == 0
    )
    for p in (out_al, out_sum, out_ir, out_traj):
        assert p.exists() and p.stat().st_size > 0
    traj = json.loads(out_traj.read_text())
    assert traj["format"] == "phase-match-trajectory-v1" and len(traj["points"]) > 10

    st_in = tmp_path / "stereo.wav"
    st_out = tmp_path / "stereo_fixed.wav"
    save_wav(st_in, np.stack([ref, resample_variable_delay(ref, np.full(ref.size, -0.4 * sr / 1000.0))], axis=1), sr, 24)
    assert cli_main(["azimuth", str(st_in), "-o", str(st_out), "--trajectory", str(out_csv)]) == 0
    loaded, sr_l = load_wav(st_out, mono=False)
    assert sr_l == sr and loaded.shape == (ref.size, 2)
    assert "time_s,delay_ms,confidence" in out_csv.read_text()

    with pytest.raises(ValueError):
        align_pair(np.zeros(100), np.zeros(100), sr=sr)
    with pytest.raises(ValueError):
        align_pair(ref, tgt, sr=0)

    # Static mode on all-zero silence must return 0.0 ms delay and polarity +1 (not -max_delay_ms)
    z = np.zeros(sr, dtype=np.float64)
    st_z, st_d, st_p = static_gcc_phat_baseline(z, z, sr=sr)
    assert st_d == 0.0 and st_p == 1 and float(np.max(np.abs(st_z))) == 0.0
    res_z = align_pair(z, z, sr=sr, mode="static")
    assert res_z.mean_delay_ms == 0.0 and res_z.polarity == 1


def test_bwf_bext_roundtrip_trailing_odd_padding_and_u64_precision(tmp_path: Path) -> None:
    import struct

    sr = 48000
    tr = 172_800_000  # 01:00:00 @ 48 kHz
    bext = make_bext_chunk(time_reference=tr, description="Scene 4B Take 2", originator="SoundDevices 833")
    # Odd sample count (101 samples @ 24-bit = 303 bytes -> requires RIFF word padding!)
    sig = np.linspace(-0.2, 0.2, 101, dtype=np.float64)
    p = tmp_path / "odd_bwf.wav"
    save_wav(p, sig, sample_rate=sr, bit_depth=24, bext_chunk=bext)
    raw = p.read_bytes()
    assert len(raw) % 2 == 0
    assert struct.unpack_from("<I", raw, 4)[0] == len(raw) - 8

    arr, sr_l, meta = load_wav_with_meta(p, mono=True)
    assert sr_l == sr and arr.size == 101
    assert meta.time_reference == tr
    assert meta.bext_chunk == bext

    # Resample 48 kHz -> 16 kHz rescales TimeReference exactly
    _, sr_16, meta_16 = load_wav_with_meta(p, target_sr=16000, mono=True)
    assert sr_16 == 16000 and meta_16.time_reference == tr // 3

    # Trailing bext chunk placed AFTER data chunk must still be parsed
    fmt_payload = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    pcm = np.zeros(101, dtype="<i2").tobytes()
    body = (
        b"fmt " + struct.pack("<I", len(fmt_payload)) + fmt_payload
        + b"data" + struct.pack("<I", len(pcm)) + pcm + (b"\x00" if (len(pcm) & 1) else b"")
        + b"bext" + struct.pack("<I", len(bext)) + bext + (b"\x00" if (len(bext) & 1) else b"")
    )
    trailing_p = tmp_path / "trailing_bext.wav"
    trailing_p.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body)
    _, _, meta_tr = load_wav_with_meta(trailing_p, mono=True)
    assert meta_tr.time_reference == tr

    # Exact uint64 precision above 2^53 and overflow clamp at 2^64 - 1
    big_tr = 9_007_199_254_740_993  # 2^53 + 1
    big_bext = make_bext_chunk(time_reference=big_tr)
    rescaled = rescale_bext_chunk(big_bext, 48000, 44100)
    expected = (big_tr * 44100 + 24000) // 48000
    assert parse_bext_time_reference(rescaled) == expected

    max_u64 = (1 << 64) - 1
    max_bext = make_bext_chunk(time_reference=max_u64)
    clamped = rescale_bext_chunk(max_bext, 48000, 96000)
    assert parse_bext_time_reference(clamped) == max_u64

    # Odd-sized 603-byte bext chunk round-trips with clean word-padding
    odd_bext = bext + b"X"
    assert len(odd_bext) == 603
    p_odd_bext = tmp_path / "odd_bext_chunk.wav"
    save_wav(p_odd_bext, sig, sample_rate=sr, bit_depth=24, bext_chunk=odd_bext)
    _, _, meta_odd_bext = load_wav_with_meta(p_odd_bext, mono=True)
    assert meta_odd_bext.bext_chunk == odd_bext and meta_odd_bext.time_reference == tr

    # Invalid target_sr <= 0 and 0-channel save_wav raise clean ValueError
    with pytest.raises(ValueError, match="target_sr"):
        load_wav_with_meta(p, target_sr=0)
    with pytest.raises(ValueError, match="at least 1 channel"):
        save_wav(tmp_path / "zero_ch.wav", np.zeros((10, 0)), sample_rate=sr)


def test_cli_bwf_preservation_and_clean_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sr = 16000
    ref = _make_speech_like(2.2, sr, seed=21)
    tgt = -resample_variable_delay(ref, np.full(ref.size, -3.2 * sr / 1000.0))
    tr_tgt = 57_600_000  # 01:00:00 @ 16 kHz
    tr_ref = 115_200_000
    bext_tgt = make_bext_chunk(time_reference=tr_tgt, description="Boom BWF")
    bext_ref = make_bext_chunk(time_reference=tr_ref, description="Lav BWF")

    rp = tmp_path / "lav.wav"
    tp = tmp_path / "boom.wav"
    save_wav(rp, ref, sample_rate=sr, bit_depth=24, bext_chunk=bext_ref)
    save_wav(tp, tgt, sample_rate=sr, bit_depth=24, bext_chunk=bext_tgt)

    out_al = tmp_path / "boom_aligned.wav"
    out_sum = tmp_path / "sum.wav"
    out_ir = tmp_path / "ir.wav"
    assert cli_main(["align", str(rp), str(tp), "-o", str(out_al), "--sum", str(out_sum), "--allpass-ir", str(out_ir)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["bwf_time_reference"] == tr_tgt

    _, _, m_al = load_wav_with_meta(out_al)
    _, _, m_sum = load_wav_with_meta(out_sum)
    _, _, m_ir = load_wav_with_meta(out_ir)
    assert m_al.time_reference == tr_tgt and m_al.bext_chunk == bext_tgt
    assert m_sum.time_reference == tr_tgt
    assert m_ir.bext_chunk is None

    # Fallback to ref BWF when target lacks bext
    tp_nobwf = tmp_path / "boom_nobwf.wav"
    save_wav(tp_nobwf, tgt, sample_rate=sr, bit_depth=24)
    out_fb = tmp_path / "boom_fb.wav"
    assert cli_main(["align", str(rp), str(tp_nobwf), "-o", str(out_fb)]) == 0
    capsys.readouterr()
    _, _, m_fb = load_wav_with_meta(out_fb)
    assert m_fb.time_reference == tr_ref

    # Azimuth BWF preservation on restored stereo, optional mono sum & allpass IR
    tr_az = 86_400_000
    bext_az = make_bext_chunk(time_reference=tr_az, description="Master Reel 1")
    st_in = tmp_path / "tape.wav"
    st_out = tmp_path / "tape_fixed.wav"
    st_sum = tmp_path / "tape_sum.wav"
    st_ir = tmp_path / "tape_ir.wav"
    save_wav(
        st_in,
        np.stack([ref, resample_variable_delay(ref, np.full(ref.size, -0.35 * sr / 1000.0))], axis=1),
        sample_rate=sr,
        bit_depth=24,
        bext_chunk=bext_az,
    )
    assert cli_main(["azimuth", str(st_in), "-o", str(st_out), "--sum", str(st_sum), "--allpass-ir", str(st_ir)]) == 0
    az_rep = json.loads(capsys.readouterr().out)
    assert az_rep["bwf_time_reference"] == tr_az
    _, _, m_st = load_wav_with_meta(st_out, mono=False)
    _, _, m_st_sum = load_wav_with_meta(st_sum, mono=True)
    _, _, m_st_ir = load_wav_with_meta(st_ir, mono=True)
    assert m_st.time_reference == tr_az and m_st_sum.time_reference == tr_az and m_st_ir.bext_chunk is None

    # Corrupt file and invalid numeric flags raise clean SystemExit (never raw ValueError traceback)
    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"NOT_A_WAV")
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["azimuth", str(bad), "-o", str(tmp_path / "bad_out.wav")])
    assert "Error:" in str(excinfo.value)
    with pytest.raises(SystemExit) as exc_neg:
        cli_main(["align", str(rp), str(tp), "-o", str(tmp_path / "neg.wav"), "--max-delay-ms", "-1"])
    assert "max-delay-ms" in str(exc_neg.value)


def test_cli_batch_pair_boom_lav_and_azimuth_with_prevalidation(tmp_path: Path) -> None:
    sr = 16000
    ref1 = _make_speech_like(2.2, sr, seed=31)
    ref2 = _make_speech_like(2.2, sr, seed=32)
    t = np.arange(ref1.size, dtype=np.float64) / float(sr)
    tau1 = 2.0 + 2.5 * (t / 2.2)
    tau2 = 4.0 - 1.5 * (t / 2.2)
    tgt1 = -resample_variable_delay(ref1, -tau1 * sr / 1000.0)
    tgt2 = resample_variable_delay(ref2, -tau2 * sr / 1000.0)
    bext1 = make_bext_chunk(time_reference=16_000_000, description="Take 1")
    bext2 = make_bext_chunk(time_reference=32_000_000, description="Take 2")

    # 1. Paired ref/target folder workflow
    ref_dir = tmp_path / "refs"
    tgt_dir = tmp_path / "tgts"
    out_pair = tmp_path / "out_pair"
    save_wav(ref_dir / "Scene01_T1.wav", ref1, sr, 24)
    save_wav(ref_dir / "Scene01_T2.wav", ref2, sr, 24)
    save_wav(tgt_dir / "Scene01_T1.wav", tgt1, sr, 24, bext_chunk=bext1)
    save_wav(tgt_dir / "Scene01_T2.wav", tgt2, sr, 24, bext_chunk=bext2)

    assert (
        cli_main(
            [
                "batch",
                str(ref_dir),
                str(tgt_dir),
                "-o",
                str(out_pair),
                "--sum",
                "--allpass-ir",
                "--trajectory",
                "json",
            ]
        )
        == 0
    )
    rep_pair = json.loads((out_pair / "batch_report.json").read_text())
    assert rep_pair["workflow"] == "pair" and rep_pair["count"] == 2
    assert [f["polarity"] for f in rep_pair["files"]] == [-1, 1]
    assert [f["bwf_time_reference"] for f in rep_pair["files"]] == [16_000_000, 32_000_000]
    for stem, tr in [("Scene01_T1", 16_000_000), ("Scene01_T2", 32_000_000)]:
        _, _, m_al = load_wav_with_meta(out_pair / f"{stem}_aligned.wav")
        _, _, m_sum = load_wav_with_meta(out_pair / f"{stem}_sum.wav")
        assert m_al.time_reference == tr and m_sum.time_reference == tr
        assert (out_pair / f"{stem}_phase_ir.wav").exists()
        assert (out_pair / f"{stem}_delay.json").exists()

    # Pre-validation aborts before creating out_dir when a matching ref is missing
    save_wav(tgt_dir / "Scene01_T3_orphan.wav", tgt1, sr, 24)
    out_fail = tmp_path / "out_should_not_exist"
    with pytest.raises(SystemExit):
        cli_main(["batch", str(ref_dir), str(tgt_dir), "-o", str(out_fail)])
    assert not out_fail.exists()

    # 2. 2-ch interleaved Boom+Lav workflow (--ref-channel 1 swaps ref=ch1, tgt=ch0)
    bl_dir = tmp_path / "boom_lav"
    out_bl = tmp_path / "out_bl"
    save_wav(bl_dir / "TakeA.wav", np.stack([tgt1, ref1], axis=1), sr, 24, bext_chunk=bext1)
    save_wav(bl_dir / "TakeB.wav", np.stack([tgt2, ref2], axis=1), sr, 24, bext_chunk=bext2)
    assert (
        cli_main(
            [
                "batch",
                str(bl_dir),
                "-o",
                str(out_bl),
                "--workflow",
                "boom-lav",
                "--ref-channel",
                "1",
                "--sum",
                "--trajectory",
                "csv",
            ]
        )
        == 0
    )
    rep_bl = json.loads((out_bl / "batch_report.json").read_text())
    assert rep_bl["workflow"] == "boom-lav" and rep_bl["count"] == 2
    assert rep_bl["files"][0]["polarity"] == -1 and rep_bl["files"][0]["ref_channel"] == 1
    st_bl, _, m_bl = load_wav_with_meta(out_bl / "TakeA_aligned.wav", mono=False)
    assert st_bl.shape == (ref1.size, 2) and m_bl.time_reference == 16_000_000
    # Verify --ref-channel 1 preserves unaltered ref1 in channel 1 (only channel 0 is time/phase aligned)
    assert np.allclose(st_bl[:, 1], ref1, atol=1e-4)
    assert (out_bl / "TakeA_delay.csv").exists()

    # 3. Stereo tape azimuth batch workflow + pre-validation guards
    az_dir = tmp_path / "tapes"
    out_az = tmp_path / "out_az"
    save_wav(
        az_dir / "Reel01.wav",
        np.stack([ref1, resample_variable_delay(ref1, np.full(ref1.size, -0.3 * sr / 1000.0))], axis=1),
        sr,
        24,
        bext_chunk=bext2,
    )
    assert cli_main(["batch", str(az_dir), "-o", str(out_az), "--workflow", "azimuth", "--sum"]) == 0
    rep_az = json.loads((out_az / "batch_report.json").read_text())
    assert rep_az["workflow"] == "azimuth" and rep_az["count"] == 1
    assert rep_az["files"][0]["bwf_time_reference"] == 32_000_000
    st_az, _, m_az = load_wav_with_meta(out_az / "Reel01_restored.wav", mono=False)
    assert st_az.shape == (ref1.size, 2) and m_az.time_reference == 32_000_000

    # Reject conflicting flags, invalid --sr, short/mono files, and in-place collisions BEFORE creating out_dir
    out_guard = tmp_path / "out_guard"
    with pytest.raises(SystemExit, match="--mode"):
        cli_main(["batch", str(az_dir), "-o", str(out_guard), "--workflow", "azimuth", "--mode", "static"])
    assert not out_guard.exists()
    with pytest.raises(SystemExit, match="--ref-channel"):
        cli_main(["batch", str(az_dir), "-o", str(out_guard), "--workflow", "azimuth", "--ref-channel", "1"])
    assert not out_guard.exists()
    with pytest.raises(SystemExit, match="--sr"):
        cli_main(["batch", str(az_dir), "-o", str(out_guard), "--workflow", "azimuth", "--sr", "0"])
    assert not out_guard.exists()

    # In-place collision guard: if out_dir == input_dir and a.wav + a_restored.wav both exist, refuse overwrite
    inplace_dir = tmp_path / "inplace"
    st_sample = np.stack([ref1, ref1], axis=1)
    save_wav(inplace_dir / "Reel01.wav", st_sample, sr, 24)
    save_wav(inplace_dir / "Reel01_restored.wav", st_sample, sr, 24)
    with pytest.raises(SystemExit, match="overwrite input file"):
        cli_main(["batch", str(inplace_dir), "-o", str(inplace_dir), "--workflow", "azimuth"])

    # Adding a mono file to azimuth folder must abort BEFORE creating out_az_fail
    save_wav(az_dir / "MonoStray.wav", ref1, sr, 24)
    out_az_fail = tmp_path / "out_az_fail"
    with pytest.raises(SystemExit) as exc_mono:
        cli_main(["batch", str(az_dir), "-o", str(out_az_fail), "--workflow", "azimuth"])
    assert "2-channel" in str(exc_mono.value)
    assert not out_az_fail.exists()


def test_dynamic_spectral_allpass_beats_global_on_sweeping_phase_and_preserves_timbre() -> None:
    """Head-turn simulation: time-varying allpass pole sweeps 260 Hz -> 1700 Hz across 4.5 s."""
    from phase_match import compute_coherence_metrics

    sr = 16000
    dur = 4.5
    ref = _make_speech_like(dur, sr, seed=55)
    n = ref.size
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Apply time-varying 2nd-order allpass phase sweep + slight walking delay
    tau_ms = 2.5 + 1.2 * np.sin(2.0 * math.pi * 0.25 * t)
    x = resample_variable_delay(ref, -tau_ms * sr / 1000.0)
    y = np.zeros(n, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    r = 0.86
    for i in range(n):
        frac = i / max(n - 1, 1)
        f0 = 260.0 * ((1700.0 / 260.0) ** frac)
        w0 = 2.0 * math.pi * f0 / sr
        a1 = -2.0 * r * math.cos(w0)
        a2 = r * r
        xi = x[i]
        yi = a2 * xi + a1 * x1 + x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        y[i] = yi
    tgt = y + np.random.default_rng(7).standard_normal(n) * 0.002

    res_v1 = align_pair(ref, tgt, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=False)
    res_v2 = align_pair(ref, tgt, sr=sr, mode="dynamic", spectral_phase=True, dynamic_phase=True)

    # Dynamic spectral phase must decisively beat global static allpass and report non-zero drift
    assert res_v2.metrics_after["band_sum_gain_db"] > res_v1.metrics_after["band_sum_gain_db"] + 0.25
    assert res_v2.metrics_after["band_sum_gain_db"] > 2.3
    assert res_v2.extra["dynamic_phase_drift_deg"] > 10.0

    # Strict unit-magnitude solo timbre invariance: 1/3-octave LTAS drift across 200..4500 Hz must be <0.2 dB
    n_fft = 2048
    freqs = rfftfreq(n_fft, 1.0 / sr)
    hop = 512
    w = np.hanning(n_fft)
    p_in = np.zeros(n_fft // 2 + 1)
    p_out = np.zeros(n_fft // 2 + 1)
    for pos in range(0, n - n_fft, hop):
        p_in += np.abs(rfft(tgt[pos : pos + n_fft] * w)) ** 2
        p_out += np.abs(rfft(res_v2.aligned_target[pos : pos + n_fft] * w)) ** 2
    band_diffs = []
    fc = 200.0
    while fc <= 4000.0:
        b = (freqs >= fc / (2.0 ** (1.0 / 6.0))) & (freqs <= fc * (2.0 ** (1.0 / 6.0)))
        if np.any(b):
            band_diffs.append(10.0 * math.log10((float(np.sum(p_out[b])) + 1e-18) / (float(np.sum(p_in[b])) + 1e-18)))
        fc *= 2.0 ** (1.0 / 3.0)
    assert math.sqrt(float(np.mean(np.square(band_diffs)))) < 0.20
    assert compute_coherence_metrics(ref, res_v2.aligned_target, sr)["comb_notch_db"] < 1.2


def test_multimic_crosstalk_immune_alignment_and_cli_bwf(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """1 Boom + 2 Actor Lavs with -9.5 dB acoustic bleed: dominance masking crushes naive pairwise RMSE."""
    from phase_match import align_multimic

    sr = 16000
    dur = 6.0
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    a1 = _make_speech_like(dur, sr, seed=81)
    a2 = _make_speech_like(dur, sr, seed=82)

    # Actor 1 dominates 0.2..2.8s, Actor 2 dominates 2.6..5.7s (includes overlap!)
    g1 = np.clip(1.0 - (t - 2.7) / 0.25, 0.0, 1.0)
    g2 = np.clip((t - 2.5) / 0.25, 0.0, 1.0)
    s1 = a1 * g1
    s2 = a2 * g2

    tau1 = 2.0 + 1.5 * np.sin(2.0 * math.pi * 0.25 * t)
    tau2 = 8.5 - 2.0 * np.cos(2.0 * math.pi * 0.2 * t)

    # Boom picks up both actors at their physical propagation delays; each lav has -9.5 dB bleed from other actor
    bleed = 10.0 ** (-9.5 / 20.0)
    bleed_sh = np.full(n, -1.8 * sr / 1000.0, dtype=np.float64)
    boom = resample_variable_delay(s1, -tau1 * sr / 1000.0) + resample_variable_delay(s2, -tau2 * sr / 1000.0)
    lav1 = s1 + bleed * resample_variable_delay(s2, bleed_sh)
    lav2 = -s2 + bleed * resample_variable_delay(s1, bleed_sh)  # Actor 2 lav polarity inverted!

    res = align_multimic(boom, [lav1, lav2], sr=sr, strategy="lavs_to_boom")
    assert res.lav_results[0].polarity == 1
    assert res.lav_results[1].polarity == -1
    assert res.mix_gain_after_db > res.mix_gain_before_db + 1.2

    # Check active-turn delay RMSE for each actor (true shift to pull lav_i onto boom is -tau_i!)
    ts = res.lav_results[0].delay_times_s
    t1_ref = -np.interp(ts, t, tau1)
    t2_ref = -np.interp(ts, t, tau2)
    m1 = (ts >= 0.4) & (ts <= 2.3)
    m2 = (ts >= 3.1) & (ts <= 5.4)
    rmse1 = math.sqrt(float(np.mean((res.lav_results[0].delay_ms[m1] - t1_ref[m1]) ** 2)))
    rmse2 = math.sqrt(float(np.mean((res.lav_results[1].delay_ms[m2] - t2_ref[m2]) ** 2)))
    assert rmse1 < 0.08 and rmse2 < 0.08, f"Multi-mic RMSE too high: lav1={rmse1:.4f}, lav2={rmse2:.4f}"

    # Verify boom_to_lavs strategy also runs cleanly and improves mix coherence
    res_b2l = align_multimic(boom, [lav1, lav2], sr=sr, strategy="boom_to_lavs")
    assert res_b2l.boom_delay_ms is not None and res_b2l.mix_gain_after_db > res_b2l.mix_gain_before_db + 0.5

    # Verify CLI `multimic` preserves BWF bext TimeReference on all outputs
    tr_b = 48_000_000
    tr_l1 = 48_001_000
    tr_l2 = 48_002_000
    p_boom = tmp_path / "boom.wav"
    p_l1 = tmp_path / "lav1.wav"
    p_l2 = tmp_path / "lav2.wav"
    save_wav(p_boom, boom, sr, 24, bext_chunk=make_bext_chunk(tr_b, "Boom"))
    save_wav(p_l1, lav1, sr, 24, bext_chunk=make_bext_chunk(tr_l1, "Lav1"))
    save_wav(p_l2, lav2, sr, 24, bext_chunk=make_bext_chunk(tr_l2, "Lav2"))
    out_dir = tmp_path / "mm_out"
    assert cli_main(["multimic", str(p_boom), str(p_l1), str(p_l2), "-o", str(out_dir), "--sum"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert len(rep["lavs"]) == 2 and rep["strategy"] == "lavs_to_boom"
    _, _, mb = load_wav_with_meta(out_dir / "boom_aligned.wav")
    _, _, ml1 = load_wav_with_meta(out_dir / "lav1_aligned.wav")
    _, _, ml2 = load_wav_with_meta(out_dir / "lav2_aligned.wav")
    _, _, mmix = load_wav_with_meta(out_dir / "multimic_mix.wav")
    assert mb.time_reference == tr_b and ml1.time_reference == tr_l1 and ml2.time_reference == tr_l2
    assert mmix.time_reference == tr_b


def test_nan_inf_audio_sanitization() -> None:
    sr = 16000
    ref = _make_speech_like(1.5, sr, seed=91)
    tgt = resample_variable_delay(ref, np.full(ref.size, -2.0 * sr / 1000.0))
    ref_bad = ref.copy()
    tgt_bad = tgt.copy()
    ref_bad[100] = float("nan")
    tgt_bad[250] = float("inf")
    tgt_bad[251] = float("-inf")
    res = align_pair(ref_bad, tgt_bad, sr=sr, mode="dynamic", dynamic_phase=True)
    assert np.all(np.isfinite(res.aligned_target))
    assert np.all(np.isfinite(res.aligned_sum))
    assert np.all(np.isfinite(res.delay_ms))
    assert abs(res.mean_delay_ms - 2.0) < 0.15


def test_large_wireless_offset_and_uncorrelated_passthrough() -> None:
    """Coarse-to-fine handles +-45 ms wireless lags out of the box; uncorrelated audio passes untouched."""
    sr = 16000
    ref = _make_speech_like(4.5, sr, seed=105)
    n = ref.size
    t = np.arange(n, dtype=np.float64) / float(sr)

    for sign in (1.0, -1.0):
        true_tau_ms = sign * (44.0 + 1.5 * np.sin(2.0 * math.pi * 0.25 * t))
        tgt = -resample_variable_delay(ref, -true_tau_ms * sr / 1000.0)
        sos = butter(4, 160.0, btype="highpass", fs=sr, output="sos")
        tgt = sosfilt(sos, tgt) + np.random.default_rng(7).standard_normal(n) * 0.003

        res = align_pair(ref, tgt, sr=sr, mode="dynamic", spectral_phase=True)
        assert res.polarity == -1
        true_at_f = np.interp(res.delay_times_s, t, true_tau_ms)
        act = res.confidence > 0.15 * float(np.max(res.confidence) + 1e-12)
        rmse_ms = math.sqrt(float(np.mean((res.delay_ms[act] - true_at_f[act]) ** 2)))
        assert rmse_ms < 0.15, f"Large lag ({sign:+.0f}*44ms) RMSE too high: {rmse_ms:.4f} ms"
        assert res.metrics_after["band_sum_gain_db"] > 2.3

    # Uncorrelated speakers (distinct F0 trajectories) and white noise must stay exact identity passthrough
    rng = np.random.default_rng(303)
    ph2 = 2.0 * math.pi * np.cumsum(215.0 + 35.0 * np.sin(2.0 * math.pi * 1.37 * t + 1.1)) / float(sr)
    other_voice = sum((1.0 / (k ** 1.05)) * np.sin(k * ph2 + rng.uniform(0, 6.28)) for k in range(1, 16))
    other_voice = (other_voice + 0.15 * rng.standard_normal(n)) * 0.14
    uncorr_pairs = [
        (ref, other_voice),
        (rng.standard_normal(n) * 0.1, rng.standard_normal(n) * 0.1),
    ]
    for r_u, t_u in uncorr_pairs:
        res_u = align_pair(r_u, t_u, sr=sr, mode="dynamic", spectral_phase=True)
        assert res_u.polarity == 1
        assert res_u.mean_delay_ms == 0.0
        assert res_u.delay_range_ms == 0.0
        assert float(np.max(np.abs(res_u.aligned_target - t_u))) == 0.0


def test_multimic_sparse_quiet_speaker_bleed_calibration() -> None:
    """3-actor roundtable where Actor 1 speaks briefly at -12 dB below Actors 0/2 with -9.5 dB bleed."""
    from phase_match import align_multimic

    sr = 16000
    dur = 8.0
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    a0 = _make_speech_like(dur, sr, seed=401)
    a1 = _make_speech_like(dur, sr, seed=402) * 0.25  # -12 dB quieter speaker!
    a2 = _make_speech_like(dur, sr, seed=403)

    def win(start: float, end: float) -> np.ndarray:
        g = np.zeros(n, dtype=np.float64)
        i0, i1 = int(start * sr), int(end * sr)
        g[i0:i1] = 1.0
        fade = min(int(0.05 * sr), (i1 - i0) // 4)
        if fade > 1:
            r = np.linspace(0.0, 1.0, fade)
            g[i0 : i0 + fade] *= r
            g[i1 - fade : i1] *= r[::-1]
        return g

    s0 = a0 * (win(0.2, 2.5) + win(5.4, 7.6))
    s1 = a1 * win(2.6, 3.8)  # brief 1.2 s turn (15% of clip)
    s2 = a2 * win(3.9, 5.5)

    taus = [2.0 + 0.4 * t, 10.5 + 0.3 * t, 16.0 - 0.4 * t]
    bleed = 10.0 ** (-9.5 / 20.0)
    bsh = np.full(n, -3.5 * sr / 1000.0)
    rng = np.random.default_rng(404)
    lavs = [
        s0 + bleed * resample_variable_delay(s1 + s2, bsh) + rng.standard_normal(n) * 0.001,
        s1 + bleed * resample_variable_delay(s0 + s2, bsh) + rng.standard_normal(n) * 0.001,
        s2 + bleed * resample_variable_delay(s0 + s1, bsh) + rng.standard_normal(n) * 0.001,
    ]
    boom = (
        resample_variable_delay(s0, -taus[0] * sr / 1000.0)
        - resample_variable_delay(s1, -taus[1] * sr / 1000.0)  # Actor 1 polarity inverted!
        + resample_variable_delay(s2, -taus[2] * sr / 1000.0)
        + rng.standard_normal(n) * 0.001
    )

    res = align_multimic(boom, lavs, sr=sr, strategy="lavs_to_boom", dynamic_phase=True)
    assert [r.polarity for r in res.lav_results] == [1, -1, 1]
    ts = res.lav_results[1].delay_times_s
    m1 = (ts >= 2.75) & (ts <= 3.65)
    t1_ref = -np.interp(ts, t, taus[1])
    rmse1 = math.sqrt(float(np.mean((res.lav_results[1].delay_ms[m1] - t1_ref[m1]) ** 2)))
    assert rmse1 < 0.08, f"Sparse quiet speaker RMSE too high: {rmse1:.4f} ms"
    assert res.mix_gain_after_db > res.mix_gain_before_db + 1.5
