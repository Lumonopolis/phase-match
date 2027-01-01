from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from phase_match import load_wav, resample_variable_delay, save_wav

CACHE_DIR = ROOT / "bench" / "data_cache"
OUT_DIR = ROOT / "web" / "public" / "presets"


def _norm(x: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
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


def _time_varying_allpass(x: np.ndarray, sr: int, f_start: float = 280.0, f_end: float = 1650.0, r: float = 0.83) -> np.ndarray:
    n = x.size
    y = np.zeros(n, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    ratio = f_end / f_start
    for i in range(n):
        f0 = f_start * (ratio ** (i / max(n - 1, 1)))
        w0 = 2.0 * math.pi * f0 / sr
        a1 = -2.0 * r * math.cos(w0)
        a2 = r * r
        xi = float(x[i])
        yi = a2 * xi + a1 * x1 + x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        y[i] = yi
    return y


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp_dir = CACHE_DIR / "speech"
    rir_dir = CACHE_DIR / "rirs"
    inst_dir = CACHE_DIR / "instruments"
    ami_dir = CACHE_DIR / "ami" / "test"

    # 1. Preset "ami": Real held-out AMI simultaneous close (IHM) + distant array (SDM) (CC-BY-4.0)
    ihm, sr_ami = load_wav(ami_dir / "test_09_EN2002a_FEO072_ihm.wav", mono=True)
    sdm, _ = load_wav(ami_dir / "test_09_EN2002a_FEO072_sdm.wav", mono=True)
    n_ami = min(ihm.size, sdm.size, int(5.2 * sr_ami))
    save_wav(OUT_DIR / "ami-ref.wav", _norm(ihm[:n_ami], 0.14), sample_rate=sr_ami, bit_depth=16)
    save_wav(OUT_DIR / "ami-tgt.wav", _norm(sdm[:n_ami], 0.14), sample_rate=sr_ami, bit_depth=16)

    # 2. Preset "boom": Held-out LibriTTS-R speech (CC-BY-4.0) + openrir-ccby measured room IR (CC-BY-4.0), exact 5.2 s @ 48 kHz
    sr = 48000
    sp, _ = load_wav(sp_dir / "libritts_preset_3570.wav", target_sr=sr, mono=True)
    sp = _trim_active(sp, sr)
    dry = _norm(sp[: int(5.2 * sr)].copy(), 0.14)

    ir, _ = load_wav(rir_dir / "openrir_office_mono.wav", target_sr=sr, mono=True)
    pk = int(np.argmax(np.abs(ir)))
    ir_tail = ir[pk + int(0.005 * sr) : pk + int(0.40 * sr)]

    n = dry.size
    t = np.arange(n, dtype=np.float64) / float(sr)
    true_tau_ms = 5.35 + 3.85 * np.sin(2.0 * math.pi * 0.26 * t - 0.8)
    rng = np.random.default_rng(2026)

    lav = dry + rng.standard_normal(n) * 0.0015
    boom_dir = -resample_variable_delay(dry, -true_tau_ms * sr / 1000.0)
    boom_dir = _time_varying_allpass(boom_dir, sr, f_start=270.0, f_end=1650.0, r=0.83)
    sos = butter(4, 120.0, btype="highpass", fs=sr, output="sos")
    boom_dir = sosfilt(sos, boom_dir)
    rev = fftconvolve(boom_dir, ir_tail, mode="full")[:n]
    rev *= (math.sqrt(float(np.mean(boom_dir ** 2))) * 10.0 ** (-6.0 / 20.0)) / (
        math.sqrt(float(np.mean(rev ** 2))) + 1e-18
    )
    boom = boom_dir + rev + rng.standard_normal(n) * 0.004
    save_wav(OUT_DIR / "boom-ref.wav", _norm(lav, 0.14), sample_rate=sr, bit_depth=16)
    save_wav(OUT_DIR / "boom-tgt.wav", _norm(boom, 0.14), sample_rate=sr, bit_depth=16)

    # 3. Preset "multimic": Held-out 16 kHz 2-actor scene (LibriTTS-R + AMI, CC-BY-4.0) with -9.5 dB crosstalk & polarity flip
    sr_mm = 16000
    sp1_mm, _ = load_wav(sp_dir / "libritts_preset_3570.wav", target_sr=sr_mm, mono=True)
    sp2_mm, _ = load_wav(ami_dir / "test_04_ES2004c_MEE014_ihm.wav", target_sr=sr_mm, mono=True)
    sp1_mm = _trim_active(sp1_mm, sr_mm)
    n_mm = int(5.4 * sr_mm)
    off_mm = min(int(21.40 * sr_mm), max(0, sp1_mm.size - n_mm))
    a1 = _norm(sp1_mm[off_mm : off_mm + n_mm].copy(), 0.14)
    a2 = _norm(sp2_mm[:n_mm].copy(), 0.14)
    t_mm = np.arange(n_mm, dtype=np.float64) / float(sr_mm)
    s1 = a1 * np.clip(1.0 - (t_mm - 2.65) / 0.30, 0.0, 1.0)
    s2 = a2 * np.clip((t_mm - 2.45) / 0.30, 0.0, 1.0)
    tau1 = 2.6 + 1.8 * np.sin(2.0 * math.pi * 0.25 * t_mm)
    tau2 = 8.4 - 2.2 * np.cos(2.0 * math.pi * 0.22 * t_mm)
    bleed = 10.0 ** (-9.5 / 20.0)
    bsh = np.full(n_mm, -1.9 * sr_mm / 1000.0, dtype=np.float64)
    rng_m = np.random.default_rng(20262)
    mm_boom = (
        resample_variable_delay(s1, -tau1 * sr_mm / 1000.0)
        + resample_variable_delay(s2, -tau2 * sr_mm / 1000.0)
        + rng_m.standard_normal(n_mm) * 0.0025
    )
    mm_l1 = s1 + bleed * resample_variable_delay(s2, bsh) + rng_m.standard_normal(n_mm) * 0.0015
    mm_l2 = -s2 + bleed * resample_variable_delay(s1, bsh) + rng_m.standard_normal(n_mm) * 0.0015
    save_wav(OUT_DIR / "multimic-boom.wav", _norm(mm_boom, 0.14), sample_rate=sr_mm, bit_depth=16)
    save_wav(OUT_DIR / "multimic-lav1.wav", _norm(mm_l1, 0.14), sample_rate=sr_mm, bit_depth=16)
    save_wav(OUT_DIR / "multimic-lav2.wav", _norm(mm_l2, 0.14), sample_rate=sr_mm, bit_depth=16)

    # 4. Preset "azimuth": Real 48 kHz Virtuosity Drums (CC0-1.0) + openrir-ccby stereo room IR (CC-BY-4.0) with tape azimuth drift
    drums, _ = load_wav(inst_dir / "virtuosity_drums_oh_stereo.wav", target_sr=sr, mono=True)
    while drums.size < int(4.5 * sr):
        drums = np.concatenate([drums, drums])
    dry_d = _norm(drums[: int(4.5 * sr)], 0.14)
    st_ir, _ = load_wav(rir_dir / "openrir_office_stereo.wav", target_sr=sr, mono=False)
    pk_o = int(np.argmax(np.abs(st_ir[:, 0])))
    ir_l = st_ir[pk_o : pk_o + int(0.22 * sr), 0]
    ir_r = st_ir[pk_o : pk_o + int(0.22 * sr), 1]
    rev_l = fftconvolve(dry_d, ir_l, mode="full")[: dry_d.size]
    rev_r = fftconvolve(dry_d, ir_r, mode="full")[: dry_d.size]
    sc_r = (0.14 * 10.0 ** (-8.5 / 20.0)) / (math.sqrt(float(np.mean(rev_l ** 2))) + 1e-18)
    master_l = dry_d + rev_l * sc_r
    master_r = dry_d + rev_r * sc_r
    td = np.arange(dry_d.size, dtype=np.float64) / float(sr)
    tau_az = -0.55 + 1.0 * (td / (dry_d.size / float(sr)))
    skewed_r = resample_variable_delay(master_r, -tau_az * sr / 1000.0)
    save_wav(OUT_DIR / "azimuth-tape.wav", np.stack([master_l, skewed_r], axis=1), sample_rate=sr, bit_depth=16)

    for p in sorted(OUT_DIR.glob("*.wav")):
        print(f"Wrote {p.name} ({p.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
