from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.linalg import solve_banded
from scipy.signal import fftconvolve, lfilter, resample_poly
from scipy.signal.windows import tukey

AlignMode = Literal["dynamic", "static", "azimuth"]
MultiMicStrategy = Literal["lavs_to_boom", "boom_to_lavs"]

_SINC_TABLE_CACHE: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray]] = {}
_DECIM_KERNEL_CACHE: dict[tuple[int, int], np.ndarray] = {}
_HANN_CACHE: dict[int, np.ndarray] = {}
_SQRT_HANN_CACHE: dict[int, np.ndarray] = {}
_LOG_KNOT_CACHE: dict[tuple[int, float, float, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_hann(n: int) -> np.ndarray:
    w = _HANN_CACHE.get(n)
    if w is None:
        w = np.hanning(n + 1)[:-1]
        _HANN_CACHE[n] = w
    return w


def _get_sqrt_hann(n: int) -> np.ndarray:
    w = _SQRT_HANN_CACHE.get(n)
    if w is None:
        w = np.sqrt(_get_hann(n))
        _SQRT_HANN_CACHE[n] = w
    return w


def _parabolic_peak_offset(c_row: np.ndarray, k: int) -> float:
    """3-point parabolic sub-sample peak refinement around integer bin k."""
    if 0 < k < c_row.size - 1:
        cm, cv, cp = float(c_row[k - 1]), float(c_row[k]), float(c_row[k + 1])
        den = cm - 2.0 * cv + cp
        if den < -1e-12:
            return float(np.clip(0.5 * (cm - cp) / den, -0.5, 0.5))
    return 0.0


def _decimate_fir(x: np.ndarray, step: int, half_k: int = 8) -> np.ndarray:
    """Exact symmetric Hamming-sinc integer decimator shared across Python, TypeScript, and C++17."""
    if step <= 1 or x.size == 0:
        return x.copy()
    key = (step, half_k)
    k = _DECIM_KERNEL_CACHE.get(key)
    if k is None:
        cutoff = 0.90 / float(step)
        m = np.arange(-half_k, half_k + 1, dtype=np.float64)
        k = np.sinc(cutoff * m) * (0.54 + 0.46 * np.cos(math.pi * m / float(half_k + 1)))
        k /= np.sum(k)
        _DECIM_KERNEL_CACHE[key] = k
    xp = np.pad(x, (half_k, half_k), mode="edge")
    out_len = (x.size + step - 1) // step
    idx_c = np.arange(out_len, dtype=np.int64) * step + half_k
    y = k[half_k] * xp[idx_c]
    for j in range(1, half_k + 1):
        y += k[half_k + j] * (xp[idx_c - j] + xp[idx_c + j])
    return y


def _downsample_to(x: np.ndarray, sr: int, sr_work: int) -> np.ndarray:
    if sr_work == sr:
        return x
    if sr > sr_work and sr % sr_work == 0:
        return _decimate_fir(x, sr // sr_work)
    g = math.gcd(sr, sr_work)
    return resample_poly(x, sr_work // g, sr // g)


def _sanitize_audio(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64).ravel()
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -1e6, 1e6)


def _get_kaiser_sinc_table(n_phases: int = 2048, half_width: int = 8, beta: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    key = (n_phases, half_width, beta)
    cached = _SINC_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    offsets = np.arange(-half_width + 1, half_width + 1, dtype=np.float64)
    fracs = np.linspace(0.0, 1.0, n_phases + 1, dtype=np.float64)[:, None]
    d = offsets[None, :] - fracs
    sinc = np.sinc(d)
    u = d / float(half_width)
    win = np.where(np.abs(u) < 1.0, np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / np.i0(beta), 0.0)
    k = sinc * win
    k /= np.maximum(np.sum(k, axis=1, keepdims=True), 1e-12)
    tbl_T = np.ascontiguousarray(k.T)
    cached = (k, tbl_T)
    _SINC_TABLE_CACHE[key] = cached
    return cached


def resample_variable_delay(audio: np.ndarray, delay_samples: np.ndarray) -> np.ndarray:
    """Evaluate y[n] = audio(n + delay_samples[n]) with a 16-tap 2048-phase Kaiser-windowed sinc LUT."""
    x = _sanitize_audio(audio)
    tau = _sanitize_audio(delay_samples)
    n = x.size
    if tau.size != n:
        raise ValueError(f"delay_samples length {tau.size} != audio length {n}")
    if n == 0:
        return x.copy()

    half_w = 8
    n_phases = 2048
    _, tbl_T = _get_kaiser_sinc_table(n_phases=n_phases, half_width=half_w, beta=5.0)
    pad = 2 * half_w + 4
    x_pad = np.pad(x, (pad, pad), mode="constant", constant_values=0.0)

    out = np.empty(n, dtype=np.float64)
    chunk = 8192
    ar_c = np.arange(chunk, dtype=np.float64)
    base_shift = pad - half_w + 1
    u_lo = float(-half_w)
    u_hi = float(n - 1 + half_w)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        m = e - s
        uc = np.clip((ar_c[:m] + float(s)) + tau[s:e], u_lo, u_hi)
        i0 = np.floor(uc).astype(np.int64)
        p = np.floor((uc - i0) * float(n_phases) + 0.5).astype(np.int64)
        base = i0 + base_shift
        acc = x_pad[base] * tbl_T[0][p]
        for j in range(1, 16):
            acc += x_pad[base + j] * tbl_T[j][p]
        out[s:e] = acc
    return out


def _stft_frames(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    n = x.size
    if n < n_fft:
        x = np.pad(x, (0, n_fft - n))
        n = x.size
    n_frames = 1 + (n - n_fft) // hop
    win = _get_hann(n_fft)
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, n_fft), strides=strides)
    return rfft(frames * win[None, :], n=n_fft, axis=1)


def _cosine_band_mask(freqs: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    lo_edge = max(20.0, f_lo * 0.7)
    hi_edge = min(float(freqs[-1]), f_hi * 1.18)
    mask = np.zeros_like(freqs, dtype=np.float64)
    in_pass = (freqs >= f_lo) & (freqs <= f_hi)
    in_lo = (freqs > lo_edge) & (freqs < f_lo)
    in_hi = (freqs > f_hi) & (freqs < hi_edge)
    mask[in_pass] = 1.0
    if np.any(in_lo):
        mask[in_lo] = 0.5 * (1.0 - np.cos(math.pi * (freqs[in_lo] - lo_edge) / max(f_lo - lo_edge, 1e-9)))
    if np.any(in_hi):
        mask[in_hi] = 0.5 * (1.0 + np.cos(math.pi * (freqs[in_hi] - f_hi) / max(hi_edge - f_hi, 1e-9)))
    return mask


def _smooth_welch_3(arr: np.ndarray) -> np.ndarray:
    if arr.shape[0] < 3:
        return arr.copy()
    out = 0.6 * arr
    out[1:] += 0.2 * arr[:-1]
    out[:-1] += 0.2 * arr[1:]
    out[0] += 0.2 * arr[0]
    out[-1] += 0.2 * arr[-1]
    return out


def _shift_integer_samples(x: np.ndarray, shift: int) -> np.ndarray:
    """Zero-padded integer sample shift matching resample_variable_delay(x, +shift): y[i] = x[i + shift]."""
    n = x.size
    if shift == 0 or n == 0:
        return x.copy()
    out = np.zeros(n, dtype=np.float64)
    if shift > 0:
        if shift < n:
            out[: n - shift] = x[shift:]
    else:
        ash = -shift
        if ash < n:
            out[ash:] = x[: n - ash]
    return out


def _estimate_coarse_lag_samples(
    ref: np.ndarray,
    tgt: np.ndarray,
    sr: int,
    max_delay_ms: float,
    f_lo: float,
    f_hi: float,
    external_weights: np.ndarray | None = None,
) -> tuple[int, float]:
    """Fast decimated 8 kHz 2x zero-padded linear Welch GCC-PHAT over [-max_delay_ms, +max_delay_ms]."""
    n_orig = min(ref.size, tgt.size)
    if n_orig < 64 or max_delay_ms <= 0.0:
        return 0, 0.0
    dec = 2 if sr >= 16000 else 1
    r = _decimate_fir(ref[:n_orig], dec, half_k=4) if dec > 1 else ref[:n_orig]
    t = _decimate_fir(tgt[:n_orig], dec, half_k=4) if dec > 1 else tgt[:n_orig]
    sr_c = float(sr) / float(dec)
    n = min(r.size, t.size)
    need_win = max(2048, int(math.ceil(4.0 * max_delay_ms * sr_c / 1000.0)))
    win_c = 1 << int(math.ceil(math.log2(max(256, need_win))))
    win_c = min(win_c, 8192)
    n_fft_c = 2 * win_c
    hop_c = win_c

    hw = np.hanning(win_c + 1)[:-1]
    freqs = rfftfreq(n_fft_c, 1.0 / sr_c)
    bmask = _cosine_band_mask(freqs, f_lo, min(f_hi, sr_c * 0.44))
    band_sel = bmask > 0.5

    n_frames = 1 if n < win_c else (1 + (n - win_c) // hop_c)
    if n < win_c:
        rp = np.pad(r[:n], (0, win_c - n))[None, :]
        tp = np.pad(t[:n], (0, win_c - n))[None, :]
    else:
        rp = r[: n_frames * win_c].reshape(n_frames, win_c)
        tp = t[: n_frames * win_c].reshape(n_frames, win_c)

    ew_frames = np.ones(n_frames, dtype=np.float64)
    if external_weights is not None:
        ew = np.asarray(external_weights, dtype=np.float64).ravel()
        if ew.size > 1:
            t_c = (np.arange(n_frames, dtype=np.float64) * hop_c + 0.5 * win_c) / sr_c
            t_e = np.linspace(0.0, max(n / sr_c, 1e-6), ew.size, dtype=np.float64)
            ew_frames = np.clip(np.interp(t_c, t_e, ew), 0.0, 1.0)

    Xf = rfft(rp * hw[None, :], n=n_fft_c, axis=1)
    Yf = rfft(tp * hw[None, :], n=n_fft_c, axis=1)
    px = Xf.real * Xf.real + Xf.imag * Xf.imag
    py = Yf.real * Yf.real + Yf.imag * Yf.imag
    er = 10.0 * np.log10(np.sum(px[:, band_sel], axis=1) + 1e-18)
    et = 10.0 * np.log10(np.sum(py[:, band_sel], axis=1) + 1e-18)

    if external_weights is not None and np.any(ew_frames > 0.25):
        sel_e = ew_frames > 0.25
        p95_r = float(np.percentile(er[sel_e], 95))
        p95_t = float(np.percentile(et[sel_e], 95))
    else:
        p95_r = float(np.percentile(er, 95))
        p95_t = float(np.percentile(et, 95))
    wf = (
        np.clip((er - (p95_r - 24.0)) / 10.0, 0.0, 1.0)
        * np.clip((et - (p95_t - 24.0)) / 10.0, 0.0, 1.0)
        * ew_frames
    )
    if float(np.sum(wf)) <= 1e-6:
        wf = ew_frames if float(np.sum(ew_frames)) > 1e-6 else np.ones(n_frames, dtype=np.float64)
    wcol = wf[:, None]
    Sxy = np.sum((np.conj(Xf) * Yf) * wcol, axis=0)
    Sxx = np.sum(px * wcol, axis=0)
    Syy = np.sum(py * wcol, axis=0)

    mag = np.abs(Sxy)
    coh = np.clip((mag * mag) / (Sxx * Syy + 1e-18), 0.0, 1.0)
    med_mag = float(np.median(mag[band_sel])) + 1e-12 if np.any(band_sel) else 1e-12
    G = (Sxy / (mag + 0.15 * med_mag + 1e-12)) * np.sqrt(coh) * bmask
    corr = irfft(G, n=n_fft_c)
    k_max = min(win_c - 2, max(8, int(math.ceil(max_delay_ms * sr_c / 1000.0))))
    lags_idx = np.concatenate([np.arange(n_fft_c - k_max, n_fft_c), np.arange(0, k_max + 1)])
    abs_sub = np.abs(corr[lags_idx])
    pk_i = int(np.argmax(abs_sub))
    pk = float(abs_sub[pk_i])
    med = float(np.median(abs_sub))
    mad = float(np.median(np.abs(abs_sub - med))) + 1e-12
    psr = (pk - med) / mad
    return int((pk_i - k_max) * dec), float(psr)


def _check_coherent_lock(
    ref: np.ndarray,
    tgt_time: np.ndarray,
    sr: int,
    f_lo: float,
    f_hi: float,
) -> tuple[bool, float, float]:
    """Fast 16 kHz non-overlapping coherent-lock verification (guards uncorrelated/noise pairs against warble)."""
    sr_l = 16000 if sr > 20000 else sr
    r = _downsample_to(ref, sr, sr_l) if sr_l != sr else ref
    t = _downsample_to(tgt_time, sr, sr_l) if sr_l != sr else tgt_time
    n = min(r.size, t.size)
    win = 1024
    n_fft = 2 * win
    hop = win
    hw = np.hanning(win + 1)[:-1]
    freqs = rfftfreq(n_fft, 1.0 / sr_l)
    bmask = _cosine_band_mask(freqs, f_lo, min(f_hi, sr_l * 0.44))
    band_sel = bmask > 0.5
    n_frames = 1 if n < win else (1 + (n - win) // hop)
    if n < win:
        rp = np.pad(r[:n], (0, win - n))[None, :]
        tp = np.pad(t[:n], (0, win - n))[None, :]
    else:
        rp = r[: n_frames * win].reshape(n_frames, win)
        tp = t[: n_frames * win].reshape(n_frames, win)

    act = (np.mean(rp * rp, axis=1) >= 1e-12) & (np.mean(tp * tp, axis=1) >= 1e-12)
    n_act = int(np.sum(act))
    if n_act == 0:
        return False, 0.0, 0.0
    Xf = rfft(rp[act] * hw[None, :], n=n_fft, axis=1)
    Yf = rfft(tp[act] * hw[None, :], n=n_fft, axis=1)
    Sxy = np.sum(np.conj(Xf) * Yf, axis=0)
    Sxx = np.sum(Xf.real * Xf.real + Xf.imag * Xf.imag, axis=0)
    Syy = np.sum(Yf.real * Yf.real + Yf.imag * Yf.imag, axis=0)

    mag = np.abs(Sxy)
    coh = np.clip((mag * mag) / (Sxx * Syy + 1e-18), 0.0, 1.0)
    mean_coh = float(np.mean(coh[band_sel])) if np.any(band_sel) else 0.0
    mean_mag = float(np.mean(mag[band_sel])) + 1e-12 if np.any(band_sel) else 1e-12
    G = (Sxy / (mag + 0.15 * mean_mag + 1e-12)) * np.sqrt(coh) * bmask
    corr = irfft(G, n=n_fft)
    k_max = min(win - 2, max(16, int(round(0.025 * sr_l))))
    lags_idx = np.concatenate([np.arange(n_fft - k_max, n_fft), np.arange(0, k_max + 1)])
    abs_sub = np.abs(corr[lags_idx])
    med = float(np.median(abs_sub))
    mad = float(np.median(np.abs(abs_sub - med))) + 1e-12
    r0 = min(k_max, max(2, int(round(0.0025 * sr_l))))
    pk0 = float(np.max(abs_sub[k_max - r0 : k_max + r0 + 1]))
    psr0 = (pk0 - med) / mad
    coh_floor = max(0.08, 1.5 / float(max(n_act, 1)))
    locked = not (psr0 < 8.5 or mean_coh < 0.04 or (psr0 < 22.0 and mean_coh < coh_floor))
    return locked, float(psr0), float(mean_coh)


def _compute_gcc_cost_volume(
    ref: np.ndarray,
    tgt: np.ndarray,
    sr: int,
    max_delay_ms: float,
    f_lo: float,
    f_hi: float,
    win_ms: float,
    hop_ms: float,
    upsample_lag: int = 1,
    external_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute signed regularized coherence-weighted GCC-PHAT volume C[T, K] and frame confidence w[T]."""
    n_fft_base = 1 << int(round(math.log2(max(256, round(win_ms * sr / 1000.0)))))
    min_nfft_lag = 1 << int(math.ceil(math.log2(max(256, int(math.ceil(2.5 * max_delay_ms * sr / 1000.0))))))
    n_fft = max(n_fft_base, min_nfft_lag)
    hop = max(64, int(round(hop_ms * sr / 1000.0)))
    hop_s = hop / float(sr)

    X = _stft_frames(ref, n_fft, hop)
    Y = _stft_frames(tgt, n_fft, hop)
    n_frames, n_bins = X.shape
    freqs = rfftfreq(n_fft, 1.0 / sr)
    bmask = _cosine_band_mask(freqs, f_lo, f_hi)
    band_sel = bmask > 0.5

    Sxy = _smooth_welch_3(np.conj(X) * Y)
    Sxx = _smooth_welch_3(X.real * X.real + X.imag * X.imag)
    Syy = _smooth_welch_3(Y.real * Y.real + Y.imag * Y.imag)

    mag_xy = np.abs(Sxy)
    coh = np.clip((mag_xy * mag_xy) / (Sxx * Syy + 1e-18), 0.0, 1.0)
    band_mags = mag_xy[:, band_sel]
    nb = band_mags.shape[1]
    if nb > 0:
        mid_b = nb // 2
        if nb % 2 == 1:
            med_mag = np.partition(band_mags, mid_b, axis=1)[:, mid_b : mid_b + 1] + 1e-12
        else:
            part = np.partition(band_mags, (mid_b - 1, mid_b), axis=1)
            med_mag = 0.5 * (part[:, mid_b - 1 : mid_b] + part[:, mid_b : mid_b + 1]) + 1e-12
    else:
        med_mag = np.full((n_frames, 1), 1e-12, dtype=np.float64)
    denom = mag_xy + 0.15 * med_mag + 1e-12
    G = (Sxy / denom) * np.sqrt(coh) * bmask[None, :]

    if upsample_lag > 1:
        n_lag_fft = n_fft * upsample_lag
        G_pad = np.zeros((n_frames, n_lag_fft // 2 + 1), dtype=np.complex128)
        G_pad[:, :n_bins] = G
        corr_full = irfft(G_pad, n=n_lag_fft, axis=1) * float(upsample_lag)
    else:
        n_lag_fft = n_fft
        corr_full = irfft(G, n=n_lag_fft, axis=1)

    sr_lag = sr * upsample_lag
    k_max = min(n_lag_fft // 2 - 2, max(8, int(math.ceil(max_delay_ms * sr_lag / 1000.0))))
    lags_idx = np.concatenate([np.arange(n_lag_fft - k_max, n_lag_fft), np.arange(0, k_max + 1)])
    C = np.ascontiguousarray(corr_full[:, lags_idx])
    lag_s = np.arange(-k_max, k_max + 1, dtype=np.float64) / float(sr_lag)
    times_s = (np.arange(n_frames, dtype=np.float64) * hop + 0.5 * n_fft) / float(sr)

    ew_vec: np.ndarray | None = None
    if external_weights is not None:
        ew = np.asarray(external_weights, dtype=np.float64).ravel()
        if ew.size == n_frames:
            ew_vec = np.clip(ew, 0.0, 1.0)
        elif ew.size > 1:
            ew_t = np.linspace(times_s[0], times_s[-1], ew.size, dtype=np.float64)
            ew_vec = np.clip(np.interp(times_s, ew_t, ew), 0.0, 1.0)

    e_ref_db = 10.0 * np.log10(np.sum(Sxx[:, band_sel], axis=1) + 1e-18)
    e_tgt_db = 10.0 * np.log10(np.sum(Syy[:, band_sel], axis=1) + 1e-18)
    if ew_vec is not None:
        sel_ew = ew_vec > 0.25
        if np.any(sel_ew):
            p95_ref = float(np.percentile(e_ref_db[sel_ew], 95))
            p95_tgt = float(np.percentile(e_tgt_db[sel_ew], 95))
        else:
            p95_ref = float(np.percentile(e_ref_db, 95))
            p95_tgt = float(np.percentile(e_tgt_db, 95))
        act_ref = np.clip((e_ref_db - (p95_ref - 24.0)) / 10.0, 0.0, 1.0)
        act_tgt = np.clip((e_tgt_db - (p95_tgt - 24.0)) / 10.0, 0.0, 1.0)
        act = act_ref * act_tgt * ew_vec
    else:
        p95_ref = float(np.percentile(e_ref_db, 95))
        p95_tgt = float(np.percentile(e_tgt_db, 95))
        act_ref = np.clip((e_ref_db - (p95_ref - 24.0)) / 10.0, 0.0, 1.0)
        act_tgt = np.clip((e_tgt_db - (p95_tgt - 24.0)) / 10.0, 0.0, 1.0)
        strong_both = (e_ref_db >= p95_ref - 14.0) & (e_tgt_db >= p95_tgt - 18.0)
        ratio_db = e_ref_db - e_tgt_db
        med_ratio = float(np.median(ratio_db[strong_both])) if np.any(strong_both) else float(np.median(ratio_db))
        w_dom = np.clip((ratio_db - (med_ratio - 12.0)) / 6.0, 0.0, 1.0)
        act = act_ref * act_tgt * w_dom

    abs_c = np.abs(C)
    pk = np.max(abs_c, axis=1)
    mu = np.mean(abs_c, axis=1)
    diff_c = abs_c - mu[:, None]
    sd = np.sqrt(np.mean(diff_c * diff_c, axis=1)) + 1e-12
    psr = (pk - mu) / sd
    w_psr = np.clip((psr - 2.2) / 5.5, 0.0, 1.0)
    w = act * w_psr
    return C, lag_s, w, times_s, hop_s


def _solve_whittaker_spline(obs: np.ndarray, weights: np.ndarray, lam2: float, lam1: float = 0.05) -> np.ndarray:
    """Solve (diag(w) + lam2 * D2^T D2 + lam1 * D1^T D1) x = w * obs via exact pentadiagonal banded LU."""
    n = obs.size
    if n < 4:
        return obs.copy()
    # Symmetric upper banded storage ab[2 + i - j, j] for i <= j, bandwidth u = 2
    ab = np.zeros((3, n), dtype=np.float64)
    # Main diagonal (row 2)
    diag = weights.astype(np.float64) + 1e-9
    # D1^T D1 contribution
    d1_diag = np.full(n, 2.0, dtype=np.float64)
    d1_diag[0] = 1.0
    d1_diag[-1] = 1.0
    diag += lam1 * d1_diag
    off1 = np.full(n - 1, -lam1, dtype=np.float64)

    # D2^T D2 contribution: row k of D2 is [1, -2, 1] at (k, k+1, k+2)
    d2_diag = np.full(n, 6.0, dtype=np.float64)
    d2_diag[0] = 1.0
    d2_diag[-1] = 1.0
    d2_diag[1] = 5.0
    d2_diag[-2] = 5.0
    diag += lam2 * d2_diag

    d2_off1 = np.full(n - 1, -4.0, dtype=np.float64)
    d2_off1[0] = -2.0
    d2_off1[-1] = -2.0
    off1 += lam2 * d2_off1

    off2 = np.full(n - 2, lam2, dtype=np.float64)

    ab[2, :] = diag
    ab[1, 1:] = off1
    ab[0, 2:] = off2
    rhs = weights * obs
    return solve_banded((2, 2), np.vstack([ab[0], ab[1], ab[2], np.append(off1, 0.0), np.append(off2, [0.0, 0.0])]), rhs)


def _viterbi_delay_track(
    C: np.ndarray,
    lag_s: np.ndarray,
    w: np.ndarray,
    hop_s: float,
    max_vel_ms_s: float,
    lam_vel: float = 0.22,
    v_ref_ms_s: float = 10.0,
) -> tuple[np.ndarray, int, float, np.ndarray]:
    """2-stage max-pooled coarse-to-fine corridor Viterbi solving exact up=2 optimal continuous lag path."""
    n_frames, n_lags = C.shape
    dt_lag_ms = float(lag_s[1] - lag_s[0]) * 1000.0
    r_step = max(3, min(n_lags // 4, int(math.ceil(max_vel_ms_s * 1.8 * hop_s / max(dt_lag_ms, 1e-6)))))

    frame_scale = np.max(np.abs(C), axis=1, keepdims=True) + 1e-12
    c_norm = C / frame_scale

    # Stage 1: Exact 4x max-pooled coarse Viterbi (preserves 100% of peaks for BOTH polarities at 4x lower cost!)
    pool = 4 if n_lags >= 64 else 2
    n_c = (n_lags + pool - 1) // pool
    pad_rem = n_c * pool - n_lags
    if pad_rem > 0:
        c_pos_pad = np.pad(c_norm, ((0, 0), (0, pad_rem)), mode="constant", constant_values=-1e18)
        c_neg_pad = np.pad(-c_norm, ((0, 0), (0, pad_rem)), mode="constant", constant_values=-1e18)
        c_pos_c = np.max(c_pos_pad.reshape(n_frames, n_c, pool), axis=2)
        c_neg_c = np.max(c_neg_pad.reshape(n_frames, n_c, pool), axis=2)
    else:
        c_pos_c = np.max(c_norm.reshape(n_frames, n_c, pool), axis=2)
        c_neg_c = np.max((-c_norm).reshape(n_frames, n_c, pool), axis=2)

    dt_c_ms = dt_lag_ms * float(pool)
    r_c = max(2, min(n_c // 4, int(math.ceil(max_vel_ms_s * 1.8 * hop_s / max(dt_c_ms, 1e-6)))))
    n_sh_c = 2 * r_c + 1
    dks_c = np.arange(-r_c, r_c + 1, dtype=np.int64)
    pen_c = lam_vel * (((dks_c * dt_c_ms) / max(hop_s, 1e-6) / v_ref_ms_s) ** 2)
    offs_c = [2 * r_c - m for m in range(n_sh_c)]
    pen_c_vals = [float(pen_c[m]) for m in range(n_sh_c)]

    w_col = w[:, None]
    sc_both = np.empty((n_frames, 2 * n_c), dtype=np.float64)
    sc_both[:, :n_c] = c_pos_c * w_col
    sc_both[:, n_c:] = c_neg_c * w_col
    dp_buf = np.full((2, n_c + 2 * r_c), -1e18, dtype=np.float64)
    dp_buf[0, r_c : r_c + n_c] = sc_both[0, :n_c]
    dp_buf[1, r_c : r_c + n_c] = sc_both[0, n_c:]
    bp = np.zeros((n_frames, 2 * n_c), dtype=np.int16)
    cand = np.empty((n_sh_c, 2 * n_c), dtype=np.float64)
    ar_2c = np.arange(2 * n_c, dtype=np.int64)
    for t in range(1, n_frames):
        for m in range(n_sh_c):
            o = offs_c[m]
            p = pen_c_vals[m]
            cand[m, :n_c] = dp_buf[0, o : o + n_c] - p
            cand[m, n_c:] = dp_buf[1, o : o + n_c] - p
        bm = np.argmax(cand, axis=0)
        nxt = sc_both[t] + cand[bm, ar_2c]
        dp_buf[0, r_c : r_c + n_c] = nxt[:n_c]
        dp_buf[1, r_c : r_c + n_c] = nxt[n_c:]
        bp[t] = bm - r_c

    # Stage 2: Exact full-resolution up=2 corridor Viterbi around Stage-1 path (fast vectorized precomputed penalties)
    half_w = 6
    k_win = 2 * half_w + 1
    dks_f = np.arange(-r_step, r_step + 1, dtype=np.int64)
    pen_f = lam_vel * (((dks_f * dt_lag_ms) / max(hop_s, 1e-6) / v_ref_ms_s) ** 2)
    offs_w = np.arange(-half_w, half_w + 1, dtype=np.int64)
    ar_f = np.arange(n_frames, dtype=np.int64)[:, None]
    ar_kw = np.arange(k_win, dtype=np.int64)

    end_p = int(np.argmax(dp_buf[0, r_c : r_c + n_c]))
    end_n = int(np.argmax(dp_buf[1, r_c : r_c + n_c]))
    tot_p = float(dp_buf[0, r_c + end_p])
    tot_n = float(dp_buf[1, r_c + end_n])
    refine_list = [(1, end_p, 0)] if tot_p >= tot_n else [(-1, end_n, n_c)]
    if abs(tot_p - tot_n) <= 0.12 * max(abs(tot_p), abs(tot_n), 1e-6):
        refine_list = [(1, end_p, 0), (-1, end_n, n_c)]

    best_pol = 1
    best_total = -1e18
    best_path_idx = np.zeros(n_frames, dtype=np.int64)

    for pol_c, end_kc, boff in refine_list:
        coarse_path = np.empty(n_frames, dtype=np.int64)
        kc = end_kc
        for t in range(n_frames - 1, -1, -1):
            coarse_path[t] = kc
            kc = int(np.clip(kc - int(bp[t, boff + kc]), 0, n_c - 1))

        centers = np.clip(coarse_path * pool + (pool // 2), 0, n_lags - 1)
        sc_pol = (pol_c * c_norm) * w_col
        idx_grid = centers[:, None] + offs_w[None, :]
        valid_grid = (idx_grid >= 0) & (idx_grid < n_lags)
        idx_cl = np.clip(idx_grid, 0, n_lags - 1)
        corr_sc = np.where(valid_grid, sc_pol[ar_f, idx_cl], -1e18)

        # Precompute ALL (n_frames-1, k_win, k_win) transition penalties in ONE vectorized op!
        dk_all = idx_grid[1:, :, None] - idx_grid[:-1, None, :]
        in_rng = (dk_all >= -r_step) & (dk_all <= r_step)
        dk_safe = np.clip(dk_all + r_step, 0, 2 * r_step)
        pen_all = np.where(in_rng, -pen_f[dk_safe], -1e18)

        dp_f = corr_sc[0].copy()
        bp_f = np.zeros((n_frames, k_win), dtype=np.int16)
        for t in range(1, n_frames):
            cand_m = dp_f[None, :] + pen_all[t - 1]
            bp_t = np.argmax(cand_m, axis=1)
            dp_f = corr_sc[t] + cand_m[ar_kw, bp_t]
            bp_f[t] = bp_t

        q_cur = int(np.argmax(dp_f))
        tot_f = float(dp_f[q_cur])
        if tot_f > best_total:
            best_total = tot_f
            best_pol = pol_c
            path = np.empty(n_frames, dtype=np.int64)
            for t in range(n_frames - 1, -1, -1):
                path[t] = int(idx_cl[t, q_cur])
                q_cur = int(bp_f[t, q_cur])
            best_path_idx = path

    C_pol = best_pol * C

    # Sub-sample 3-point parabolic refinement along winning up=2 polarity surface
    tau_obs = np.empty(n_frames, dtype=np.float64)
    w_obs = np.empty(n_frames, dtype=np.float64)
    dt_lag_s = float(lag_s[1] - lag_s[0])
    for t in range(n_frames):
        k = int(best_path_idx[t])
        row = C_pol[t]
        val = float(row[k])
        frac = _parabolic_peak_offset(row, k)
        tau_obs[t] = lag_s[k] + frac * dt_lag_s
        norm_val = max(0.0, val / float(frame_scale[t, 0]))
        w_obs[t] = float(w[t]) * (norm_val * norm_val)

    return tau_obs, best_pol, best_total / max(float(np.sum(w)), 1e-6), w_obs


def _get_log_knot_plan(
    k_lim: int,
    df: float,
    rel_bw: float = 0.14,
    min_hz: float = 45.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (k_lim, round(df, 8), rel_bw, min_hz)
    cached = _LOG_KNOT_CACHE.get(key)
    if cached is not None:
        return cached
    freqs = np.arange(k_lim, dtype=np.float64) * df
    f_top = max(200.0, float(freqs[-1]))
    knots_hz = np.geomspace(max(30.0, df), f_top, 36, dtype=np.float64)
    knots_b = knots_hz / max(df, 1e-12)
    n_k = knots_hz.size

    W_knot = np.zeros((k_lim, n_k), dtype=np.float64)
    for m in range(n_k):
        fk = float(knots_hz[m])
        kb = float(knots_b[m])
        sig_b = max(1.0, max(min_hz, rel_bw * fk) / max(df, 1e-12))
        rad = min(k_lim - 1, int(math.ceil(2.3 * sig_b)))
        lo = max(0, int(round(kb)) - rad)
        hi = min(k_lim, int(round(kb)) + rad + 1)
        idx = np.arange(lo, hi, dtype=np.float64)
        gw = np.exp(-0.5 * ((idx - kb) / sig_b) ** 2)
        gw /= np.sum(gw) + 1e-18
        W_knot[lo:hi, m] = gw
    W_knot = np.ascontiguousarray(W_knot)

    log_knots = np.log2(knots_hz)
    log_f = np.log2(np.maximum(freqs, knots_hz[0]))
    j_idx = np.clip(np.searchsorted(log_knots, log_f) - 1, 0, n_k - 2)
    denom = np.maximum(log_knots[j_idx + 1] - log_knots[j_idx], 1e-12)
    t_w = np.clip((log_f - log_knots[j_idx]) / denom, 0.0, 1.0)
    t_w = np.where(log_f <= log_knots[0], 0.0, np.where(log_f >= log_knots[-1], 1.0, t_w))
    j_idx = np.where(log_f <= log_knots[0], 0, np.where(log_f >= log_knots[-1], n_k - 2, j_idx))
    plan = (W_knot, j_idx.astype(np.int64), t_w, 1.0 - t_w)
    _LOG_KNOT_CACHE[key] = plan
    return plan


def _smooth_complex_log_freq(
    z: np.ndarray,
    freqs: np.ndarray,
    rel_bw: float = 0.14,
    min_hz: float = 45.0,
    k_max: int | None = None,
) -> np.ndarray:
    """Fast 36-knot frequency-proportional Gaussian smoother on complex phasor z(f) over [0..k_max]."""
    n_bins = freqs.size
    k_lim = n_bins if k_max is None else min(n_bins, k_max + 1)
    if k_lim <= 2:
        return z.copy()
    df = float(freqs[1] - freqs[0]) if n_bins > 1 else 1.0
    W_knot, j_idx, t_w, om_t = _get_log_knot_plan(k_lim, df, rel_bw=rel_bw, min_hz=min_hz)
    zr = np.where(np.abs(z.real[:k_lim]) < 1e-15, 0.0, z.real[:k_lim])
    zi = np.where(np.abs(z.imag[:k_lim]) < 1e-15, 0.0, z.imag[:k_lim])
    kr = zr @ W_knot
    ki = zi @ W_knot
    out_re = np.ones(n_bins, dtype=np.float64)
    out_im = np.zeros(n_bins, dtype=np.float64)
    out_re[:k_lim] = om_t * kr[j_idx] + t_w * kr[j_idx + 1]
    out_im[:k_lim] = om_t * ki[j_idx] + t_w * ki[j_idx + 1]
    return out_re + 1j * out_im


def _allpass_fir_from_unit_spectrum(H: np.ndarray, n_fft: int, n_taps: int) -> np.ndarray:
    """Build zero-latency flat-top Tukey-windowed allpass FIR from unit-magnitude positive-frequency spectrum H."""
    h_full = np.fft.fftshift(irfft(H, n=n_fft))
    mid = n_fft // 2
    half = n_taps // 2
    h_crop = h_full[mid - half : mid + half + 1].copy()
    win = tukey(n_taps, alpha=0.25)
    h_fir = h_crop * win
    h_fir /= math.sqrt(float(np.sum(h_fir * h_fir)) + 1e-18)
    return h_fir


def estimate_allpass_phase_fir(
    ref: np.ndarray,
    tgt_time_aligned: np.ndarray,
    sr: int,
    f_lo: float = 55.0,
    f_hi: float = 7500.0,
    strength: float = 1.0,
    external_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate compact zero-latency unit-magnitude allpass FIR cancelling frequency-dependent phase skew."""
    n_fft = 2048 if sr <= 24000 else 4096
    hop = n_fft // 2
    X = _stft_frames(ref, n_fft, hop)
    Y = _stft_frames(tgt_time_aligned, n_fft, hop)
    freqs = rfftfreq(n_fft, 1.0 / sr)
    n_frames = X.shape[0]

    px = np.sum(X.real * X.real + X.imag * X.imag, axis=1)
    py = np.sum(Y.real * Y.real + Y.imag * Y.imag, axis=1)
    ex_db = 10.0 * np.log10(px + 1e-18)
    ey_db = 10.0 * np.log10(py + 1e-18)
    if external_weights is not None and external_weights.size > 1:
        t_f = (np.arange(n_frames, dtype=np.float64) * hop + 0.5 * n_fft) / float(sr)
        t_e = np.linspace(0.0, max(ref.size / float(sr), 1e-6), external_weights.size, dtype=np.float64)
        ew_f = np.clip(np.interp(t_f, t_e, external_weights), 0.0, 1.0)
        sel_e = ew_f > 0.25
        p95_x = float(np.percentile(ex_db[sel_e], 95)) if np.any(sel_e) else float(np.percentile(ex_db, 95))
        p95_y = float(np.percentile(ey_db[sel_e], 95)) if np.any(sel_e) else float(np.percentile(ey_db, 95))
        act = (ex_db >= p95_x - 24.0) & (ey_db >= p95_y - 24.0) & (ew_f > 0.25)
    else:
        act = (ex_db >= np.percentile(ex_db, 95) - 24.0) & (ey_db >= np.percentile(ey_db, 95) - 24.0)
    if np.sum(act) < 3:
        act = np.ones(n_frames, dtype=bool)

    Sxy = np.mean(np.conj(X[act]) * Y[act], axis=0)
    Sxx = np.mean(X[act].real ** 2 + X[act].imag ** 2, axis=0)
    Syy = np.mean(Y[act].real ** 2 + Y[act].imag ** 2, axis=0)

    mag_xy = np.abs(Sxy)
    coh = np.clip((mag_xy * mag_xy) / (Sxx * Syy + 1e-18), 0.0, 1.0)
    bmask = _cosine_band_mask(freqs, f_lo, min(f_hi, sr * 0.44))
    nz_b = np.flatnonzero(bmask > 1e-6)
    k_max = min(freqs.size - 1, int(nz_b[-1]) + 2) if nz_b.size > 0 else freqs.size - 1
    w_coh = (np.clip((coh - 0.12) / 0.35, 0.0, 1.0) ** 1.2) * bmask * float(np.clip(strength, 0.0, 1.0))

    u = np.conj(Sxy) / (mag_xy + 1e-18)
    z_blend = w_coh * u + (1.0 - w_coh) * (1.0 + 0.0j)
    z_smooth = _smooth_complex_log_freq(z_blend, freqs, rel_bw=0.14, min_hz=40.0, k_max=k_max)
    H = z_smooth / np.maximum(np.abs(z_smooth), 1e-12)
    H[0] = 1.0 + 0.0j
    H[-1] = 1.0 + 0.0j

    n_taps = 1025 if sr <= 24000 else 2049
    h_fir = _allpass_fir_from_unit_spectrum(H, n_fft=n_fft, n_taps=n_taps)
    phase_corr_deg = np.degrees(np.angle(H))
    return h_fir, freqs, phase_corr_deg, coh


def _exp_zero_phase_smooth(arr: np.ndarray, tau_frames: float) -> np.ndarray:
    """O(T) forward-backward zero-phase exponential smoother along axis 0 via C lfilter (exact Py/TS/C++ parity)."""
    n_f = arr.shape[0]
    if n_f <= 1 or tau_frames <= 0.25:
        return arr.copy()
    a = math.exp(-1.0 / tau_frames)
    b = 1.0 - a
    b_vec = np.array([b], dtype=np.float64)
    a_vec = np.array([1.0, -a], dtype=np.float64)
    fwd, _ = lfilter(b_vec, a_vec, arr, axis=0, zi=arr[0:1] * a)
    bwd, _ = lfilter(b_vec, a_vec, fwd[::-1], axis=0, zi=fwd[-1:] * a)
    return np.ascontiguousarray(bwd[::-1])


def _log_freq_smooth_matrix_banded(
    z_re: np.ndarray,
    z_im: np.ndarray,
    freqs: np.ndarray,
    k_max: int,
    rel_bw: float = 0.14,
    min_hz: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast BLAS-vectorized 36-knot log-frequency smoother over active bins [0..k_max]."""
    n_frames, n_bins = z_re.shape
    out_r = np.ones((n_frames, n_bins), dtype=np.float64)
    out_i = np.zeros((n_frames, n_bins), dtype=np.float64)
    k_lim = min(n_bins, k_max + 1)
    if k_lim <= 2:
        return out_r, out_i

    df = float(freqs[1] - freqs[0]) if n_bins > 1 else 1.0
    W_knot, j_idx, t_w, om_t = _get_log_knot_plan(k_lim, df, rel_bw=rel_bw, min_hz=min_hz)
    zr_clean = np.where(np.abs(z_re[:, :k_lim]) < 1e-15, 0.0, z_re[:, :k_lim])
    zi_clean = np.where(np.abs(z_im[:, :k_lim]) < 1e-15, 0.0, z_im[:, :k_lim])
    kr = zr_clean @ W_knot
    ki = zi_clean @ W_knot

    out_r[:, :k_lim] = kr[:, j_idx] * om_t[None, :] + kr[:, j_idx + 1] * t_w[None, :]
    out_i[:, :k_lim] = ki[:, j_idx] * om_t[None, :] + ki[:, j_idx + 1] * t_w[None, :]
    return out_r, out_i


def apply_dynamic_allpass_phase(
    ref: np.ndarray,
    tgt_time_aligned: np.ndarray,
    sr: int,
    f_lo: float = 55.0,
    f_hi: float = 7500.0,
    strength: float = 1.0,
    sigma_s: float = 0.28,
    external_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Single-pass 50%-OLA time-varying unit-magnitude spectral allpass phase tracking Delta phi(t, f)."""
    n = min(ref.size, tgt_time_aligned.size)
    r = _sanitize_audio(ref)[:n]
    y = _sanitize_audio(tgt_time_aligned)[:n]

    n_fft_fir = 2048 if sr <= 24000 else 4096
    n_taps = 1025 if sr <= 24000 else 2049
    freqs_glob = rfftfreq(n_fft_fir, 1.0 / sr)
    if strength <= 1e-4 or n < int(0.15 * sr):
        id_fir = np.zeros(n_taps, dtype=np.float64)
        id_fir[n_taps // 2] = 1.0
        return y.copy(), id_fir, freqs_glob, np.zeros_like(freqs_glob), np.zeros_like(freqs_glob), 0.0

    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 2
    win = _get_sqrt_hann(n_fft)
    freqs = rfftfreq(n_fft, 1.0 / sr)
    n_bins = freqs.size

    # Pad both ends by n_fft for exact 50% sqrt-Hann COLA reconstruction (w^2[n] + w^2[n+N/2] == 1.0!)
    rp = np.pad(r, (n_fft, n_fft), mode="constant")
    yp = np.pad(y, (n_fft, n_fft), mode="constant")
    n_frames = 1 + (yp.size - n_fft) // hop
    st_r = rp.strides[0]
    fr_r = np.lib.stride_tricks.as_strided(rp, shape=(n_frames, n_fft), strides=(st_r * hop, st_r))
    st_y = yp.strides[0]
    fr_y = np.lib.stride_tricks.as_strided(yp, shape=(n_frames, n_fft), strides=(st_y * hop, st_y))
    X = rfft(fr_r * win[None, :], n=n_fft, axis=1)
    Y = rfft(fr_y * win[None, :], n=n_fft, axis=1)

    px = np.sum(X.real * X.real + X.imag * X.imag, axis=1)
    py = np.sum(Y.real * Y.real + Y.imag * Y.imag, axis=1)
    ex_db = 10.0 * np.log10(px + 1e-18)
    ey_db = 10.0 * np.log10(py + 1e-18)
    ew_f: np.ndarray | None = None
    if external_weights is not None and external_weights.size > 1:
        t_f = (np.arange(n_frames, dtype=np.float64) * hop - 0.5 * n_fft) / float(sr)
        t_e = np.linspace(0.0, max(n / float(sr), 1e-6), external_weights.size, dtype=np.float64)
        ew_f = np.clip(np.interp(t_f, t_e, external_weights), 0.0, 1.0)
        sel_e = ew_f > 0.25
        p95_x = float(np.percentile(ex_db[sel_e], 95)) if np.any(sel_e) else float(np.percentile(ex_db, 95))
        p95_y = float(np.percentile(ey_db[sel_e], 95)) if np.any(sel_e) else float(np.percentile(ey_db, 95))
        act_w = (
            np.clip((ex_db - (p95_x - 24.0)) / 8.0, 0.0, 1.0)
            * np.clip((ey_db - (p95_y - 24.0)) / 8.0, 0.0, 1.0)
            * ew_f
        )
    else:
        act_w = np.clip((ex_db - (float(np.percentile(ex_db, 95)) - 24.0)) / 8.0, 0.0, 1.0) * np.clip(
            (ey_db - (float(np.percentile(ey_db, 95)) - 24.0)) / 8.0, 0.0, 1.0
        )
    if float(np.sum(act_w)) < 2.0:
        act_w = ew_f if (ew_f is not None and float(np.sum(ew_f)) > 1e-6) else np.ones(n_frames, dtype=np.float64)

    f_hi_cl = min(f_hi, sr * 0.44)
    bmask = _cosine_band_mask(freqs, f_lo, f_hi_cl)
    nz_b = np.flatnonzero(bmask > 1e-6)
    k_max = int(nz_b[-1]) + 2 if nz_b.size > 0 else n_bins - 1
    k_max = min(n_bins - 1, k_max)
    k_lim = k_max + 1

    Xb = X[:, :k_lim]
    Yb = Y[:, :k_lim]
    w_col = act_w[:, None]
    w_sum = max(float(np.sum(act_w)), 1e-12)

    Sxy_inst = (np.conj(Xb) * Yb) * w_col
    Sxx_inst = (Xb.real * Xb.real + Xb.imag * Xb.imag) * w_col
    Syy_inst = (Yb.real * Yb.real + Yb.imag * Yb.imag) * w_col

    Sxy_g = np.sum(Sxy_inst, axis=0) / w_sum
    Sxx_g = np.sum(Sxx_inst, axis=0) / w_sum
    Syy_g = np.sum(Syy_inst, axis=0) / w_sum
    mag_g = np.abs(Sxy_g)
    coh_g = np.clip((mag_g * mag_g) / (Sxx_g * Syy_g + 1e-18), 0.0, 1.0)
    str_cl = float(np.clip(strength, 0.0, 1.0))
    bm_b = bmask[:k_lim]
    wg = (np.clip((coh_g - 0.12) / 0.35, 0.0, 1.0) ** 1.2) * bm_b * str_cl
    ug = np.conj(Sxy_g) / (mag_g + 1e-18)
    zg = _smooth_complex_log_freq(wg * ug + (1.0 - wg) * (1.0 + 0.0j), freqs[:k_lim], rel_bw=0.14, min_hz=45.0)
    H_glob = zg / np.maximum(np.abs(zg), 1e-12)
    H_glob[0] = 1.0 + 0.0j

    # Derive global allpass FIR & diagnostics directly from H_glob (zero redundant 4096-pt STFT!)
    H_full_coarse = np.ones(n_bins, dtype=np.complex128)
    H_full_coarse[:k_lim] = H_glob
    H_full_coarse[-1] = 1.0 + 0.0j
    coh_coarse = np.zeros(n_bins, dtype=np.float64)
    coh_coarse[:k_lim] = coh_g
    # Upsample H_full_coarse onto 2*n_fft grid via linear interpolation + unit-magnitude projection
    Hr_up = np.interp(freqs_glob, freqs, H_full_coarse.real)
    Hi_up = np.interp(freqs_glob, freqs, H_full_coarse.imag)
    Hm_up = np.maximum(np.hypot(Hr_up, Hi_up), 1e-12)
    H_up = (Hr_up / Hm_up) + 1j * (Hi_up / Hm_up)
    H_up[0] = 1.0 + 0.0j
    H_up[-1] = 1.0 + 0.0j
    h_glob_fir = _allpass_fir_from_unit_spectrum(H_up, n_fft=n_fft_fir, n_taps=n_taps)
    phase_glob_deg = np.degrees(np.angle(H_up))
    coh_glob = np.interp(freqs_glob, freqs, coh_coarse)

    hop_s = hop / float(sr)
    tau_f = max(1.5, (0.72 * sigma_s) / max(hop_s, 1e-6))
    # Stack all 5 temporal channels into ONE lfilter pass (2 C calls instead of 10!)
    stacked = np.empty((n_frames, 4 * k_lim + 1), dtype=np.float64)
    stacked[:, 0:k_lim] = Sxy_inst.real
    stacked[:, k_lim : 2 * k_lim] = Sxy_inst.imag
    stacked[:, 2 * k_lim : 3 * k_lim] = Sxx_inst
    stacked[:, 3 * k_lim : 4 * k_lim] = Syy_inst
    stacked[:, 4 * k_lim] = act_w
    sm_all = _exp_zero_phase_smooth(stacked, tau_f)
    Sxy_lr = sm_all[:, 0:k_lim]
    Sxy_li = sm_all[:, k_lim : 2 * k_lim]
    Sxx_loc = sm_all[:, 2 * k_lim : 3 * k_lim]
    Syy_loc = sm_all[:, 3 * k_lim : 4 * k_lim]
    act_loc = sm_all[:, 4 * k_lim]

    mag_loc = np.hypot(Sxy_lr, Sxy_li)
    coh_loc = np.clip((mag_loc * mag_loc) / (Sxx_loc * Syy_loc + 1e-18), 0.0, 1.0)
    w_act_loc = np.clip(act_loc / 0.25, 0.0, 1.0)[:, None]
    w_loc = (np.clip((coh_loc - 0.14) / 0.32, 0.0, 1.0) ** 1.15) * w_act_loc * bm_b[None, :] * str_cl

    inv_mag = 1.0 / (mag_loc + 1e-18)
    zb_r = w_loc * (Sxy_lr * inv_mag) + (1.0 - w_loc) * H_glob.real[None, :]
    zb_i = w_loc * (-Sxy_li * inv_mag) + (1.0 - w_loc) * H_glob.imag[None, :]

    zs_r, zs_i = _log_freq_smooth_matrix_banded(zb_r, zb_i, freqs[:k_lim], k_max, rel_bw=0.14, min_hz=45.0)
    z_mag = np.hypot(zs_r, zs_i)
    safe_z = z_mag >= 1e-12
    ht_r = np.where(safe_z, zs_r / np.where(safe_z, z_mag, 1.0), 1.0)
    ht_i = np.where(safe_z, zs_i / np.where(safe_z, z_mag, 1.0), 0.0)
    ht_r[:, 0] = 1.0
    ht_i[:, 0] = 0.0
    if k_lim == n_bins:
        ht_r[:, -1] = 1.0
        ht_i[:, -1] = 0.0

    sel_drift = (w_loc > 0.25) & (bm_b[None, :] > 0.5)
    if np.any(sel_drift):
        hg_r_b = np.broadcast_to(H_glob.real[None, :], ht_r.shape)[sel_drift]
        hg_i_b = np.broadcast_to(H_glob.imag[None, :], ht_i.shape)[sel_drift]
        hr_s = ht_r[sel_drift]
        hi_s = ht_i[sel_drift]
        rel_ang = np.degrees(np.arctan2(hi_s * hg_r_b - hr_s * hg_i_b, hr_s * hg_r_b + hi_s * hg_i_b))
        drift_deg = float(math.sqrt(float(np.mean(rel_ang * rel_ang))))
    else:
        drift_deg = 0.0

    Y[:, :k_lim] = Yb * (ht_r + 1j * ht_i)
    frames_out = irfft(Y, n=n_fft, axis=1) * win[None, :]

    # Exact 50% sqrt-Hann COLA: even frames never overlap each other, odd frames never overlap each other!
    out_pad = np.zeros(yp.size, dtype=np.float64)
    ev = frames_out[0::2].ravel()
    out_pad[: ev.size] += ev
    if n_frames > 1:
        od = frames_out[1::2].ravel()
        out_pad[hop : hop + od.size] += od
    out = out_pad[n_fft : n_fft + n]
    return out, h_glob_fir, freqs_glob, phase_glob_deg, coh_glob, drift_deg


def _compute_coherence_metrics_core(
    r: np.ndarray,
    t: np.ndarray,
    sr: int,
    f_lo: float,
    f_hi: float,
    ref_cache: tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None = None,
) -> tuple[dict[str, float], tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
    n = min(r.size, t.size)
    r = r[:n]
    t = t[:n]
    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 2

    if ref_cache is None:
        r_rms = math.sqrt(float(np.dot(r, r)) / float(max(n, 1)) + 1e-18)
        inv_r = 1.0 / r_rms
        X = _stft_frames(r, n_fft, hop) * inv_r
        px_f = X.real * X.real + X.imag * X.imag
        ex_db = 10.0 * np.log10(np.sum(px_f, axis=1) + 1e-18)
        th_x = float(np.percentile(ex_db, 95)) - 22.0
        ref_cache = (X, px_f, ex_db, th_x, inv_r)
    else:
        X, px_f, ex_db, th_x, inv_r = ref_cache

    t_rms = math.sqrt(float(np.dot(t, t)) / float(max(n, 1)) + 1e-18)
    inv_t = 1.0 / t_rms
    # Exact algebraic sum_gain_db via 1 BLAS dot product (zero rn/tn/s array allocations!)
    rr_n = float(np.dot(r, r)) * (inv_r * inv_r)
    tt_n = float(np.dot(t, t)) * (inv_t * inv_t)
    rt_n = float(np.dot(r, t)) * (inv_r * inv_t)
    e_sum = (rr_n + tt_n + 2.0 * rt_n) / float(max(n, 1))
    e_incoh = (rr_n + tt_n) / float(max(n, 1))
    sum_gain_db = 10.0 * math.log10((e_sum + 1e-18) / (e_incoh + 1e-18))

    Y = _stft_frames(t, n_fft, hop) * inv_t
    py_f = Y.real * Y.real + Y.imag * Y.imag
    ey_db = 10.0 * np.log10(np.sum(py_f, axis=1) + 1e-18)
    th_y = float(np.percentile(ey_db, 95)) - 22.0
    act = (ex_db >= th_x) & (ey_db >= th_y)
    if np.sum(act) < 2:
        act = np.ones(X.shape[0], dtype=bool)

    Xa = X[act]
    Ya = Y[act]
    Sxy_r = np.mean(Xa.real * Ya.real + Xa.imag * Ya.imag, axis=0)
    Sxx = np.mean(px_f[act], axis=0)
    Syy = np.mean(py_f[act], axis=0)
    Sss = Sxx + Syy + 2.0 * Sxy_r

    freqs = rfftfreq(n_fft, 1.0 / sr)
    bsel = (freqs >= f_lo) & (freqs <= min(f_hi, sr * 0.45))

    w_band = np.sqrt(Sxx[bsel] * Syy[bsel]) + 1e-18
    phase_cos = float(np.sum(Sxy_r[bsel]) / np.sum(w_band))
    band_sum_gain_db = 10.0 * math.log10(
        (float(np.sum(Sss[bsel])) + 1e-18) / (float(np.sum(Sxx[bsel] + Syy[bsel])) + 1e-18)
    )
    ratio_db = 10.0 * np.log10((Sss[bsel] + 1e-18) / (Sxx[bsel] + Syy[bsel] + 1e-18))
    comb_notch_db = float(max(0.0, 3.0103 - float(np.percentile(ratio_db, 10))))

    hf_sel = (freqs >= 2000.0) & (freqs <= min(12000.0, sr * 0.45))
    hf_gain_db = (
        10.0 * math.log10((float(np.sum(Sss[hf_sel])) + 1e-18) / (float(np.sum(Sxx[hf_sel] + Syy[hf_sel])) + 1e-18))
        if np.any(hf_sel)
        else band_sum_gain_db
    )

    return (
        {
            "sum_gain_db": round(sum_gain_db, 3),
            "band_sum_gain_db": round(band_sum_gain_db, 3),
            "phase_cos": round(phase_cos, 4),
            "comb_notch_db": round(comb_notch_db, 3),
            "hf_sum_gain_db": round(hf_gain_db, 3),
        },
        ref_cache,
    )


def compute_coherence_metrics(ref: np.ndarray, tgt: np.ndarray, sr: int, f_lo: float = 150.0, f_hi: float = 4500.0) -> dict[str, float]:
    """Measure wideband coherent summation gain (dB), band-weighted cosine phase alignment, and comb-notch depth."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    t = np.asarray(tgt, dtype=np.float64).ravel()
    metrics, _ = _compute_coherence_metrics_core(r, t, sr, f_lo=f_lo, f_hi=f_hi)
    return metrics


@dataclass
class PhaseMatchResult:
    aligned_target: np.ndarray
    aligned_sum: np.ndarray
    delay_times_s: np.ndarray
    delay_ms: np.ndarray
    confidence: np.ndarray
    polarity: int
    mean_delay_ms: float
    delay_range_ms: float
    allpass_fir: np.ndarray
    phase_freqs_hz: np.ndarray
    phase_corr_deg: np.ndarray
    coherence: np.ndarray
    metrics_before: dict[str, float]
    metrics_after: dict[str, float]
    solve_time_ms: float
    mode: AlignMode = "dynamic"
    extra: dict[str, float] = field(default_factory=dict)


def static_gcc_phat_baseline(
    ref_audio: np.ndarray,
    tgt_audio: np.ndarray,
    sr: int,
    max_delay_ms: float = 55.0,
    f_lo: float = 150.0,
    f_hi: float = 4500.0,
) -> tuple[np.ndarray, float, int]:
    """Strong static multi-mic baseline (global Welch regularized GCC-PHAT + sub-sample delay + polarity flip)."""
    ref = np.asarray(ref_audio, dtype=np.float64).ravel()
    tgt = np.asarray(tgt_audio, dtype=np.float64).ravel()
    n = min(ref.size, tgt.size)
    ref, tgt = ref[:n], tgt[:n]

    sr_work = 16000 if (sr > 20000 and f_hi <= 6000.0) else sr
    ref_w = _downsample_to(ref, sr, sr_work)
    tgt_w = _downsample_to(tgt, sr, sr_work)

    coarse_shift_s = 0.0
    fine_max_d = max_delay_ms
    if max_delay_ms > 15.0:
        k_c, psr_c = _estimate_coarse_lag_samples(ref_w, tgt_w, sr_work, max_delay_ms, f_lo, f_hi)
        if psr_c >= 5.5:
            if abs(k_c) * 1000.0 / float(sr_work) > 10.0:
                tgt_w = _shift_integer_samples(tgt_w, k_c)
                coarse_shift_s = k_c / float(sr_work)
            fine_max_d = min(max_delay_ms, 20.0)

    C, lag_s, w, _, _ = _compute_gcc_cost_volume(
        ref_w, tgt_w, sr_work, max_delay_ms=fine_max_d, f_lo=f_lo, f_hi=f_hi, win_ms=64.0, hop_ms=16.0, upsample_lag=2
    )
    if float(np.sum(w)) < 1e-6:
        w = np.ones_like(w)
    c_global = np.sum(C * w[:, None], axis=0) / np.sum(w)
    if float(np.max(np.abs(c_global))) < 1e-12:
        return tgt.copy(), 0.0, 1
    k = int(np.argmax(np.abs(c_global)))
    pol = 1 if c_global[k] >= 0.0 else -1
    frac = _parabolic_peak_offset(pol * c_global, k)
    tau_s = float(coarse_shift_s + lag_s[k] + frac * (lag_s[1] - lag_s[0]))
    aligned = pol * resample_variable_delay(tgt, np.full(n, tau_s * sr, dtype=np.float64))
    return aligned, tau_s * 1000.0, pol


def align_pair(
    ref_audio: np.ndarray,
    tgt_audio: np.ndarray,
    sr: int,
    mode: AlignMode = "dynamic",
    max_delay_ms: float | None = None,
    spectral_phase: bool = True,
    dynamic_phase: bool = True,
    phase_strength: float = 1.0,
    blend_target: float = 0.5,
    external_weights: np.ndarray | None = None,
) -> PhaseMatchResult:
    """Align `tgt_audio` onto `ref_audio` via Viterbi dynamic fractional delay + time-varying allpass spectral phase."""
    t0 = time.perf_counter()
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}")
    ref = _sanitize_audio(ref_audio)
    tgt = _sanitize_audio(tgt_audio)
    n = min(ref.size, tgt.size)
    if n < int(0.25 * sr):
        raise ValueError("Audio clips must be at least 0.25 s long")
    ref = ref[:n]
    tgt = tgt[:n]

    if mode == "azimuth":
        max_d = 3.0 if max_delay_ms is None else float(max_delay_ms)
        f_lo, f_hi = 200.0, min(10000.0, sr * 0.44)
        win_ms, hop_ms = 85.0, 42.0
        max_vel = 1.5
        v_ref = 2.0
        lam_vel = 0.25
        lam2 = 12.0
        phase_fhi = min(14000.0, sr * 0.44)
        sr_work = sr
        up_lag = 2
    elif mode == "static":
        max_d = 55.0 if max_delay_ms is None else float(max_delay_ms)
        f_lo, f_hi = 120.0, min(5500.0, sr * 0.44)
        win_ms, hop_ms = 64.0, 16.0
        max_vel = 0.5
        v_ref = 1.0
        lam_vel = 1.0
        lam2 = 1e6
        phase_fhi = min(8000.0, sr * 0.44)
        sr_work = 16000 if sr > 20000 else sr
        up_lag = 2
    else:
        max_d = 55.0 if max_delay_ms is None else float(max_delay_ms)
        f_lo, f_hi = 150.0, min(4500.0, sr * 0.44)
        win_ms, hop_ms = 64.0, 16.0
        max_vel = 8.0
        v_ref = 10.0
        lam_vel = 0.22
        lam2 = 18.0
        phase_fhi = min(7500.0, sr * 0.44)
        sr_work = 16000 if sr > 20000 else sr
        up_lag = 2

    metrics_before, ref_met_cache = _compute_coherence_metrics_core(ref, tgt, sr, f_lo=f_lo, f_hi=f_hi)

    ref_w = _downsample_to(ref, sr, sr_work)
    tgt_w_orig = _downsample_to(tgt, sr, sr_work)
    tgt_w = tgt_w_orig

    # Stage 1b: Decimated 8 kHz coarse-to-fine linear pre-centering for large lags
    coarse_shift_s = 0.0
    fine_max_d = max_d
    if mode != "azimuth" and max_d > 15.0:
        k_c, psr_c = _estimate_coarse_lag_samples(
            ref_w, tgt_w_orig, sr_work, max_d, f_lo, f_hi, external_weights=external_weights
        )
        if psr_c >= 5.5:
            if abs(k_c) * 1000.0 / float(sr_work) > 3.0:
                tgt_w = _shift_integer_samples(tgt_w_orig, k_c)
                coarse_shift_s = k_c / float(sr_work)
            fine_max_d = min(max_d, 15.0)

    C, lag_s, w, times_s, hop_s = _compute_gcc_cost_volume(
        ref_w,
        tgt_w,
        sr_work,
        max_delay_ms=fine_max_d,
        f_lo=f_lo,
        f_hi=f_hi,
        win_ms=win_ms,
        hop_ms=hop_ms,
        upsample_lag=up_lag,
        external_weights=external_weights,
    )

    if mode == "static":
        w_use = w if float(np.sum(w)) >= 1e-6 else np.ones_like(w)
        c_glob = np.sum(C * w_use[:, None], axis=0) / np.sum(w_use)
        if float(np.max(np.abs(c_glob))) < 1e-12:
            pol = 1
            tau_const = 0.0
        else:
            k = int(np.argmax(np.abs(c_glob)))
            pol = 1 if c_glob[k] >= 0.0 else -1
            frac = _parabolic_peak_offset(pol * c_glob, k)
            tau_const = float(coarse_shift_s + lag_s[k] + frac * (lag_s[1] - lag_s[0]))
        tau_smooth_s = np.full(times_s.size, tau_const, dtype=np.float64)
        w_obs = w_use
    else:
        tau_obs_s, pol, _, w_obs = _viterbi_delay_track(
            C, lag_s, w, hop_s=hop_s, max_vel_ms_s=max_vel, lam_vel=lam_vel, v_ref_ms_s=v_ref
        )
        if float(np.sum(w_obs)) < 1e-6:
            tau_smooth_s = np.zeros_like(tau_obs_s)
        else:
            tau_smooth_s = _solve_whittaker_spline(tau_obs_s, w_obs, lam2=lam2, lam1=0.04) + coarse_shift_s

    sample_t = np.arange(n, dtype=np.float64) / float(sr)
    tau_per_sample_s = np.interp(sample_t, times_s, tau_smooth_s)
    tgt_time = float(pol) * resample_variable_delay(tgt, tau_per_sample_s * float(sr))

    # Stage 3b: Fast 16 kHz coherent-lock identity guard
    if external_weights is None:
        if sr_work == 16000 and sr > 20000:
            lock_tgt = _downsample_to(tgt_time, sr, sr_work)
            locked, _, _ = _check_coherent_lock(ref_w, lock_tgt, sr_work, f_lo, f_hi)
        else:
            locked, _, _ = _check_coherent_lock(ref, tgt_time, sr, f_lo, f_hi)
    else:
        locked = True

    # Stage 4: Single-pass 50%-OLA unit-magnitude allpass spectral phase alignment
    phase_drift_deg = 0.0
    if not locked:
        pol = 1
        tau_smooth_s = np.zeros_like(tau_smooth_s)
        w_obs = np.zeros_like(w_obs)
        tgt_time = tgt.copy()
        n_taps = 1025 if sr <= 24000 else 2049
        allpass_fir = np.zeros(n_taps, dtype=np.float64)
        allpass_fir[n_taps // 2] = 1.0
        phase_freqs = rfftfreq(2048 if sr <= 24000 else 4096, 1.0 / sr)
        phase_corr_deg = np.zeros_like(phase_freqs)
        coh = np.zeros_like(phase_freqs)
        aligned_target = tgt_time
    elif spectral_phase and phase_strength > 0.0:
        if dynamic_phase and mode == "dynamic":
            aligned_target, allpass_fir, phase_freqs, phase_corr_deg, coh, phase_drift_deg = (
                apply_dynamic_allpass_phase(
                    ref, tgt_time, sr, f_lo=55.0, f_hi=phase_fhi, strength=phase_strength
                )
            )
        else:
            allpass_fir, phase_freqs, phase_corr_deg, coh = estimate_allpass_phase_fir(
                ref, tgt_time, sr, f_lo=55.0, f_hi=phase_fhi, strength=phase_strength
            )
            aligned_target = fftconvolve(tgt_time, allpass_fir, mode="same")
    else:
        n_taps = 1025 if sr <= 24000 else 2049
        allpass_fir = np.zeros(n_taps, dtype=np.float64)
        allpass_fir[n_taps // 2] = 1.0
        phase_freqs = rfftfreq(2048 if sr <= 24000 else 4096, 1.0 / sr)
        phase_corr_deg = np.zeros_like(phase_freqs)
        coh = np.zeros_like(phase_freqs)
        aligned_target = tgt_time

    b = float(np.clip(blend_target, 0.0, 1.0))
    aligned_sum = (1.0 - b) * ref + b * aligned_target
    pk = float(np.max(np.abs(aligned_sum)))
    if pk > 0.98:
        aligned_sum = aligned_sum * (0.98 / pk)

    metrics_after, _ = _compute_coherence_metrics_core(
        ref, aligned_target, sr, f_lo=f_lo, f_hi=f_hi, ref_cache=ref_met_cache
    )
    delay_ms = tau_smooth_s * 1000.0
    w_sum = float(np.sum(w_obs))
    mean_delay = float(np.sum(delay_ms * w_obs) / w_sum) if w_sum > 1e-6 else float(np.mean(delay_ms))
    act_mask = w_obs > 0.1 * float(np.max(w_obs) + 1e-12)
    delay_range = float(np.ptp(delay_ms[act_mask])) if np.any(act_mask) else 0.0
    max_slope = float(np.max(np.abs(np.diff(delay_ms)) / max(hop_s, 1e-6))) if delay_ms.size > 1 else 0.0

    return PhaseMatchResult(
        aligned_target=aligned_target,
        aligned_sum=aligned_sum,
        delay_times_s=times_s,
        delay_ms=delay_ms,
        confidence=w_obs,
        polarity=int(pol),
        mean_delay_ms=mean_delay,
        delay_range_ms=delay_range,
        allpass_fir=allpass_fir,
        phase_freqs_hz=phase_freqs,
        phase_corr_deg=phase_corr_deg,
        coherence=coh,
        metrics_before=metrics_before,
        metrics_after=metrics_after,
        solve_time_ms=(time.perf_counter() - t0) * 1000.0,
        mode=mode,
        extra={
            "max_slope_ms_s": round(max_slope, 3),
            "dynamic_phase_drift_deg": round(phase_drift_deg, 2),
        },
    )


@dataclass
class MultiMicResult:
    strategy: MultiMicStrategy
    aligned_boom: np.ndarray
    aligned_lavs: list[np.ndarray]
    aligned_mix: np.ndarray
    unaligned_mix: np.ndarray
    lav_results: list[PhaseMatchResult]
    dominance_masks: list[np.ndarray]
    crosstalk_rejected_pct: list[float]
    boom_delay_ms: np.ndarray | None
    mix_gain_before_db: float
    mix_gain_after_db: float
    solve_time_ms: float


def compute_crosstalk_dominance_masks(
    lavs: list[np.ndarray],
    sr: int,
    f_lo: float = 150.0,
    f_hi: float = 4500.0,
    win_ms: float = 64.0,
    hop_ms: float = 16.0,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Compute per-frame speaker dominance weights D_i(t) in [0, 1] via noise-floor-gated pairwise bleed calibration."""
    n_lavs = len(lavs)
    sr_work = 16000 if sr > 20000 else sr
    lavs_w: list[np.ndarray] = [_downsample_to(_sanitize_audio(lv), sr, sr_work) for lv in lavs]
    n_min = min(x.size for x in lavs_w)
    lavs_w = [x[:n_min] for x in lavs_w]

    n_fft = 1 << int(round(math.log2(max(256, round(win_ms * sr_work / 1000.0)))))
    hop = max(64, int(round(hop_ms * sr_work / 1000.0)))
    freqs = rfftfreq(n_fft, 1.0 / sr_work)
    bsel = (freqs >= f_lo) & (freqs <= min(f_hi, sr_work * 0.44))

    e_db_list = []
    floors = []
    for x in lavs_w:
        X = _stft_frames(x, n_fft, hop)
        P = _smooth_welch_3(X.real * X.real + X.imag * X.imag)
        e_db = 10.0 * np.log10(np.sum(P[:, bsel], axis=1) + 1e-18)
        e_db_list.append(e_db)
        floors.append(float(np.percentile(e_db, 10)))

    e_mat = np.stack(e_db_list, axis=0)  # (N_lavs, T)
    n_frames = e_mat.shape[1]
    times_s = (np.arange(n_frames, dtype=np.float64) * hop + 0.5 * n_fft) / float(sr_work)

    # Antisymmetric pairwise preamp gain offset calibration via bimodal bleed symmetry
    dg_mat = np.zeros((n_lavs, n_lavs), dtype=np.float64)
    for i in range(n_lavs):
        for j in range(i + 1, n_lavs):
            act_ij = (e_mat[i] >= floors[i] + 8.0) | (e_mat[j] >= floors[j] + 8.0)
            diff = e_mat[i] - e_mat[j]
            d_act = diff[act_ij] if int(np.sum(act_ij)) >= 8 else diff
            p_lo = float(np.percentile(d_act, 1))
            p_hi = float(np.percentile(d_act, 99))
            dg = float(np.clip(0.5 * (p_lo + p_hi), -18.0, 18.0)) if (p_hi - p_lo) >= 6.0 else 0.0
            dg_mat[i, j] = dg
            dg_mat[j, i] = -dg

    masks: list[np.ndarray] = []
    for i in range(n_lavs):
        if n_lavs == 1:
            masks.append(np.ones(n_frames, dtype=np.float64))
            continue
        margins = [e_mat[i] - e_mat[j] - dg_mat[i, j] for j in range(n_lavs) if j != i]
        margin_db = np.min(np.stack(margins, axis=0), axis=0)
        w_dom = np.clip((margin_db + 1.5) / 7.5, 0.0, 1.0)
        w_act = np.clip((e_mat[i] - (floors[i] + 4.0)) / 6.0, 0.0, 1.0)
        masks.append(w_dom * w_act)
    return masks, times_s


def align_multimic(
    boom_audio: np.ndarray,
    lav_audios: list[np.ndarray],
    sr: int,
    strategy: MultiMicStrategy = "lavs_to_boom",
    max_delay_ms: float = 25.0,
    spectral_phase: bool = True,
    dynamic_phase: bool = True,
    phase_strength: float = 1.0,
) -> MultiMicResult:
    """Crosstalk-immune multi-mic alignment for 1 Boom + N Actor Lavaliers (N >= 1).

    Strategies:
      - `lavs_to_boom` (default): Aligns each actor's lav continuously onto the shared overhead boom
        while gating out frames dominated by other actors' bleed (zero crosstalk pull!).
      - `boom_to_lavs`: Tracks every actor's clean boom-relative trajectory and steers the single boom
        smoothly onto whichever actor is currently speaking via a dominance-weighted Whittaker spline.
    """
    t0 = time.perf_counter()
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}")
    if len(lav_audios) == 0:
        raise ValueError("lav_audios must contain at least one lavalier track")

    boom = _sanitize_audio(boom_audio)
    lavs = [_sanitize_audio(x) for x in lav_audios]
    n = min(boom.size, min(x.size for x in lavs))
    if n < int(0.25 * sr):
        raise ValueError("Audio clips must be at least 0.25 s long")
    boom = boom[:n]
    lavs = [x[:n] for x in lavs]

    dom_masks, _ = compute_crosstalk_dominance_masks(lavs, sr=sr)

    # Measure multi-mic coherent mix gain (equal-RMS normalized boom + lavs)
    def _multi_sum_gain_db(b_sig: np.ndarray, l_sigs: list[np.ndarray]) -> float:
        tracks = [b_sig] + l_sigs
        normed = [tr / math.sqrt(float(np.mean(tr * tr)) + 1e-18) for tr in tracks]
        mix = np.sum(normed, axis=0)
        e_mix = float(np.mean(mix * mix))
        e_incoh = sum(float(np.mean(tr * tr)) for tr in normed)
        return round(10.0 * math.log10((e_mix + 1e-18) / (e_incoh + 1e-18)), 3)

    unaligned_mix = boom + np.sum(lavs, axis=0)
    pk_u = float(np.max(np.abs(unaligned_mix)))
    if pk_u > 0.98:
        unaligned_mix = unaligned_mix * (0.98 / pk_u)
    gain_before = _multi_sum_gain_db(boom, lavs)

    lav_results: list[PhaseMatchResult] = []
    xtalk_rej_pct: list[float] = []
    for i, lv in enumerate(lavs):
        mask = dom_masks[i]
        # Fraction of active-scene frames where bleed from another actor suppressed this lav's observation
        other_act = np.max(np.stack(dom_masks, axis=0), axis=0) > 0.35
        rej = float(np.mean(mask[other_act] < 0.2) * 100.0) if np.any(other_act) else 0.0
        xtalk_rej_pct.append(round(rej, 1))
        res_i = align_pair(
            boom,
            lv,
            sr=sr,
            mode="dynamic",
            max_delay_ms=max_delay_ms,
            spectral_phase=spectral_phase,
            dynamic_phase=dynamic_phase,
            phase_strength=phase_strength,
            external_weights=mask,
        )
        lav_results.append(res_i)

    boom_delay_ms: np.ndarray | None = None
    if strategy == "lavs_to_boom":
        aligned_boom = boom.copy()
        aligned_lavs = [r.aligned_target for r in lav_results]
    else:
        # boom_to_lavs: composite dominance-weighted trajectory steering the single boom onto active speaker
        times_s = lav_results[0].delay_times_s
        n_f = times_s.size
        obs_boom = np.zeros(n_f, dtype=np.float64)
        w_tot = np.zeros(n_f, dtype=np.float64)
        pol_votes = 0.0
        for i, r in enumerate(lav_results):
            # lav_i delayed by +r.delay_ms matches boom -> boom shifted by -r.delay_ms matches lav_i!
            wi = r.confidence * dom_masks[i][:n_f]
            obs_boom += wi * (-r.delay_ms / 1000.0)
            w_tot += wi
            pol_votes += float(np.sum(wi)) * float(r.polarity)
        valid = w_tot > 1e-6
        obs_safe = np.where(valid, obs_boom / np.maximum(w_tot, 1e-12), 0.0)
        tau_boom_s = _solve_whittaker_spline(obs_safe, w_tot, lam2=14.0, lam1=0.05) if np.any(valid) else np.zeros(n_f)
        boom_pol = 1 if pol_votes >= 0.0 else -1
        sample_t = np.arange(n, dtype=np.float64) / float(sr)
        tau_samp = np.interp(sample_t, times_s, tau_boom_s) * float(sr)
        boom_time = float(boom_pol) * resample_variable_delay(boom, tau_samp)

        # Build clean active-speaker lav reference composite for dynamic spectral phase polish
        lav_ref_comp = np.zeros(n, dtype=np.float64)
        for i, lv in enumerate(lavs):
            env_i = np.interp(sample_t, times_s, dom_masks[i][:n_f])
            lav_ref_comp += env_i * lv
        if spectral_phase and phase_strength > 0.0:
            if dynamic_phase:
                aligned_boom, _, _, _, _, _ = apply_dynamic_allpass_phase(
                    lav_ref_comp, boom_time, sr, f_lo=55.0, f_hi=min(7500.0, sr * 0.44), strength=phase_strength
                )
            else:
                fir_b, _, _, _ = estimate_allpass_phase_fir(
                    lav_ref_comp, boom_time, sr, f_lo=55.0, f_hi=min(7500.0, sr * 0.44), strength=phase_strength
                )
                aligned_boom = fftconvolve(boom_time, fir_b, mode="same")
        else:
            aligned_boom = boom_time
        aligned_lavs = [lv.copy() for lv in lavs]
        boom_delay_ms = tau_boom_s * 1000.0

    aligned_mix = aligned_boom + np.sum(aligned_lavs, axis=0)
    pk_a = float(np.max(np.abs(aligned_mix)))
    if pk_a > 0.98:
        aligned_mix = aligned_mix * (0.98 / pk_a)
    gain_after = _multi_sum_gain_db(aligned_boom, aligned_lavs)

    return MultiMicResult(
        strategy=strategy,
        aligned_boom=aligned_boom,
        aligned_lavs=aligned_lavs,
        aligned_mix=aligned_mix,
        unaligned_mix=unaligned_mix,
        lav_results=lav_results,
        dominance_masks=dom_masks,
        crosstalk_rejected_pct=xtalk_rej_pct,
        boom_delay_ms=boom_delay_ms,
        mix_gain_before_db=gain_before,
        mix_gain_after_db=gain_after,
        solve_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


def align_stereo_azimuth(
    stereo_audio: np.ndarray,
    sr: int,
    max_delay_ms: float = 3.0,
    spectral_phase: bool = True,
) -> tuple[np.ndarray, PhaseMatchResult]:
    """Align Right channel to Left channel for drifting stereo analog tape azimuth restoration."""
    x = np.asarray(stereo_audio, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("stereo_audio must have shape (n_samples, 2)")
    res = align_pair(x[:, 0], x[:, 1], sr=sr, mode="azimuth", max_delay_ms=max_delay_ms, spectral_phase=spectral_phase)
    fixed_stereo = np.stack([x[:, 0], res.aligned_target], axis=1)
    return fixed_stereo, res
