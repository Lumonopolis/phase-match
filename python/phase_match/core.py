from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.linalg import solve_banded
from scipy.signal import fftconvolve, resample_poly
from scipy.signal.windows import tukey

AlignMode = Literal["dynamic", "static", "azimuth"]
MultiMicStrategy = Literal["lavs_to_boom", "boom_to_lavs"]

_SINC_TABLE_CACHE: dict[tuple[int, int, float], np.ndarray] = {}


def _sanitize_audio(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64).ravel()
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -1e6, 1e6)


def _get_kaiser_sinc_table(n_phases: int = 256, half_width: int = 8, beta: float = 5.0) -> np.ndarray:
    key = (n_phases, half_width, beta)
    tbl = _SINC_TABLE_CACHE.get(key)
    if tbl is not None:
        return tbl
    offsets = np.arange(-half_width + 1, half_width + 1, dtype=np.float64)  # length 2*M
    # Include phase=1.0 row (n_phases+1 rows) for clean linear phase interpolation
    fracs = np.linspace(0.0, 1.0, n_phases + 1, dtype=np.float64)[:, None]
    d = offsets[None, :] - fracs
    sinc = np.sinc(d)
    u = d / float(half_width)
    win = np.where(np.abs(u) < 1.0, np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / np.i0(beta), 0.0)
    k = sinc * win
    k /= np.maximum(np.sum(k, axis=1, keepdims=True), 1e-12)
    _SINC_TABLE_CACHE[key] = k
    return k


def resample_variable_delay(audio: np.ndarray, delay_samples: np.ndarray) -> np.ndarray:
    """Evaluate y[n] = audio(n + delay_samples[n]) with a 16-tap Kaiser-windowed sinc interpolator."""
    x = _sanitize_audio(audio)
    tau = _sanitize_audio(delay_samples)
    n = x.size
    if tau.size != n:
        raise ValueError(f"delay_samples length {tau.size} != audio length {n}")
    if n == 0:
        return x.copy()

    half_w = 8
    n_phases = 256
    tbl = _get_kaiser_sinc_table(n_phases=n_phases, half_width=half_w, beta=5.0)
    # Pad edges with zeros so every tap index stays strictly inside [0, x_pad.size - 1]
    pad = 2 * half_w + 4
    x_pad = np.pad(x, (pad, pad), mode="constant", constant_values=0.0)

    u = np.arange(n, dtype=np.float64) + tau
    # Clamp query position slightly outside audio bounds so padded zeros fade cleanly
    u = np.clip(u, -half_w, n - 1 + half_w)
    i0 = np.floor(u).astype(np.int64)
    frac = u - i0
    p_f = frac * n_phases
    p0 = np.floor(p_f).astype(np.int64)
    p0 = np.clip(p0, 0, n_phases - 1)
    pf = (p_f - p0)[:, None]
    w = (1.0 - pf) * tbl[p0] + pf * tbl[p0 + 1]  # (n, 16)

    # Gather 16-tap neighborhoods in chunks to bound peak memory on long 48 kHz clips
    out = np.empty(n, dtype=np.float64)
    offsets = np.arange(-half_w + 1, half_w + 1, dtype=np.int64) + pad
    chunk = 65536
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        idx = i0[s:e, None] + offsets[None, :]
        out[s:e] = np.sum(x_pad[idx] * w[s:e], axis=1)
    return out


def _stft_frames(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    n = x.size
    if n < n_fft:
        x = np.pad(x, (0, n_fft - n))
        n = x.size
    n_frames = 1 + (n - n_fft) // hop
    win = np.hanning(n_fft + 1)[:-1]
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, n_fft), strides=strides)
    return rfft(frames * win[None, :], n=n_fft, axis=1)


def _cosine_band_mask(freqs: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    mask = np.zeros_like(freqs, dtype=np.float64)
    lo_edge = max(20.0, f_lo * 0.7)
    hi_edge = min(float(freqs[-1]), f_hi * 1.18)
    for i, f in enumerate(freqs):
        if f_lo <= f <= f_hi:
            mask[i] = 1.0
        elif lo_edge < f < f_lo:
            mask[i] = 0.5 * (1.0 - math.cos(math.pi * (f - lo_edge) / max(f_lo - lo_edge, 1e-9)))
        elif f_hi < f < hi_edge:
            mask[i] = 0.5 * (1.0 + math.cos(math.pi * (f - f_hi) / max(hi_edge - f_hi, 1e-9)))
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
    """Fast 2x zero-padded linear Welch GCC-PHAT over [-max_delay_ms, +max_delay_ms] (zero circular wraparound)."""
    n = min(ref.size, tgt.size)
    if n < 64 or max_delay_ms <= 0.0:
        return 0, 0.0
    need_win = max(4096 if sr <= 24000 else 8192, int(math.ceil(4.0 * max_delay_ms * sr / 1000.0)))
    win_c = 1 << int(math.ceil(math.log2(max(256, need_win))))
    win_c = min(win_c, 16384 if sr <= 24000 else 32768)
    n_fft_c = 2 * win_c
    hop_c = win_c // 2

    hw = np.hanning(win_c + 1)[:-1]
    freqs = rfftfreq(n_fft_c, 1.0 / sr)
    bmask = _cosine_band_mask(freqs, f_lo, min(f_hi, sr * 0.44))
    band_sel = bmask > 0.5

    if n < win_c:
        n_frames = 1
    else:
        n_frames = 1 + (n - win_c) // hop_c

    ew_frames = np.ones(n_frames, dtype=np.float64)
    if external_weights is not None:
        ew = np.asarray(external_weights, dtype=np.float64).ravel()
        if ew.size > 1:
            t_c = (np.arange(n_frames, dtype=np.float64) * hop_c + 0.5 * win_c) / float(sr)
            t_e = np.linspace(0.0, max(n / float(sr), 1e-6), ew.size, dtype=np.float64)
            ew_frames = np.clip(np.interp(t_c, t_e, ew), 0.0, 1.0)

    X_list = []
    Y_list = []
    er = np.empty(n_frames, dtype=np.float64)
    et = np.empty(n_frames, dtype=np.float64)
    for f in range(n_frames):
        s = f * hop_c
        xr = ref[s : s + win_c]
        yt = tgt[s : s + win_c]
        if xr.size < win_c:
            xr = np.pad(xr, (0, win_c - xr.size))
            yt = np.pad(yt, (0, win_c - yt.size))
        Xf = rfft(xr * hw, n=n_fft_c)
        Yf = rfft(yt * hw, n=n_fft_c)
        X_list.append(Xf)
        Y_list.append(Yf)
        er[f] = 10.0 * math.log10(float(np.sum(Xf[band_sel].real ** 2 + Xf[band_sel].imag ** 2)) + 1e-18)
        et[f] = 10.0 * math.log10(float(np.sum(Yf[band_sel].real ** 2 + Yf[band_sel].imag ** 2)) + 1e-18)

    p95_r = float(np.percentile(er, 95))
    p95_t = float(np.percentile(et, 95))
    Sxy = np.zeros(freqs.size, dtype=np.complex128)
    Sxx = np.zeros(freqs.size, dtype=np.float64)
    Syy = np.zeros(freqs.size, dtype=np.float64)
    w_sum = 0.0
    for f in range(n_frames):
        wf = float(np.clip((er[f] - (p95_r - 24.0)) / 10.0, 0.0, 1.0)) * float(
            np.clip((et[f] - (p95_t - 24.0)) / 10.0, 0.0, 1.0)
        ) * float(ew_frames[f])
        if wf <= 1e-6:
            continue
        Xf, Yf = X_list[f], Y_list[f]
        Sxy += wf * (np.conj(Xf) * Yf)
        Sxx += wf * (Xf.real * Xf.real + Xf.imag * Xf.imag)
        Syy += wf * (Yf.real * Yf.real + Yf.imag * Yf.imag)
        w_sum += wf
    if w_sum <= 1e-6:
        for f in range(n_frames):
            Xf, Yf = X_list[f], Y_list[f]
            Sxy += np.conj(Xf) * Yf
            Sxx += Xf.real * Xf.real + Xf.imag * Xf.imag
            Syy += Yf.real * Yf.real + Yf.imag * Yf

    mag = np.abs(Sxy)
    coh = np.clip((mag * mag) / (Sxx * Syy + 1e-18), 0.0, 1.0)
    med_mag = float(np.median(mag[band_sel])) + 1e-12 if np.any(band_sel) else 1e-12
    G = (Sxy / (mag + 0.15 * med_mag + 1e-12)) * np.sqrt(coh) * bmask
    corr = irfft(G, n=n_fft_c)
    k_max = min(win_c - 2, max(8, int(math.ceil(max_delay_ms * sr / 1000.0))))
    lags_idx = np.concatenate([np.arange(n_fft_c - k_max, n_fft_c), np.arange(0, k_max + 1)])
    sub = corr[lags_idx]
    abs_sub = np.abs(sub)
    pk_i = int(np.argmax(abs_sub))
    pk = float(abs_sub[pk_i])
    med = float(np.median(abs_sub))
    mad = float(np.median(np.abs(abs_sub - med))) + 1e-12
    psr = (pk - med) / mad
    return int(pk_i - k_max), float(psr)


def _check_coherent_lock(
    ref: np.ndarray,
    tgt_time: np.ndarray,
    sr: int,
    f_lo: float,
    f_hi: float,
) -> tuple[bool, float, float]:
    """Verify genuine time-aligned cross-correlation lock (guards uncorrelated/noise pairs against warble)."""
    n = min(ref.size, tgt_time.size)
    win = 2048 if sr <= 24000 else 4096
    n_fft = 2 * win
    hop = win // 2
    hw = np.hanning(win + 1)[:-1]
    freqs = rfftfreq(n_fft, 1.0 / sr)
    bmask = _cosine_band_mask(freqs, f_lo, min(f_hi, sr * 0.44))
    band_sel = bmask > 0.5
    n_frames = 1 if n < win else (1 + (n - win) // hop)

    Sxy = np.zeros(freqs.size, dtype=np.complex128)
    Sxx = np.zeros(freqs.size, dtype=np.float64)
    Syy = np.zeros(freqs.size, dtype=np.float64)
    n_act = 0
    for f in range(n_frames):
        s = f * hop
        xr = ref[s : s + win]
        yt = tgt_time[s : s + win]
        if xr.size < win:
            xr = np.pad(xr, (0, win - xr.size))
            yt = np.pad(yt, (0, win - yt.size))
        ex = float(np.mean(xr * xr))
        ey = float(np.mean(yt * yt))
        if ex < 1e-12 or ey < 1e-12:
            continue
        Xf = rfft(xr * hw, n=n_fft)
        Yf = rfft(yt * hw, n=n_fft)
        Sxy += np.conj(Xf) * Yf
        Sxx += Xf.real * Xf.real + Xf.imag * Xf.imag
        Syy += Yf.real * Yf.real + Yf.imag * Yf.imag
        n_act += 1
    if n_act == 0:
        return False, 0.0, 0.0

    mag = np.abs(Sxy)
    coh = np.clip((mag * mag) / (Sxx * Syy + 1e-18), 0.0, 1.0)
    mean_coh = float(np.mean(coh[band_sel])) if np.any(band_sel) else 0.0
    med_mag = float(np.median(mag[band_sel])) + 1e-12 if np.any(band_sel) else 1e-12
    G = (Sxy / (mag + 0.15 * med_mag + 1e-12)) * np.sqrt(coh) * bmask
    corr = irfft(G, n=n_fft)
    k_max = min(win - 2, max(16, int(round(0.025 * sr))))
    lags_idx = np.concatenate([np.arange(n_fft - k_max, n_fft), np.arange(0, k_max + 1)])
    sub = corr[lags_idx]
    abs_sub = np.abs(sub)
    med = float(np.median(abs_sub))
    mad = float(np.median(np.abs(abs_sub - med))) + 1e-12
    r0 = min(k_max, max(2, int(round(0.0025 * sr))))
    pk0 = float(np.max(abs_sub[k_max - r0 : k_max + r0 + 1]))
    psr0 = (pk0 - med) / mad
    coh_floor = max(0.08, 1.5 / float(max(n_act, 1)))
    locked = not (psr0 < 12.0 or mean_coh < 0.04 or (psr0 < 22.0 and mean_coh < coh_floor))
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
    upsample_lag: int = 2,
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

    Sxy = _smooth_welch_3(np.conj(X) * Y)
    Sxx = _smooth_welch_3((X.real * X.real + X.imag * X.imag))
    Syy = _smooth_welch_3((Y.real * Y.real + Y.imag * Y.imag))

    mag_xy = np.abs(Sxy)
    coh = np.clip((mag_xy * mag_xy) / (Sxx * Syy + 1e-18), 0.0, 1.0)
    # Regularized PHAT denominator avoids blowing up quiet/noise bins
    med_mag = np.median(mag_xy[:, bmask > 0.5], axis=1, keepdims=True) + 1e-12
    denom = mag_xy + 0.15 * med_mag + 1e-12
    G = (Sxy / denom) * np.sqrt(coh) * bmask[None, :]

    # Zero-pad spectrum by upsample_lag for higher lag resolution before parabolic sub-sample fit
    n_lag_fft = n_fft * upsample_lag
    G_pad = np.zeros((n_frames, n_lag_fft // 2 + 1), dtype=np.complex128)
    G_pad[:, :n_bins] = G
    corr_full = irfft(G_pad, n=n_lag_fft, axis=1) * float(upsample_lag)

    sr_lag = sr * upsample_lag
    k_max = min(n_lag_fft // 2 - 2, max(8, int(math.ceil(max_delay_ms * sr_lag / 1000.0))))
    # Slice lags [-k_max, ..., +k_max]
    lags_idx = np.concatenate([np.arange(n_lag_fft - k_max, n_lag_fft), np.arange(0, k_max + 1)])
    C = corr_full[:, lags_idx]  # (T, 2*k_max+1)
    lag_s = np.arange(-k_max, k_max + 1, dtype=np.float64) / float(sr_lag)

    # Frame energy, close-mic dominance (crosstalk guard), & peak sharpness (PSR) confidence gating
    band_sel = bmask > 0.5
    e_ref_db = 10.0 * np.log10(np.sum(Sxx[:, band_sel], axis=1) + 1e-18)
    e_tgt_db = 10.0 * np.log10(np.sum(Syy[:, band_sel], axis=1) + 1e-18)
    p95_ref = float(np.percentile(e_ref_db, 95))
    p95_tgt = float(np.percentile(e_tgt_db, 95))
    act_ref = np.clip((e_ref_db - (p95_ref - 24.0)) / 10.0, 0.0, 1.0)
    act_tgt = np.clip((e_tgt_db - (p95_tgt - 24.0)) / 10.0, 0.0, 1.0)
    # Reject off-mic crosstalk frames where ref suddenly drops >10 dB below tgt relative to active median ratio
    strong_both = (e_ref_db >= p95_ref - 14.0) & (e_tgt_db >= p95_tgt - 18.0)
    ratio_db = e_ref_db - e_tgt_db
    med_ratio = float(np.median(ratio_db[strong_both])) if np.any(strong_both) else float(np.median(ratio_db))
    w_dom = np.clip((ratio_db - (med_ratio - 12.0)) / 6.0, 0.0, 1.0)
    act = act_ref * act_tgt * w_dom

    abs_c = np.abs(C)
    pk = np.max(abs_c, axis=1)
    med = np.median(abs_c, axis=1)
    mad = np.median(np.abs(abs_c - med[:, None]), axis=1) + 1e-12
    psr = (pk - med) / mad
    w_psr = np.clip((psr - 3.0) / 8.0, 0.0, 1.0)
    w = act * w_psr

    times_s = (np.arange(n_frames, dtype=np.float64) * hop + 0.5 * n_fft) / float(sr)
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
    """Solve globally optimal continuous lag path for both polarities (+1, -1) and pick winning polarity."""
    n_frames, n_lags = C.shape
    dt_lag_ms = float(lag_s[1] - lag_s[0]) * 1000.0
    r_step = max(3, min(n_lags // 4, int(math.ceil(max_vel_ms_s * 1.8 * hop_s / max(dt_lag_ms, 1e-6)))))

    # Quadratic velocity penalty per step dk in [-r_step, +r_step]
    dks = np.arange(-r_step, r_step + 1, dtype=np.int64)
    vel_ms_s = (dks * dt_lag_ms) / max(hop_s, 1e-6)
    step_pen = lam_vel * ((vel_ms_s / v_ref_ms_s) ** 2)

    frame_scale = np.max(np.abs(C), axis=1, keepdims=True) + 1e-12
    best_pol = 1
    best_total = -1e18
    best_path_idx = np.zeros(n_frames, dtype=np.int64)

    for pol in (1, -1):
        score_mat = (pol * C / frame_scale) * w[:, None]
        dp_prev = score_mat[0].copy()
        backptr = np.zeros((n_frames, n_lags), dtype=np.int16)

        for t in range(1, n_frames):
            best_prev = np.full(n_lags, -1e18, dtype=np.float64)
            best_shift = np.zeros(n_lags, dtype=np.int16)
            for idx_dk, dk in enumerate(dks):
                pen = step_pen[idx_dk]
                if dk == 0:
                    cand = dp_prev - pen
                    better = cand > best_prev
                    best_prev = np.where(better, cand, best_prev)
                    best_shift = np.where(better, 0, best_shift)
                elif dk > 0:
                    # prev index is k - dk -> valid for k >= dk
                    cand = dp_prev[:-dk] - pen
                    sl = best_prev[dk:]
                    better = cand > sl
                    sl[better] = cand[better]
                    best_shift[dk:][better] = dk
                else:
                    # dk < 0: prev index is k - dk = k + |dk| -> valid for k < n_lags - |dk|
                    adk = -dk
                    cand = dp_prev[adk:] - pen
                    sl = best_prev[:-adk]
                    better = cand > sl
                    sl[better] = cand[better]
                    best_shift[:-adk][better] = dk
            dp_prev = score_mat[t] + best_prev
            backptr[t] = best_shift

        end_k = int(np.argmax(dp_prev))
        total_score = float(dp_prev[end_k])
        path = np.empty(n_frames, dtype=np.int64)
        k_cur = end_k
        for t in range(n_frames - 1, -1, -1):
            path[t] = k_cur
            k_cur = int(np.clip(k_cur - int(backptr[t, k_cur]), 0, n_lags - 1))

        if total_score > best_total:
            best_total = total_score
            best_pol = pol
            best_path_idx = path

    # Sub-sample 3-point parabolic refinement along winning polarity surface
    tau_obs = np.empty(n_frames, dtype=np.float64)
    w_obs = np.empty(n_frames, dtype=np.float64)
    dt_lag_s = float(lag_s[1] - lag_s[0])
    C_pol = best_pol * C
    for t in range(n_frames):
        k = int(best_path_idx[t])
        val = float(C_pol[t, k])
        frac = 0.0
        if 0 < k < n_lags - 1:
            cm = float(C_pol[t, k - 1])
            cp = float(C_pol[t, k + 1])
            denom = cm - 2.0 * val + cp
            if denom < -1e-12:
                frac = float(np.clip(0.5 * (cm - cp) / denom, -0.5, 0.5))
        tau_obs[t] = lag_s[k] + frac * dt_lag_s
        norm_val = max(0.0, val / float(frame_scale[t, 0]))
        w_obs[t] = float(w[t]) * (norm_val ** 2)

    return tau_obs, best_pol, best_total / max(float(np.sum(w)), 1e-6), w_obs


def _smooth_complex_log_freq(z: np.ndarray, freqs: np.ndarray, rel_bw: float = 0.14, min_hz: float = 45.0) -> np.ndarray:
    """Two-scale frequency-proportional Gaussian smoother on complex phasor z(f)."""
    n_bins = freqs.size
    df = float(freqs[1] - freqs[0]) if n_bins > 1 else 1.0
    out_re = np.empty(n_bins, dtype=np.float64)
    out_im = np.empty(n_bins, dtype=np.float64)
    zr = z.real
    zi = z.imag
    for k in range(n_bins):
        sig_hz = max(min_hz, rel_bw * float(freqs[k]))
        sig_b = max(1.0, sig_hz / df)
        rad = min(n_bins - 1, int(math.ceil(2.6 * sig_b)))
        lo = max(0, k - rad)
        hi = min(n_bins, k + rad + 1)
        idx = np.arange(lo, hi, dtype=np.float64)
        gw = np.exp(-0.5 * ((idx - k) / sig_b) ** 2)
        gw /= np.sum(gw) + 1e-18
        out_re[k] = float(np.dot(gw, zr[lo:hi]))
        out_im[k] = float(np.dot(gw, zi[lo:hi]))
    return out_re + 1j * out_im


def estimate_allpass_phase_fir(
    ref: np.ndarray,
    tgt_time_aligned: np.ndarray,
    sr: int,
    f_lo: float = 55.0,
    f_hi: float = 7500.0,
    strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate compact zero-latency unit-magnitude allpass FIR cancelling frequency-dependent phase skew."""
    n_fft = 2048 if sr <= 24000 else 4096
    hop = n_fft // 4
    X = _stft_frames(ref, n_fft, hop)
    Y = _stft_frames(tgt_time_aligned, n_fft, hop)
    freqs = rfftfreq(n_fft, 1.0 / sr)

    # Gate to active frames in both channels so room noise never corrupts phase estimate
    px = np.sum(X.real * X.real + X.imag * X.imag, axis=1)
    py = np.sum(Y.real * Y.real + Y.imag * Y.imag, axis=1)
    ex_db = 10.0 * np.log10(px + 1e-18)
    ey_db = 10.0 * np.log10(py + 1e-18)
    act = (ex_db >= np.percentile(ex_db, 95) - 24.0) & (ey_db >= np.percentile(ey_db, 95) - 24.0)
    if np.sum(act) < 3:
        act = np.ones(X.shape[0], dtype=bool)

    Sxy = np.mean(np.conj(X[act]) * Y[act], axis=0)
    Sxx = np.mean(X[act].real ** 2 + X[act].imag ** 2, axis=0)
    Syy = np.mean(Y[act].real ** 2 + Y[act].imag ** 2, axis=0)

    mag_xy = np.abs(Sxy)
    coh = np.clip((mag_xy * mag_xy) / (Sxx * Syy + 1e-18), 0.0, 1.0)
    bmask = _cosine_band_mask(freqs, f_lo, min(f_hi, sr * 0.44))
    w_coh = (np.clip((coh - 0.12) / 0.35, 0.0, 1.0) ** 1.2) * bmask * float(np.clip(strength, 0.0, 1.0))

    # conj(Sxy) rotates Y onto X (since Sxy = E[X* Y] has angle +phi_Y - phi_X)
    u = np.conj(Sxy) / (mag_xy + 1e-18)
    z_blend = w_coh * u + (1.0 - w_coh) * (1.0 + 0.0j)
    z_smooth = _smooth_complex_log_freq(z_blend, freqs, rel_bw=0.14, min_hz=40.0)
    H = z_smooth / np.maximum(np.abs(z_smooth), 1e-12)
    H[0] = 1.0 + 0.0j
    H[-1] = 1.0 + 0.0j

    # Flat-top Tukey windowed allpass FIR preserves full ~10 ms group delay of 4th-order HPFs with <0.1 dB ripple
    h_full = np.fft.fftshift(irfft(H, n=n_fft))
    n_taps = 1025 if sr <= 24000 else 2049
    mid = n_fft // 2
    half = n_taps // 2
    h_crop = h_full[mid - half : mid + half + 1].copy()
    win = tukey(n_taps, alpha=0.25)
    h_fir = h_crop * win
    h_fir /= math.sqrt(float(np.sum(h_fir * h_fir)) + 1e-18)

    phase_corr_deg = np.degrees(np.angle(H))
    return h_fir, freqs, phase_corr_deg, coh


def _exp_zero_phase_smooth(arr: np.ndarray, tau_frames: float) -> np.ndarray:
    """O(T) forward-backward zero-phase exponential smoother along axis 0 (exact parity across Py/TS/C++)."""
    n_f = arr.shape[0]
    if n_f <= 1 or tau_frames <= 0.25:
        return arr.copy()
    a = math.exp(-1.0 / tau_frames)
    b = 1.0 - a
    fwd = np.empty_like(arr)
    fwd[0] = arr[0]
    for t in range(1, n_f):
        fwd[t] = a * fwd[t - 1] + b * arr[t]
    out = np.empty_like(arr)
    out[-1] = fwd[-1]
    for t in range(n_f - 2, -1, -1):
        out[t] = a * out[t + 1] + b * fwd[t]
    return out


def _log_freq_smooth_matrix_banded(
    z_re: np.ndarray,
    z_im: np.ndarray,
    freqs: np.ndarray,
    k_max: int,
    rel_bw: float = 0.14,
    min_hz: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast banded log-frequency smoother over active bins [0..k_max] via 36 log-spaced control knots."""
    n_frames, n_bins = z_re.shape
    out_r = np.ones((n_frames, n_bins), dtype=np.float64)
    out_i = np.zeros((n_frames, n_bins), dtype=np.float64)
    k_lim = min(n_bins, k_max + 1)
    if k_lim <= 2:
        return out_r, out_i

    df = float(freqs[1] - freqs[0]) if n_bins > 1 else 1.0
    f_top = max(200.0, float(freqs[k_lim - 1]))
    # 36 log-spaced knots span 30 Hz..f_top smoothly (<1/6-octave spacing) -> 15x faster than per-bin matmul!
    knots_hz = np.geomspace(max(30.0, df), f_top, 36, dtype=np.float64)
    knots_b = knots_hz / df
    n_k = knots_hz.size

    kr = np.empty((n_frames, n_k), dtype=np.float64)
    ki = np.empty((n_frames, n_k), dtype=np.float64)
    for m in range(n_k):
        fk = float(knots_hz[m])
        kb = float(knots_b[m])
        sig_b = max(1.0, max(min_hz, rel_bw * fk) / df)
        rad = min(k_lim - 1, int(math.ceil(2.3 * sig_b)))
        lo = max(0, int(round(kb)) - rad)
        hi = min(k_lim, int(round(kb)) + rad + 1)
        idx = np.arange(lo, hi, dtype=np.float64)
        gw = np.exp(-0.5 * ((idx - kb) / sig_b) ** 2)
        gw /= np.sum(gw) + 1e-18
        kr[:, m] = z_re[:, lo:hi] @ gw
        ki[:, m] = z_im[:, lo:hi] @ gw

    # Linearly interpolate complex phasor from log knots back to active linear bins [0..k_lim-1]
    log_knots = np.log2(knots_hz)
    log_f = np.log2(np.maximum(freqs[:k_lim], knots_hz[0]))
    for k in range(k_lim):
        lf = float(log_f[k])
        if lf <= log_knots[0]:
            out_r[:, k] = kr[:, 0]
            out_i[:, k] = ki[:, 0]
        elif lf >= log_knots[-1]:
            out_r[:, k] = kr[:, -1]
            out_i[:, k] = ki[:, -1]
        else:
            j = int(np.searchsorted(log_knots, lf)) - 1
            j = max(0, min(n_k - 2, j))
            t = (lf - float(log_knots[j])) / max(float(log_knots[j + 1] - log_knots[j]), 1e-12)
            out_r[:, k] = (1.0 - t) * kr[:, j] + t * kr[:, j + 1]
            out_i[:, k] = (1.0 - t) * ki[:, j] + t * ki[:, j + 1]
    return out_r, out_i


def apply_dynamic_allpass_phase(
    ref: np.ndarray,
    tgt_time_aligned: np.ndarray,
    sr: int,
    f_lo: float = 55.0,
    f_hi: float = 7500.0,
    strength: float = 1.0,
    sigma_s: float = 0.28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """True time-varying unit-magnitude spectral allpass phase tracking Delta phi(t, f).

    Tracks head turns, moving wall reflections, and changing boom angles smoothly across time while
    strictly maintaining |H(t, f)| == 1.0 (zero EQ coloration / solo timbre invariance) and shrinking
    cleanly toward the global allpass prior in low-coherence frames/pauses.
    """
    n = min(ref.size, tgt_time_aligned.size)
    r = _sanitize_audio(ref)[:n]
    y = _sanitize_audio(tgt_time_aligned)[:n]

    # Global anchor FIR & diagnostics (also exported as DAW IR & fallback prior)
    h_glob_fir, freqs_glob, phase_glob_deg, coh_glob = estimate_allpass_phase_fir(
        r, y, sr, f_lo=f_lo, f_hi=f_hi, strength=strength
    )
    if strength <= 1e-4 or n < int(0.15 * sr):
        return y.copy(), h_glob_fir, freqs_glob, phase_glob_deg, coh_glob, 0.0

    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    win = np.sqrt(np.hanning(n_fft + 1)[:-1])
    freqs = rfftfreq(n_fft, 1.0 / sr)
    n_bins = freqs.size

    # Pad both ends by n_fft for exact 75% sqrt-Hann COLA reconstruction with zero edge clicks
    rp = np.pad(r, (n_fft, n_fft), mode="constant")
    yp = np.pad(y, (n_fft, n_fft), mode="constant")
    n_frames = 1 + (yp.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    X = rfft(rp[idx] * win[None, :], n=n_fft, axis=1)
    Y = rfft(yp[idx] * win[None, :], n=n_fft, axis=1)

    px = np.sum(X.real * X.real + X.imag * X.imag, axis=1)
    py = np.sum(Y.real * Y.real + Y.imag * Y.imag, axis=1)
    ex_db = 10.0 * np.log10(px + 1e-18)
    ey_db = 10.0 * np.log10(py + 1e-18)
    act_w = np.clip((ex_db - (float(np.percentile(ex_db, 95)) - 24.0)) / 8.0, 0.0, 1.0) * np.clip(
        (ey_db - (float(np.percentile(ey_db, 95)) - 24.0)) / 8.0, 0.0, 1.0
    )
    if float(np.sum(act_w)) < 2.0:
        act_w = np.ones(n_frames, dtype=np.float64)

    f_hi_cl = min(f_hi, sr * 0.44)
    bmask = _cosine_band_mask(freqs, f_lo, f_hi_cl)
    nz_b = np.flatnonzero(bmask > 1e-6)
    k_max = int(nz_b[-1]) + 2 if nz_b.size > 0 else n_bins - 1
    k_max = min(n_bins - 1, k_max)
    k_lim = k_max + 1

    # Slice only active frequency band [0..k_lim] (cuts 48 kHz compute by ~3x!)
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

    # Fast O(T) forward-backward zero-phase exponential temporal smoothing (tau ~ 0.72 * sigma_s matches Gaussian variance!)
    hop_s = hop / float(sr)
    tau_f = max(1.5, (0.72 * sigma_s) / max(hop_s, 1e-6))
    Sxy_lr = _exp_zero_phase_smooth(Sxy_inst.real, tau_f)
    Sxy_li = _exp_zero_phase_smooth(Sxy_inst.imag, tau_f)
    Sxx_loc = _exp_zero_phase_smooth(Sxx_inst, tau_f)
    Syy_loc = _exp_zero_phase_smooth(Syy_inst, tau_f)
    act_loc = _exp_zero_phase_smooth(w_col, tau_f)[:, 0]

    mag_loc = np.hypot(Sxy_lr, Sxy_li)
    coh_loc = np.clip((mag_loc * mag_loc) / (Sxx_loc * Syy_loc + 1e-18), 0.0, 1.0)
    w_act_loc = np.clip(act_loc / 0.25, 0.0, 1.0)[:, None]
    w_loc = (np.clip((coh_loc - 0.14) / 0.32, 0.0, 1.0) ** 1.15) * w_act_loc * bm_b[None, :] * str_cl

    inv_mag = 1.0 / (mag_loc + 1e-18)
    # conj(Sxy_loc) / mag_loc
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

    # Measure RMS dynamic phase drift relative to global allpass across active coherent bins (deg)
    # rel = H_tf * conj(H_glob)
    rel_r = ht_r * H_glob.real[None, :] + ht_i * H_glob.imag[None, :]
    rel_i = ht_i * H_glob.real[None, :] - ht_r * H_glob.imag[None, :]
    rel_ang = np.degrees(np.arctan2(rel_i, rel_r))
    sel_drift = (w_loc > 0.25) & (bm_b[None, :] > 0.5)
    drift_deg = float(math.sqrt(float(np.mean(rel_ang[sel_drift] ** 2)))) if np.any(sel_drift) else 0.0

    # Apply unit-magnitude time-varying allpass phase on [0..k_lim] (bins >= k_lim remain untouched!)
    Y_rot = Y.copy()
    Y_rot[:, :k_lim] = Yb * (ht_r + 1j * ht_i)
    frames_out = irfft(Y_rot, n=n_fft, axis=1) * win[None, :]
    out_pad = np.zeros(yp.size, dtype=np.float64)
    w_acc = np.zeros(yp.size, dtype=np.float64)
    w2 = win * win
    for f in range(n_frames):
        s = f * hop
        out_pad[s : s + n_fft] += frames_out[f]
        w_acc[s : s + n_fft] += w2
    out = out_pad[n_fft : n_fft + n] / np.maximum(w_acc[n_fft : n_fft + n], 1e-12)
    return out, h_glob_fir, freqs_glob, phase_glob_deg, coh_glob, drift_deg


def compute_coherence_metrics(ref: np.ndarray, tgt: np.ndarray, sr: int, f_lo: float = 150.0, f_hi: float = 4500.0) -> dict[str, float]:
    """Measure wideband coherent summation gain (dB), band-weighted cosine phase alignment, and comb-notch depth."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    t = np.asarray(tgt, dtype=np.float64).ravel()
    n = min(r.size, t.size)
    r = r[:n]
    t = t[:n]

    # RMS-normalize both tracks to equal level before summation (pure phase/coherence oracle!)
    r_rms = math.sqrt(float(np.mean(r * r)) + 1e-18)
    t_rms = math.sqrt(float(np.mean(t * t)) + 1e-18)
    rn = r / r_rms
    tn = t / t_rms
    s = rn + tn

    # Coherent sum gain: 10 log10(E[rn+tn] / (E[rn] + E[tn])) -> 0 dB orthogonal, +3.01 dB perfectly in-phase!
    e_sum = float(np.mean(s * s))
    e_incoh = float(np.mean(rn * rn) + np.mean(tn * tn))
    sum_gain_db = 10.0 * math.log10((e_sum + 1e-18) / (e_incoh + 1e-18))

    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    X = _stft_frames(rn, n_fft, hop)
    Y = _stft_frames(tn, n_fft, hop)
    S = X + Y
    freqs = rfftfreq(n_fft, 1.0 / sr)
    bsel = (freqs >= f_lo) & (freqs <= min(f_hi, sr * 0.45))

    px = np.sum(X.real ** 2 + X.imag ** 2, axis=1)
    py = np.sum(Y.real ** 2 + Y.imag ** 2, axis=1)
    ex_db = 10.0 * np.log10(px + 1e-18)
    ey_db = 10.0 * np.log10(py + 1e-18)
    act = (ex_db >= np.percentile(ex_db, 95) - 22.0) & (ey_db >= np.percentile(ey_db, 95) - 22.0)
    if np.sum(act) < 2:
        act = np.ones(X.shape[0], dtype=bool)

    Sxy = np.mean(np.conj(X[act]) * Y[act], axis=0)
    Sxx = np.mean(X[act].real ** 2 + X[act].imag ** 2, axis=0)
    Syy = np.mean(Y[act].real ** 2 + Y[act].imag ** 2, axis=0)
    Sss = np.mean(S[act].real ** 2 + S[act].imag ** 2, axis=0)

    # Energy-weighted real cross-correlation cos(Delta phi) across coherent band
    w_band = np.sqrt(Sxx[bsel] * Syy[bsel]) + 1e-18
    phase_cos = float(np.sum(Sxy[bsel].real) / np.sum(w_band))

    # Band-limited coherent summation gain inside [f_lo, f_hi]
    band_sum_gain_db = 10.0 * math.log10(
        (float(np.sum(Sss[bsel])) + 1e-18) / (float(np.sum(Sxx[bsel] + Syy[bsel])) + 1e-18)
    )

    # Comb-filter spectral notch depth: 10th-percentile deficit of log(S_sum / (S_x + S_y)) in dB
    ratio_db = 10.0 * np.log10((Sss[bsel] + 1e-18) / (Sxx[bsel] + Syy[bsel] + 1e-18))
    # Deficit below ideal coherent +3.01 dB (measured at worst 10% comb notches)
    comb_notch_db = float(max(0.0, 3.0103 - float(np.percentile(ratio_db, 10))))

    # High-frequency (2..12 kHz) summation gain (critical for stereo azimuth!)
    hf_sel = (freqs >= 2000.0) & (freqs <= min(12000.0, sr * 0.45))
    hf_gain_db = (
        10.0 * math.log10((float(np.sum(Sss[hf_sel])) + 1e-18) / (float(np.sum(Sxx[hf_sel] + Syy[hf_sel])) + 1e-18))
        if np.any(hf_sel)
        else band_sum_gain_db
    )

    return {
        "sum_gain_db": round(sum_gain_db, 3),
        "band_sum_gain_db": round(band_sum_gain_db, 3),
        "phase_cos": round(phase_cos, 4),
        "comb_notch_db": round(comb_notch_db, 3),
        "hf_sum_gain_db": round(hf_gain_db, 3),
    }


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
    if sr_work != sr:
        g = math.gcd(sr, sr_work)
        ref_w = resample_poly(ref, sr_work // g, sr // g)
        tgt_w = resample_poly(tgt, sr_work // g, sr // g)
    else:
        ref_w, tgt_w = ref, tgt

    coarse_shift_s = 0.0
    fine_max_d = max_delay_ms
    if max_delay_ms > 15.0:
        k_c, psr_c = _estimate_coarse_lag_samples(ref_w, tgt_w, sr_work, max_delay_ms, f_lo, f_hi)
        if psr_c >= 5.5:
            if abs(k_c) * 1000.0 / float(sr_work) > 10.0:
                tgt_w = _shift_integer_samples(tgt_w, k_c)
                coarse_shift_s = k_c / float(sr_work)
            fine_max_d = min(max_delay_ms, 25.0)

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
    val = float(pol * c_global[k])
    frac = 0.0
    if 0 < k < c_global.size - 1:
        cm = float(pol * c_global[k - 1])
        cp = float(pol * c_global[k + 1])
        denom = cm - 2.0 * val + cp
        if denom < -1e-12:
            frac = float(np.clip(0.5 * (cm - cp) / denom, -0.5, 0.5))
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
        win_ms, hop_ms = 85.0, 21.0
        max_vel = 1.5
        v_ref = 2.0
        lam_vel = 0.25
        lam2 = 45.0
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

    metrics_before = compute_coherence_metrics(ref, tgt, sr, f_lo=f_lo, f_hi=f_hi)

    if sr_work != sr:
        g = math.gcd(sr, sr_work)
        ref_w = resample_poly(ref, sr_work // g, sr // g)
        tgt_w = resample_poly(tgt, sr_work // g, sr // g)
    else:
        ref_w, tgt_w = ref, tgt

    # Stage 1b: Coarse-to-fine linear-padded pre-centering for large lags (>10 ms, e.g. wireless headsets / ICSI)
    tgt_w_orig = tgt_w
    coarse_shift_s = 0.0
    fine_max_d = max_d
    if mode != "azimuth" and max_d > 15.0:
        k_c, psr_c = _estimate_coarse_lag_samples(
            ref_w, tgt_w_orig, sr_work, max_d, f_lo, f_hi, external_weights=external_weights
        )
        if psr_c >= 5.5:
            if abs(k_c) * 1000.0 / float(sr_work) > 10.0:
                tgt_w = _shift_integer_samples(tgt_w_orig, k_c)
                coarse_shift_s = k_c / float(sr_work)
            fine_max_d = min(max_d, 25.0)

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
    )
    if external_weights is not None:
        ew = np.asarray(external_weights, dtype=np.float64).ravel()
        if ew.size == w.size:
            w = w * np.clip(ew, 0.0, 1.0)
        elif ew.size > 1:
            ew_t = np.linspace(times_s[0], times_s[-1], ew.size, dtype=np.float64)
            w = w * np.clip(np.interp(times_s, ew_t, ew), 0.0, 1.0)

    if mode == "static":
        w_use = w if float(np.sum(w)) >= 1e-6 else np.ones_like(w)
        c_glob = np.sum(C * w_use[:, None], axis=0) / np.sum(w_use)
        if float(np.max(np.abs(c_glob))) < 1e-12:
            pol = 1
            tau_const = 0.0
        else:
            k = int(np.argmax(np.abs(c_glob)))
            pol = 1 if c_glob[k] >= 0.0 else -1
            val = float(pol * c_glob[k])
            frac = 0.0
            if 0 < k < c_glob.size - 1:
                cm = float(pol * c_glob[k - 1])
                cp = float(pol * c_glob[k + 1])
                denom = cm - 2.0 * val + cp
                if denom < -1e-12:
                    frac = float(np.clip(0.5 * (cm - cp) / denom, -0.5, 0.5))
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

    # Interpolate smooth frame delay trajectory to exact sample grid
    sample_t = np.arange(n, dtype=np.float64) / float(sr)
    tau_per_sample_s = np.interp(sample_t, times_s, tau_smooth_s)
    tgt_time = float(pol) * resample_variable_delay(tgt, tau_per_sample_s * float(sr))

    # Stage 3b: Coherent-lock identity guard (prevents warble / random polarity flips on uncorrelated signals)
    if external_weights is None:
        if sr_work == sr:
            lock_tgt = tgt_time
        else:
            lock_tgt = float(pol) * resample_variable_delay(
                tgt_w_orig,
                np.interp(np.arange(ref_w.size, dtype=np.float64) / float(sr_work), times_s, tau_smooth_s) * float(sr_work),
            )
        locked, _, _ = _check_coherent_lock(ref_w, lock_tgt, sr_work, f_lo, f_hi)
    else:
        locked = True

    # Stage 4: Unit-magnitude coherence-weighted allpass spectral phase alignment (time-varying in dynamic mode!)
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

    # Blended coherent sum preview
    b = float(np.clip(blend_target, 0.0, 1.0))
    aligned_sum = (1.0 - b) * ref + b * aligned_target
    pk = float(np.max(np.abs(aligned_sum)))
    if pk > 0.98:
        aligned_sum = aligned_sum * (0.98 / pk)

    metrics_after = compute_coherence_metrics(ref, aligned_target, sr, f_lo=f_lo, f_hi=f_hi)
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
    """Compute per-frame speaker dominance weights D_i(t) in [0, 1] rejecting inter-actor bleed."""
    n_lavs = len(lavs)
    sr_work = 16000 if sr > 20000 else sr
    lavs_w: list[np.ndarray] = []
    for lv in lavs:
        x = _sanitize_audio(lv)
        if sr_work != sr:
            g = math.gcd(sr, sr_work)
            x = resample_poly(x, sr_work // g, sr // g)
        lavs_w.append(x)
    n_min = min(x.size for x in lavs_w)
    lavs_w = [x[:n_min] for x in lavs_w]

    n_fft = 1 << int(round(math.log2(max(256, round(win_ms * sr_work / 1000.0)))))
    hop = max(64, int(round(hop_ms * sr_work / 1000.0)))
    freqs = rfftfreq(n_fft, 1.0 / sr_work)
    bsel = (freqs >= f_lo) & (freqs <= min(f_hi, sr_work * 0.44))

    rel_db_list = []
    for x in lavs_w:
        X = _stft_frames(x, n_fft, hop)
        P = _smooth_welch_3(X.real * X.real + X.imag * X.imag)
        e_db = 10.0 * np.log10(np.sum(P[:, bsel], axis=1) + 1e-18)
        p95 = float(np.percentile(e_db, 95))
        rel_db_list.append(e_db - p95)

    rel_mat = np.stack(rel_db_list, axis=0)  # (N_lavs, T)
    n_frames = rel_mat.shape[1]
    times_s = (np.arange(n_frames, dtype=np.float64) * hop + 0.5 * n_fft) / float(sr_work)

    masks: list[np.ndarray] = []
    for i in range(n_lavs):
        if n_lavs == 1:
            masks.append(np.ones(n_frames, dtype=np.float64))
            continue
        other = np.max(np.delete(rel_mat, i, axis=0), axis=0)
        margin_db = rel_mat[i] - other
        # Dominant (+6 dB over other lavs) -> 1.0; equal overlap (0 dB) -> 0.33; bleed (<= -3 dB) -> 0.0
        w_dom = np.clip((margin_db + 3.0) / 9.0, 0.0, 1.0)
        # Also mute quiet silent frames where lav_i is >26 dB below its own peak
        w_act = np.clip((rel_mat[i] + 26.0) / 8.0, 0.0, 1.0)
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
