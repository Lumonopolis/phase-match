#include "phase_match_dsp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>

namespace phase_match {

namespace {

double bessel_i0(double x) {
    double half_x = 0.5 * x;
    double sq = half_x * half_x;
    double sum = 1.0;
    double term = 1.0;
    for (int k = 1; k <= 24; ++k) {
        term *= sq / static_cast<double>(k * k);
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

std::vector<double> build_kaiser_sinc_table(size_t n_phases, size_t half_w, double beta) {
    const size_t taps = 2 * half_w;
    const size_t rows = n_phases + 1;
    std::vector<double> tbl(rows * taps, 0.0);
    const double inv_i0 = 1.0 / bessel_i0(beta);
    for (size_t p = 0; p < rows; ++p) {
        double frac = static_cast<double>(p) / static_cast<double>(n_phases);
        double sum = 0.0;
        for (size_t j = 0; j < taps; ++j) {
            double off = -static_cast<double>(half_w) + 1.0 + static_cast<double>(j);
            double d = off - frac;
            double sinc = (std::abs(d) < 1e-12) ? 1.0 : std::sin(kPi * d) / (kPi * d);
            double u = d / static_cast<double>(half_w);
            double win = (std::abs(u) < 1.0)
                             ? bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - u * u))) * inv_i0
                             : 0.0;
            double v = sinc * win;
            tbl[p * taps + j] = v;
            sum += v;
        }
        double inv_s = 1.0 / std::max(sum, 1e-12);
        for (size_t j = 0; j < taps; ++j) tbl[p * taps + j] *= inv_s;
    }
    return tbl;
}

double percentile_vec(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (q / 100.0) * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(v.size() - 1, lo + 1);
    double f = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - f) + v[hi] * f;
}

double median_copy(const double* data, size_t n, std::vector<double>& scratch) {
    if (n == 0) return 0.0;
    scratch.assign(data, data + n);
    size_t mid = n / 2;
    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(mid), scratch.end());
    double v = scratch[mid];
    if ((n & 1u) == 0u) {
        double lo = *std::max_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(mid));
        return 0.5 * (lo + v);
    }
    return v;
}

std::vector<double> make_hann(size_t n) {
    std::vector<double> w(n);
    double f = kTwoPi / static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) w[i] = 0.5 - 0.5 * std::cos(f * static_cast<double>(i));
    return w;
}

std::vector<double> make_tukey(size_t n, double alpha = 0.25) {
    std::vector<double> w(n, 1.0);
    if (n <= 1) return w;
    double edge = 0.5 * alpha * static_cast<double>(n - 1);
    for (size_t i = 0; i < n; ++i) {
        double di = static_cast<double>(i);
        if (di < edge) {
            w[i] = 0.5 * (1.0 - std::cos(kPi * di / edge));
        } else if (di > static_cast<double>(n - 1) - edge) {
            w[i] = 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(n - 1) - di) / edge));
        }
    }
    return w;
}

std::vector<double> make_cosine_band_mask(const std::vector<double>& freqs, double f_lo, double f_hi) {
    std::vector<double> mask(freqs.size(), 0.0);
    if (freqs.empty()) return mask;
    double lo_edge = std::max(20.0, f_lo * 0.7);
    double hi_edge = std::min(freqs.back(), f_hi * 1.18);
    for (size_t i = 0; i < freqs.size(); ++i) {
        double f = freqs[i];
        if (f >= f_lo && f <= f_hi) {
            mask[i] = 1.0;
        } else if (f > lo_edge && f < f_lo) {
            mask[i] = 0.5 * (1.0 - std::cos(kPi * (f - lo_edge) / std::max(f_lo - lo_edge, 1e-9)));
        } else if (f > f_hi && f < hi_edge) {
            mask[i] = 0.5 * (1.0 + std::cos(kPi * (f - f_hi) / std::max(hi_edge - f_hi, 1e-9)));
        }
    }
    return mask;
}

std::vector<double> make_rfft_freqs(size_t n_fft, int sr) {
    size_t bins = n_fft / 2 + 1;
    std::vector<double> freqs(bins);
    double sc = static_cast<double>(sr) / static_cast<double>(n_fft);
    for (size_t k = 0; k < bins; ++k) freqs[k] = static_cast<double>(k) * sc;
    return freqs;
}

struct StftMatrix {
    std::vector<double> re;
    std::vector<double> im;
    size_t n_frames = 0;
    size_t n_bins = 0;
};

StftMatrix compute_stft(const std::vector<double>& x_in, size_t n_fft, size_t hop,
                        const std::vector<double>* custom_win = nullptr) {
    std::vector<double> padded;
    const double* x_ptr = x_in.data();
    size_t x_len = x_in.size();
    if (x_len < n_fft) {
        padded.assign(n_fft, 0.0);
        std::copy(x_in.begin(), x_in.end(), padded.begin());
        x_ptr = padded.data();
        x_len = n_fft;
    }
    StftMatrix out;
    out.n_frames = 1 + (x_len - n_fft) / hop;
    out.n_bins = n_fft / 2 + 1;
    out.re.assign(out.n_frames * out.n_bins, 0.0);
    out.im.assign(out.n_frames * out.n_bins, 0.0);

    std::vector<double> win = custom_win ? *custom_win : make_hann(n_fft);
    RealFftPlan plan(n_fft);
    std::vector<double> frame(n_fft), z_re(n_fft / 2), z_im(n_fft / 2);

    for (size_t f = 0; f < out.n_frames; ++f) {
        size_t s = f * hop;
        for (size_t i = 0; i < n_fft; ++i) frame[i] = x_ptr[s + i] * win[i];
        plan.rfft(frame.data(), n_fft, &out.re[f * out.n_bins], &out.im[f * out.n_bins],
                  z_re.data(), z_im.data());
    }
    return out;
}

std::vector<double> smooth_welch_3(const std::vector<double>& arr, size_t n_frames, size_t n_bins) {
    if (n_frames < 3) return arr;
    std::vector<double> out(n_frames * n_bins);
    for (size_t f = 0; f < n_frames; ++f) {
        size_t row = f * n_bins;
        size_t prev = (f > 0 ? f - 1 : 0) * n_bins;
        size_t next = (f + 1 < n_frames ? f + 1 : n_frames - 1) * n_bins;
        for (size_t k = 0; k < n_bins; ++k) {
            out[row + k] = 0.2 * arr[prev + k] + 0.6 * arr[row + k] + 0.2 * arr[next + k];
        }
    }
    return out;
}

std::vector<double> exp_zero_phase_smooth(const std::vector<double>& arr, size_t n_frames,
                                          size_t cols, double tau_frames) {
    if (n_frames <= 1 || tau_frames <= 0.25) return arr;
    double a = std::exp(-1.0 / tau_frames);
    double b = 1.0 - a;
    std::vector<double> fwd(n_frames * cols);
    std::copy(arr.begin(), arr.begin() + static_cast<std::ptrdiff_t>(cols), fwd.begin());
    for (size_t t = 1; t < n_frames; ++t) {
        size_t row = t * cols;
        size_t prev = row - cols;
        for (size_t k = 0; k < cols; ++k) fwd[row + k] = a * fwd[prev + k] + b * arr[row + k];
    }
    std::vector<double> out(n_frames * cols);
    size_t last = (n_frames - 1) * cols;
    std::copy(fwd.begin() + static_cast<std::ptrdiff_t>(last), fwd.end(),
              out.begin() + static_cast<std::ptrdiff_t>(last));
    for (size_t t = n_frames - 1; t-- > 0;) {
        size_t row = t * cols;
        size_t next = row + cols;
        for (size_t k = 0; k < cols; ++k) out[row + k] = a * out[next + k] + b * fwd[row + k];
    }
    return out;
}

std::vector<double> decimate_fir(const std::vector<double>& x, int step, int half_k = 8) {
    size_t n = x.size();
    if (step <= 1 || n == 0) return x;
    int klen = 2 * half_k + 1;
    std::vector<double> k(static_cast<size_t>(klen));
    double cutoff = 0.90 / static_cast<double>(step);
    double wsum = 0.0;
    for (int m = -half_k; m <= half_k; ++m) {
        double u = kPi * cutoff * static_cast<double>(m);
        double sinc = (m == 0) ? 1.0 : std::sin(u) / u;
        double win = 0.54 + 0.46 * std::cos(kPi * static_cast<double>(m) / static_cast<double>(half_k + 1));
        double v = sinc * win;
        k[static_cast<size_t>(m + half_k)] = v;
        wsum += v;
    }
    double inv_w = 1.0 / wsum;
    for (double& v : k) v *= inv_w;

    size_t out_len = (n + static_cast<size_t>(step) - 1) / static_cast<size_t>(step);
    std::vector<double> out(out_len, 0.0);
    double k0 = k[static_cast<size_t>(half_k)];
    int last = static_cast<int>(n) - 1;
    for (size_t i = 0; i < out_len; ++i) {
        int c = static_cast<int>(i) * step;
        if (c >= half_k && c + half_k <= last) {
            double acc = k0 * x[static_cast<size_t>(c)];
            for (int j = 1; j <= half_k; ++j) {
                acc += k[static_cast<size_t>(half_k + j)] *
                       (x[static_cast<size_t>(c - j)] + x[static_cast<size_t>(c + j)]);
            }
            out[i] = acc;
        } else {
            int cc = std::min(last, c);
            double acc = k0 * x[static_cast<size_t>(cc)];
            for (int j = 1; j <= half_k; ++j) {
                int iL = std::max(0, std::min(last, c - j));
                int iR = std::max(0, std::min(last, c + j));
                acc += k[static_cast<size_t>(half_k + j)] *
                       (x[static_cast<size_t>(iL)] + x[static_cast<size_t>(iR)]);
            }
            out[i] = acc;
        }
    }
    return out;
}

std::vector<double> downsample_to(const std::vector<double>& x, int sr, int sr_work) {
    if (sr_work == sr) return x;
    if (sr > sr_work && (sr % sr_work) == 0) return decimate_fir(x, sr / sr_work, 8);
    return resample_linear_sinc(x, sr, sr_work);
}

int py_round_int(double x) {
    double fl = std::floor(x);
    double frac = x - fl;
    if (std::abs(frac - 0.5) < 1e-12) {
        int fl_i = static_cast<int>(fl);
        return (fl_i % 2 == 0) ? fl_i : (fl_i + 1);
    }
    return static_cast<int>(std::llround(x));
}

void log_freq_smooth_matrix_banded(const std::vector<double>& zr, const std::vector<double>& zi,
                                   size_t n_frames, size_t n_bins, const std::vector<double>& freqs,
                                   size_t k_max, double rel_bw, double min_hz,
                                   std::vector<double>& out_r, std::vector<double>& out_i) {
    out_r.assign(n_frames * n_bins, 1.0);
    out_i.assign(n_frames * n_bins, 0.0);
    size_t k_lim = std::min(n_bins, k_max + 1);
    if (k_lim <= 2) return;

    double df = (n_bins > 1) ? (freqs[1] - freqs[0]) : 1.0;
    double safe_df = std::max(df, 1e-12);
    double f_start = std::max(30.0, df);
    double f_top = std::max(200.0, static_cast<double>(k_lim - 1) * df);
    constexpr size_t kNK = 36;
    std::array<double, kNK> knots_hz{}, log_knots{};
    double log_s = std::log(f_start);
    double log_span = std::log(f_top) - log_s;
    for (size_t m = 0; m < kNK; ++m) {
        knots_hz[m] = (m == 0) ? f_start
                               : (m == kNK - 1 ? f_top
                                               : std::exp(log_s + (static_cast<double>(m) / (kNK - 1)) * log_span));
        log_knots[m] = std::log2(knots_hz[m]);
    }

    std::array<size_t, kNK> k_lo{}, k_len{};
    std::array<std::vector<double>, kNK> k_weights;
    for (size_t m = 0; m < kNK; ++m) {
        double fk = knots_hz[m];
        double kb = fk / safe_df;
        double sig_b = std::max(1.0, std::max(min_hz, rel_bw * fk) / safe_df);
        double inv2 = -0.5 / (sig_b * sig_b);
        int rad = static_cast<int>(std::min(k_lim - 1, static_cast<size_t>(std::ceil(2.3 * sig_b))));
        int kb_i = py_round_int(kb);
        size_t lo = static_cast<size_t>(std::max(0, kb_i - rad));
        size_t hi = static_cast<size_t>(std::min<int>(static_cast<int>(k_lim), kb_i + rad + 1));
        size_t wlen = hi - lo;
        k_lo[m] = lo;
        k_len[m] = wlen;
        k_weights[m].resize(wlen);
        double ws = 1e-18;
        for (size_t j = lo; j < hi; ++j) {
            double d = static_cast<double>(j) - kb;
            double g = std::exp(d * d * inv2);
            k_weights[m][j - lo] = g;
            ws += g;
        }
        double inv_w = 1.0 / ws;
        for (size_t j = 0; j < wlen; ++j) k_weights[m][j] *= inv_w;
    }

    std::vector<int> idx_j(k_lim, 0);
    std::vector<double> t_val(k_lim, 0.0), omt_val(k_lim, 1.0);
    for (size_t k = 0; k < k_lim; ++k) {
        double lf = std::log2(std::max(static_cast<double>(k) * df, knots_hz[0]));
        if (lf <= log_knots[0]) {
            idx_j[k] = 0; t_val[k] = 0.0; omt_val[k] = 1.0;
        } else if (lf >= log_knots[kNK - 1]) {
            idx_j[k] = static_cast<int>(kNK) - 2; t_val[k] = 1.0; omt_val[k] = 0.0;
        } else {
            auto it = std::lower_bound(log_knots.begin(), log_knots.end(), lf);
            int j = static_cast<int>(it - log_knots.begin()) - 1;
            j = std::max(0, std::min<int>(static_cast<int>(kNK) - 2, j));
            double t = std::max(0.0, std::min(1.0, (lf - log_knots[j]) / std::max(log_knots[j + 1] - log_knots[j], 1e-12)));
            idx_j[k] = j; t_val[k] = t; omt_val[k] = 1.0 - t;
        }
    }

    std::array<double, kNK> kr{}, ki{};
    for (size_t f = 0; f < n_frames; ++f) {
        size_t zrow = f * n_bins;
        for (size_t m = 0; m < kNK; ++m) {
            const double* rr = &zr[zrow + k_lo[m]];
            const double* ri = &zi[zrow + k_lo[m]];
            const double* gw = k_weights[m].data();
            size_t wlen = k_len[m];
            double ar = 0.0, ai = 0.0;
            for (size_t j = 0; j < wlen; ++j) {
                ar += rr[j] * gw[j];
                ai += ri[j] * gw[j];
            }
            kr[m] = ar;
            ki[m] = ai;
        }
        for (size_t k = 0; k < k_lim; ++k) {
            int j = idx_j[k];
            double omt = omt_val[k], t = t_val[k];
            out_r[zrow + k] = omt * kr[j] + t * kr[j + 1];
            out_i[zrow + k] = omt * ki[j] + t * ki[j + 1];
        }
    }
}

void smooth_complex_log_freq(const std::vector<double>& zr, const std::vector<double>& zi,
                             const std::vector<double>& freqs, double rel_bw, double min_hz,
                             std::vector<double>& out_r, std::vector<double>& out_i,
                             size_t k_max = std::numeric_limits<size_t>::max()) {
    size_t n_bins = freqs.size();
    size_t km = std::min(n_bins > 0 ? n_bins - 1 : 0, k_max);
    if (km + 1 <= 2) {
        out_r = zr;
        out_i = zi;
        return;
    }
    log_freq_smooth_matrix_banded(zr, zi, 1, n_bins, freqs, km, rel_bw, min_hz, out_r, out_i);
}

std::vector<double> allpass_fir_from_unit_spectrum(const std::vector<double>& hr,
                                                   const std::vector<double>& hi,
                                                   size_t n_fft, size_t n_taps) {
    RealFftPlan plan(n_fft);
    std::vector<double> z_r(n_fft / 2), z_i(n_fft / 2), h_full(n_fft);
    plan.irfft(hr.data(), hi.data(), h_full.data(), z_r.data(), z_i.data());
    size_t mid = n_fft / 2;
    size_t half = n_taps / 2;
    auto win = make_tukey(n_taps, 0.25);
    std::vector<double> fir(n_taps);
    double e = 1e-18;
    for (size_t i = 0; i < n_taps; ++i) {
        size_t shifted = mid - half + i;
        size_t orig = (shifted < mid) ? (shifted + mid) : (shifted - mid);
        fir[i] = h_full[orig] * win[i];
        e += fir[i] * fir[i];
    }
    double inv_n = 1.0 / std::sqrt(e);
    for (double& v : fir) v *= inv_n;
    return fir;
}

std::vector<double> solve_whittaker_spline(const std::vector<double>& obs,
                                           const std::vector<double>& weights,
                                           double lam2, double lam1 = 0.04) {
    size_t n = obs.size();
    if (n < 4) return obs;
    std::vector<double> d0(n), d1(n, 0.0), d2(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double c1 = (i == 0 || i == n - 1) ? 1.0 : 2.0;
        double c2 = (i == 0 || i == n - 1) ? 1.0 : ((i == 1 || i == n - 2) ? 5.0 : 6.0);
        d0[i] = weights[i] + 1e-9 + lam1 * c1 + lam2 * c2;
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        double c2 = (i == 0 || i == n - 2) ? -2.0 : -4.0;
        d1[i] = -lam1 + lam2 * c2;
    }
    for (size_t i = 0; i + 2 < n; ++i) d2[i] = lam2;

    std::vector<double> D(n), L1(n, 0.0), L2(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double diag = d0[i];
        if (i >= 1) diag -= L1[i - 1] * L1[i - 1] * D[i - 1];
        if (i >= 2) diag -= L2[i - 2] * L2[i - 2] * D[i - 2];
        D[i] = diag;
        if (i + 1 < n) {
            double s1 = d1[i];
            if (i >= 1) s1 -= L2[i - 1] * L1[i - 1] * D[i - 1];
            L1[i] = s1 / diag;
        }
        if (i + 2 < n) L2[i] = d2[i] / diag;
    }

    std::vector<double> y(n), x(n);
    for (size_t i = 0; i < n; ++i) {
        double s = weights[i] * obs[i];
        if (i >= 1) s -= L1[i - 1] * y[i - 1];
        if (i >= 2) s -= L2[i - 2] * y[i - 2];
        y[i] = s;
    }
    for (size_t i = n; i-- > 0;) {
        double s = y[i] / D[i];
        if (i + 1 < n) s -= L1[i] * x[i + 1];
        if (i + 2 < n) s -= L2[i] * x[i + 2];
        x[i] = s;
    }
    return x;
}

struct GccVolume {
    std::vector<double> C;
    size_t n_frames = 0;
    size_t n_lags = 0;
    std::vector<double> lag_s;
    std::vector<double> w;
    std::vector<double> times_s;
    double hop_s = 0.016;
};

std::vector<double> shift_integer_samples(const std::vector<double>& x, int shift) {
    size_t n = x.size();
    if (shift == 0 || n == 0) return x;
    std::vector<double> out(n, 0.0);
    if (shift > 0) {
        size_t s = static_cast<size_t>(shift);
        if (s < n) std::copy(x.begin() + static_cast<std::ptrdiff_t>(s), x.end(), out.begin());
    } else {
        size_t ash = static_cast<size_t>(-shift);
        if (ash < n) std::copy(x.begin(), x.end() - static_cast<std::ptrdiff_t>(ash), out.begin() + static_cast<std::ptrdiff_t>(ash));
    }
    return out;
}

std::pair<int, double> estimate_coarse_lag_samples(
    const std::vector<double>& ref, const std::vector<double>& tgt,
    int sr, double max_delay_ms, double f_lo, double f_hi,
    const std::vector<double>* external_weights = nullptr) {
    size_t n = std::min(ref.size(), tgt.size());
    if (n < 64 || max_delay_ms <= 0.0) return {0, 0.0};
    int dec = (sr >= 16000) ? 2 : 1;
    int sr_c = sr / dec;
    std::vector<double> r_c = (dec > 1) ? decimate_fir(ref, dec, 4) : ref;
    std::vector<double> t_c = (dec > 1) ? decimate_fir(tgt, dec, 4) : tgt;
    size_t nc = std::min(r_c.size(), t_c.size());

    size_t need_win = std::max<size_t>(
        2048,
        static_cast<size_t>(std::ceil(4.0 * max_delay_ms * static_cast<double>(sr_c) / 1000.0)));
    size_t win_c = size_t(1) << static_cast<size_t>(std::ceil(std::log2(static_cast<double>(std::max<size_t>(256, need_win)))));
    win_c = std::min<size_t>(win_c, 8192);
    size_t n_fft_c = 2 * win_c;
    size_t hop_c = win_c;
    size_t nb = n_fft_c / 2 + 1;
    auto hw = make_hann(win_c);
    auto freqs = make_rfft_freqs(n_fft_c, sr_c);
    auto bmask = make_cosine_band_mask(freqs, f_lo, std::min(f_hi, sr_c * 0.44));
    std::vector<size_t> band_bins;
    for (size_t k = 0; k < nb; ++k) if (bmask[k] > 0.5) band_bins.push_back(k);

    size_t nf = (nc < win_c) ? 1 : (1 + (nc - win_c) / hop_c);
    std::vector<double> ew_frames(nf, 1.0);
    bool has_ew = (external_weights && external_weights->size() > 1);
    if (has_ew) {
        const auto& ew = *external_weights;
        double span_e = std::max(static_cast<double>(nc) / static_cast<double>(sr_c), 1e-6);
        size_t elen = ew.size();
        for (size_t f = 0; f < nf; ++f) {
            double tc = (static_cast<double>(f * hop_c) + 0.5 * static_cast<double>(win_c)) / static_cast<double>(sr_c);
            double pos = (tc / span_e) * static_cast<double>(elen - 1);
            size_t i0 = static_cast<size_t>(std::max<long>(0, std::min<long>(static_cast<long>(elen) - 2, static_cast<long>(std::floor(pos)))));
            double fr = std::max(0.0, std::min(1.0, pos - static_cast<double>(i0)));
            ew_frames[f] = std::max(0.0, std::min(1.0, ew[i0] * (1.0 - fr) + ew[i0 + 1] * fr));
        }
    }

    RealFftPlan plan(n_fft_c);
    std::vector<double> xr_re(nf * nb), xr_im(nf * nb), yt_re(nf * nb), yt_im(nf * nb);
    std::vector<double> er(nf), et(nf), frame(win_c), z_re(n_fft_c / 2), z_im(n_fft_c / 2);
    for (size_t f = 0; f < nf; ++f) {
        size_t s = f * hop_c;
        size_t avail = (s < nc) ? std::min(win_c, nc - s) : 0;
        std::fill(frame.begin(), frame.end(), 0.0);
        for (size_t i = 0; i < avail; ++i) frame[i] = r_c[s + i] * hw[i];
        plan.rfft(frame.data(), win_c, &xr_re[f * nb], &xr_im[f * nb], z_re.data(), z_im.data());
        double px = 1e-18;
        for (size_t k : band_bins) {
            double r = xr_re[f * nb + k], im = xr_im[f * nb + k];
            px += r * r + im * im;
        }
        er[f] = 10.0 * std::log10(px);

        std::fill(frame.begin(), frame.end(), 0.0);
        for (size_t i = 0; i < avail; ++i) frame[i] = t_c[s + i] * hw[i];
        plan.rfft(frame.data(), win_c, &yt_re[f * nb], &yt_im[f * nb], z_re.data(), z_im.data());
        double py = 1e-18;
        for (size_t k : band_bins) {
            double r = yt_re[f * nb + k], im = yt_im[f * nb + k];
            py += r * r + im * im;
        }
        et[f] = 10.0 * std::log10(py);
    }

    double p95_r = percentile_vec(er, 95.0);
    double p95_t = percentile_vec(et, 95.0);
    if (has_ew) {
        std::vector<double> er_ew, et_ew;
        for (size_t f = 0; f < nf; ++f) {
            if (ew_frames[f] > 0.25) { er_ew.push_back(er[f]); et_ew.push_back(et[f]); }
        }
        if (er_ew.size() >= 2) {
            p95_r = percentile_vec(er_ew, 95.0);
            p95_t = percentile_vec(et_ew, 95.0);
        }
    }
    std::vector<double> sxy_r(nb, 0.0), sxy_i(nb, 0.0), sxx(nb, 0.0), syy(nb, 0.0);
    double w_sum = 0.0;
    for (size_t f = 0; f < nf; ++f) {
        double wf = std::max(0.0, std::min(1.0, (er[f] - (p95_r - 24.0)) / 10.0)) *
                    std::max(0.0, std::min(1.0, (et[f] - (p95_t - 24.0)) / 10.0)) * ew_frames[f];
        if (wf <= 1e-6) continue;
        size_t row = f * nb;
        for (size_t k = 0; k < nb; ++k) {
            double xr = xr_re[row + k], xi = xr_im[row + k], yr = yt_re[row + k], yi = yt_im[row + k];
            sxy_r[k] += wf * (xr * yr + xi * yi);
            sxy_i[k] += wf * (xr * yi - xi * yr);
            sxx[k] += wf * (xr * xr + xi * xi);
            syy[k] += wf * (yr * yr + yi * yi);
        }
        w_sum += wf;
    }
    if (w_sum <= 1e-6) {
        for (size_t f = 0; f < nf; ++f) {
            size_t row = f * nb;
            double wf = ew_frames[f];
            for (size_t k = 0; k < nb; ++k) {
                double xr = xr_re[row + k], xi = xr_im[row + k], yr = yt_re[row + k], yi = yt_im[row + k];
                sxy_r[k] += wf * (xr * yr + xi * yi);
                sxy_i[k] += wf * (xr * yi - xi * yr);
                sxx[k] += wf * (xr * xr + xi * xi);
                syy[k] += wf * (yr * yr + yi * yi);
            }
        }
    }

    std::vector<double> bmags(band_bins.size()), scratch;
    for (size_t bi = 0; bi < band_bins.size(); ++bi) bmags[bi] = std::hypot(sxy_r[band_bins[bi]], sxy_i[band_bins[bi]]);
    double med_m = (!bmags.empty() ? median_copy(bmags.data(), bmags.size(), scratch) : 0.0) + 1e-12;
    std::vector<double> g_r(nb, 0.0), g_i(nb, 0.0), corr(n_fft_c);
    for (size_t k = 0; k < nb; ++k) {
        if (bmask[k] <= 0.0) continue;
        double mag = std::hypot(sxy_r[k], sxy_i[k]);
        double coh = std::max(0.0, std::min(1.0, (mag * mag) / (sxx[k] * syy[k] + 1e-18)));
        double gain = (std::sqrt(coh) * bmask[k]) / (mag + 0.15 * med_m + 1e-12);
        g_r[k] = sxy_r[k] * gain;
        g_i[k] = sxy_i[k] * gain;
    }
    plan.irfft(g_r.data(), g_i.data(), corr.data(), z_re.data(), z_im.data());

    size_t k_max = std::min(win_c - 2, std::max<size_t>(8, static_cast<size_t>(std::ceil(max_delay_ms * static_cast<double>(sr_c) / 1000.0))));
    size_t nl = 2 * k_max + 1;
    std::vector<double> abs_sub(nl), dev(nl);
    double pk = 0.0;
    size_t pk_i = k_max;
    for (size_t i = 0; i < k_max; ++i) {
        double a = std::abs(corr[n_fft_c - k_max + i]);
        abs_sub[i] = a;
        if (a > pk) { pk = a; pk_i = i; }
    }
    for (size_t i = 0; i <= k_max; ++i) {
        double a = std::abs(corr[i]);
        abs_sub[k_max + i] = a;
        if (a > pk) { pk = a; pk_i = k_max + i; }
    }
    double med = median_copy(abs_sub.data(), nl, scratch);
    for (size_t i = 0; i < nl; ++i) dev[i] = std::abs(abs_sub[i] - med);
    double mad = median_copy(dev.data(), nl, scratch) + 1e-12;
    return {(static_cast<int>(pk_i) - static_cast<int>(k_max)) * dec, (pk - med) / mad};
}

bool check_coherent_lock(const std::vector<double>& ref, const std::vector<double>& tgt_time,
                         int sr, double f_lo, double f_hi) {
    int sr_l = (sr > 20000) ? 16000 : sr;
    std::vector<double> r = (sr_l != sr) ? downsample_to(ref, sr, sr_l) : ref;
    std::vector<double> t = (sr_l != sr) ? downsample_to(tgt_time, sr, sr_l) : tgt_time;
    size_t n = std::min(r.size(), t.size());
    size_t win = 1024;
    size_t n_fft = 2 * win;
    size_t hop = win;
    size_t nb = n_fft / 2 + 1;
    auto hw = make_hann(win);
    auto freqs = make_rfft_freqs(n_fft, sr_l);
    auto bmask = make_cosine_band_mask(freqs, f_lo, std::min(f_hi, sr_l * 0.44));
    std::vector<size_t> band_bins;
    for (size_t k = 0; k < nb; ++k) if (bmask[k] > 0.5) band_bins.push_back(k);

    size_t nf = (n < win) ? 1 : (1 + (n - win) / hop);
    RealFftPlan plan(n_fft);
    std::vector<double> sxy_r(nb, 0.0), sxy_i(nb, 0.0), sxx(nb, 0.0), syy(nb, 0.0);
    std::vector<double> frame(win), z_re(n_fft / 2), z_im(n_fft / 2), xr(nb), xi(nb), yr(nb), yi(nb);
    size_t n_act = 0;
    for (size_t f = 0; f < nf; ++f) {
        size_t s = f * hop;
        size_t avail = (s < n) ? std::min(win, n - s) : 0;
        double ex = 0.0, ey = 0.0;
        for (size_t i = 0; i < avail; ++i) {
            ex += r[s + i] * r[s + i];
            ey += t[s + i] * t[s + i];
        }
        if (ex / static_cast<double>(win) < 1e-12 || ey / static_cast<double>(win) < 1e-12) continue;
        std::fill(frame.begin(), frame.end(), 0.0);
        for (size_t i = 0; i < avail; ++i) frame[i] = r[s + i] * hw[i];
        plan.rfft(frame.data(), win, xr.data(), xi.data(), z_re.data(), z_im.data());
        std::fill(frame.begin(), frame.end(), 0.0);
        for (size_t i = 0; i < avail; ++i) frame[i] = t[s + i] * hw[i];
        plan.rfft(frame.data(), win, yr.data(), yi.data(), z_re.data(), z_im.data());
        for (size_t k = 0; k < nb; ++k) {
            sxy_r[k] += xr[k] * yr[k] + xi[k] * yi[k];
            sxy_i[k] += xr[k] * yi[k] - xi[k] * yr[k];
            sxx[k] += xr[k] * xr[k] + xi[k] * xi[k];
            syy[k] += yr[k] * yr[k] + yi[k] * yi[k];
        }
        ++n_act;
    }
    if (n_act == 0) return false;

    double coh_sum = 0.0, mag_sum = 0.0;
    for (size_t k : band_bins) {
        double mag = std::hypot(sxy_r[k], sxy_i[k]);
        mag_sum += mag;
        coh_sum += std::max(0.0, std::min(1.0, (mag * mag) / (sxx[k] * syy[k] + 1e-18)));
    }
    double mean_coh = !band_bins.empty() ? (coh_sum / static_cast<double>(band_bins.size())) : 0.0;
    double mean_mag = (!band_bins.empty() ? (mag_sum / static_cast<double>(band_bins.size())) : 0.0) + 1e-12;
    std::vector<double> g_r(nb, 0.0), g_i(nb, 0.0), corr(n_fft);
    for (size_t k = 0; k < nb; ++k) {
        if (bmask[k] <= 0.0) continue;
        double mag = std::hypot(sxy_r[k], sxy_i[k]);
        double coh = std::max(0.0, std::min(1.0, (mag * mag) / (sxx[k] * syy[k] + 1e-18)));
        double gain = (std::sqrt(coh) * bmask[k]) / (mag + 0.15 * mean_mag + 1e-12);
        g_r[k] = sxy_r[k] * gain;
        g_i[k] = sxy_i[k] * gain;
    }
    plan.irfft(g_r.data(), g_i.data(), corr.data(), z_re.data(), z_im.data());

    size_t k_max = std::min(win - 2, std::max<size_t>(16, static_cast<size_t>(std::llround(0.025 * sr_l))));
    size_t nl = 2 * k_max + 1;
    std::vector<double> abs_sub(nl), dev(nl), scratch;
    for (size_t i = 0; i < k_max; ++i) abs_sub[i] = std::abs(corr[n_fft - k_max + i]);
    for (size_t i = 0; i <= k_max; ++i) abs_sub[k_max + i] = std::abs(corr[i]);
    double med = median_copy(abs_sub.data(), nl, scratch);
    for (size_t i = 0; i < nl; ++i) dev[i] = std::abs(abs_sub[i] - med);
    double mad = median_copy(dev.data(), nl, scratch) + 1e-12;
    size_t r0 = std::min(k_max, std::max<size_t>(2, static_cast<size_t>(std::llround(0.0025 * sr_l))));
    double pk0 = 0.0;
    for (size_t i = k_max - r0; i <= k_max + r0; ++i) pk0 = std::max(pk0, abs_sub[i]);
    double psr0 = (pk0 - med) / mad;
    double coh_floor = std::max(0.08, 1.5 / static_cast<double>(std::max<size_t>(1, n_act)));
    return !(psr0 < 8.5 || mean_coh < 0.04 || (psr0 < 22.0 && mean_coh < coh_floor));
}

GccVolume compute_gcc_cost_volume(const std::vector<double>& ref, const std::vector<double>& tgt,
                                  int sr, double max_delay_ms, double f_lo, double f_hi,
                                  double win_ms, double hop_ms, size_t up_lag = 2,
                                  const std::vector<double>* external_weights = nullptr) {
    size_t n_fft_base = size_t(1) << static_cast<size_t>(std::llround(std::log2(
        std::max(256.0, std::round(win_ms * sr / 1000.0)))));
    size_t min_nfft_lag = size_t(1) << static_cast<size_t>(std::ceil(std::log2(
        std::max(256.0, std::ceil(2.5 * max_delay_ms * sr / 1000.0)))));
    size_t n_fft = std::max(n_fft_base, min_nfft_lag);
    size_t hop = std::max<size_t>(64, static_cast<size_t>(std::llround(hop_ms * sr / 1000.0)));
    double hop_s = static_cast<double>(hop) / static_cast<double>(sr);

    auto X = compute_stft(ref, n_fft, hop);
    auto Y = compute_stft(tgt, n_fft, hop);
    size_t nf = X.n_frames;
    size_t nb = X.n_bins;
    auto freqs = make_rfft_freqs(n_fft, sr);
    auto bmask = make_cosine_band_mask(freqs, f_lo, f_hi);

    std::vector<double> rxy_r(nf * nb), rxy_i(nf * nb), rxx(nf * nb), ryy(nf * nb);
    for (size_t i = 0; i < nf * nb; ++i) {
        double xr = X.re[i], xi = X.im[i], yr = Y.re[i], yi = Y.im[i];
        rxy_r[i] = xr * yr + xi * yi;
        rxy_i[i] = xr * yi - xi * yr;
        rxx[i] = xr * xr + xi * xi;
        ryy[i] = yr * yr + yi * yi;
    }
    auto sxy_r = smooth_welch_3(rxy_r, nf, nb);
    auto sxy_i = smooth_welch_3(rxy_i, nf, nb);
    auto sxx = smooth_welch_3(rxx, nf, nb);
    auto syy = smooth_welch_3(ryy, nf, nb);

    std::vector<size_t> band_bins;
    for (size_t k = 0; k < nb; ++k) if (bmask[k] > 0.5) band_bins.push_back(k);

    size_t n_lag_fft = n_fft * up_lag;
    size_t n_lag_bins = n_lag_fft / 2 + 1;
    double sr_lag = static_cast<double>(sr) * static_cast<double>(up_lag);
    size_t k_max = std::min(n_lag_fft / 2 - 2,
                            std::max<size_t>(8, static_cast<size_t>(std::ceil(max_delay_ms * sr_lag / 1000.0))));
    size_t n_lags = 2 * k_max + 1;

    GccVolume vol;
    vol.n_frames = nf;
    vol.n_lags = n_lags;
    vol.hop_s = hop_s;
    vol.C.assign(nf * n_lags, 0.0);
    vol.lag_s.resize(n_lags);
    for (size_t i = 0; i < n_lags; ++i) {
        vol.lag_s[i] = (static_cast<double>(i) - static_cast<double>(k_max)) / sr_lag;
    }

    RealFftPlan lag_plan(n_lag_fft);
    std::vector<double> g_r(n_lag_bins, 0.0), g_i(n_lag_bins, 0.0);
    std::vector<double> z_r(n_lag_fft / 2), z_i(n_lag_fft / 2), corr(n_lag_fft);
    std::vector<double> bmags(band_bins.size()), scratch;
    std::vector<double> e_ref_db(nf), e_tgt_db(nf);

    for (size_t f = 0; f < nf; ++f) {
        size_t row = f * nb;
        double ex = 1e-18, ey = 1e-18;
        for (size_t bi = 0; bi < band_bins.size(); ++bi) {
            size_t idx = row + band_bins[bi];
            bmags[bi] = std::hypot(sxy_r[idx], sxy_i[idx]);
            ex += sxx[idx];
            ey += syy[idx];
        }
        e_ref_db[f] = 10.0 * std::log10(ex);
        e_tgt_db[f] = 10.0 * std::log10(ey);
        double med_m = (!bmags.empty() ? median_copy(bmags.data(), bmags.size(), scratch) : 0.0) + 1e-12;

        std::fill(g_r.begin(), g_r.end(), 0.0);
        std::fill(g_i.begin(), g_i.end(), 0.0);
        for (size_t k = 0; k < nb; ++k) {
            if (bmask[k] <= 0.0) continue;
            size_t idx = row + k;
            double mag = std::hypot(sxy_r[idx], sxy_i[idx]);
            double coh = std::max(0.0, std::min(1.0, (mag * mag) / (sxx[idx] * syy[idx] + 1e-18)));
            double gain = (std::sqrt(coh) * bmask[k]) / (mag + 0.15 * med_m + 1e-12);
            g_r[k] = sxy_r[idx] * gain;
            g_i[k] = sxy_i[idx] * gain;
        }
        lag_plan.irfft(g_r.data(), g_i.data(), corr.data(), z_r.data(), z_i.data());
        size_t crow = f * n_lags;
        for (size_t i = 0; i < k_max; ++i) vol.C[crow + i] = corr[n_lag_fft - k_max + i] * static_cast<double>(up_lag);
        for (size_t i = 0; i <= k_max; ++i) vol.C[crow + k_max + i] = corr[i] * static_cast<double>(up_lag);
    }

    bool use_ew = (external_weights && external_weights->size() == nf);
    double p95_r = percentile_vec(e_ref_db, 95.0);
    double p95_t = percentile_vec(e_tgt_db, 95.0);
    if (use_ew) {
        std::vector<double> er_ew, et_ew;
        for (size_t f = 0; f < nf; ++f) {
            if ((*external_weights)[f] > 0.25) { er_ew.push_back(e_ref_db[f]); et_ew.push_back(e_tgt_db[f]); }
        }
        if (er_ew.size() >= 3) {
            p95_r = percentile_vec(er_ew, 95.0);
            p95_t = percentile_vec(et_ew, 95.0);
        }
    }

    std::vector<double> ratio_db(nf), strong_r;
    double med_ratio = 0.0;
    if (!use_ew) {
        for (size_t f = 0; f < nf; ++f) {
            ratio_db[f] = e_ref_db[f] - e_tgt_db[f];
            if (e_ref_db[f] >= p95_r - 14.0 && e_tgt_db[f] >= p95_t - 18.0) strong_r.push_back(ratio_db[f]);
        }
        med_ratio = !strong_r.empty()
                        ? median_copy(strong_r.data(), strong_r.size(), scratch)
                        : median_copy(ratio_db.data(), ratio_db.size(), scratch);
    }

    vol.w.resize(nf);
    double inv_nl = 1.0 / static_cast<double>(n_lags);
    for (size_t f = 0; f < nf; ++f) {
        double ar = std::max(0.0, std::min(1.0, (e_ref_db[f] - (p95_r - 24.0)) / 10.0));
        double at = std::max(0.0, std::min(1.0, (e_tgt_db[f] - (p95_t - 24.0)) / 10.0));
        double wd = use_ew ? 1.0 : std::max(0.0, std::min(1.0, (ratio_db[f] - (med_ratio - 12.0)) / 6.0));
        size_t crow = f * n_lags;
        double pk = 0.0, sum_a = 0.0, sum_a2 = 0.0;
        for (size_t i = 0; i < n_lags; ++i) {
            double a = std::abs(vol.C[crow + i]);
            if (a > pk) pk = a;
            sum_a += a;
            sum_a2 += a * a;
        }
        double mu = sum_a * inv_nl;
        double sd = std::sqrt(std::max(sum_a2 * inv_nl - mu * mu, 0.0)) + 1e-12;
        double psr = (pk - mu) / sd;
        vol.w[f] = ar * at * wd * std::max(0.0, std::min(1.0, (psr - 2.2) / 5.5));
    }

    vol.times_s.resize(nf);
    for (size_t f = 0; f < nf; ++f) {
        vol.times_s[f] = (static_cast<double>(f * hop) + 0.5 * static_cast<double>(n_fft)) / static_cast<double>(sr);
    }
    return vol;
}

}  // namespace

std::vector<double> sanitize_audio(const std::vector<double>& x) {
    std::vector<double> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        double v = x[i];
        if (!std::isfinite(v)) out[i] = 0.0;
        else if (v > 1e6) out[i] = 1e6;
        else if (v < -1e6) out[i] = -1e6;
        else out[i] = v;
    }
    return out;
}

std::vector<double> resample_variable_delay(const std::vector<double>& audio_in,
                                            const std::vector<double>& delay_in) {
    auto audio = sanitize_audio(audio_in);
    auto delay = sanitize_audio(delay_in);
    size_t n = std::min(audio.size(), delay.size());
    if (n == 0) return {};

    static const std::vector<double> tbl = build_kaiser_sinc_table(2048, 8, 5.0);
    constexpr int kHalfW = 8;
    constexpr size_t kTaps = 16;
    constexpr int kPhases = 2048;
    constexpr int kPad = 2 * kHalfW + 4;

    std::vector<double> xpad(n + 2 * kPad, 0.0);
    std::copy(audio.begin(), audio.begin() + static_cast<std::ptrdiff_t>(n), xpad.begin() + kPad);

    std::vector<double> out(n, 0.0);
    double u_min = -static_cast<double>(kHalfW);
    double u_max = static_cast<double>(n - 1 + kHalfW);
    int base_shift = kPad - kHalfW + 1;

    for (size_t i = 0; i < n; ++i) {
        double u = std::max(u_min, std::min(u_max, static_cast<double>(i) + delay[i]));
        int i0 = static_cast<int>(std::floor(u));
        double frac = u - static_cast<double>(i0);
        int p = std::max(0, std::min(kPhases, static_cast<int>(std::floor(frac * static_cast<double>(kPhases) + 0.5))));
        const double* row = &tbl[static_cast<size_t>(p) * kTaps];
        const double* xb = &xpad[static_cast<size_t>(i0 + base_shift)];
        double acc = 0.0;
        for (size_t j = 0; j < kTaps; ++j) acc += xb[j] * row[j];
        out[i] = acc;
    }
    return out;
}

std::vector<double> resample_linear_sinc(const std::vector<double>& x, int orig_sr, int target_sr) {
    if (orig_sr == target_sr || x.empty() || orig_sr <= 0 || target_sr <= 0) return x;
    double ratio = static_cast<double>(target_sr) / static_cast<double>(orig_sr);
    size_t out_len = std::max<size_t>(1, static_cast<size_t>(std::llround(x.size() * ratio)));
    std::vector<double> out(out_len, 0.0);
    double cutoff = std::min(1.0, ratio) * 0.94;
    int half_k = (ratio < 1.0) ? std::min(24, static_cast<int>(std::ceil(8.0 / ratio))) : 8;
    double inv_ratio = static_cast<double>(orig_sr) / static_cast<double>(target_sr);

    for (size_t i = 0; i < out_len; ++i) {
        double center = static_cast<double>(i) * inv_ratio;
        int c_int = static_cast<int>(std::floor(center));
        double acc = 0.0, ws = 0.0;
        int j0 = std::max(0, c_int - half_k);
        int j1 = std::min<int>(static_cast<int>(x.size()) - 1, c_int + half_k);
        for (int j = j0; j <= j1; ++j) {
            double d = center - static_cast<double>(j);
            double u = kPi * cutoff * d;
            double sinc = (std::abs(u) < 1e-8) ? 1.0 : std::sin(u) / u;
            double win = 0.54 + 0.46 * std::cos(kPi * d / static_cast<double>(half_k + 1));
            double w = sinc * win;
            acc += x[static_cast<size_t>(j)] * w;
            ws += w;
        }
        out[i] = (ws > 1e-12) ? (acc / ws) : 0.0;
    }
    return out;
}

CoherenceMetrics compute_coherence_metrics(const std::vector<double>& ref_in,
                                           const std::vector<double>& tgt_in,
                                           int sr, double f_lo, double f_hi) {
    CoherenceMetrics m;
    size_t n = std::min(ref_in.size(), tgt_in.size());
    if (n == 0 || sr <= 0) return m;
    double er = 1e-18, et = 1e-18;
    for (size_t i = 0; i < n; ++i) {
        er += ref_in[i] * ref_in[i];
        et += tgt_in[i] * tgt_in[i];
    }
    double r_rms = std::sqrt(er / static_cast<double>(n));
    double t_rms = std::sqrt(et / static_cast<double>(n));
    std::vector<double> rn(n), tn(n);
    double e_sum = 0.0, e_incoh = 0.0;
    for (size_t i = 0; i < n; ++i) {
        rn[i] = ref_in[i] / r_rms;
        tn[i] = tgt_in[i] / t_rms;
        double s = rn[i] + tn[i];
        e_sum += s * s;
        e_incoh += rn[i] * rn[i] + tn[i] * tn[i];
    }
    m.sum_gain_db = 10.0 * std::log10((e_sum / static_cast<double>(n) + 1e-18) /
                                      (e_incoh / static_cast<double>(n) + 1e-18));

    size_t n_fft = (sr <= 24000) ? 1024 : 2048;
    size_t hop = n_fft / 2;
    auto X = compute_stft(rn, n_fft, hop);
    auto Y = compute_stft(tn, n_fft, hop);
    auto freqs = make_rfft_freqs(n_fft, sr);
    double f_hi_l = std::min(f_hi, sr * 0.45);
    double hf_hi_l = std::min(12000.0, sr * 0.45);

    std::vector<double> ex_db(X.n_frames), ey_db(X.n_frames);
    for (size_t f = 0; f < X.n_frames; ++f) {
        double px = 1e-18, py = 1e-18;
        size_t row = f * X.n_bins;
        for (size_t k = 0; k < X.n_bins; ++k) {
            px += X.re[row + k] * X.re[row + k] + X.im[row + k] * X.im[row + k];
            py += Y.re[row + k] * Y.re[row + k] + Y.im[row + k] * Y.im[row + k];
        }
        ex_db[f] = 10.0 * std::log10(px);
        ey_db[f] = 10.0 * std::log10(py);
    }
    double th_x = percentile_vec(ex_db, 95.0) - 22.0;
    double th_y = percentile_vec(ey_db, 95.0) - 22.0;
    std::vector<size_t> act;
    for (size_t f = 0; f < X.n_frames; ++f) if (ex_db[f] >= th_x && ey_db[f] >= th_y) act.push_back(f);
    if (act.size() < 2) {
        act.resize(X.n_frames);
        std::iota(act.begin(), act.end(), 0);
    }

    double inv_a = 1.0 / static_cast<double>(act.size());
    double num_cos = 0.0, den_cos = 0.0, s_b = 0.0, i_b = 0.0, s_hf = 0.0, i_hf = 0.0;
    bool has_hf = false;
    std::vector<double> ratios_b;
    for (size_t k = 0; k < X.n_bins; ++k) {
        double sxy_r = 0.0, sxx = 0.0, syy = 0.0, sss = 0.0;
        for (size_t f : act) {
            size_t idx = f * X.n_bins + k;
            double xr = X.re[idx], xi = X.im[idx], yr = Y.re[idx], yi = Y.im[idx];
            sxy_r += xr * yr + xi * yi;
            sxx += xr * xr + xi * xi;
            syy += yr * yr + yi * yi;
            double sr_s = xr + yr, si_s = xi + yi;
            sss += sr_s * sr_s + si_s * si_s;
        }
        sxy_r *= inv_a; sxx *= inv_a; syy *= inv_a; sss *= inv_a;
        if (freqs[k] >= f_lo && freqs[k] <= f_hi_l) {
            num_cos += sxy_r;
            den_cos += std::sqrt(sxx * syy) + 1e-18;
            s_b += sss;
            i_b += sxx + syy;
            ratios_b.push_back(10.0 * std::log10((sss + 1e-18) / (sxx + syy + 1e-18)));
        }
        if (freqs[k] >= 2000.0 && freqs[k] <= hf_hi_l) {
            has_hf = true;
            s_hf += sss;
            i_hf += sxx + syy;
        }
    }
    m.phase_cos = num_cos / std::max(den_cos, 1e-18);
    m.band_sum_gain_db = 10.0 * std::log10((s_b + 1e-18) / (i_b + 1e-18));
    m.comb_notch_db = !ratios_b.empty() ? std::max(0.0, 3.0103 - percentile_vec(ratios_b, 10.0)) : 0.0;
    m.hf_sum_gain_db = has_hf ? 10.0 * std::log10((s_hf + 1e-18) / (i_hf + 1e-18)) : m.band_sum_gain_db;
    return m;
}

std::vector<double> estimate_allpass_phase_fir(const std::vector<double>& ref,
                                               const std::vector<double>& tgt_time_aligned,
                                               int sr, double f_lo, double f_hi, double strength) {
    size_t n_fft = (sr <= 24000) ? 2048 : 4096;
    size_t hop = n_fft / 2;
    auto X = compute_stft(ref, n_fft, hop);
    auto Y = compute_stft(tgt_time_aligned, n_fft, hop);
    auto freqs = make_rfft_freqs(n_fft, sr);

    std::vector<double> ex_db(X.n_frames), ey_db(X.n_frames);
    for (size_t f = 0; f < X.n_frames; ++f) {
        double px = 1e-18, py = 1e-18;
        size_t row = f * X.n_bins;
        for (size_t k = 0; k < X.n_bins; ++k) {
            px += X.re[row + k] * X.re[row + k] + X.im[row + k] * X.im[row + k];
            py += Y.re[row + k] * Y.re[row + k] + Y.im[row + k] * Y.im[row + k];
        }
        ex_db[f] = 10.0 * std::log10(px);
        ey_db[f] = 10.0 * std::log10(py);
    }
    double th_x = percentile_vec(ex_db, 95.0) - 24.0;
    double th_y = percentile_vec(ey_db, 95.0) - 24.0;
    std::vector<size_t> act;
    for (size_t f = 0; f < X.n_frames; ++f) if (ex_db[f] >= th_x && ey_db[f] >= th_y) act.push_back(f);
    if (act.size() < 3) {
        act.resize(X.n_frames);
        std::iota(act.begin(), act.end(), 0);
    }

    double inv_a = 1.0 / static_cast<double>(act.size());
    std::vector<double> sxy_r(X.n_bins, 0.0), sxy_i(X.n_bins, 0.0), sxx(X.n_bins, 0.0), syy(X.n_bins, 0.0);
    for (size_t f : act) {
        size_t row = f * X.n_bins;
        for (size_t k = 0; k < X.n_bins; ++k) {
            double xr = X.re[row + k], xi = X.im[row + k], yr = Y.re[row + k], yi = Y.im[row + k];
            sxy_r[k] += xr * yr + xi * yi;
            sxy_i[k] += xr * yi - xi * yr;
            sxx[k] += xr * xr + xi * xi;
            syy[k] += yr * yr + yi * yi;
        }
    }
    auto bmask = make_cosine_band_mask(freqs, f_lo, std::min(f_hi, sr * 0.44));
    size_t last_nz = X.n_bins - 1;
    bool found_nz = false;
    for (size_t k = 0; k < X.n_bins; ++k) {
        if (bmask[k] > 1e-6) { last_nz = k; found_nz = true; }
    }
    size_t k_max = std::min(X.n_bins - 1, found_nz ? (last_nz + 2) : (X.n_bins - 1));
    double str = std::max(0.0, std::min(1.0, strength));
    std::vector<double> zr(X.n_bins), zi(X.n_bins);
    for (size_t k = 0; k < X.n_bins; ++k) {
        double sr_r = sxy_r[k] * inv_a, sr_i = sxy_i[k] * inv_a;
        double mag = std::hypot(sr_r, sr_i);
        double coh = std::max(0.0, std::min(1.0, (mag * mag) / (sxx[k] * inv_a * syy[k] * inv_a + 1e-18)));
        double wc = std::pow(std::max(0.0, std::min(1.0, (coh - 0.12) / 0.35)), 1.2) * bmask[k] * str;
        zr[k] = wc * (sr_r / (mag + 1e-18)) + (1.0 - wc);
        zi[k] = wc * (-sr_i / (mag + 1e-18));
    }

    std::vector<double> sm_r, sm_i;
    smooth_complex_log_freq(zr, zi, freqs, 0.14, 40.0, sm_r, sm_i, k_max);
    std::vector<double> hr(X.n_bins), hi(X.n_bins);
    for (size_t k = 0; k < X.n_bins; ++k) {
        double mg = std::max(std::hypot(sm_r[k], sm_i[k]), 1e-12);
        hr[k] = sm_r[k] / mg;
        hi[k] = sm_i[k] / mg;
    }
    hr[0] = 1.0; hi[0] = 0.0;
    hr.back() = 1.0; hi.back() = 0.0;

    size_t n_taps = (sr <= 24000) ? 1025 : 2049;
    return allpass_fir_from_unit_spectrum(hr, hi, n_fft, n_taps);
}

std::vector<double> apply_dynamic_allpass_phase(const std::vector<double>& ref_in,
                                                const std::vector<double>& tgt_in,
                                                int sr, double f_lo, double f_hi, double strength,
                                                double sigma_s, double* out_drift_deg,
                                                std::vector<double>* out_global_fir) {
    size_t n = std::min(ref_in.size(), tgt_in.size());
    std::vector<double> r = sanitize_audio(std::vector<double>(ref_in.begin(), ref_in.begin() + static_cast<std::ptrdiff_t>(n)));
    std::vector<double> y = sanitize_audio(std::vector<double>(tgt_in.begin(), tgt_in.begin() + static_cast<std::ptrdiff_t>(n)));

    size_t n_fft_fir = (sr <= 24000) ? 2048 : 4096;
    size_t n_taps = (sr <= 24000) ? 1025 : 2049;
    if (out_drift_deg) *out_drift_deg = 0.0;
    if (strength <= 1e-4 || n < static_cast<size_t>(0.15 * sr)) {
        if (out_global_fir) {
            out_global_fir->assign(n_taps, 0.0);
            (*out_global_fir)[n_taps / 2] = 1.0;
        }
        return y;
    }

    size_t n_fft = (sr <= 24000) ? 1024 : 2048;
    size_t hop = n_fft / 2;
    auto hann = make_hann(n_fft);
    std::vector<double> win(n_fft);
    for (size_t i = 0; i < n_fft; ++i) win[i] = std::sqrt(hann[i]);
    auto freqs = make_rfft_freqs(n_fft, sr);
    size_t n_bins = freqs.size();

    size_t pad_len = n + 2 * n_fft;
    std::vector<double> rp(pad_len, 0.0), yp(pad_len, 0.0);
    std::copy(r.begin(), r.end(), rp.begin() + static_cast<std::ptrdiff_t>(n_fft));
    std::copy(y.begin(), y.end(), yp.begin() + static_cast<std::ptrdiff_t>(n_fft));

    auto X = compute_stft(rp, n_fft, hop, &win);
    auto Y = compute_stft(yp, n_fft, hop, &win);
    size_t nf = X.n_frames;

    std::vector<double> ex_db(nf), ey_db(nf);
    for (size_t f = 0; f < nf; ++f) {
        double px = 1e-18, py = 1e-18;
        size_t row = f * n_bins;
        for (size_t k = 0; k < n_bins; ++k) {
            px += X.re[row + k] * X.re[row + k] + X.im[row + k] * X.im[row + k];
            py += Y.re[row + k] * Y.re[row + k] + Y.im[row + k] * Y.im[row + k];
        }
        ex_db[f] = 10.0 * std::log10(px);
        ey_db[f] = 10.0 * std::log10(py);
    }
    double p95_x = percentile_vec(ex_db, 95.0);
    double p95_y = percentile_vec(ey_db, 95.0);
    std::vector<double> act_w(nf);
    double w_sum = 0.0;
    for (size_t f = 0; f < nf; ++f) {
        double ax = std::max(0.0, std::min(1.0, (ex_db[f] - (p95_x - 24.0)) / 8.0));
        double ay = std::max(0.0, std::min(1.0, (ey_db[f] - (p95_y - 24.0)) / 8.0));
        act_w[f] = ax * ay;
        w_sum += act_w[f];
    }
    if (w_sum < 2.0) {
        std::fill(act_w.begin(), act_w.end(), 1.0);
        w_sum = static_cast<double>(nf);
    }
    double inv_ws = 1.0 / std::max(w_sum, 1e-12);

    auto bmask = make_cosine_band_mask(freqs, f_lo, std::min(f_hi, sr * 0.44));
    size_t last_nz = n_bins - 1;
    bool found_nz = false;
    for (size_t k = 0; k < n_bins; ++k) {
        if (bmask[k] > 1e-6) { last_nz = k; found_nz = true; }
    }
    size_t k_max = std::min(n_bins - 1, found_nz ? (last_nz + 2) : (n_bins - 1));
    size_t k_lim = k_max + 1;

    std::vector<double> sxy_ir(nf * k_lim), sxy_ii(nf * k_lim), sxx_i(nf * k_lim), syy_i(nf * k_lim);
    std::vector<double> sxy_gr(k_lim, 0.0), sxy_gi(k_lim, 0.0), sxx_g(k_lim, 0.0), syy_g(k_lim, 0.0);
    for (size_t f = 0; f < nf; ++f) {
        double aw = act_w[f];
        size_t srow = f * n_bins;
        size_t brow = f * k_lim;
        for (size_t k = 0; k < k_lim; ++k) {
            double xr = X.re[srow + k], xi = X.im[srow + k];
            double yr = Y.re[srow + k], yi = Y.im[srow + k];
            double rxy = (xr * yr + xi * yi) * aw;
            double ixy = (xr * yi - xi * yr) * aw;
            double pxx = (xr * xr + xi * xi) * aw;
            double pyy = (yr * yr + yi * yi) * aw;
            sxy_ir[brow + k] = rxy; sxy_ii[brow + k] = ixy;
            sxx_i[brow + k] = pxx; syy_i[brow + k] = pyy;
            sxy_gr[k] += rxy; sxy_gi[k] += ixy; sxx_g[k] += pxx; syy_g[k] += pyy;
        }
    }

    double str_cl = std::max(0.0, std::min(1.0, strength));
    std::vector<double> zg_r(k_lim), zg_i(k_lim), freqs_b(freqs.begin(), freqs.begin() + static_cast<std::ptrdiff_t>(k_lim));
    for (size_t k = 0; k < k_lim; ++k) {
        double sr_r = sxy_gr[k] * inv_ws, sr_i = sxy_gi[k] * inv_ws;
        double mag = std::hypot(sr_r, sr_i);
        double coh = std::max(0.0, std::min(1.0, (mag * mag) / (sxx_g[k] * inv_ws * syy_g[k] * inv_ws + 1e-18)));
        double wg = std::pow(std::max(0.0, std::min(1.0, (coh - 0.12) / 0.35)), 1.2) * bmask[k] * str_cl;
        zg_r[k] = wg * (sr_r / (mag + 1e-18)) + (1.0 - wg);
        zg_i[k] = wg * (-sr_i / (mag + 1e-18));
    }
    std::vector<double> hg_r, hg_i;
    smooth_complex_log_freq(zg_r, zg_i, freqs_b, 0.14, 45.0, hg_r, hg_i, k_max);
    for (size_t k = 0; k < k_lim; ++k) {
        double mg = std::max(std::hypot(hg_r[k], hg_i[k]), 1e-12);
        hg_r[k] /= mg; hg_i[k] /= mg;
    }
    hg_r[0] = 1.0; hg_i[0] = 0.0;

    if (out_global_fir) {
        std::vector<double> hf_r(n_bins, 1.0), hf_i(n_bins, 0.0);
        for (size_t k = 0; k < k_lim; ++k) { hf_r[k] = hg_r[k]; hf_i[k] = hg_i[k]; }
        hf_r[n_bins - 1] = 1.0; hf_i[n_bins - 1] = 0.0;
        size_t nb_glob = n_fft_fir / 2 + 1;
        std::vector<double> hu_r(nb_glob), hu_i(nb_glob);
        for (size_t k = 0; k < nb_glob; ++k) {
            double pos = static_cast<double>(k) * 0.5;
            size_t k0 = std::min(n_bins - 1, static_cast<size_t>(std::floor(pos)));
            size_t k1 = std::min(n_bins - 1, k0 + 1);
            double fr = pos - static_cast<double>(k0);
            double hr = hf_r[k0] * (1.0 - fr) + hf_r[k1] * fr;
            double hi = hf_i[k0] * (1.0 - fr) + hf_i[k1] * fr;
            double mg = std::max(std::hypot(hr, hi), 1e-12);
            hu_r[k] = hr / mg;
            hu_i[k] = hi / mg;
        }
        hu_r[0] = 1.0; hu_i[0] = 0.0;
        hu_r[nb_glob - 1] = 1.0; hu_i[nb_glob - 1] = 0.0;
        *out_global_fir = allpass_fir_from_unit_spectrum(hu_r, hu_i, n_fft_fir, n_taps);
    }

    double hop_s = static_cast<double>(hop) / static_cast<double>(sr);
    double tau_f = std::max(1.5, (0.72 * sigma_s) / std::max(hop_s, 1e-6));
    auto sxy_lr = exp_zero_phase_smooth(sxy_ir, nf, k_lim, tau_f);
    auto sxy_li = exp_zero_phase_smooth(sxy_ii, nf, k_lim, tau_f);
    auto sxx_loc = exp_zero_phase_smooth(sxx_i, nf, k_lim, tau_f);
    auto syy_loc = exp_zero_phase_smooth(syy_i, nf, k_lim, tau_f);
    auto act_loc = exp_zero_phase_smooth(act_w, nf, 1, tau_f);

    std::vector<double> zb_r(nf * k_lim), zb_i(nf * k_lim), wl_mat(nf * k_lim);
    for (size_t f = 0; f < nf; ++f) {
        double wa = std::max(0.0, std::min(1.0, act_loc[f] / 0.25));
        size_t row = f * k_lim;
        for (size_t k = 0; k < k_lim; ++k) {
            size_t idx = row + k;
            double lr = sxy_lr[idx], li = sxy_li[idx];
            double mag = std::hypot(lr, li);
            double coh = std::max(0.0, std::min(1.0, (mag * mag) / (sxx_loc[idx] * syy_loc[idx] + 1e-18)));
            double wl = std::pow(std::max(0.0, std::min(1.0, (coh - 0.14) / 0.32)), 1.15) * wa * bmask[k] * str_cl;
            wl_mat[idx] = wl;
            double inv_m = 1.0 / (mag + 1e-18);
            zb_r[idx] = wl * (lr * inv_m) + (1.0 - wl) * hg_r[k];
            zb_i[idx] = wl * (-li * inv_m) + (1.0 - wl) * hg_i[k];
        }
    }

    std::vector<double> zs_r, zs_i;
    log_freq_smooth_matrix_banded(zb_r, zb_i, nf, k_lim, freqs_b, k_max, 0.14, 45.0, zs_r, zs_i);

    RealFftPlan plan(n_fft);
    std::vector<double> re_row(n_bins), im_row(n_bins), z_r(n_fft / 2), z_i(n_fft / 2), f_out(n_fft);
    std::vector<double> out_pad(pad_len, 0.0);
    double drift_sq = 0.0;
    size_t drift_cnt = 0;

    for (size_t f = 0; f < nf; ++f) {
        size_t brow = f * k_lim;
        size_t srow = f * n_bins;
        std::copy(&Y.re[srow], &Y.re[srow + n_bins], re_row.begin());
        std::copy(&Y.im[srow], &Y.im[srow + n_bins], im_row.begin());
        for (size_t k = 0; k < k_lim; ++k) {
            double hr = 1.0, hi = 0.0;
            if (k > 0 && !(k_lim == n_bins && k == n_bins - 1)) {
                double sr_z = zs_r[brow + k], si_z = zs_i[brow + k];
                double zm = std::hypot(sr_z, si_z);
                if (zm >= 1e-12) {
                    hr = sr_z / zm;
                    hi = si_z / zm;
                }
            }
            if (wl_mat[brow + k] > 0.25 && bmask[k] > 0.5) {
                double rel_r = hr * hg_r[k] + hi * hg_i[k];
                double rel_i = hi * hg_r[k] - hr * hg_i[k];
                double ang = std::atan2(rel_i, rel_r) * (180.0 / kPi);
                drift_sq += ang * ang;
                ++drift_cnt;
            }
            double yr = re_row[k], yi = im_row[k];
            re_row[k] = yr * hr - yi * hi;
            im_row[k] = yr * hi + yi * hr;
        }
        plan.irfft(re_row.data(), im_row.data(), f_out.data(), z_r.data(), z_i.data());
        size_t st = f * hop;
        for (size_t i = 0; i < n_fft; ++i) {
            out_pad[st + i] += f_out[i] * win[i];
        }
    }

    if (out_drift_deg) *out_drift_deg = (drift_cnt > 0) ? std::sqrt(drift_sq / static_cast<double>(drift_cnt)) : 0.0;
    std::vector<double> out(n);
    std::copy(out_pad.begin() + static_cast<std::ptrdiff_t>(n_fft),
              out_pad.begin() + static_cast<std::ptrdiff_t>(n_fft + n), out.begin());
    return out;
}

std::vector<double> apply_allpass_fir(const std::vector<double>& x, const std::vector<double>& fir) {
    return fft_convolve_same(x, fir);
}

PhaseMatchResult align_pair(const std::vector<double>& ref_audio,
                            const std::vector<double>& tgt_audio,
                            int sr, const AlignOptions& opts) {
    auto t0 = std::chrono::steady_clock::now();
    PhaseMatchResult res;
    if (sr <= 0) return res;
    auto ref = sanitize_audio(ref_audio);
    auto tgt = sanitize_audio(tgt_audio);
    size_t n = std::min(ref.size(), tgt.size());
    if (n < static_cast<size_t>(0.25 * sr)) {
        res.aligned_target = tgt;
        res.aligned_sum = tgt;
        return res;
    }
    ref.resize(n);
    tgt.resize(n);

    double max_d = 55.0, f_lo = 150.0, f_hi = std::min(4500.0, sr * 0.44);
    double win_ms = 64.0, hop_ms = 16.0, max_vel = 8.0, v_ref = 10.0, lam_vel = 0.22, lam2 = 18.0;
    double phase_fhi = std::min(7500.0, sr * 0.44);
    int sr_work = (sr > 20000) ? 16000 : sr;

    if (opts.mode == AlignMode::Azimuth) {
        max_d = (opts.max_delay_ms > 0.0) ? opts.max_delay_ms : 3.0;
        f_lo = 200.0; f_hi = std::min(10000.0, sr * 0.44);
        win_ms = 85.0; hop_ms = 42.0; max_vel = 1.5; v_ref = 2.0; lam_vel = 0.25; lam2 = 12.0;
        phase_fhi = std::min(14000.0, sr * 0.44);
        sr_work = sr;
    } else if (opts.mode == AlignMode::Static) {
        max_d = (opts.max_delay_ms > 0.0) ? opts.max_delay_ms : 55.0;
        f_lo = 120.0; f_hi = std::min(5500.0, sr * 0.44);
        phase_fhi = std::min(8000.0, sr * 0.44);
    } else {
        if (opts.max_delay_ms > 0.0) max_d = opts.max_delay_ms;
    }

    res.metrics_before = compute_coherence_metrics(ref, tgt, sr, f_lo, f_hi);

    auto ref_w = (sr_work != sr) ? downsample_to(ref, sr, sr_work) : ref;
    auto tgt_w_orig = (sr_work != sr) ? downsample_to(tgt, sr, sr_work) : tgt;
    auto tgt_w = tgt_w_orig;
    double coarse_shift_s = 0.0;
    double fine_max_d = max_d;
    if (opts.mode != AlignMode::Azimuth && max_d > 15.0) {
        auto [k_c, psr_c] = estimate_coarse_lag_samples(ref_w, tgt_w_orig, sr_work, max_d, f_lo, f_hi, opts.external_weights);
        if (psr_c >= 5.5) {
            if (std::abs(k_c) * 1000.0 / static_cast<double>(sr_work) > 3.0) {
                tgt_w = shift_integer_samples(tgt_w_orig, k_c);
                coarse_shift_s = static_cast<double>(k_c) / static_cast<double>(sr_work);
            }
            fine_max_d = std::min(max_d, 15.0);
        }
    }
    auto vol = compute_gcc_cost_volume(ref_w, tgt_w, sr_work, fine_max_d, f_lo, f_hi, win_ms, hop_ms, 2, opts.external_weights);
    if (opts.external_weights && !opts.external_weights->empty()) {
        const auto& ew = *opts.external_weights;
        if (ew.size() == vol.w.size()) {
            for (size_t f = 0; f < vol.w.size(); ++f) vol.w[f] *= std::max(0.0, std::min(1.0, ew[f]));
        }
    }

    std::vector<double> tau_smooth_s(vol.n_frames, 0.0);
    std::vector<double> w_obs(vol.n_frames, 0.0);
    int pol = 1;

    if (opts.mode == AlignMode::Static) {
        double ws = std::accumulate(vol.w.begin(), vol.w.end(), 0.0);
        bool uni = (ws < 1e-6);
        std::vector<double> cg(vol.n_lags, 0.0);
        for (size_t f = 0; f < vol.n_frames; ++f) {
            double wf = uni ? 1.0 : vol.w[f];
            for (size_t k = 0; k < vol.n_lags; ++k) cg[k] += vol.C[f * vol.n_lags + k] * wf;
        }
        double inv_w = 1.0 / (uni ? static_cast<double>(vol.n_frames) : ws);
        size_t best_k = 0;
        double max_a = 0.0;
        for (size_t k = 0; k < vol.n_lags; ++k) {
            cg[k] *= inv_w;
            if (std::abs(cg[k]) > max_a) { max_a = std::abs(cg[k]); best_k = k; }
        }
        double tau_c = 0.0;
        if (max_a >= 1e-12) {
            pol = (opts.polarity_override != 0) ? opts.polarity_override : (cg[best_k] >= 0.0 ? 1 : -1);
            double val = pol * cg[best_k];
            double frac = 0.0;
            if (best_k > 0 && best_k + 1 < vol.n_lags) {
                double cm = pol * cg[best_k - 1], cp = pol * cg[best_k + 1];
                double den = cm - 2.0 * val + cp;
                if (den < -1e-12) frac = std::max(-0.5, std::min(0.5, 0.5 * (cm - cp) / den));
            }
            tau_c = coarse_shift_s + vol.lag_s[best_k] + frac * (vol.lag_s[1] - vol.lag_s[0]);
        }
        std::fill(tau_smooth_s.begin(), tau_smooth_s.end(), tau_c);
        w_obs = uni ? std::vector<double>(vol.n_frames, 1.0) : vol.w;
    } else {
        // 2-stage 4x max-pooled corridor Viterbi DP (bit-exact with Python & TS!)
        size_t nf = vol.n_frames;
        size_t nl = vol.n_lags;
        double dt_ms = (vol.lag_s[1] - vol.lag_s[0]) * 1000.0;
        int r_step = std::max(3, std::min<int>(static_cast<int>(nl) / 4,
                              static_cast<int>(std::ceil((max_vel * 1.8 * vol.hop_s) / std::max(dt_ms, 1e-6)))));
        std::vector<double> fscale(nf);
        std::vector<double> c_norm(nf * nl);
        for (size_t f = 0; f < nf; ++f) {
            double mx = 0.0;
            size_t row = f * nl;
            for (size_t k = 0; k < nl; ++k) mx = std::max(mx, std::abs(vol.C[row + k]));
            double fs = mx + 1e-12;
            fscale[f] = fs;
            double inv_fs = 1.0 / fs;
            for (size_t k = 0; k < nl; ++k) c_norm[row + k] = vol.C[row + k] * inv_fs;
        }
        std::vector<int> pol_list;
        if (opts.polarity_override != 0) pol_list.push_back(opts.polarity_override);
        else { pol_list.push_back(1); pol_list.push_back(-1); }

        size_t pool = (nl >= 64) ? 4 : 2;
        size_t n_c = (nl + pool - 1) / pool;
        double dt_c_ms = dt_ms * static_cast<double>(pool);
        int r_c = std::max(2, std::min<int>(static_cast<int>(n_c) / 4,
                           static_cast<int>(std::ceil((max_vel * 1.8 * vol.hop_s) / std::max(dt_c_ms, 1e-6)))));
        std::vector<double> step_pen_c(static_cast<size_t>(2 * r_c + 1));
        for (int dk = -r_c; dk <= r_c; ++dk) {
            double vel = (dk * dt_c_ms) / std::max(vol.hop_s, 1e-6);
            step_pen_c[static_cast<size_t>(dk + r_c)] = lam_vel * (vel / v_ref) * (vel / v_ref);
        }

        struct CoarseRes { int pol; double score; std::vector<int> path; };
        std::vector<CoarseRes> coarse_res;
        std::vector<double> mc(nf * n_c), dp_cp(n_c), dp_cc(n_c);
        std::vector<int16_t> bp_c(nf * n_c, 0);

        for (int pc : pol_list) {
            for (size_t t = 0; t < nf; ++t) {
                size_t row = t * nl;
                size_t crow = t * n_c;
                for (size_t b = 0; b < n_c; ++b) {
                    size_t k0 = b * pool;
                    size_t k1 = std::min(nl, k0 + pool);
                    double mx = -1e18;
                    for (size_t k = k0; k < k1; ++k) {
                        double v = pc * c_norm[row + k];
                        if (v > mx) mx = v;
                    }
                    mc[crow + b] = mx;
                }
            }
            for (size_t b = 0; b < n_c; ++b) dp_cp[b] = vol.w[0] * mc[b];
            for (size_t t = 1; t < nf; ++t) {
                size_t crow = t * n_c;
                double wt = vol.w[t];
                for (int b = 0; b < static_cast<int>(n_c); ++b) {
                    int dk_lo = std::max(-r_c, b - static_cast<int>(n_c) + 1);
                    int dk_hi = std::min(r_c, b);
                    double bv = -1e18;
                    int bdk = 0;
                    for (int dk = dk_lo; dk <= dk_hi; ++dk) {
                        double cand = dp_cp[static_cast<size_t>(b - dk)] - step_pen_c[static_cast<size_t>(dk + r_c)];
                        if (cand > bv) { bv = cand; bdk = dk; }
                    }
                    dp_cc[static_cast<size_t>(b)] = wt * mc[crow + static_cast<size_t>(b)] + bv;
                    bp_c[crow + static_cast<size_t>(b)] = static_cast<int16_t>(bdk);
                }
                dp_cp.swap(dp_cc);
            }
            size_t end_b = static_cast<size_t>(std::max_element(dp_cp.begin(), dp_cp.end()) - dp_cp.begin());
            std::vector<int> path_c(nf, 0);
            int bc = static_cast<int>(end_b);
            for (size_t t = nf; t-- > 0;) {
                path_c[t] = bc;
                int sh = bp_c[t * n_c + static_cast<size_t>(bc)];
                bc = std::max(0, std::min<int>(static_cast<int>(n_c) - 1, bc - sh));
            }
            coarse_res.push_back({pc, dp_cp[end_b], std::move(path_c)});
        }
        std::sort(coarse_res.begin(), coarse_res.end(), [](const CoarseRes& a, const CoarseRes& b) {
            return a.score > b.score;
        });

        std::vector<const CoarseRes*> refine_list;
        refine_list.push_back(&coarse_res[0]);
        if (coarse_res.size() > 1 && coarse_res[1].score >= coarse_res[0].score - 0.12 * std::abs(coarse_res[0].score) - 1e-6) {
            refine_list.push_back(&coarse_res[1]);
        }

        constexpr int kHalfW = 6;
        constexpr size_t kCW = 2 * kHalfW + 1;
        double vel_coef = lam_vel * (dt_ms / std::max(vol.hop_s, 1e-6) / v_ref) * (dt_ms / std::max(vol.hop_s, 1e-6) / v_ref);
        double best_tot = -1e18;
        std::vector<int> best_path(nf, 0);
        std::vector<int> k_grid(nf * kCW);
        std::vector<double> dp_p(kCW), dp_c(kCW);
        std::vector<int16_t> bp_f(nf * kCW, 0);

        for (const CoarseRes* cr : refine_list) {
            int pc = cr->pol;
            for (size_t t = 0; t < nf; ++t) {
                int kc = std::min<int>(static_cast<int>(nl) - 1, cr->path[t] * static_cast<int>(pool) + static_cast<int>(pool) / 2);
                size_t grow = t * kCW;
                for (int j = 0; j < static_cast<int>(kCW); ++j) {
                    k_grid[grow + static_cast<size_t>(j)] = std::max(0, std::min<int>(static_cast<int>(nl) - 1, kc - kHalfW + j));
                }
            }
            for (size_t j = 0; j < kCW; ++j) {
                dp_p[j] = vol.w[0] * pc * c_norm[static_cast<size_t>(k_grid[j])];
            }
            for (size_t t = 1; t < nf; ++t) {
                size_t crow = t * nl;
                size_t grow = t * kCW;
                size_t prow = (t - 1) * kCW;
                double wt = vol.w[t];
                for (size_t j = 0; j < kCW; ++j) {
                    int kj = k_grid[grow + j];
                    double bv = -1e18;
                    int bp_best = 0;
                    for (size_t i = 0; i < kCW; ++i) {
                        int dk = kj - k_grid[prow + i];
                        if (std::abs(dk) > r_step) continue;
                        double cand = dp_p[i] - vel_coef * static_cast<double>(dk) * static_cast<double>(dk);
                        if (cand > bv) { bv = cand; bp_best = static_cast<int>(i); }
                    }
                    dp_c[j] = wt * pc * c_norm[crow + static_cast<size_t>(kj)] + bv;
                    bp_f[grow + j] = static_cast<int16_t>(bp_best);
                }
                dp_p.swap(dp_c);
            }
            size_t end_j = static_cast<size_t>(std::max_element(dp_p.begin(), dp_p.end()) - dp_p.begin());
            if (dp_p[end_j] > best_tot) {
                best_tot = dp_p[end_j];
                pol = pc;
                int jc = static_cast<int>(end_j);
                for (size_t t = nf; t-- > 0;) {
                    best_path[t] = k_grid[t * kCW + static_cast<size_t>(jc)];
                    jc = bp_f[t * kCW + static_cast<size_t>(jc)];
                }
            }
        }

        std::vector<double> tau_obs(nf);
        double dt_s = vol.lag_s[1] - vol.lag_s[0];
        for (size_t t = 0; t < nf; ++t) {
            size_t k = static_cast<size_t>(best_path[t]);
            double val = pol * vol.C[t * nl + k];
            double frac = 0.0;
            if (k > 0 && k + 1 < nl) {
                double cm = pol * vol.C[t * nl + k - 1];
                double cp = pol * vol.C[t * nl + k + 1];
                double den = cm - 2.0 * val + cp;
                if (den < -1e-12) frac = std::max(-0.5, std::min(0.5, 0.5 * (cm - cp) / den));
            }
            tau_obs[t] = vol.lag_s[k] + frac * dt_s;
            double nv = std::max(0.0, val / fscale[t]);
            w_obs[t] = vol.w[t] * nv * nv;
        }
        double wtot = std::accumulate(w_obs.begin(), w_obs.end(), 0.0);
        if (wtot < 1e-6) {
            tau_smooth_s.assign(nf, 0.0);
        } else {
            tau_smooth_s = solve_whittaker_spline(tau_obs, w_obs, lam2, 0.04);
            if (coarse_shift_s != 0.0) {
                for (double& v : tau_smooth_s) v += coarse_shift_s;
            }
        }
    }

    // Interpolate smooth trajectory onto sample grid
    std::vector<double> tau_samp(n);
    size_t nt = vol.times_s.size();
    size_t fi = 0;
    for (size_t i = 0; i < n; ++i) {
        double ti = static_cast<double>(i) / static_cast<double>(sr);
        double ts = 0.0;
        if (ti <= vol.times_s[0]) ts = tau_smooth_s[0];
        else if (ti >= vol.times_s.back()) ts = tau_smooth_s.back();
        else {
            while (fi + 1 < nt && vol.times_s[fi + 1] < ti) ++fi;
            double frac = (ti - vol.times_s[fi]) / std::max(vol.times_s[fi + 1] - vol.times_s[fi], 1e-18);
            ts = tau_smooth_s[fi] * (1.0 - frac) + tau_smooth_s[fi + 1] * frac;
        }
        tau_samp[i] = ts * static_cast<double>(sr);
    }

    auto tgt_time = resample_variable_delay(tgt, tau_samp);
    if (pol < 0) for (double& v : tgt_time) v = -v;

    bool locked = true;
    if (!opts.external_weights && opts.polarity_override == 0) {
        if (sr_work == sr) {
            locked = check_coherent_lock(ref_w, tgt_time, sr_work, f_lo, f_hi);
        } else {
            size_t nw = ref_w.size();
            std::vector<double> tau_w_samp(nw);
            size_t fw = 0;
            for (size_t i = 0; i < nw; ++i) {
                double ti = static_cast<double>(i) / static_cast<double>(sr_work);
                double ts = 0.0;
                if (ti <= vol.times_s[0]) ts = tau_smooth_s[0];
                else if (ti >= vol.times_s.back()) ts = tau_smooth_s.back();
                else {
                    while (fw + 1 < nt && vol.times_s[fw + 1] < ti) ++fw;
                    double frac = (ti - vol.times_s[fw]) / std::max(vol.times_s[fw + 1] - vol.times_s[fw], 1e-18);
                    ts = tau_smooth_s[fw] * (1.0 - frac) + tau_smooth_s[fw + 1] * frac;
                }
                tau_w_samp[i] = ts * static_cast<double>(sr_work);
            }
            auto lock_tgt = resample_variable_delay(tgt_w_orig, tau_w_samp);
            if (pol < 0) for (double& v : lock_tgt) v = -v;
            locked = check_coherent_lock(ref_w, lock_tgt, sr_work, f_lo, f_hi);
        }
    }

    if (!locked) {
        pol = 1;
        std::fill(tau_smooth_s.begin(), tau_smooth_s.end(), 0.0);
        std::fill(w_obs.begin(), w_obs.end(), 0.0);
        size_t ntaps = (sr <= 24000) ? 1025 : 2049;
        res.allpass_fir.assign(ntaps, 0.0);
        res.allpass_fir[ntaps / 2] = 1.0;
        res.aligned_target = tgt;
    } else if (opts.spectral_phase && opts.phase_strength > 0.0) {
        if (opts.dynamic_phase && opts.mode == AlignMode::Dynamic) {
            res.aligned_target = apply_dynamic_allpass_phase(
                ref, tgt_time, sr, 55.0, phase_fhi, opts.phase_strength, 0.28,
                &res.dynamic_phase_drift_deg, &res.allpass_fir);
        } else {
            res.allpass_fir = estimate_allpass_phase_fir(ref, tgt_time, sr, 55.0, phase_fhi, opts.phase_strength);
            res.aligned_target = fft_convolve_same(tgt_time, res.allpass_fir);
        }
    } else {
        size_t ntaps = (sr <= 24000) ? 1025 : 2049;
        res.allpass_fir.assign(ntaps, 0.0);
        res.allpass_fir[ntaps / 2] = 1.0;
        res.aligned_target = tgt_time;
    }

    double b = std::max(0.0, std::min(1.0, opts.blend_target));
    res.aligned_sum.resize(n);
    double pk = 0.0;
    for (size_t i = 0; i < n; ++i) {
        res.aligned_sum[i] = (1.0 - b) * ref[i] + b * res.aligned_target[i];
        pk = std::max(pk, std::abs(res.aligned_sum[i]));
    }
    if (pk > 0.98) {
        double sc = 0.98 / pk;
        for (double& v : res.aligned_sum) v *= sc;
    }

    res.delay_times_s = std::move(vol.times_s);
    res.delay_ms.resize(tau_smooth_s.size());
    for (size_t i = 0; i < tau_smooth_s.size(); ++i) res.delay_ms[i] = tau_smooth_s[i] * 1000.0;
    res.confidence = std::move(w_obs);
    res.polarity = pol;
    res.metrics_after = compute_coherence_metrics(ref, res.aligned_target, sr, f_lo, f_hi);

    double ws = 0.0, ds = 0.0, maxc = 0.0;
    for (size_t i = 0; i < res.delay_ms.size(); ++i) {
        ws += res.confidence[i];
        ds += res.delay_ms[i] * res.confidence[i];
        maxc = std::max(maxc, res.confidence[i]);
    }
    res.mean_delay_ms = (ws > 1e-6) ? (ds / ws) : 0.0;
    double dmin = 1e9, dmax = -1e9;
    for (size_t i = 0; i < res.delay_ms.size(); ++i) {
        if (res.confidence[i] > 0.1 * (maxc + 1e-12)) {
            dmin = std::min(dmin, res.delay_ms[i]);
            dmax = std::max(dmax, res.delay_ms[i]);
        }
    }
    res.delay_range_ms = (dmax >= dmin) ? (dmax - dmin) : 0.0;
    for (size_t i = 1; i < res.delay_ms.size(); ++i) {
        res.max_slope_ms_s = std::max(res.max_slope_ms_s, std::abs(res.delay_ms[i] - res.delay_ms[i - 1]) / std::max(vol.hop_s, 1e-6));
    }
    auto t1 = std::chrono::steady_clock::now();
    res.solve_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

// --- WAV I/O ---
bool load_wav_channels(const std::string& path, std::vector<std::vector<double>>& channels, int& sr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (raw.size() < 44 || std::memcmp(raw.data(), "RIFF", 4) != 0 || std::memcmp(raw.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    uint16_t fmt_tag = 0, n_ch = 0, bits = 0;
    uint32_t sample_rate = 0;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_len = 0;

    size_t pos = 12;
    while (pos + 8 <= raw.size()) {
        uint32_t csize = 0;
        std::memcpy(&csize, raw.data() + pos + 4, 4);
        size_t payload = pos + 8;
        if (payload + csize > raw.size()) break;
        if (std::memcmp(raw.data() + pos, "fmt ", 4) == 0 && csize >= 16) {
            std::memcpy(&fmt_tag, raw.data() + payload, 2);
            std::memcpy(&n_ch, raw.data() + payload + 2, 2);
            std::memcpy(&sample_rate, raw.data() + payload + 4, 4);
            std::memcpy(&bits, raw.data() + payload + 14, 2);
            if (fmt_tag == 0xFFFE && csize >= 40) {
                static const uint8_t kWavGuidTail[14] = {
                    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
                if (std::memcmp(raw.data() + payload + 26, kWavGuidTail, 14) != 0) return false;
                uint16_t sub = 0;
                std::memcpy(&sub, raw.data() + payload + 24, 2);
                fmt_tag = sub;
            }
        } else if (std::memcmp(raw.data() + pos, "data", 4) == 0) {
            data_ptr = raw.data() + payload;
            data_len = csize;
        }
        pos = payload + csize + (csize & 1u);
    }
    if (!data_ptr || data_len == 0 || n_ch == 0 || sample_rate == 0) return false;
    if (!((fmt_tag == 1 && (bits == 16 || bits == 24 || bits == 32)) || (fmt_tag == 3 && bits == 32))) {
        return false;
    }
    size_t bps = bits / 8;
    size_t n_frames = data_len / (bps * n_ch);
    channels.assign(n_ch, std::vector<double>(n_frames, 0.0));
    sr = static_cast<int>(sample_rate);

    for (size_t i = 0; i < n_frames; ++i) {
        for (size_t c = 0; c < n_ch; ++c) {
            const uint8_t* p = data_ptr + (i * n_ch + c) * bps;
            double v = 0.0;
            if (fmt_tag == 3 && bits == 32) {
                float fv = 0.0f; std::memcpy(&fv, p, 4); v = fv;
            } else if (bits == 16) {
                int16_t iv = 0; std::memcpy(&iv, p, 2); v = iv / 32768.0;
            } else if (bits == 24) {
                int32_t iv = (p[0]) | (p[1] << 8) | (p[2] << 16);
                if (iv & 0x800000) iv |= ~0xFFFFFF;
                v = iv / 8388608.0;
            } else if (bits == 32) {
                int32_t iv = 0; std::memcpy(&iv, p, 4); v = iv / 2147483648.0;
            }
            channels[c][i] = std::isfinite(v) ? v : 0.0;
        }
    }
    return true;
}

bool load_wav_mono(const std::string& path, std::vector<double>& mono, int& sr) {
    std::vector<std::vector<double>> chs;
    if (!load_wav_channels(path, chs, sr) || chs.empty()) return false;
    size_t n = chs[0].size();
    mono.assign(n, 0.0);
    double inv = 1.0 / static_cast<double>(chs.size());
    for (const auto& c : chs) for (size_t i = 0; i < n; ++i) mono[i] += c[i] * inv;
    return true;
}

bool save_wav_24(const std::string& path, const std::vector<std::vector<double>>& channels, int sr) {
    if (channels.empty() || sr <= 0) return false;
    uint16_t n_ch = static_cast<uint16_t>(channels.size());
    size_t n = channels[0].size();
    uint32_t data_bytes = static_cast<uint32_t>(n * n_ch * 3);
    uint32_t pad = data_bytes & 1u;
    uint32_t riff_size = 36 + data_bytes + pad;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    f.write("RIFF", 4); w32(riff_size); f.write("WAVE", 4);
    f.write("fmt ", 4); w32(16); w16(1); w16(n_ch);
    w32(static_cast<uint32_t>(sr)); w32(static_cast<uint32_t>(sr * n_ch * 3));
    w16(static_cast<uint16_t>(n_ch * 3)); w16(24);
    f.write("data", 4); w32(data_bytes);
    for (size_t i = 0; i < n; ++i) {
        for (size_t c = 0; c < n_ch; ++c) {
            double v = std::max(-1.0, std::min(1.0, channels[c][i]));
            int32_t iv = static_cast<int32_t>(std::llround(v * 8388607.0));
            uint8_t b[3] = {static_cast<uint8_t>(iv & 0xFF), static_cast<uint8_t>((iv >> 8) & 0xFF),
                            static_cast<uint8_t>((iv >> 16) & 0xFF)};
            f.write(reinterpret_cast<const char*>(b), 3);
        }
    }
    if (pad) { char z = 0; f.write(&z, 1); }
    return f.good();
}

// =================================================================================================
// Real-Time Lock-Free Allocation-Free Adaptive Phase & Dynamic Spectral Allpass Aligner
// =================================================================================================

void OnlinePhaseAligner::prepare(int sample_rate) {
    sr_ = std::max(8000, std::min(384000, sample_rate));
    delay_lookahead_ = static_cast<size_t>(std::ceil(0.030 * sr_)) + 16;  // 30 ms + sinc safety
    ring_size_ = next_pow2(delay_lookahead_ * 2 + 256);
    ring_mask_ = ring_size_ - 1;
    ref_ring_.assign(ring_size_, 0.0);
    tgt_ring_.assign(ring_size_, 0.0);
    rt_sinc_tbl_ = build_kaiser_sinc_table(kRtSincPhases, kRtSincHalf, 5.0);

    // GCC-PHAT causal estimator (~170 ms window, ~10.6 ms hop @ 48 kHz; eliminates pitch-alias & wraparound across full +-30 ms)
    gcc_nfft_ = (sr_ <= 24000) ? 4096 : 8192;
    gcc_hop_ = (sr_ <= 24000) ? 256 : 512;
    gcc_up_ = (sr_ <= 24000) ? 2 : 1;
    gcc_lag_nfft_ = gcc_nfft_ * gcc_up_;
    gcc_bins_ = gcc_nfft_ / 2 + 1;
    gcc_plan_.init(gcc_nfft_);
    gcc_lag_plan_.init(gcc_lag_nfft_);
    gcc_win_ = make_hann(gcc_nfft_);
    gcc_ref_fifo_.assign(gcc_nfft_, 0.0);
    gcc_tgt_fifo_.assign(gcc_nfft_, 0.0);
    gcc_frame_buf_.assign(gcc_nfft_, 0.0);
    gcc_z_re_.assign(gcc_nfft_ / 2, 0.0);
    gcc_z_im_.assign(gcc_nfft_ / 2, 0.0);
    gcc_lag_z_re_.assign(gcc_lag_nfft_ / 2, 0.0);
    gcc_lag_z_im_.assign(gcc_lag_nfft_ / 2, 0.0);
    gcc_xr_.assign(gcc_bins_, 0.0);
    gcc_xi_.assign(gcc_bins_, 0.0);
    gcc_yr_.assign(gcc_bins_, 0.0);
    gcc_yi_.assign(gcc_bins_, 0.0);
    gcc_sxy_r_.assign(gcc_bins_, 0.0);
    gcc_sxy_i_.assign(gcc_bins_, 0.0);
    gcc_sxx_.assign(gcc_bins_, 0.0);
    gcc_syy_.assign(gcc_bins_, 0.0);
    gcc_pad_r_.assign(gcc_lag_nfft_ / 2 + 1, 0.0);
    gcc_pad_i_.assign(gcc_lag_nfft_ / 2 + 1, 0.0);
    gcc_corr_.assign(gcc_lag_nfft_, 0.0);

    auto gcc_freqs = make_rfft_freqs(gcc_nfft_, sr_);
    gcc_bmask_dyn_ = make_cosine_band_mask(gcc_freqs, 150.0, std::min(4500.0, sr_ * 0.44));
    gcc_bmask_az_ = make_cosine_band_mask(gcc_freqs, 200.0, std::min(10000.0, sr_ * 0.44));

    // Real-time causal STFT Dynamic Spectral Allpass (75% sqrt-Hann COLA, exact latency = ap_nfft_)
    ap_nfft_ = (sr_ <= 24000) ? 512 : 1024;
    ap_hop_ = ap_nfft_ / 4;
    ap_latency_ = ap_nfft_;
    ap_bins_ = ap_nfft_ / 2 + 1;
    ap_plan_.init(ap_nfft_);
    auto ap_hann = make_hann(ap_nfft_);
    ap_win_.resize(ap_nfft_);
    for (size_t i = 0; i < ap_nfft_; ++i) ap_win_[i] = std::sqrt(ap_hann[i]);

    ap_ref_in_.assign(ap_nfft_, 0.0);
    ap_tgt_in_.assign(ap_nfft_, 0.0);
    ap_ref_ola_.assign(ap_nfft_, 0.0);
    ap_tgt_ola_.assign(ap_nfft_, 0.0);
    ap_ref_out_fifo_.assign(ap_hop_, 0.0);
    ap_tgt_out_fifo_.assign(ap_hop_, 0.0);
    ap_frame_.assign(ap_nfft_, 0.0);
    ap_z_re_.assign(ap_nfft_ / 2, 0.0);
    ap_z_im_.assign(ap_nfft_ / 2, 0.0);
    ap_xr_.assign(ap_bins_, 0.0);
    ap_xi_.assign(ap_bins_, 0.0);
    ap_yr_.assign(ap_bins_, 0.0);
    ap_yi_.assign(ap_bins_, 0.0);
    ap_rot_r_.assign(ap_bins_, 0.0);
    ap_rot_i_.assign(ap_bins_, 0.0);
    ap_sxy_r_.assign(ap_bins_, 0.0);
    ap_sxy_i_.assign(ap_bins_, 0.0);
    ap_sxx_.assign(ap_bins_, 0.0);
    ap_syy_.assign(ap_bins_, 0.0);
    ap_sxy_g_r_.assign(ap_bins_, 0.0);
    ap_sxy_g_i_.assign(ap_bins_, 0.0);
    ap_sxx_g_.assign(ap_bins_, 0.0);
    ap_syy_g_.assign(ap_bins_, 0.0);
    ap_zb_r_.assign(ap_bins_, 1.0);
    ap_zb_i_.assign(ap_bins_, 0.0);
    ap_ht_r_.assign(ap_bins_, 1.0);
    ap_ht_i_.assign(ap_bins_, 0.0);

    auto ap_freqs = make_rfft_freqs(ap_nfft_, sr_);
    ap_bmask_dyn_ = make_cosine_band_mask(ap_freqs, 55.0, std::min(7500.0, sr_ * 0.44));
    ap_bmask_az_ = make_cosine_band_mask(ap_freqs, 55.0, std::min(14000.0, sr_ * 0.44));
    ap_klim_ = ap_bins_;

    // Precompute 36 log-spaced frequency knots for allocation-free RT smoothing
    double df = ap_freqs[1] - ap_freqs[0];
    double f_start = std::max(30.0, df);
    double f_top = std::max(200.0, ap_freqs.back());
    std::array<double, kNumKnots> knots_hz{}, log_k{};
    double ls = std::log(f_start), lspan = std::log(f_top) - ls;
    for (size_t m = 0; m < kNumKnots; ++m) {
        knots_hz[m] = (m == 0) ? f_start
                               : (m == kNumKnots - 1 ? f_top
                                                     : std::exp(ls + (static_cast<double>(m) / (kNumKnots - 1)) * lspan));
        log_k[m] = std::log2(knots_hz[m]);
        double kb = knots_hz[m] / df;
        double sig_b = std::max(1.0, std::max(45.0, 0.14 * knots_hz[m]) / df);
        double inv2 = -0.5 / (sig_b * sig_b);
        int rad = static_cast<int>(std::min(ap_bins_ - 1, static_cast<size_t>(std::ceil(2.3 * sig_b))));
        int kbi = py_round_int(kb);
        size_t lo = static_cast<size_t>(std::max(0, kbi - rad));
        size_t hi = static_cast<size_t>(std::min<int>(static_cast<int>(ap_bins_), kbi + rad + 1));
        knot_spans_[m].lo = lo;
        knot_spans_[m].hi = hi;
        knot_spans_[m].weights.resize(hi - lo);
        double ws = 1e-18;
        for (size_t j = lo; j < hi; ++j) {
            double d = static_cast<double>(j) - kb;
            double g = std::exp(d * d * inv2);
            knot_spans_[m].weights[j - lo] = g;
            ws += g;
        }
        for (double& w : knot_spans_[m].weights) w /= ws;
    }
    bin_interp_mode_.assign(ap_bins_, 0);
    bin_interp_idx_.assign(ap_bins_, 0);
    bin_interp_t_.assign(ap_bins_, 0.0);
    for (size_t k = 0; k < ap_bins_; ++k) {
        double lf = std::log2(std::max(ap_freqs[k], knots_hz[0]));
        if (lf <= log_k[0]) bin_interp_mode_[k] = 0;
        else if (lf >= log_k[kNumKnots - 1]) bin_interp_mode_[k] = 1;
        else {
            auto it = std::lower_bound(log_k.begin(), log_k.end(), lf);
            int j = std::max(0, std::min<int>(static_cast<int>(kNumKnots) - 2,
                                              static_cast<int>(it - log_k.begin()) - 1));
            bin_interp_mode_[k] = 2;
            bin_interp_idx_[k] = j;
            bin_interp_t_[k] = (lf - log_k[j]) / std::max(log_k[j + 1] - log_k[j], 1e-12);
        }
    }

    // Precompute 48 log-spaced UI Comb-Notch spectrum bands (80 Hz .. min(12 kHz, 0.44*sr))
    double sp_lo = 80.0;
    double sp_hi = std::min(12000.0, sr_ * 0.44);
    double sp_ls = std::log(sp_lo), sp_span = std::log(sp_hi) - sp_ls;
    double half_step = std::exp(0.5 * sp_span / static_cast<double>(kUiSpecBands - 1));
    for (size_t b = 0; b < kUiSpecBands; ++b) {
        double fc = std::exp(sp_ls + (static_cast<double>(b) / static_cast<double>(kUiSpecBands - 1)) * sp_span);
        spec_freqs_hz_[b] = static_cast<float>(fc);
        size_t klo = static_cast<size_t>(std::max<long>(1, std::lround((fc / half_step) / df)));
        size_t khi = static_cast<size_t>(std::min<long>(static_cast<long>(ap_bins_) - 1,
                                                        std::max<long>(static_cast<long>(klo), std::lround((fc * half_step) / df))));
        spec_bin_lo_[b] = klo;
        spec_bin_hi_[b] = khi;
    }

    reset();
}

void OnlinePhaseAligner::reset() {
    std::fill(ref_ring_.begin(), ref_ring_.end(), 0.0);
    std::fill(tgt_ring_.begin(), tgt_ring_.end(), 0.0);
    ring_write_ = 0;

    std::fill(gcc_ref_fifo_.begin(), gcc_ref_fifo_.end(), 0.0);
    std::fill(gcc_tgt_fifo_.begin(), gcc_tgt_fifo_.end(), 0.0);
    gcc_fifo_pos_ = 0;
    gcc_hop_cnt_ = 0;
    std::fill(gcc_sxy_r_.begin(), gcc_sxy_r_.end(), 0.0);
    std::fill(gcc_sxy_i_.begin(), gcc_sxy_i_.end(), 0.0);
    std::fill(gcc_sxx_.begin(), gcc_sxx_.end(), 0.0);
    std::fill(gcc_syy_.begin(), gcc_syy_.end(), 0.0);

    tau_target_samp_ = 0.0;
    tau_cur_samp_ = 0.0;
    pol_vote_ema_ = 0.0;
    pol_locked_ = 1;
    pol_gain_cur_ = 1.0;
    peak_ref_db_ = -60.0;
    peak_tgt_db_ = -60.0;
    cur_coherence_ = 0.0;
    cur_gain_before_db_ = 0.0;
    cur_gain_after_db_ = 0.0;
    cur_drift_deg_ = 0.0;

    std::fill(ap_ref_in_.begin(), ap_ref_in_.end(), 0.0);
    std::fill(ap_tgt_in_.begin(), ap_tgt_in_.end(), 0.0);
    std::fill(ap_ref_ola_.begin(), ap_ref_ola_.end(), 0.0);
    std::fill(ap_tgt_ola_.begin(), ap_tgt_ola_.end(), 0.0);
    std::fill(ap_ref_out_fifo_.begin(), ap_ref_out_fifo_.end(), 0.0);
    std::fill(ap_tgt_out_fifo_.begin(), ap_tgt_out_fifo_.end(), 0.0);
    ap_in_pos_ = 0;
    ap_out_pos_ = 0;
    std::fill(ap_sxy_r_.begin(), ap_sxy_r_.end(), 0.0);
    std::fill(ap_sxy_i_.begin(), ap_sxy_i_.end(), 0.0);
    std::fill(ap_sxx_.begin(), ap_sxx_.end(), 0.0);
    std::fill(ap_syy_.begin(), ap_syy_.end(), 0.0);
    std::fill(ap_sxy_g_r_.begin(), ap_sxy_g_r_.end(), 0.0);
    std::fill(ap_sxy_g_i_.begin(), ap_sxy_g_i_.end(), 0.0);
    std::fill(ap_sxx_g_.begin(), ap_sxx_g_.end(), 0.0);
    std::fill(ap_syy_g_.begin(), ap_syy_g_.end(), 0.0);

    spec_bef_sum_.fill(1e-12);
    spec_bef_inc_.fill(1e-12);
    spec_aft_sum_.fill(1e-12);
    spec_aft_inc_.fill(1e-12);
    traj_ms_hist_.fill(0.0f);
    traj_conf_hist_.fill(0.0f);
    traj_write_ = 0;

    publish_telemetry(false);
}

void OnlinePhaseAligner::run_gcc_frame(const PluginParams& params) noexcept {
    const bool is_az = (params.mode >= 0.5);
    const auto& bmask = is_az ? gcc_bmask_az_ : gcc_bmask_dyn_;
    const double max_d_ms = is_az ? std::min(params.max_delay_ms, 4.0) : params.max_delay_ms;

    // Unwrap circular GCC FIFO into windowed frame buffer
    for (size_t i = 0; i < gcc_nfft_; ++i) {
        size_t idx = (gcc_fifo_pos_ + i) & (gcc_nfft_ - 1);
        gcc_frame_buf_[i] = gcc_ref_fifo_[idx] * gcc_win_[i];
    }
    gcc_plan_.rfft(gcc_frame_buf_.data(), gcc_nfft_, gcc_xr_.data(), gcc_xi_.data(),
                   gcc_z_re_.data(), gcc_z_im_.data());

    for (size_t i = 0; i < gcc_nfft_; ++i) {
        size_t idx = (gcc_fifo_pos_ + i) & (gcc_nfft_ - 1);
        gcc_frame_buf_[i] = gcc_tgt_fifo_[idx] * gcc_win_[i];
    }
    gcc_plan_.rfft(gcc_frame_buf_.data(), gcc_nfft_, gcc_yr_.data(), gcc_yi_.data(),
                   gcc_z_re_.data(), gcc_z_im_.data());

    // Fast causal Welch smoothing (alpha = 0.55 -> ~2.2 hops = 23 ms response)
    constexpr double kAlpha = 0.55;
    constexpr double kOm = 1.0 - kAlpha;
    double ex = 1e-18, ey = 1e-18;
    double mag_sum = 0.0;
    size_t mag_cnt = 0;
    for (size_t k = 0; k < gcc_bins_; ++k) {
        double xr = gcc_xr_[k], xi = gcc_xi_[k], yr = gcc_yr_[k], yi = gcc_yi_[k];
        double rxy = xr * yr + xi * yi;
        double ixy = xr * yi - xi * yr;
        double pxx = xr * xr + xi * xi;
        double pyy = yr * yr + yi * yi;
        gcc_sxy_r_[k] = kOm * gcc_sxy_r_[k] + kAlpha * rxy;
        gcc_sxy_i_[k] = kOm * gcc_sxy_i_[k] + kAlpha * ixy;
        gcc_sxx_[k] = kOm * gcc_sxx_[k] + kAlpha * pxx;
        gcc_syy_[k] = kOm * gcc_syy_[k] + kAlpha * pyy;
        if (bmask[k] > 0.5) {
            ex += pxx;
            ey += pyy;
            mag_sum += std::hypot(gcc_sxy_r_[k], gcc_sxy_i_[k]);
            ++mag_cnt;
        }
    }

    // Update rolling Before-alignment comb-notch spectrum telemetry (RMS-normalized per frame!)
    if (ex > 1e-10 && ey > 1e-10) {
        double inv_r = 1.0 / std::sqrt(ex);
        double inv_t = 1.0 / std::sqrt(ey);
        // Map gcc bins (gcc_nfft = 2*ap_nfft) to spec bands
        size_t scale = gcc_nfft_ / ap_nfft_;
        for (size_t b = 0; b < kUiSpecBands; ++b) {
            size_t k0 = std::min(gcc_bins_ - 1, spec_bin_lo_[b] * scale);
            size_t k1 = std::min(gcc_bins_ - 1, spec_bin_hi_[b] * scale + scale - 1);
            double bs = 0.0, bi = 0.0;
            for (size_t k = k0; k <= k1; ++k) {
                double rx = gcc_xr_[k] * inv_r, ix = gcc_xi_[k] * inv_r;
                double ry = gcc_yr_[k] * inv_t, iy = gcc_yi_[k] * inv_t;
                double sr_s = rx + ry, si_s = ix + iy;
                bs += sr_s * sr_s + si_s * si_s;
                bi += rx * rx + ix * ix + ry * ry + iy * iy;
            }
            spec_bef_sum_[b] = 0.90 * spec_bef_sum_[b] + 0.10 * bs;
            spec_bef_inc_[b] = 0.90 * spec_bef_inc_[b] + 0.10 * bi;
        }
    }

    double ex_db = 10.0 * std::log10(ex);
    double ey_db = 10.0 * std::log10(ey);
    peak_ref_db_ = std::max(ex_db, peak_ref_db_ - 0.06);  // ~5 dB/sec slow peak decay
    peak_tgt_db_ = std::max(ey_db, peak_tgt_db_ - 0.06);
    bool active = (ex_db > -72.0 && ey_db > -72.0 &&
                   ex_db >= peak_ref_db_ - 26.0 && ey_db >= peak_tgt_db_ - 26.0);
    if (!active || params.freeze >= 0.5) {
        publish_telemetry(active);
        return;
    }

    // Coherence-weighted regularized GCC-PHAT
    double mean_mag = (mag_cnt > 0) ? (mag_sum / static_cast<double>(mag_cnt)) : 1e-12;
    std::fill(gcc_pad_r_.begin(), gcc_pad_r_.end(), 0.0);
    std::fill(gcc_pad_i_.begin(), gcc_pad_i_.end(), 0.0);
    for (size_t k = 0; k < gcc_bins_; ++k) {
        double bm = bmask[k];
        if (bm <= 0.0) continue;
        double sr_r = gcc_sxy_r_[k], sr_i = gcc_sxy_i_[k];
        double mag = std::hypot(sr_r, sr_i);
        double coh = std::max(0.0, std::min(1.0, (mag * mag) / (gcc_sxx_[k] * gcc_syy_[k] + 1e-18)));
        double gain = (std::sqrt(coh) * bm) / (mag + 0.12 * mean_mag + 1e-12);
        gcc_pad_r_[k] = sr_r * gain;
        gcc_pad_i_[k] = sr_i * gain;
    }
    gcc_lag_plan_.irfft(gcc_pad_r_.data(), gcc_pad_i_.data(), gcc_corr_.data(),
                        gcc_lag_z_re_.data(), gcc_lag_z_im_.data());

    double sr_lag = static_cast<double>(sr_) * static_cast<double>(gcc_up_);
    size_t k_max = std::min(gcc_lag_nfft_ / 2 - 2,
                            std::max<size_t>(8, static_cast<size_t>(std::ceil(max_d_ms * sr_lag / 1000.0))));

    // Scan [-k_max .. +k_max] for peak correlation & PSR (zero heap allocations!)
    int best_lag = 0;
    double best_signed = 0.0;
    double best_abs = 0.0;
    double sum_abs = 0.0;
    size_t cnt_lags = 2 * k_max + 1;
    int pol_mode = static_cast<int>(std::llround(params.polarity_mode));

    auto corr_at = [&](int lag) -> double {
        size_t idx = (lag < 0) ? (gcc_lag_nfft_ - static_cast<size_t>(-lag)) : static_cast<size_t>(lag);
        return gcc_corr_[idx];
    };

    for (int lag = -static_cast<int>(k_max); lag <= static_cast<int>(k_max); ++lag) {
        double v = corr_at(lag);
        double a = std::abs(v);
        sum_abs += a;
        double score = (pol_mode == 1) ? v : ((pol_mode == 2) ? -v : a);
        if (score > best_abs) {
            best_abs = score;
            best_signed = v;
            best_lag = lag;
        }
    }
    double mean_abs = sum_abs / static_cast<double>(std::max<size_t>(1, cnt_lags)) + 1e-12;
    double psr = best_abs / mean_abs;

    double psr_gate = is_az ? 4.2 : 6.2;
    if (psr > psr_gate && best_abs > 1e-9) {
        int cand_pol = (pol_mode == 1) ? 1 : ((pol_mode == 2) ? -1 : (best_signed >= 0.0 ? 1 : -1));
        // Hysteresis polarity lock so polarity never flickers on brief transients
        if (pol_mode != 0) {
            pol_locked_ = cand_pol;
            pol_vote_ema_ = static_cast<double>(cand_pol);
        } else {
            double vote = (best_signed >= 0.0 ? 1.0 : -1.0) * std::min(1.0, (psr - (psr_gate - 0.2)) / 5.0);
            pol_vote_ema_ = 0.85 * pol_vote_ema_ + 0.15 * vote;
            if (pol_vote_ema_ > 0.25) pol_locked_ = 1;
            else if (pol_vote_ema_ < -0.25) pol_locked_ = -1;
        }

        // Parabolic sub-sample lag refinement
        double val = cand_pol * best_signed;
        double frac = 0.0;
        if (best_lag > -static_cast<int>(k_max) && best_lag < static_cast<int>(k_max)) {
            double cm = cand_pol * corr_at(best_lag - 1);
            double cp = cand_pol * corr_at(best_lag + 1);
            double den = cm - 2.0 * val + cp;
            if (den < -1e-12) frac = std::max(-0.5, std::min(0.5, 0.5 * (cm - cp) / den));
        }
        double obs_samp = (static_cast<double>(best_lag) + frac) / static_cast<double>(gcc_up_);
        double max_samp = max_d_ms * static_cast<double>(sr_) / 1000.0;
        obs_samp = std::max(-max_samp, std::min(max_samp, obs_samp));

        // Slew-limited adaptive delay update (snaps fast on large initial acquisition, glides smoothly on movement)
        double conf = std::max(0.0, std::min(1.0, (psr - psr_gate) / 9.0));
        double diff = obs_samp - tau_target_samp_;
        double hop_s = static_cast<double>(gcc_hop_) / static_cast<double>(sr_);
        // If strong jump during initial acquisition (cur_coherence_ < 0.35 or psr > 8), allow rapid lock
        double max_vel_ms_s = is_az ? 4.0 : 18.0;
        if (psr > 7.5 && std::abs(diff) > 0.0005 * sr_) max_vel_ms_s = 180.0;
        double max_step = (max_vel_ms_s * hop_s / 1000.0) * static_cast<double>(sr_);
        double delta = std::max(-max_step, std::min(max_step, diff * (0.15 + 0.45 * conf)));
        tau_target_samp_ = std::max(-max_samp, std::min(max_samp, tau_target_samp_ + delta));

        traj_ms_hist_[traj_write_] = static_cast<float>((tau_cur_samp_ * 1000.0) / static_cast<double>(sr_));
        traj_conf_hist_[traj_write_] = static_cast<float>(conf);
        traj_write_ = (traj_write_ + 1) % kUiTrajPoints;
    }

    publish_telemetry(active);
}

void OnlinePhaseAligner::run_allpass_frame(const PluginParams& params) noexcept {
    const bool is_az = (params.mode >= 0.5);
    const auto& bmask = is_az ? ap_bmask_az_ : ap_bmask_dyn_;
    const bool dyn_on = !is_az && (params.dynamic_phase >= 0.5);
    const double strength = std::max(0.0, std::min(1.0, params.phase_strength));

    for (size_t i = 0; i < ap_nfft_; ++i) ap_frame_[i] = ap_ref_in_[i] * ap_win_[i];
    ap_plan_.rfft(ap_frame_.data(), ap_nfft_, ap_xr_.data(), ap_xi_.data(), ap_z_re_.data(), ap_z_im_.data());

    for (size_t i = 0; i < ap_nfft_; ++i) ap_frame_[i] = ap_tgt_in_[i] * ap_win_[i];
    ap_plan_.rfft(ap_frame_.data(), ap_nfft_, ap_yr_.data(), ap_yi_.data(), ap_z_re_.data(), ap_z_im_.data());

    double ex = 1e-18, ey = 1e-18;
    for (size_t k = 0; k < ap_bins_; ++k) {
        ex += ap_xr_[k] * ap_xr_[k] + ap_xi_[k] * ap_xi_[k];
        ey += ap_yr_[k] * ap_yr_[k] + ap_yi_[k] * ap_yi_[k];
    }
    bool active = (ex > 1e-11 && ey > 1e-11);

    // Causal exponential Welch smoothing: local tau ~ 180 ms (tracks head turns), global tau ~ 2.5 s (anchor)
    double hop_s = static_cast<double>(ap_hop_) / static_cast<double>(sr_);
    double a_loc = std::exp(-hop_s / 0.18);
    double b_loc = 1.0 - a_loc;
    double a_glob = std::exp(-hop_s / 2.50);
    double b_glob = 1.0 - a_glob;

    if (active && params.freeze < 0.5) {
        for (size_t k = 0; k < ap_bins_; ++k) {
            double xr = ap_xr_[k], xi = ap_xi_[k], yr = ap_yr_[k], yi = ap_yi_[k];
            double rxy = xr * yr + xi * yi;
            double ixy = xr * yi - xi * yr;
            double pxx = xr * xr + xi * xi;
            double pyy = yr * yr + yi * yi;
            ap_sxy_r_[k] = a_loc * ap_sxy_r_[k] + b_loc * rxy;
            ap_sxy_i_[k] = a_loc * ap_sxy_i_[k] + b_loc * ixy;
            ap_sxx_[k] = a_loc * ap_sxx_[k] + b_loc * pxx;
            ap_syy_[k] = a_loc * ap_syy_[k] + b_loc * pyy;

            ap_sxy_g_r_[k] = a_glob * ap_sxy_g_r_[k] + b_glob * rxy;
            ap_sxy_g_i_[k] = a_glob * ap_sxy_g_i_[k] + b_glob * ixy;
            ap_sxx_g_[k] = a_glob * ap_sxx_g_[k] + b_glob * pxx;
            ap_syy_g_[k] = a_glob * ap_syy_g_[k] + b_glob * pyy;
        }
    }

    if (strength > 1e-4) {
        for (size_t k = 0; k < ap_bins_; ++k) {
            double sr_r = dyn_on ? ap_sxy_r_[k] : ap_sxy_g_r_[k];
            double sr_i = dyn_on ? ap_sxy_i_[k] : ap_sxy_g_i_[k];
            double sxx = dyn_on ? ap_sxx_[k] : ap_sxx_g_[k];
            double syy = dyn_on ? ap_syy_[k] : ap_syy_g_[k];
            double mag = std::hypot(sr_r, sr_i);
            double coh = std::max(0.0, std::min(1.0, (mag * mag) / (sxx * syy + 1e-18)));
            double w = std::pow(std::max(0.0, std::min(1.0, (coh - 0.14) / 0.34)), 1.15) * bmask[k] * strength;
            double inv_m = 1.0 / (mag + 1e-18);
            ap_zb_r_[k] = w * (sr_r * inv_m) + (1.0 - w);
            ap_zb_i_[k] = w * (-sr_i * inv_m);
        }

        // Allocation-free 36-knot log-frequency smooth -> strict unit magnitude |H(t,f)| == 1.0
        for (size_t m = 0; m < kNumKnots; ++m) {
            const auto& sp = knot_spans_[m];
            double ar = 0.0, ai = 0.0;
            for (size_t j = sp.lo; j < sp.hi; ++j) {
                double w = sp.weights[j - sp.lo];
                ar += ap_zb_r_[j] * w;
                ai += ap_zb_i_[j] * w;
            }
            knot_r_[m] = ar;
            knot_i_[m] = ai;
        }
        double drift_sq = 0.0;
        size_t drift_cnt = 0;
        for (size_t k = 0; k < ap_bins_; ++k) {
            if (k == 0 || k == ap_bins_ - 1) {
                ap_ht_r_[k] = 1.0;
                ap_ht_i_[k] = 0.0;
                continue;
            }
            double sr_z = 1.0, si_z = 0.0;
            int md = bin_interp_mode_[k];
            if (md == 0) { sr_z = knot_r_[0]; si_z = knot_i_[0]; }
            else if (md == 1) { sr_z = knot_r_[kNumKnots - 1]; si_z = knot_i_[kNumKnots - 1]; }
            else {
                int j = bin_interp_idx_[k];
                double t = bin_interp_t_[k];
                sr_z = (1.0 - t) * knot_r_[j] + t * knot_r_[j + 1];
                si_z = (1.0 - t) * knot_i_[j] + t * knot_i_[j + 1];
            }
            double zm = std::hypot(sr_z, si_z);
            if (zm >= 1e-12) {
                ap_ht_r_[k] = sr_z / zm;
                ap_ht_i_[k] = si_z / zm;
            } else {
                ap_ht_r_[k] = 1.0;
                ap_ht_i_[k] = 0.0;
            }
            if (bmask[k] > 0.5) {
                double ang = std::atan2(ap_ht_i_[k], ap_ht_r_[k]) * (180.0 / kPi);
                drift_sq += ang * ang;
                ++drift_cnt;
            }
        }
        cur_drift_deg_ = (drift_cnt > 0) ? std::sqrt(drift_sq / static_cast<double>(drift_cnt)) : 0.0;

        for (size_t k = 0; k < ap_bins_; ++k) {
            double yr = ap_yr_[k], yi = ap_yi_[k];
            ap_rot_r_[k] = yr * ap_ht_r_[k] - yi * ap_ht_i_[k];
            ap_rot_i_[k] = yr * ap_ht_i_[k] + yi * ap_ht_r_[k];
        }
    } else {
        cur_drift_deg_ = 0.0;
        std::copy(ap_yr_.begin(), ap_yr_.end(), ap_rot_r_.begin());
        std::copy(ap_yi_.begin(), ap_yi_.end(), ap_rot_i_.begin());
    }

    // Update live After-alignment comb-notch spectrum & scalar coherence telemetry
    if (active) {
        double inv_r = 1.0 / std::sqrt(ex);
        double inv_t = 1.0 / std::sqrt(ey);
        double c_num = 0.0, c_den = 1e-18;
        for (size_t k = 1; k < ap_bins_ - 1; ++k) {
            if (bmask[k] > 0.5) {
                double rx = ap_xr_[k] * inv_r, ix = ap_xi_[k] * inv_r;
                double ry = ap_rot_r_[k] * inv_t, iy = ap_rot_i_[k] * inv_t;
                c_num += rx * ry + ix * iy;
                c_den += std::sqrt((rx * rx + ix * ix) * (ry * ry + iy * iy)) + 1e-18;
            }
        }
        cur_coherence_ = 0.85 * cur_coherence_ + 0.15 * std::max(-1.0, std::min(1.0, c_num / c_den));

        double bef_s_tot = 1e-18, bef_i_tot = 1e-18, aft_s_tot = 1e-18, aft_i_tot = 1e-18;
        const float band_lo = is_az ? 2000.0f : 150.0f;
        const float band_hi = is_az ? 12000.0f : 4500.0f;
        for (size_t b = 0; b < kUiSpecBands; ++b) {
            double as = 0.0, ai = 0.0;
            for (size_t k = spec_bin_lo_[b]; k <= spec_bin_hi_[b]; ++k) {
                double rx = ap_xr_[k] * inv_r, ix = ap_xi_[k] * inv_r;
                double ry = ap_rot_r_[k] * inv_t, iy = ap_rot_i_[k] * inv_t;
                double sr_s = rx + ry, si_s = ix + iy;
                as += sr_s * sr_s + si_s * si_s;
                ai += rx * rx + ix * ix + ry * ry + iy * iy;
            }
            spec_aft_sum_[b] = 0.90 * spec_aft_sum_[b] + 0.10 * as;
            spec_aft_inc_[b] = 0.90 * spec_aft_inc_[b] + 0.10 * ai;
            if (spec_freqs_hz_[b] >= band_lo && spec_freqs_hz_[b] <= band_hi) {
                bef_s_tot += spec_bef_sum_[b]; bef_i_tot += spec_bef_inc_[b];
                aft_s_tot += spec_aft_sum_[b]; aft_i_tot += spec_aft_inc_[b];
            }
        }
        cur_gain_before_db_ = 10.0 * std::log10(bef_s_tot / bef_i_tot);
        cur_gain_after_db_ = 10.0 * std::log10(aft_s_tot / aft_i_tot);
    }

    // Exact 75% sqrt-Hann COLA synthesis for BOTH ref (identity delay-matched) and tgt (rotated)
    ap_plan_.irfft(ap_xr_.data(), ap_xi_.data(), ap_frame_.data(), ap_z_re_.data(), ap_z_im_.data());
    for (size_t i = 0; i < ap_nfft_; ++i) ap_ref_ola_[i] += ap_frame_[i] * ap_win_[i];

    ap_plan_.irfft(ap_rot_r_.data(), ap_rot_i_.data(), ap_frame_.data(), ap_z_re_.data(), ap_z_im_.data());
    for (size_t i = 0; i < ap_nfft_; ++i) ap_tgt_ola_[i] += ap_frame_[i] * ap_win_[i];

    // 4 overlapping periodic Hann windows sum to exactly 2.0 everywhere
    for (size_t i = 0; i < ap_hop_; ++i) {
        ap_ref_out_fifo_[i] = 0.5 * ap_ref_ola_[i];
        ap_tgt_out_fifo_[i] = 0.5 * ap_tgt_ola_[i];
    }
    std::memmove(ap_ref_ola_.data(), ap_ref_ola_.data() + ap_hop_, sizeof(double) * (ap_nfft_ - ap_hop_));
    std::memset(ap_ref_ola_.data() + (ap_nfft_ - ap_hop_), 0, sizeof(double) * ap_hop_);
    std::memmove(ap_tgt_ola_.data(), ap_tgt_ola_.data() + ap_hop_, sizeof(double) * (ap_nfft_ - ap_hop_));
    std::memset(ap_tgt_ola_.data() + (ap_nfft_ - ap_hop_), 0, sizeof(double) * ap_hop_);
}

void OnlinePhaseAligner::publish_telemetry(bool active) noexcept {
    LiveTelemetry& dst = telem_slots_[telem_write_idx_];
    dst.delay_ms = (tau_cur_samp_ * 1000.0) / static_cast<double>(sr_);
    dst.polarity = pol_locked_;
    dst.coherence = cur_coherence_;
    dst.sum_gain_before_db = cur_gain_before_db_;
    dst.sum_gain_after_db = cur_gain_after_db_;
    dst.dynamic_phase_drift_deg = cur_drift_deg_;
    dst.signal_active = active;
    dst.ara_active = false;
    dst.traj_ms = traj_ms_hist_;
    dst.traj_conf = traj_conf_hist_;
    dst.traj_write_idx = traj_write_;
    dst.spec_freqs_hz = spec_freqs_hz_;
    for (size_t b = 0; b < kUiSpecBands; ++b) {
        double db_b = 10.0 * std::log10((spec_bef_sum_[b] + 1e-18) / (spec_bef_inc_[b] + 1e-18));
        double db_a = 10.0 * std::log10((spec_aft_sum_[b] + 1e-18) / (spec_aft_inc_[b] + 1e-18));
        dst.spec_before_db[b] = static_cast<float>(std::max(-14.0, std::min(3.5, db_b)));
        dst.spec_after_db[b] = static_cast<float>(std::max(-14.0, std::min(3.5, db_a)));
    }

    uint32_t prev = telem_shared_.exchange((telem_write_idx_ & 3u) | 4u, std::memory_order_acq_rel);
    telem_write_idx_ = prev & 3u;
}

LiveTelemetry OnlinePhaseAligner::read_telemetry() const noexcept {
    std::lock_guard<std::mutex> lk(telem_read_mu_);
    uint32_t cur = telem_shared_.load(std::memory_order_acquire);
    if ((cur & 4u) != 0u) {
        uint32_t prev = telem_shared_.exchange(telem_read_idx_ & 3u, std::memory_order_acq_rel);
        telem_read_idx_ = prev & 3u;
    }
    return telem_slots_[telem_read_idx_];
}

void OnlinePhaseAligner::process_block(const double* ref_in, const double* tgt_in,
                                       double* ref_aligned_out, double* tgt_aligned_out,
                                       size_t n_frames, const PluginParams& params) noexcept {
    int cur_mode = (params.mode >= 0.5) ? 1 : 0;
    if (cur_mode != last_mode_) {
        // Lock-free, allocation-free full estimator state reset on mode switch
        last_mode_ = cur_mode;
        tau_target_samp_ = 0.0;
        pol_vote_ema_ = 0.0;
        pol_locked_ = 1;
        peak_ref_db_ = -60.0;
        peak_tgt_db_ = -60.0;
        cur_coherence_ = 0.0;
        cur_gain_before_db_ = 0.0;
        cur_gain_after_db_ = 0.0;
        cur_drift_deg_ = 0.0;
        std::fill(gcc_sxy_r_.begin(), gcc_sxy_r_.end(), 0.0);
        std::fill(gcc_sxy_i_.begin(), gcc_sxy_i_.end(), 0.0);
        std::fill(gcc_sxx_.begin(), gcc_sxx_.end(), 0.0);
        std::fill(gcc_syy_.begin(), gcc_syy_.end(), 0.0);
        std::fill(ap_sxy_r_.begin(), ap_sxy_r_.end(), 0.0);
        std::fill(ap_sxy_i_.begin(), ap_sxy_i_.end(), 0.0);
        std::fill(ap_sxx_.begin(), ap_sxx_.end(), 0.0);
        std::fill(ap_syy_.begin(), ap_syy_.end(), 0.0);
        std::fill(ap_sxy_g_r_.begin(), ap_sxy_g_r_.end(), 0.0);
        std::fill(ap_sxy_g_i_.begin(), ap_sxy_g_i_.end(), 0.0);
        std::fill(ap_sxx_g_.begin(), ap_sxx_g_.end(), 0.0);
        std::fill(ap_syy_g_.begin(), ap_syy_g_.end(), 0.0);
        spec_bef_sum_.fill(1e-12);
        spec_bef_inc_.fill(1e-12);
        spec_aft_sum_.fill(1e-12);
        spec_aft_inc_.fill(1e-12);
        publish_telemetry(false);
    }

    // Per-sample smoothers: 15 ms delay glide, 12 ms polarity crossfade (zero clicks/zipper!)
    const double tau_alpha = 1.0 - std::exp(-1.0 / std::max(32.0, 0.015 * sr_));
    const double pol_step = 1.0 / std::max(32.0, 0.012 * sr_);

    for (size_t i = 0; i < n_frames; ++i) {
        double r = (ref_in && std::isfinite(ref_in[i])) ? ref_in[i] : 0.0;
        double t = (tgt_in && std::isfinite(tgt_in[i])) ? tgt_in[i] : 0.0;

        // 1. Feed circular rings & GCC-PHAT FIFOs
        ref_ring_[ring_write_] = r;
        tgt_ring_[ring_write_] = t;

        gcc_ref_fifo_[gcc_fifo_pos_] = r;
        gcc_tgt_fifo_[gcc_fifo_pos_] = t;
        gcc_fifo_pos_ = (gcc_fifo_pos_ + 1) & (gcc_nfft_ - 1);
        if (++gcc_hop_cnt_ >= gcc_hop_) {
            gcc_hop_cnt_ = 0;
            run_gcc_frame(params);
        }

        // 2. Smooth fractional delay & polarity
        tau_cur_samp_ += tau_alpha * (tau_target_samp_ - tau_cur_samp_);
        double pol_tgt = static_cast<double>(pol_locked_);
        double dp = pol_tgt - pol_gain_cur_;
        if (std::abs(dp) <= pol_step) pol_gain_cur_ = pol_tgt;
        else pol_gain_cur_ += (dp > 0.0 ? pol_step : -pol_step);

        // Read ref at fixed lookahead L_delay
        double ref_del = ref_ring_[(ring_write_ - delay_lookahead_) & ring_mask_];

        // Read tgt at fractional delay d_read = L_delay - tau_cur_samp_ via 8-tap Kaiser-sinc
        double d_read = static_cast<double>(delay_lookahead_) - tau_cur_samp_;
        double u = static_cast<double>(ring_write_) - d_read;
        int64_t i0 = static_cast<int64_t>(std::floor(u));
        double frac = u - static_cast<double>(i0);
        double pf_full = frac * static_cast<double>(kRtSincPhases);
        size_t p0 = static_cast<size_t>(std::max(0, std::min<int>(static_cast<int>(kRtSincPhases) - 1,
                                                                  static_cast<int>(std::floor(pf_full)))));
        double pf = pf_full - static_cast<double>(p0);
        double om = 1.0 - pf;
        const double* row0 = &rt_sinc_tbl_[p0 * kRtSincTaps];
        const double* row1 = row0 + kRtSincTaps;
        double acc0 = 0.0, acc1 = 0.0;
        for (size_t j = 0; j < kRtSincTaps; ++j) {
            int64_t off = -static_cast<int64_t>(kRtSincHalf) + 1 + static_cast<int64_t>(j);
            double s = tgt_ring_[static_cast<size_t>(i0 + off) & ring_mask_];
            acc0 += s * row0[j];
            acc1 += s * row1[j];
        }
        double tgt_time = (om * acc0 + pf * acc1) * pol_gain_cur_;

        ring_write_ = (ring_write_ + 1) & ring_mask_;

        // 3. Causal 75% COLA STFT Dynamic Spectral Allpass Stage
        double r_out = ap_ref_out_fifo_[ap_out_pos_];
        double t_out = ap_tgt_out_fifo_[ap_out_pos_];
        ap_ref_in_[ap_nfft_ - ap_hop_ + ap_out_pos_] = ref_del;
        ap_tgt_in_[ap_nfft_ - ap_hop_ + ap_out_pos_] = tgt_time;
        ++ap_out_pos_;
        if (ap_out_pos_ == ap_hop_) {
            run_allpass_frame(params);
            std::memmove(ap_ref_in_.data(), ap_ref_in_.data() + ap_hop_, sizeof(double) * (ap_nfft_ - ap_hop_));
            std::memmove(ap_tgt_in_.data(), ap_tgt_in_.data() + ap_hop_, sizeof(double) * (ap_nfft_ - ap_hop_));
            ap_out_pos_ = 0;
        }

        if (ref_aligned_out) ref_aligned_out[i] = r_out;
        if (tgt_aligned_out) tgt_aligned_out[i] = t_out;
    }
}

}  // namespace phase_match
