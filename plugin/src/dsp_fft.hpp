#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace phase_match {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

inline size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

struct FftPlan {
    size_t n = 0;
    std::vector<size_t> bitrev;
    std::vector<double> cos_t;
    std::vector<double> sin_t;

    explicit FftPlan(size_t size = 0) {
        if (size > 0) init(size);
    }

    void init(size_t size) {
        if (size == n) return;
        n = size;
        bitrev.assign(n, 0);
        size_t logn = 0;
        while ((size_t(1) << logn) < n) ++logn;
        for (size_t i = 0; i < n; ++i) {
            size_t r = 0;
            for (size_t b = 0; b < logn; ++b) {
                if (i & (size_t(1) << b)) r |= (size_t(1) << (logn - 1 - b));
            }
            bitrev[i] = r;
        }
        cos_t.resize(n / 2);
        sin_t.resize(n / 2);
        for (size_t k = 0; k < n / 2; ++k) {
            double ang = -kTwoPi * static_cast<double>(k) / static_cast<double>(n);
            cos_t[k] = std::cos(ang);
            sin_t[k] = std::sin(ang);
        }
    }

    void transform(double* re, double* im, bool inverse) const {
        for (size_t i = 0; i < n; ++i) {
            size_t j = bitrev[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            size_t half = len >> 1;
            size_t step = n / len;
            for (size_t i = 0; i < n; i += len) {
                size_t tw = 0;
                for (size_t j = 0; j < half; ++j) {
                    double wr = cos_t[tw];
                    double wi = inverse ? -sin_t[tw] : sin_t[tw];
                    tw += step;
                    size_t u = i + j;
                    size_t v = u + half;
                    double tr = wr * re[v] - wi * im[v];
                    double ti = wr * im[v] + wi * re[v];
                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
            }
        }
        if (inverse) {
            double inv_n = 1.0 / static_cast<double>(n);
            for (size_t i = 0; i < n; ++i) {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
};

struct RealFftPlan {
    size_t n = 0;
    size_t half = 0;
    FftPlan cplan;
    std::vector<double> w_re;
    std::vector<double> w_im;

    explicit RealFftPlan(size_t size = 0) {
        if (size > 0) init(size);
    }

    void init(size_t size) {
        if (size == n) return;
        n = size;
        half = size / 2;
        cplan.init(half);
        w_re.resize(half);
        w_im.resize(half);
        for (size_t k = 0; k < half; ++k) {
            double ang = -kTwoPi * static_cast<double>(k) / static_cast<double>(n);
            w_re[k] = std::cos(ang);
            w_im[k] = std::sin(ang);
        }
    }

    void rfft(const double* x, size_t x_len, double* out_re, double* out_im,
              double* z_re, double* z_im) const {
        for (size_t k = 0; k < half; ++k) {
            size_t e = 2 * k;
            z_re[k] = (e < x_len) ? x[e] : 0.0;
            z_im[k] = (e + 1 < x_len) ? x[e + 1] : 0.0;
        }
        cplan.transform(z_re, z_im, false);
        out_re[0] = z_re[0] + z_im[0];
        out_im[0] = 0.0;
        out_re[half] = z_re[0] - z_im[0];
        out_im[half] = 0.0;
        for (size_t k = 1; k < half; ++k) {
            size_t mk = half - k;
            double zr = z_re[k], zi = z_im[k];
            double zmr = z_re[mk], zmi = z_im[mk];
            double er = 0.5 * (zr + zmr);
            double ei = 0.5 * (zi - zmi);
            double or_ = 0.5 * (zi + zmi);
            double oi = 0.5 * (zmr - zr);
            double wr = w_re[k], wi = w_im[k];
            double tr = wr * or_ - wi * oi;
            double ti = wr * oi + wi * or_;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
        }
    }

    void irfft(const double* in_re, const double* in_im, double* out,
               double* z_re, double* z_im) const {
        z_re[0] = 0.5 * (in_re[0] + in_re[half]);
        z_im[0] = 0.5 * (in_re[0] - in_re[half]);
        for (size_t k = 1; k < half; ++k) {
            size_t mk = half - k;
            double xr = in_re[k], xi = in_im[k];
            double xmr = in_re[mk], xmi = -in_im[mk];
            double er = 0.5 * (xr + xmr);
            double ei = 0.5 * (xi + xmi);
            double dr = xr - xmr;
            double di = xi - xmi;
            double wr = w_re[k], wi = -w_im[k];
            double od_r = 0.5 * (dr * wr - di * wi);
            double od_i = 0.5 * (dr * wi + di * wr);
            z_re[k] = er - od_i;
            z_im[k] = ei + od_r;
        }
        cplan.transform(z_re, z_im, true);
        for (size_t k = 0; k < half; ++k) {
            out[2 * k] = z_re[k];
            out[2 * k + 1] = z_im[k];
        }
    }
};

inline std::vector<double> fft_convolve_same(const std::vector<double>& x, const std::vector<double>& h) {
    const size_t nx = x.size();
    const size_t nh = h.size();
    if (nx == 0 || nh == 0) return std::vector<double>(nx, 0.0);
    const size_t start = (nh - 1) / 2;
    const size_t ola_fft = next_pow2(std::max<size_t>(4 * nh, 4096));
    const size_t step = ola_fft - nh + 1;

    RealFftPlan plan(ola_fft);
    const size_t bins = ola_fft / 2 + 1;
    std::vector<double> z_re(ola_fft / 2), z_im(ola_fft / 2);
    std::vector<double> h_re(bins), h_im(bins);
    plan.rfft(h.data(), nh, h_re.data(), h_im.data(), z_re.data(), z_im.data());

    std::vector<double> x_re(bins), x_im(bins), y_blk(ola_fft);
    std::vector<double> out(nx, 0.0);

    for (size_t pos = 0; pos < nx; pos += step) {
        size_t chunk = std::min(step, nx - pos);
        plan.rfft(x.data() + pos, chunk, x_re.data(), x_im.data(), z_re.data(), z_im.data());
        for (size_t k = 0; k < bins; ++k) {
            double xr = x_re[k], xi = x_im[k];
            double hr = h_re[k], hi = h_im[k];
            x_re[k] = xr * hr - xi * hi;
            x_im[k] = xr * hi + xi * hr;
        }
        plan.irfft(x_re.data(), x_im.data(), y_blk.data(), z_re.data(), z_im.data());
        int64_t out_start = static_cast<int64_t>(pos) - static_cast<int64_t>(start);
        size_t i0 = (out_start < 0) ? static_cast<size_t>(-out_start) : 0;
        size_t i1 = std::min<size_t>(ola_fft, static_cast<size_t>(static_cast<int64_t>(nx) - out_start));
        for (size_t i = i0; i < i1; ++i) {
            out[static_cast<size_t>(out_start + static_cast<int64_t>(i))] += y_blk[i];
        }
    }
    return out;
}

}  // namespace phase_match
