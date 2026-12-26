#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "dsp_fft.hpp"
#include "plugin_state.hpp"

namespace phase_match {

enum class AlignMode {
    Dynamic = 0,
    Static = 1,
    Azimuth = 2,
};

struct CoherenceMetrics {
    double sum_gain_db = 0.0;
    double band_sum_gain_db = 0.0;
    double phase_cos = 0.0;
    double comb_notch_db = 0.0;
    double hf_sum_gain_db = 0.0;
};

struct AlignOptions {
    AlignMode mode = AlignMode::Dynamic;
    double max_delay_ms = -1.0;  // <0 uses mode default (25 dynamic, 30 static, 3 azimuth)
    bool spectral_phase = true;
    bool dynamic_phase = true;
    double phase_strength = 1.0;
    double blend_target = 0.5;
    int polarity_override = 0;  // 0=auto, +1=force positive, -1=force negative
    const std::vector<double>* external_weights = nullptr;
};

struct PhaseMatchResult {
    std::vector<double> aligned_target;
    std::vector<double> aligned_sum;
    std::vector<double> delay_times_s;
    std::vector<double> delay_ms;
    std::vector<double> confidence;
    int polarity = 1;
    double mean_delay_ms = 0.0;
    double delay_range_ms = 0.0;
    double max_slope_ms_s = 0.0;
    double dynamic_phase_drift_deg = 0.0;
    std::vector<double> allpass_fir;
    CoherenceMetrics metrics_before;
    CoherenceMetrics metrics_after;
    double solve_time_ms = 0.0;
};

// Sanitize NaN/Inf and extreme amplitudes
std::vector<double> sanitize_audio(const std::vector<double>& x);

// 16-tap Kaiser-sinc variable fractional delay
std::vector<double> resample_variable_delay(const std::vector<double>& audio,
                                            const std::vector<double>& delay_samples);

// Exact linear-sinc resampler (matching TS/Python)
std::vector<double> resample_linear_sinc(const std::vector<double>& x, int orig_sr, int target_sr);

// Offline coherence metrics
CoherenceMetrics compute_coherence_metrics(const std::vector<double>& ref,
                                           const std::vector<double>& tgt,
                                           int sr, double f_lo = 150.0, double f_hi = 4500.0);

// Global Tukey-windowed unit-magnitude allpass FIR
std::vector<double> estimate_allpass_phase_fir(const std::vector<double>& ref,
                                               const std::vector<double>& tgt_time_aligned,
                                               int sr, double f_lo = 55.0, double f_hi = 7500.0,
                                               double strength = 1.0);

// Apply centered zero-phase/allpass FIR to signal (same length)
std::vector<double> apply_allpass_fir(const std::vector<double>& x, const std::vector<double>& fir);

// True time-varying unit-magnitude spectral allpass phase
std::vector<double> apply_dynamic_allpass_phase(const std::vector<double>& ref,
                                                const std::vector<double>& tgt_time_aligned,
                                                int sr, double f_lo, double f_hi, double strength,
                                                double sigma_s, double* out_drift_deg = nullptr,
                                                std::vector<double>* out_global_fir = nullptr);

// Full offline v2 solver (used by ARA2 + CLI parity)
PhaseMatchResult align_pair(const std::vector<double>& ref_audio,
                            const std::vector<double>& tgt_audio,
                            int sr, const AlignOptions& opts = AlignOptions{});

// WAV loader/writer for plugin Ref WAV & verification tests (PCM 16/24/32 + IEEE float32)
bool load_wav_channels(const std::string& path, std::vector<std::vector<double>>& channels, int& sr);
bool load_wav_mono(const std::string& path, std::vector<double>& mono, int& sr);
bool save_wav_24(const std::string& path, const std::vector<std::vector<double>>& channels, int sr);

// Strictly lock-free, allocation-free Real-Time Adaptive Phase & Dynamic Allpass Aligner.
// Constant PDC latency: delay_lookahead + ap_nfft. Zero glitches on parameter automation.
class OnlinePhaseAligner {
public:
    OnlinePhaseAligner() = default;

    void prepare(int sample_rate);
    void reset();
    int latency_samples() const noexcept { return static_cast<int>(delay_lookahead_ + ap_latency_); }

    // Process one audio block strictly lock-free & allocation-free.
    // Input: ref_in[n], tgt_in[n].
    // Output: ref_aligned_out[n] (delay-matched to exact latency), tgt_aligned_out[n] (time + polarity + dynamic phase aligned!).
    void process_block(const double* ref_in, const double* tgt_in,
                       double* ref_aligned_out, double* tgt_aligned_out,
                       size_t n_frames, const PluginParams& params) noexcept;

    // Wait-free audio-producer triple-buffered telemetry snapshot (zero ARM64 data races)
    LiveTelemetry read_telemetry() const noexcept;

private:
    void run_gcc_frame(const PluginParams& params) noexcept;
    void run_allpass_frame(const PluginParams& params) noexcept;
    void publish_telemetry(bool active) noexcept;

    int sr_ = 48000;
    size_t delay_lookahead_ = 1440;  // 30 ms @ 48 kHz
    size_t ring_size_ = 4096;
    size_t ring_mask_ = 4095;

    // Circular delay buffers for ref (fixed lookahead) and tgt (variable fractional read)
    std::vector<double> ref_ring_;
    std::vector<double> tgt_ring_;
    size_t ring_write_ = 0;

    // 8-tap Kaiser-sinc LUT (256 fractional phases) for glitch-free real-time fractional delay
    static constexpr size_t kRtSincHalf = 4;
    static constexpr size_t kRtSincTaps = 8;
    static constexpr size_t kRtSincPhases = 256;
    std::vector<double> rt_sinc_tbl_;

    // Real-time GCC-PHAT delay & polarity estimator state
    size_t gcc_nfft_ = 2048;
    size_t gcc_hop_ = 512;
    size_t gcc_up_ = 2;
    size_t gcc_lag_nfft_ = 4096;
    size_t gcc_bins_ = 1025;
    RealFftPlan gcc_plan_;
    RealFftPlan gcc_lag_plan_;
    std::vector<double> gcc_win_;
    std::vector<double> gcc_ref_fifo_;
    std::vector<double> gcc_tgt_fifo_;
    size_t gcc_fifo_pos_ = 0;
    size_t gcc_hop_cnt_ = 0;

    std::vector<double> gcc_frame_buf_, gcc_z_re_, gcc_z_im_, gcc_lag_z_re_, gcc_lag_z_im_;
    std::vector<double> gcc_xr_, gcc_xi_, gcc_yr_, gcc_yi_;
    std::vector<double> gcc_sxy_r_, gcc_sxy_i_, gcc_sxx_, gcc_syy_;
    std::vector<double> gcc_pad_r_, gcc_pad_i_, gcc_corr_;
    std::vector<double> gcc_bmask_dyn_, gcc_bmask_az_;

    // Tracker state
    double tau_target_samp_ = 0.0;
    double tau_cur_samp_ = 0.0;
    double pol_vote_ema_ = 0.0;
    int pol_locked_ = 1;
    double pol_gain_cur_ = 1.0;
    double peak_ref_db_ = -60.0;
    double peak_tgt_db_ = -60.0;
    double cur_coherence_ = 0.0;
    double cur_gain_before_db_ = 0.0;
    double cur_gain_after_db_ = 0.0;
    double cur_drift_deg_ = 0.0;
    int last_mode_ = 0;

    // Real-time causal STFT Dynamic Spectral Allpass Phase (75% sqrt-Hann COLA)
    size_t ap_nfft_ = 1024;
    size_t ap_hop_ = 256;
    size_t ap_latency_ = 1024;  // exact causal COLA latency = ap_nfft_
    size_t ap_bins_ = 513;
    size_t ap_klim_ = 513;
    RealFftPlan ap_plan_;
    std::vector<double> ap_win_;
    std::vector<double> ap_ref_in_, ap_tgt_in_, ap_ref_ola_, ap_tgt_ola_;
    std::vector<double> ap_ref_out_fifo_, ap_tgt_out_fifo_;
    size_t ap_in_pos_ = 0;
    size_t ap_out_pos_ = 0;
    std::vector<double> ap_frame_, ap_z_re_, ap_z_im_;
    std::vector<double> ap_xr_, ap_xi_, ap_yr_, ap_yi_, ap_rot_r_, ap_rot_i_;
    std::vector<double> ap_sxy_r_, ap_sxy_i_, ap_sxx_, ap_syy_;
    std::vector<double> ap_sxy_g_r_, ap_sxy_g_i_, ap_sxx_g_, ap_syy_g_;
    std::vector<double> ap_bmask_dyn_, ap_bmask_az_;
    std::vector<double> ap_zb_r_, ap_zb_i_, ap_ht_r_, ap_ht_i_;

    // Precomputed 36-knot log-frequency smoother (zero allocations on audio thread!)
    static constexpr size_t kNumKnots = 36;
    struct KnotSpan {
        size_t lo = 0;
        size_t hi = 0;
        std::vector<double> weights;
    };
    std::array<KnotSpan, kNumKnots> knot_spans_;
    std::vector<int> bin_interp_mode_;  // 0=lo, 1=hi, 2=lerp
    std::vector<int> bin_interp_idx_;
    std::vector<double> bin_interp_t_;
    std::array<double, kNumKnots> knot_r_{}, knot_i_{};

    // Live 48-band comb-notch spectrum telemetry (Before vs After)
    std::array<size_t, kUiSpecBands> spec_bin_lo_{}, spec_bin_hi_{};
    std::array<float, kUiSpecBands> spec_freqs_hz_{};
    std::array<double, kUiSpecBands> spec_bef_sum_{}, spec_bef_inc_{};
    std::array<double, kUiSpecBands> spec_aft_sum_{}, spec_aft_inc_{};

    // Wait-free single-producer triple buffer (audio writes exclusive slot then swaps atomically; UI never races)
    std::array<LiveTelemetry, 3> telem_slots_{};
    mutable std::atomic<uint32_t> telem_shared_{1u};  // bits [0..1] = middle slot idx, bit 2 = dirty
    uint32_t telem_write_idx_ = 0u;
    mutable uint32_t telem_read_idx_ = 2u;
    mutable std::mutex telem_read_mu_;
    std::array<float, kUiTrajPoints> traj_ms_hist_{};
    std::array<float, kUiTrajPoints> traj_conf_hist_{};
    uint32_t traj_write_ = 0;
};

}  // namespace phase_match
