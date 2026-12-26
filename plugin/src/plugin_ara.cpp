#include "plugin_ara.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "ARA_Library/Utilities/ARASamplePositionConversion.h"

namespace phase_match {

namespace {

LiveTelemetry build_offline_telemetry(const std::vector<double>& ref, const std::vector<double>& raw_tgt,
                                      const PhaseMatchResult& res, int sr) {
    LiveTelemetry t;
    t.ara_active = true;
    t.signal_active = true;
    t.delay_ms = res.mean_delay_ms;
    t.polarity = res.polarity;
    t.coherence = res.metrics_after.phase_cos;
    t.sum_gain_before_db = res.metrics_before.band_sum_gain_db;
    t.sum_gain_after_db = res.metrics_after.band_sum_gain_db;
    t.dynamic_phase_drift_deg = res.dynamic_phase_drift_deg;

    // Resample delay trajectory into kUiTrajPoints slots
    if (!res.delay_ms.empty()) {
        size_t n_src = res.delay_ms.size();
        for (size_t i = 0; i < kUiTrajPoints; ++i) {
            size_t idx = std::min(n_src - 1, (i * n_src) / kUiTrajPoints);
            t.traj_ms[i] = static_cast<float>(res.delay_ms[idx]);
            t.traj_conf[i] = (idx < res.confidence.size()) ? static_cast<float>(res.confidence[idx]) : 1.0f;
        }
        t.traj_write_idx = 0;
    }

    // Populate 48-band comb-notch spectrum Before vs After for FabFilter CoreGraphics display
    size_t n = std::min({ref.size(), raw_tgt.size(), res.aligned_target.size()});
    size_t n_fft = (sr <= 24000) ? 1024 : 2048;
    size_t hop = n_fft / 2;
    size_t bins = n_fft / 2 + 1;
    double df = static_cast<double>(sr) / static_cast<double>(n_fft);
    double f_lo = 80.0, f_hi = std::min(12000.0, sr * 0.44);
    double ls = std::log(f_lo), lspan = std::log(f_hi) - ls;
    double half_step = std::exp(0.5 * lspan / static_cast<double>(kUiSpecBands - 1));
    for (size_t b = 0; b < kUiSpecBands; ++b) {
        t.spec_freqs_hz[b] = static_cast<float>(std::exp(ls + (static_cast<double>(b) / (kUiSpecBands - 1)) * lspan));
    }

    if (n >= n_fft) {
        auto calc_rms = [&](const std::vector<double>& v) {
            double e = 1e-18;
            for (size_t i = 0; i < n; ++i) e += v[i] * v[i];
            return std::sqrt(e / static_cast<double>(n));
        };
        double ir = 1.0 / calc_rms(ref);
        double it0 = 1.0 / calc_rms(raw_tgt);
        double it1 = 1.0 / calc_rms(res.aligned_target);

        RealFftPlan plan(n_fft);
        std::vector<double> win(n_fft), frm(n_fft), zr(n_fft / 2), zi(n_fft / 2);
        for (size_t i = 0; i < n_fft; ++i) win[i] = 0.5 - 0.5 * std::cos(kTwoPi * i / static_cast<double>(n_fft));
        std::vector<double> xr(bins), xi(bins), yr0(bins), yi0(bins), yr1(bins), yi1(bins);
        std::vector<double> sb(bins, 1e-18), ib(bins, 1e-18), sa(bins, 1e-18), ia(bins, 1e-18);

        for (size_t pos = 0; pos + n_fft <= n; pos += hop) {
            for (size_t i = 0; i < n_fft; ++i) frm[i] = ref[pos + i] * ir * win[i];
            plan.rfft(frm.data(), n_fft, xr.data(), xi.data(), zr.data(), zi.data());
            for (size_t i = 0; i < n_fft; ++i) frm[i] = raw_tgt[pos + i] * it0 * win[i];
            plan.rfft(frm.data(), n_fft, yr0.data(), yi0.data(), zr.data(), zi.data());
            for (size_t i = 0; i < n_fft; ++i) frm[i] = res.aligned_target[pos + i] * it1 * win[i];
            plan.rfft(frm.data(), n_fft, yr1.data(), yi1.data(), zr.data(), zi.data());
            for (size_t k = 0; k < bins; ++k) {
                double sr0 = xr[k] + yr0[k], si0 = xi[k] + yi0[k];
                double sr1 = xr[k] + yr1[k], si1 = xi[k] + yi1[k];
                sb[k] += sr0 * sr0 + si0 * si0;
                ib[k] += xr[k] * xr[k] + xi[k] * xi[k] + yr0[k] * yr0[k] + yi0[k] * yi0[k];
                sa[k] += sr1 * sr1 + si1 * si1;
                ia[k] += xr[k] * xr[k] + xi[k] * xi[k] + yr1[k] * yr1[k] + yi1[k] * yi1[k];
            }
        }
        for (size_t b = 0; b < kUiSpecBands; ++b) {
            double fc = t.spec_freqs_hz[b];
            size_t k0 = static_cast<size_t>(std::max<long>(1, std::lround((fc / half_step) / df)));
            size_t k1 = static_cast<size_t>(std::min<long>(static_cast<long>(bins) - 1,
                                                           std::max<long>(static_cast<long>(k0), std::lround((fc * half_step) / df))));
            double n0 = 1e-18, d0 = 1e-18, n1 = 1e-18, d1 = 1e-18;
            for (size_t k = k0; k <= k1; ++k) {
                n0 += sb[k]; d0 += ib[k]; n1 += sa[k]; d1 += ia[k];
            }
            t.spec_before_db[b] = static_cast<float>(std::max(-14.0, std::min(3.5, 10.0 * std::log10(n0 / d0))));
            t.spec_after_db[b] = static_cast<float>(std::max(-14.0, std::min(3.5, 10.0 * std::log10(n1 / d1))));
        }
    }
    return t;
}

}  // namespace

PhaseMatchAraAudioSource::~PhaseMatchAraAudioSource() {
    active_snap_.store(nullptr, std::memory_order_release);
    retired_snaps_.clear();
    current_owned_.reset();
}

void PhaseMatchAraAudioSource::publish_snapshot(std::unique_ptr<AraAudioSnapshot> snap) {
    const AraAudioSnapshot* raw_ptr = snap.get();
    active_snap_.store(raw_ptr, std::memory_order_seq_cst);
    if (current_owned_) retired_snaps_.push_back(std::move(current_owned_));
    current_owned_ = std::move(snap);
}

void PhaseMatchAraAudioSource::reclaim_retired_when_quiescent() {
    retired_snaps_.clear();
}

void PhaseMatchAraAudioSource::clear_cache() {
    active_snap_.store(nullptr, std::memory_order_release);
    raw_ch_.clear();
    retired_snaps_.clear();
    current_owned_.reset();
}

void PhaseMatchAraAudioSource::set_raw_for_test(std::vector<std::vector<float>> raw, int sr) {
    sr_ = std::max(8000, sr);
    raw_ch_ = std::move(raw);
    auto snap = std::make_unique<AraAudioSnapshot>();
    snap->sr = sr_;
    snap->channels = raw_ch_;
    publish_snapshot(std::move(snap));
}

bool PhaseMatchAraAudioSource::load_from_host() {
    if (!isSampleAccessEnabled()) return false;
    try {
        const auto count = getSampleCount();
        const auto ch_count = getChannelCount();
        const double raw_sr = getSampleRate();
        if (!std::isfinite(raw_sr)) return false;
        const int sr_i = static_cast<int>(std::llround(raw_sr));
        if (count <= 0 || ch_count <= 0 || ch_count > 8 || sr_i < 8000 || sr_i > 384000) return false;

        const ARA::ARASampleCount max_samples = static_cast<ARA::ARASampleCount>(sr_i) * 120;
        const ARA::ARASampleCount n_read = std::min(count, max_samples);

        ARA::PlugIn::HostAudioReader reader(this);
        std::vector<std::vector<float>> tmp_ch(static_cast<size_t>(ch_count),
                                               std::vector<float>(static_cast<size_t>(n_read), 0.0f));
        std::vector<void*> ptrs(static_cast<size_t>(ch_count));

        constexpr ARA::ARASampleCount kChunk = 8192;
        ARA::ARASamplePosition pos = 0;
        while (pos < n_read) {
            ARA::ARASampleCount chunk = std::min(kChunk, n_read - pos);
            for (ARA::ARAChannelCount c = 0; c < ch_count; ++c) {
                ptrs[static_cast<size_t>(c)] = tmp_ch[static_cast<size_t>(c)].data() + pos;
            }
            if (!reader.readAudioSamples(pos, chunk, ptrs.data())) {
                return false;
            }
            pos += chunk;
        }
        sr_ = sr_i;
        raw_ch_ = std::move(tmp_ch);
        auto snap = std::make_unique<AraAudioSnapshot>();
        snap->sr = sr_;
        snap->channels = raw_ch_;
        publish_snapshot(std::move(snap));
        return true;
    } catch (...) {
        return false;
    }
}

void PhaseMatchAraAudioSource::render_aligned(const PluginParams& params,
                                              const std::vector<double>& external_ref_mono,
                                              int external_ref_sr) {
    if (!has_raw()) return;
    if (params.bypass >= 0.5) {
        auto snap = std::make_unique<AraAudioSnapshot>();
        snap->sr = sr_;
        snap->channels = raw_ch_;
        publish_snapshot(std::move(snap));
        return;
    }

    const size_t n_ch = raw_ch_.size();
    const size_t n_s = raw_ch_[0].size();
    if (n_s < static_cast<size_t>(0.25 * sr_)) {
        auto snap = std::make_unique<AraAudioSnapshot>();
        snap->sr = sr_;
        snap->channels = raw_ch_;
        publish_snapshot(std::move(snap));
        return;
    }

    AlignOptions opts;
    opts.mode = (params.mode >= 0.5) ? AlignMode::Azimuth : AlignMode::Dynamic;
    opts.max_delay_ms = (opts.mode == AlignMode::Azimuth) ? std::min(params.max_delay_ms, 4.0) : params.max_delay_ms;
    opts.spectral_phase = (params.phase_strength > 1e-4);
    opts.dynamic_phase = (params.dynamic_phase >= 0.5);
    opts.phase_strength = params.phase_strength;
    int pm = static_cast<int>(std::llround(params.polarity_mode));
    opts.polarity_override = (pm == 1) ? 1 : ((pm == 2) ? -1 : 0);

    auto snap = std::make_unique<AraAudioSnapshot>();
    snap->sr = sr_;
    snap->channels = raw_ch_;

    // Case 1: 2-channel clip (Stereo Tape Azimuth or 2-ch interleaved Boom+Lav -> align Ch1 onto Ch0!)
    if (n_ch >= 2 && external_ref_mono.empty()) {
        std::vector<double> ch0(n_s), ch1(n_s);
        for (size_t i = 0; i < n_s; ++i) {
            ch0[i] = static_cast<double>(raw_ch_[0][i]);
            ch1[i] = static_cast<double>(raw_ch_[1][i]);
        }
        auto res = align_pair(ch0, ch1, sr_, opts);
        if (params.monitor >= 0.5) {
            for (size_t i = 0; i < n_s; ++i) {
                float s = static_cast<float>(res.aligned_sum[i]);
                snap->channels[0][i] = s;
                snap->channels[1][i] = s;
            }
        } else {
            for (size_t i = 0; i < n_s; ++i) {
                snap->channels[0][i] = raw_ch_[0][i];
                snap->channels[1][i] = static_cast<float>(res.aligned_target[i]);
            }
        }
        snap->telemetry = build_offline_telemetry(ch0, ch1, res, sr_);
    } else if (!external_ref_mono.empty()) {
        // Case 2: External Reference WAV loaded (align mono or stereo clip cleanly onto external Ref!)
        std::vector<double> ref_d = (external_ref_sr != sr_)
                                        ? resample_linear_sinc(external_ref_mono, external_ref_sr, sr_)
                                        : external_ref_mono;
        size_t n_al = std::min(n_s, ref_d.size());
        if (n_al >= static_cast<size_t>(0.25 * sr_)) {
            ref_d.resize(n_al);
            std::vector<double> tgt_d(n_al);
            for (size_t i = 0; i < n_al; ++i) tgt_d[i] = static_cast<double>(raw_ch_[0][i]);
            auto res = align_pair(ref_d, tgt_d, sr_, opts);

            // Build per-sample delay trajectory seamlessly across full clip length (holding final delay beyond n_al)
            std::vector<double> delay_samp_full(n_s, 0.0);
            if (!res.delay_times_s.empty() && res.delay_times_s.size() == res.delay_ms.size()) {
                const double ms_to_samp = static_cast<double>(sr_) / 1000.0;
                const size_t nt = res.delay_times_s.size();
                size_t seg = 0;
                for (size_t i = 0; i < n_s; ++i) {
                    double t = static_cast<double>(i) / static_cast<double>(sr_);
                    double d_ms = res.delay_ms.back();
                    if (t <= res.delay_times_s.front()) {
                        d_ms = res.delay_ms.front();
                    } else if (t < res.delay_times_s.back()) {
                        while (seg + 1 < nt && res.delay_times_s[seg + 1] < t) ++seg;
                        double t0 = res.delay_times_s[seg];
                        double t1 = res.delay_times_s[std::min(nt - 1, seg + 1)];
                        double a = (t1 > t0) ? ((t - t0) / (t1 - t0)) : 0.0;
                        d_ms = (1.0 - a) * res.delay_ms[seg] + a * res.delay_ms[std::min(nt - 1, seg + 1)];
                    }
                    delay_samp_full[i] = d_ms * ms_to_samp;
                }
            }

            // Compute global RMS alignment weights for monitor-sum mode
            double ref_rms = 0.0, tgt_rms = 0.0;
            for (size_t i = 0; i < n_al; ++i) {
                ref_rms += ref_d[i] * ref_d[i];
                tgt_rms += res.aligned_target[i] * res.aligned_target[i];
            }
            ref_rms = std::sqrt(ref_rms / static_cast<double>(n_al) + 1e-18);
            tgt_rms = std::sqrt(tgt_rms / static_cast<double>(n_al) + 1e-18);
            double ref_w = 0.5 * (0.14 / ref_rms);
            double tgt_w = 0.5 * (0.14 / tgt_rms);

            for (size_t c = 0; c < n_ch; ++c) {
                std::vector<double> ch_aligned;
                if (c == 0 && n_s == n_al) {
                    ch_aligned = res.aligned_target;
                } else {
                    std::vector<double> ch_full(n_s);
                    for (size_t i = 0; i < n_s; ++i) ch_full[i] = static_cast<double>(raw_ch_[c][i]);
                    ch_aligned = resample_variable_delay(ch_full, delay_samp_full);
                    for (double& v : ch_aligned) v *= static_cast<double>(res.polarity);
                    if (opts.spectral_phase && !res.allpass_fir.empty()) {
                        ch_aligned = apply_allpass_fir(ch_aligned, res.allpass_fir);
                    }
                    // For Ch0 when n_s > n_al, smoothly crossfade dynamic-allpass [0..n_al) into held-FIR tail
                    if (c == 0 && n_s > n_al) {
                        size_t xf = std::min<size_t>(n_al, static_cast<size_t>(0.02 * sr_));
                        for (size_t i = 0; i + xf < n_al; ++i) ch_aligned[i] = res.aligned_target[i];
                        for (size_t k = 0; k < xf; ++k) {
                            size_t idx = n_al - xf + k;
                            double a = static_cast<double>(k) / static_cast<double>(std::max<size_t>(1, xf));
                            ch_aligned[idx] = (1.0 - a) * res.aligned_target[idx] + a * ch_aligned[idx];
                        }
                    }
                }
                for (size_t i = 0; i < n_s; ++i) {
                    double v = ch_aligned[i];
                    if (params.monitor >= 0.5) {
                        double rv = (i < n_al) ? ref_d[i] : 0.0;
                        v = std::max(-0.98, std::min(0.98, ref_w * rv + tgt_w * v));
                    }
                    snap->channels[c][i] = static_cast<float>(v);
                }
            }
            snap->telemetry = build_offline_telemetry(ref_d, tgt_d, res, sr_);
        }
    }
    publish_snapshot(std::move(snap));
}

// --- PlaybackRenderer ---
void PhaseMatchAraPlaybackRenderer::enable_rendering(double sample_rate, int channel_count,
                                                     uint32_t max_frames) noexcept {
    sample_rate_ = sample_rate;
    channel_count_ = std::max(1, channel_count);
    max_frames_ = max_frames;
}

void PhaseMatchAraPlaybackRenderer::disable_rendering() noexcept {}

void PhaseMatchAraPlaybackRenderer::render_playback_regions(float* const* outputs,
                                                            int out_channels,
                                                            int64_t sample_position,
                                                            int64_t samples_to_render,
                                                            bool is_playing) noexcept {
    if (samples_to_render <= 0 || !outputs) return;
    const int n_out = std::max(0, std::min(out_channels, channel_count_));
    for (int c = 0; c < n_out; ++c) {
        if (outputs[c]) {
            std::memset(outputs[c], 0, sizeof(float) * static_cast<size_t>(samples_to_render));
        }
    }
    if (!is_playing || n_out <= 0) return;

    auto* dc = getDocumentController<PhaseMatchAraDocumentController>();
    if (!dc || !dc->renderer_enter()) return;

    const int64_t sample_end = sample_position + samples_to_render;
    for (const auto* region : getPlaybackRegions()) {
        const auto* mod = region->getAudioModification();
        if (!mod || mod->isDeactivatedForUndoHistory()) continue;
        const auto* src = mod->getAudioSource<const PhaseMatchAraAudioSource>();
        if (!src || src->isDeactivatedForUndoHistory() || !src->isSampleAccessEnabled()) continue;
        const auto* snap = src->active_snapshot();
        if (!snap || snap->channels.empty() || snap->channels[0].empty()) continue;
        if (std::abs(static_cast<double>(snap->sr) - sample_rate_) > 1.0) continue;

        const int64_t reg_start = region->getStartInPlaybackSamples(sample_rate_);
        const int64_t reg_end = region->getEndInPlaybackSamples(sample_rate_);
        if (sample_end <= reg_start || reg_end <= sample_position) continue;

        int64_t s0 = std::max(reg_start, sample_position);
        int64_t s1 = std::min(reg_end, sample_end);
        const int64_t offset = region->getStartInAudioModificationSamples() - reg_start;

        const int64_t avail0 = std::max<int64_t>(0, region->getStartInAudioModificationSamples());
        const int64_t avail1 = std::min<int64_t>(static_cast<int64_t>(snap->channels[0].size()),
                                                 region->getEndInAudioModificationSamples());
        s0 = std::max(s0, avail0 - offset);
        s1 = std::min(s1, avail1 - offset);
        if (s1 <= s0) continue;

        const auto& chs = snap->channels;
        const int src_ch = static_cast<int>(chs.size());
        for (int64_t pos = s0; pos < s1; ++pos) {
            const size_t bi = static_cast<size_t>(pos - sample_position);
            const size_t si = static_cast<size_t>(pos + offset);
            if (src_ch == n_out) {
                for (int c = 0; c < n_out; ++c) {
                    if (outputs[c]) outputs[c][bi] += chs[static_cast<size_t>(c)][si];
                }
            } else if (src_ch == 1) {
                float v = chs[0][si];
                for (int c = 0; c < n_out; ++c) if (outputs[c]) outputs[c][bi] += v;
            } else {
                float mono = 0.0f;
                for (int c = 0; c < src_ch; ++c) mono += chs[static_cast<size_t>(c)][si];
                mono /= static_cast<float>(src_ch);
                for (int c = 0; c < n_out; ++c) if (outputs[c]) outputs[c][bi] += mono;
            }
        }
    }
    dc->renderer_leave();
}

// --- DocumentController ---
struct PhaseMatchAraFactoryConfig : public ARA::PlugIn::FactoryConfig {
    const char* getFactoryID() const noexcept override { return "com.lumonopolis.phase-match.ara"; }
    const char* getPlugInName() const noexcept override { return "Phase Match"; }
    const char* getManufacturerName() const noexcept override { return "Lumonopolis"; }
    const char* getInformationURL() const noexcept override { return "https://github.com/Lumonopolis/phase-match"; }
    const char* getVersion() const noexcept override { return "0.2.0"; }
    const char* getDocumentArchiveID() const noexcept override { return "com.lumonopolis.phase-match.archive.v1"; }
    ARA::ARASize getAnalyzeableContentTypesCount() const noexcept override { return 0; }
    const ARA::ARAContentType* getAnalyzeableContentTypes() const noexcept override { return nullptr; }
    ARA::ARAPlaybackTransformationFlags getSupportedPlaybackTransformationFlags() const noexcept override {
        return ARA::kARAPlaybackTransformationNoChanges;
    }
};

const ARA::ARAFactory* PhaseMatchAraDocumentController::get_ara_factory() noexcept {
    return ARA::PlugIn::PlugInEntry::getPlugInEntry<PhaseMatchAraFactoryConfig,
                                                    PhaseMatchAraDocumentController>()
        ->getFactory();
}

bool PhaseMatchAraDocumentController::renderer_enter() noexcept {
    active_renderers_.fetch_add(1, std::memory_order_seq_cst);
    if (!renderers_allowed_.load(std::memory_order_seq_cst)) {
        active_renderers_.fetch_sub(1, std::memory_order_seq_cst);
        return false;
    }
    return true;
}

void PhaseMatchAraDocumentController::renderer_leave() noexcept {
    active_renderers_.fetch_sub(1, std::memory_order_seq_cst);
}

void PhaseMatchAraDocumentController::pause_renderers_for_structural_edit() noexcept {
    edit_mutex_.lock();
    if (++structural_edit_depth_ == 1) {
        renderers_allowed_.store(false, std::memory_order_seq_cst);
        while (active_renderers_.load(std::memory_order_seq_cst) > 0) {
            std::this_thread::yield();
        }
    }
}

void PhaseMatchAraDocumentController::resume_renderers_after_structural_edit() noexcept {
    if (--structural_edit_depth_ <= 0) {
        structural_edit_depth_ = 0;
        renderers_allowed_.store(true, std::memory_order_seq_cst);
    }
    edit_mutex_.unlock();
}

void PhaseMatchAraDocumentController::willBeginEditing() noexcept { pause_renderers_for_structural_edit(); }
void PhaseMatchAraDocumentController::didEndEditing() noexcept { resume_renderers_after_structural_edit(); }

bool PhaseMatchAraDocumentController::doRestoreObjectsFromArchive(
    ARA::PlugIn::HostArchiveReader*, const ARA::PlugIn::RestoreObjectsFilter*) noexcept {
    return true;
}

bool PhaseMatchAraDocumentController::doStoreObjectsToArchive(
    ARA::PlugIn::HostArchiveWriter*, const ARA::PlugIn::StoreObjectsFilter*) noexcept {
    return true;
}

ARA::PlugIn::AudioSource* PhaseMatchAraDocumentController::doCreateAudioSource(
    ARA::PlugIn::Document* document, ARA::ARAAudioSourceHostRef hostRef) noexcept {
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    auto* src = new PhaseMatchAraAudioSource(document, hostRef);
    sources_.push_back(src);
    return src;
}

void PhaseMatchAraDocumentController::didEnableAudioSourceSamplesAccess(
    ARA::PlugIn::AudioSource* audioSource, bool enable) noexcept {
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    auto* src = static_cast<PhaseMatchAraAudioSource*>(audioSource);
    if (enable && src->load_from_host()) {
        src->render_aligned(active_params_, external_ref_mono_, external_ref_sr_);
        if (const auto* s = src->active_snapshot()) {
            std::lock_guard<std::mutex> tlk(telem_mutex_);
            latest_telem_ = s->telemetry;
        }
    } else {
        pause_renderers_for_structural_edit();
        src->clear_cache();
        resume_renderers_after_structural_edit();
    }
}

void PhaseMatchAraDocumentController::willDestroyAudioSource(ARA::PlugIn::AudioSource* audioSource) noexcept {
    auto* src = static_cast<PhaseMatchAraAudioSource*>(audioSource);
    pause_renderers_for_structural_edit();
    sources_.erase(std::remove(sources_.begin(), sources_.end(), src), sources_.end());
    src->clear_cache();
    resume_renderers_after_structural_edit();
}

ARA::PlugIn::PlaybackRenderer* PhaseMatchAraDocumentController::doCreatePlaybackRenderer() noexcept {
    return new PhaseMatchAraPlaybackRenderer(this);
}

void PhaseMatchAraDocumentController::set_params(const PluginParams& params) {
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    active_params_ = params;
    reprocess_all_sources();
}

void PhaseMatchAraDocumentController::set_external_ref(std::vector<double> ref_mono, int ref_sr) {
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    external_ref_mono_ = std::move(ref_mono);
    external_ref_sr_ = std::max(8000, ref_sr);
    reprocess_all_sources();
}

LiveTelemetry PhaseMatchAraDocumentController::get_latest_telemetry() const {
    std::lock_guard<std::mutex> tlk(telem_mutex_);
    return latest_telem_;
}

void PhaseMatchAraDocumentController::reprocess_all_sources() {
    std::lock_guard<std::recursive_mutex> lk(edit_mutex_);
    for (auto* src : sources_) {
        if (src && src->has_raw()) {
            src->render_aligned(active_params_, external_ref_mono_, external_ref_sr_);
            if (const auto* s = src->active_snapshot()) {
                std::lock_guard<std::mutex> tlk(telem_mutex_);
                latest_telem_ = s->telemetry;
            }
            if (active_renderers_.load(std::memory_order_seq_cst) == 0) {
                src->reclaim_retired_when_quiescent();
            }
        }
    }
}

}  // namespace phase_match
