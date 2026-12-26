#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "ARA_API/ARACLAP.h"
#include "ARA_Library/PlugIn/ARAPlug.h"

#include "phase_match_dsp.hpp"
#include "plugin_state.hpp"

namespace phase_match {

struct AraAudioSnapshot {
    int sr = 48000;
    std::vector<std::vector<float>> channels;
    LiveTelemetry telemetry;
};

class PhaseMatchAraAudioSource : public ARA::PlugIn::AudioSource {
public:
    using ARA::PlugIn::AudioSource::AudioSource;
    ~PhaseMatchAraAudioSource() override;

    void clear_cache();
    bool load_from_host();
    void set_raw_for_test(std::vector<std::vector<float>> raw, int sr);
    void render_aligned(const PluginParams& params, const std::vector<double>& external_ref_mono,
                        int external_ref_sr);
    void reclaim_retired_when_quiescent();

    bool has_raw() const { return !raw_ch_.empty() && !raw_ch_[0].empty(); }
    int sample_rate() const { return sr_; }
    size_t num_samples() const {
        const auto* snap = active_snap_.load(std::memory_order_acquire);
        return (snap && !snap->channels.empty()) ? snap->channels[0].size() : 0;
    }
    const AraAudioSnapshot* active_snapshot() const noexcept {
        return active_snap_.load(std::memory_order_seq_cst);
    }

private:
    void publish_snapshot(std::unique_ptr<AraAudioSnapshot> snap);

    int sr_ = 48000;
    std::vector<std::vector<float>> raw_ch_;
    std::atomic<const AraAudioSnapshot*> active_snap_{nullptr};
    std::unique_ptr<AraAudioSnapshot> current_owned_;
    std::vector<std::unique_ptr<AraAudioSnapshot>> retired_snaps_;
};

class PhaseMatchAraPlaybackRenderer : public ARA::PlugIn::PlaybackRenderer {
public:
    using ARA::PlugIn::PlaybackRenderer::PlaybackRenderer;

    void enable_rendering(double sample_rate, int channel_count, uint32_t max_frames) noexcept;
    void disable_rendering() noexcept;
    void render_playback_regions(float* const* outputs, int out_channels,
                                 int64_t sample_position, int64_t samples_to_render,
                                 bool is_playing) noexcept;

private:
    double sample_rate_ = 48000.0;
    int channel_count_ = 2;
    uint32_t max_frames_ = 512;
};

class PhaseMatchAraDocumentController : public ARA::PlugIn::DocumentController {
public:
    using ARA::PlugIn::DocumentController::DocumentController;

    static const ARA::ARAFactory* get_ara_factory() noexcept;

    void set_params(const PluginParams& params);
    void set_external_ref(std::vector<double> ref_mono, int ref_sr);
    LiveTelemetry get_latest_telemetry() const;

    bool renderer_enter() noexcept;
    void renderer_leave() noexcept;

protected:
    void willBeginEditing() noexcept override;
    void didEndEditing() noexcept override;
    bool doRestoreObjectsFromArchive(ARA::PlugIn::HostArchiveReader* reader,
                                     const ARA::PlugIn::RestoreObjectsFilter* filter) noexcept override;
    bool doStoreObjectsToArchive(ARA::PlugIn::HostArchiveWriter* writer,
                                 const ARA::PlugIn::StoreObjectsFilter* filter) noexcept override;
    ARA::PlugIn::AudioSource* doCreateAudioSource(ARA::PlugIn::Document* document,
                                                  ARA::ARAAudioSourceHostRef hostRef) noexcept override;
    void doUpdateMusicalContextContent(ARA::PlugIn::MusicalContext*,
                                       const ARA::ARAContentTimeRange*,
                                       ARA::ContentUpdateScopes) noexcept override {}
    void doUpdateAudioSourceContent(ARA::PlugIn::AudioSource*,
                                    const ARA::ARAContentTimeRange*,
                                    ARA::ContentUpdateScopes) noexcept override {}
    void willEnableAudioSourceSamplesAccess(ARA::PlugIn::AudioSource*, bool) noexcept override {}
    void didEnableAudioSourceSamplesAccess(ARA::PlugIn::AudioSource* audioSource,
                                           bool enable) noexcept override;
    void willDestroyAudioSource(ARA::PlugIn::AudioSource* audioSource) noexcept override;
    ARA::PlugIn::PlaybackRenderer* doCreatePlaybackRenderer() noexcept override;

private:
    void pause_renderers_for_structural_edit() noexcept;
    void resume_renderers_after_structural_edit() noexcept;
    void reprocess_all_sources();

    mutable std::recursive_mutex edit_mutex_;
    mutable std::mutex telem_mutex_;
    int structural_edit_depth_ = 0;
    std::atomic<bool> renderers_allowed_{true};
    std::atomic<int> active_renderers_{0};
    PluginParams active_params_;
    std::vector<double> external_ref_mono_;
    int external_ref_sr_ = 48000;
    LiveTelemetry latest_telem_{};
    std::vector<PhaseMatchAraAudioSource*> sources_;
};

}  // namespace phase_match
