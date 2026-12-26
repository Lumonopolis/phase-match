#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>

namespace phase_match {

enum ParamId : uint32_t {
    kParamMode = 0,           // 0 = Boom+Lav Sidechain, 1 = Stereo Azimuth
    kParamMaxDelayMs = 1,     // 1.0 .. 30.0 ms
    kParamDynamicPhase = 2,   // 0 = Off (time-only / global), 1 = Dynamic Allpass
    kParamPhaseStrength = 3,  // 0.0 .. 1.0
    kParamPolarityMode = 4,   // 0 = Auto, 1 = Lock +1, 2 = Lock -1
    kParamMonitor = 5,        // 0 = Output (Aligned / Stereo), 1 = Coherent Sum / Mono Check
    kParamFreeze = 6,         // 0 = Tracking, 1 = Frozen
    kParamBypass = 7,         // 0 = Active, 1 = Bypass
    kNumParams = 8
};

struct PluginParams {
    double mode = 0.0;
    double max_delay_ms = 25.0;
    double dynamic_phase = 1.0;
    double phase_strength = 1.0;
    double polarity_mode = 0.0;
    double monitor = 0.0;
    double freeze = 0.0;
    double bypass = 0.0;

    double get(uint32_t id) const {
        switch (id) {
            case kParamMode: return mode;
            case kParamMaxDelayMs: return max_delay_ms;
            case kParamDynamicPhase: return dynamic_phase;
            case kParamPhaseStrength: return phase_strength;
            case kParamPolarityMode: return polarity_mode;
            case kParamMonitor: return monitor;
            case kParamFreeze: return freeze;
            case kParamBypass: return bypass;
            default: return 0.0;
        }
    }

    void set(uint32_t id, double val) {
        if (!std::isfinite(val)) return;
        switch (id) {
            case kParamMode: mode = std::round(std::max(0.0, std::min(1.0, val))); break;
            case kParamMaxDelayMs: max_delay_ms = std::max(1.0, std::min(30.0, val)); break;
            case kParamDynamicPhase: dynamic_phase = (val >= 0.5) ? 1.0 : 0.0; break;
            case kParamPhaseStrength: phase_strength = std::max(0.0, std::min(1.0, val)); break;
            case kParamPolarityMode: polarity_mode = std::round(std::max(0.0, std::min(2.0, val))); break;
            case kParamMonitor: monitor = (val >= 0.5) ? 1.0 : 0.0; break;
            case kParamFreeze: freeze = (val >= 0.5) ? 1.0 : 0.0; break;
            case kParamBypass: bypass = (val >= 0.5) ? 1.0 : 0.0; break;
            default: break;
        }
    }
};

constexpr size_t kUiTrajPoints = 128;
constexpr size_t kUiSpecBands = 48;

struct LiveTelemetry {
    double delay_ms = 0.0;
    int polarity = 1;
    double coherence = 0.0;
    double sum_gain_before_db = 0.0;
    double sum_gain_after_db = 0.0;
    double dynamic_phase_drift_deg = 0.0;
    bool signal_active = false;
    bool ara_active = false;
    std::array<float, kUiTrajPoints> traj_ms{};
    std::array<float, kUiTrajPoints> traj_conf{};
    uint32_t traj_write_idx = 0;
    std::array<float, kUiSpecBands> spec_freqs_hz{};
    std::array<float, kUiSpecBands> spec_before_db{};
    std::array<float, kUiSpecBands> spec_after_db{};
};

struct PluginUiBridge {
    virtual ~PluginUiBridge() = default;
    virtual PluginParams get_params_snapshot() const = 0;
    virtual LiveTelemetry get_telemetry_snapshot() const = 0;
    virtual std::string ui_status_text() const = 0;
    virtual void ui_set_param(uint32_t id, double val) = 0;
    virtual bool ui_load_ara_ref_wav(const std::string& path) = 0;
};

}  // namespace phase_match
