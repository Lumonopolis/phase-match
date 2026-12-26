#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <clap/clap.h>
#include <clapwrapper/auv2.h>
#include "ARA_API/ARACLAP.h"

#include "phase_match_dsp.hpp"
#include "plugin_ara.hpp"
#include "plugin_entry.h"
#include "plugin_gui.hpp"
#include "plugin_state.hpp"

namespace phase_match {

namespace {

constexpr const char* kPluginId = "com.lumonopolis.phase-match";
constexpr const char* kPluginName = "Phase Match";
constexpr const char* kPluginVendor = "Lumonopolis";
constexpr const char* kPluginUrl = "https://github.com/Lumonopolis/phase-match";
constexpr const char* kPluginVersion = "0.2.0";

const char* const kPluginFeatures[] = {
    CLAP_PLUGIN_FEATURE_AUDIO_EFFECT,
    CLAP_PLUGIN_FEATURE_UTILITY,
    CLAP_PLUGIN_FEATURE_RESTORATION,
    CLAP_PLUGIN_FEATURE_MIXING,
    CLAP_PLUGIN_FEATURE_STEREO,
    CLAP_PLUGIN_FEATURE_ARA_SUPPORTED,
    nullptr,
};

const clap_plugin_descriptor_t kDescriptor = {
    CLAP_VERSION_INIT,
    kPluginId,
    kPluginName,
    kPluginVendor,
    kPluginUrl,
    kPluginUrl,
    kPluginUrl,
    kPluginVersion,
    "Dynamic moving multi-mic phase alignment, spectral allpass phase, and stereo tape azimuth restoration",
    kPluginFeatures,
};

struct PhaseMatchPlugin : public PluginUiBridge {
    clap_plugin_t clap_plug{};
    const clap_host_t* host = nullptr;
    const clap_host_params_t* host_params = nullptr;
    const clap_host_latency_t* host_latency = nullptr;

    std::atomic<double> sample_rate{48000.0};
    uint32_t max_frames = 512;
    std::atomic<bool> active{false};

    // Lock-free atomic parameters
    std::atomic<double> param_vals[kNumParams];
    std::atomic<bool> ui_param_dirty[kNumParams];

    // Real-time lock-free aligner (owned exclusively by audio thread when active!)
    OnlinePhaseAligner rt_aligner;
    std::vector<double> rt_ref_buf;
    std::vector<double> rt_tgt_buf;
    std::vector<double> rt_ref_out;
    std::vector<double> rt_tgt_out;
    // PDC-matched lock-free bypass delay line (keeps bypass 100% phase-locked to latency_samples())
    std::vector<float> bypass_ring_l;
    std::vector<float> bypass_ring_r;
    size_t bypass_ring_mask = 4095;
    size_t bypass_ring_write = 0;

    // Background worker exclusively for ARA2 non-RT offline reprocessing & Ref WAV loading
    std::mutex worker_pause_mutex;
    mutable std::mutex state_mutex;
    std::string status_text = "Tracking live — Boom+Lav Sidechain or Stereo Azimuth";
    std::string pending_ara_ref_path;
    std::atomic<bool> ara_need_reprocess{false};

    std::thread worker_thread;
    std::mutex worker_mutex;
    std::condition_variable worker_cv;
    std::atomic<bool> worker_stop{false};
    std::atomic<bool> worker_wake{false};
    std::atomic<bool> host_meta_dirty{false};

    ARA::PlugIn::PlugInExtension ara_extension;
    NativeGuiHandle* gui = nullptr;

    explicit PhaseMatchPlugin(const clap_host_t* h) : host(h) {
        PluginParams defaults;
        for (uint32_t i = 0; i < kNumParams; ++i) {
            param_vals[i].store(defaults.get(i), std::memory_order_relaxed);
            ui_param_dirty[i].store(false, std::memory_order_relaxed);
        }
        rt_aligner.prepare(48000);
        rt_ref_buf.assign(512, 0.0);
        rt_tgt_buf.assign(512, 0.0);
        rt_ref_out.assign(512, 0.0);
        rt_tgt_out.assign(512, 0.0);
        prepare_bypass_ring();
        worker_thread = std::thread([this]() { worker_loop(); });
    }

    void prepare_bypass_ring() {
        size_t lat = static_cast<size_t>(std::max(1, rt_aligner.latency_samples()));
        size_t sz = 1;
        while (sz <= lat + 64) sz <<= 1;
        bypass_ring_l.assign(sz, 0.0f);
        bypass_ring_r.assign(sz, 0.0f);
        bypass_ring_mask = sz - 1;
        bypass_ring_write = 0;
    }

    void reset_bypass_ring() {
        std::fill(bypass_ring_l.begin(), bypass_ring_l.end(), 0.0f);
        std::fill(bypass_ring_r.begin(), bypass_ring_r.end(), 0.0f);
        bypass_ring_write = 0;
    }

    ~PhaseMatchPlugin() override {
        worker_stop.store(true, std::memory_order_release);
        worker_wake.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(worker_mutex);
        }
        worker_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();

#ifdef __APPLE__
        if (gui) {
            destroy_native_gui(gui);
            gui = nullptr;
        }
#endif
    }

    PluginParams get_params_snapshot() const override {
        PluginParams p;
        for (uint32_t i = 0; i < kNumParams; ++i) p.set(i, param_vals[i].load(std::memory_order_relaxed));
        return p;
    }

    LiveTelemetry get_telemetry_snapshot() const override {
        if (const auto* dc = ara_extension.getDocumentController<PhaseMatchAraDocumentController>()) {
            auto at = dc->get_latest_telemetry();
            if (at.ara_active) return at;
        }
        return rt_aligner.read_telemetry();
    }

    std::string ui_status_text() const override {
        std::lock_guard<std::mutex> lk(state_mutex);
        return status_text;
    }

    void wake_worker_rt() noexcept {
        ara_need_reprocess.store(true, std::memory_order_release);
        worker_wake.store(true, std::memory_order_release);
    }

    void wake_worker() {
        wake_worker_rt();
        worker_cv.notify_one();
    }

    void ui_set_param(uint32_t id, double val) override {
        if (id >= kNumParams) return;
        PluginParams tmp;
        tmp.set(id, val);
        double clamped = tmp.get(id);
        param_vals[id].store(clamped, std::memory_order_relaxed);
        ui_param_dirty[id].store(true, std::memory_order_release);
        if (id == kParamMode) {
            std::lock_guard<std::mutex> lk(state_mutex);
            status_text = (clamped >= 0.5)
                              ? "Stereo Azimuth mode: aligning Ch R onto Ch L"
                              : "Boom+Lav Sidechain mode: aligning Main onto Sidechain Bus 1";
        }
        wake_worker();
        if (host_params && host_params->request_flush) host_params->request_flush(host);
    }

    bool ui_load_ara_ref_wav(const std::string& path) override {
        if (path.empty()) return false;
        {
            std::lock_guard<std::mutex> lk(state_mutex);
            pending_ara_ref_path = path;
            status_text = "Loading ARA Reference WAV...";
        }
        wake_worker();
        return true;
    }

    void worker_loop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(worker_mutex);
                worker_cv.wait_for(lk, std::chrono::milliseconds(15), [this]() {
                    return worker_stop.load(std::memory_order_acquire) ||
                           worker_wake.load(std::memory_order_acquire);
                });
                if (worker_stop.load(std::memory_order_acquire)) break;
                worker_wake.store(false, std::memory_order_release);
            }
            std::lock_guard<std::mutex> pause_lk(worker_pause_mutex);
            if (worker_stop.load(std::memory_order_acquire)) break;

            std::string ref_path;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                if (!pending_ara_ref_path.empty()) {
                    ref_path = std::move(pending_ara_ref_path);
                    pending_ara_ref_path.clear();
                }
            }
            if (!ref_path.empty()) {
                std::vector<double> wav;
                int wav_sr = 0;
                if (!load_wav_mono(ref_path, wav, wav_sr) || wav.size() < static_cast<size_t>(0.25 * wav_sr)) {
                    std::lock_guard<std::mutex> lk(state_mutex);
                    status_text = "Failed to load ARA Ref WAV (need >=0.25s PCM/float WAV)";
                } else {
                    if (auto* dc = ara_extension.getDocumentController<PhaseMatchAraDocumentController>()) {
                        dc->set_external_ref(std::move(wav), wav_sr);
                        std::lock_guard<std::mutex> lk(state_mutex);
                        status_text = "ARA2 aligned timeline clips against Ref WAV";
                    } else {
                        std::lock_guard<std::mutex> lk(state_mutex);
                        status_text = "Loaded Ref WAV (bind plugin via ARA2 for timeline mode)";
                    }
                }
            }

            if (ara_need_reprocess.exchange(false, std::memory_order_acq_rel)) {
                if (auto* dc = ara_extension.getDocumentController<PhaseMatchAraDocumentController>()) {
                    dc->set_params(get_params_snapshot());
                }
            }
        }
    }

    void handle_events(const clap_input_events_t* in_events, const clap_output_events_t* out_events) noexcept {
        if (in_events && in_events->size && in_events->get) {
            uint32_t n = in_events->size(in_events);
            for (uint32_t i = 0; i < n; ++i) {
                const clap_event_header_t* hdr = in_events->get(in_events, i);
                if (!hdr || hdr->space_id != CLAP_CORE_EVENT_SPACE_ID) continue;
                if (hdr->type == CLAP_EVENT_PARAM_VALUE) {
                    const auto* ev = reinterpret_cast<const clap_event_param_value_t*>(hdr);
                    if (ev->param_id < kNumParams && std::isfinite(ev->value)) {
                        PluginParams tmp;
                        tmp.set(ev->param_id, ev->value);
                        double nv = tmp.get(ev->param_id);
                        double ov = param_vals[ev->param_id].exchange(nv, std::memory_order_relaxed);
                        if (std::abs(ov - nv) > 1e-9) wake_worker_rt();
                    }
                }
            }
        }
        if (out_events && out_events->try_push) {
            for (uint32_t id = 0; id < kNumParams; ++id) {
                if (ui_param_dirty[id].exchange(false, std::memory_order_acq_rel)) {
                    clap_event_param_value_t ev{};
                    ev.header.size = sizeof(ev);
                    ev.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
                    ev.header.type = CLAP_EVENT_PARAM_VALUE;
                    ev.param_id = id;
                    ev.note_id = -1;
                    ev.port_index = -1;
                    ev.channel = -1;
                    ev.key = -1;
                    ev.value = param_vals[id].load(std::memory_order_relaxed);
                    out_events->try_push(out_events, &ev.header);
                }
            }
        }
    }
};

// --- CLAP Audio Ports (Bus 0: Stereo Main, Bus 1: Stereo Sidechain Ref) ---
uint32_t ports_count(const clap_plugin_t*, bool is_input) { return is_input ? 2 : 1; }

bool ports_get(const clap_plugin_t*, uint32_t index, bool is_input, clap_audio_port_info_t* info) {
    if (!info) return false;
    std::memset(info, 0, sizeof(*info));
    if (is_input && index == 0) {
        info->id = 0;
        std::snprintf(info->name, sizeof(info->name), "Main In (Target / Stereo Tape)");
        info->flags = CLAP_AUDIO_PORT_IS_MAIN;
        info->channel_count = 2;
        info->port_type = CLAP_PORT_STEREO;
        info->in_place_pair = 0;
        return true;
    }
    if (is_input && index == 1) {
        info->id = 1;
        std::snprintf(info->name, sizeof(info->name), "Reference (Sidechain)");
        info->flags = 0;
        info->channel_count = 2;
        info->port_type = CLAP_PORT_STEREO;
        info->in_place_pair = CLAP_INVALID_ID;
        return true;
    }
    if (!is_input && index == 0) {
        info->id = 0;
        std::snprintf(info->name, sizeof(info->name), "Main Out");
        info->flags = CLAP_AUDIO_PORT_IS_MAIN;
        info->channel_count = 2;
        info->port_type = CLAP_PORT_STEREO;
        info->in_place_pair = 0;
        return true;
    }
    return false;
}

const clap_plugin_audio_ports_t kAudioPortsExt = {ports_count, ports_get};

// --- CLAP Params ---
uint32_t params_count(const clap_plugin_t*) { return kNumParams; }

bool params_get_info(const clap_plugin_t*, uint32_t idx, clap_param_info_t* info) {
    if (!info || idx >= kNumParams) return false;
    std::memset(info, 0, sizeof(*info));
    info->id = idx;
    info->flags = CLAP_PARAM_IS_AUTOMATABLE;
    switch (idx) {
        case kParamMode:
            std::snprintf(info->name, sizeof(info->name), "Mode");
            info->flags |= CLAP_PARAM_IS_STEPPED;
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.0;
            break;
        case kParamMaxDelayMs:
            std::snprintf(info->name, sizeof(info->name), "Max Delay");
            info->min_value = 1.0; info->max_value = 30.0; info->default_value = 25.0;
            break;
        case kParamDynamicPhase:
            std::snprintf(info->name, sizeof(info->name), "Dynamic Phase");
            info->flags |= CLAP_PARAM_IS_STEPPED;
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 1.0;
            break;
        case kParamPhaseStrength:
            std::snprintf(info->name, sizeof(info->name), "Phase Strength");
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 1.0;
            break;
        case kParamPolarityMode:
            std::snprintf(info->name, sizeof(info->name), "Polarity");
            info->flags |= CLAP_PARAM_IS_STEPPED;
            info->min_value = 0.0; info->max_value = 2.0; info->default_value = 0.0;
            break;
        case kParamMonitor:
            std::snprintf(info->name, sizeof(info->name), "Sum / Mono Check");
            info->flags |= CLAP_PARAM_IS_STEPPED;
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.0;
            break;
        case kParamFreeze:
            std::snprintf(info->name, sizeof(info->name), "Freeze Track");
            info->flags |= CLAP_PARAM_IS_STEPPED;
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.0;
            break;
        case kParamBypass:
            std::snprintf(info->name, sizeof(info->name), "Bypass");
            info->flags |= CLAP_PARAM_IS_STEPPED | CLAP_PARAM_IS_BYPASS;
            info->min_value = 0.0; info->max_value = 1.0; info->default_value = 0.0;
            break;
        default:
            return false;
    }
    return true;
}

bool params_get_value(const clap_plugin_t* plug, clap_id id, double* out) {
    if (!plug || !out || id >= kNumParams) return false;
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    *out = self->param_vals[id].load(std::memory_order_relaxed);
    return true;
}

bool params_value_to_text(const clap_plugin_t*, clap_id id, double val, char* buf, uint32_t sz) {
    if (!buf || sz == 0) return false;
    switch (id) {
        case kParamMode:
            std::snprintf(buf, sz, "%s", val >= 0.5 ? "Stereo Azimuth" : "Boom+Lav SC");
            return true;
        case kParamMaxDelayMs:
            std::snprintf(buf, sz, "%.1f ms", val);
            return true;
        case kParamDynamicPhase:
            std::snprintf(buf, sz, "%s", val >= 0.5 ? "Dynamic" : "Global");
            return true;
        case kParamPhaseStrength:
            std::snprintf(buf, sz, "%.0f%%", val * 100.0);
            return true;
        case kParamPolarityMode: {
            int m = static_cast<int>(std::llround(val));
            std::snprintf(buf, sz, "%s", m == 1 ? "Lock +1" : (m == 2 ? "Lock -1" : "Auto"));
            return true;
        }
        case kParamMonitor:
            std::snprintf(buf, sz, "%s", val >= 0.5 ? "Sum / Mono" : "Aligned");
            return true;
        case kParamFreeze:
            std::snprintf(buf, sz, "%s", val >= 0.5 ? "Frozen" : "Tracking");
            return true;
        case kParamBypass:
            std::snprintf(buf, sz, "%s", val >= 0.5 ? "On" : "Off");
            return true;
        default:
            return false;
    }
}

static bool ci_contains(const char* hay, const char* needle) {
    if (!hay || !needle) return false;
    size_t nlen = std::strlen(needle);
    if (nlen == 0) return true;
    for (const char* p = hay; *p; ++p) {
        size_t k = 0;
        while (k < nlen && p[k]) {
            char a = p[k], b = needle[k];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
            ++k;
        }
        if (k == nlen) return true;
    }
    return false;
}

bool params_text_to_value(const clap_plugin_t*, clap_id id, const char* txt, double* out) {
    if (!txt || !out) return false;
    double v = 0.0;
    bool matched = true;
    if (id == kParamMode) {
        if (ci_contains(txt, "azim") || ci_contains(txt, "stereo") || ci_contains(txt, "tape")) v = 1.0;
        else if (ci_contains(txt, "boom") || ci_contains(txt, "lav") || ci_contains(txt, "dyn")) v = 0.0;
        else matched = false;
    } else if (id == kParamDynamicPhase) {
        if (ci_contains(txt, "dyn") || ci_contains(txt, "on")) v = 1.0;
        else if (ci_contains(txt, "glob") || ci_contains(txt, "off") || ci_contains(txt, "stat")) v = 0.0;
        else matched = false;
    } else if (id == kParamPolarityMode) {
        if (ci_contains(txt, "-1") || ci_contains(txt, "inv")) v = 2.0;
        else if (ci_contains(txt, "+1")) v = 1.0;
        else if (ci_contains(txt, "auto")) v = 0.0;
        else matched = false;
    } else if (id == kParamMonitor) {
        if (ci_contains(txt, "sum") || ci_contains(txt, "mono")) v = 1.0;
        else if (ci_contains(txt, "align")) v = 0.0;
        else matched = false;
    } else if (id == kParamFreeze) {
        if (ci_contains(txt, "froz") || ci_contains(txt, "on")) v = 1.0;
        else if (ci_contains(txt, "track") || ci_contains(txt, "live") || ci_contains(txt, "off")) v = 0.0;
        else matched = false;
    } else if (id == kParamBypass) {
        if (ci_contains(txt, "on") || ci_contains(txt, "byp")) v = 1.0;
        else if (ci_contains(txt, "off")) v = 0.0;
        else matched = false;
    } else {
        matched = false;
    }
    if (!matched) {
        char* endp = nullptr;
        v = std::strtod(txt, &endp);
        if (endp == txt || !std::isfinite(v)) return false;
        if (id == kParamPhaseStrength && (std::strchr(txt, '%') || v > 1.5)) v *= 0.01;
    }
    PluginParams tmp;
    tmp.set(id, v);
    *out = tmp.get(id);
    return true;
}

void params_flush(const clap_plugin_t* plug, const clap_input_events_t* in, const clap_output_events_t* out) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    self->handle_events(in, out);
}

const clap_plugin_params_t kParamsExt = {
    params_count, params_get_info, params_get_value,
    params_value_to_text, params_text_to_value, params_flush,
};

// --- CLAP State ("PHM2") with strict validation ---
template <typename T>
void append_pod(std::vector<uint8_t>& b, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

template <typename T>
bool extract_pod(const uint8_t* d, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, d + off, sizeof(T));
    off += sizeof(T);
    return true;
}

bool state_save(const clap_plugin_t* plug, const clap_ostream_t* stream) {
    if (!plug || !stream || !stream->write) return false;
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'P', 'H', 'M', '2'});
    uint32_t ver = 2;
    append_pod(buf, ver);
    PluginParams p = self->get_params_snapshot();
    for (uint32_t i = 0; i < kNumParams; ++i) append_pod(buf, p.get(i));

    size_t written = 0;
    while (written < buf.size()) {
        int64_t r = stream->write(stream, buf.data() + written, buf.size() - written);
        if (r <= 0) return false;
        written += static_cast<size_t>(r);
    }
    return true;
}

bool state_load(const clap_plugin_t* plug, const clap_istream_t* stream) {
    if (!plug || !stream || !stream->read) return false;
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    std::vector<uint8_t> buf;
    uint8_t tmp[1024];
    while (true) {
        int64_t r = stream->read(stream, tmp, sizeof(tmp));
        if (r < 0) return false;
        if (r == 0) break;
        buf.insert(buf.end(), tmp, tmp + r);
        if (buf.size() > 65536) return false;
    }
    constexpr size_t kExpectedBytes = 8 + kNumParams * sizeof(double);
    if (buf.size() != kExpectedBytes || std::memcmp(buf.data(), "PHM2", 4) != 0) return false;
    size_t off = 4;
    uint32_t ver = 0;
    if (!extract_pod(buf.data(), buf.size(), off, ver) || ver != 2) return false;
    PluginParams p;
    for (uint32_t i = 0; i < kNumParams; ++i) {
        double v = 0.0;
        if (!extract_pod(buf.data(), buf.size(), off, v) || !std::isfinite(v)) return false;
        p.set(i, v);
    }

    std::lock_guard<std::mutex> pause_lk(self->worker_pause_mutex);
    for (uint32_t i = 0; i < kNumParams; ++i) {
        self->param_vals[i].store(p.get(i), std::memory_order_relaxed);
    }
    self->wake_worker();
    return true;
}

const clap_plugin_state_t kStateExt = {state_save, state_load};

// --- CLAP Latency (0 in ARA2 offline timeline mode; exact constant PDC in live insert mode!) ---
uint32_t latency_get(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    if (self->ara_extension.getPlaybackRenderer<PhaseMatchAraPlaybackRenderer>()) return 0;
    return static_cast<uint32_t>(std::max(0, self->rt_aligner.latency_samples()));
}
const clap_plugin_latency_t kLatencyExt = {latency_get};

// --- CLAP GUI (macOS Cocoa) ---
#ifdef __APPLE__
bool gui_is_api_supported(const clap_plugin_t*, const char* api, bool is_floating) {
    return !is_floating && api && std::strcmp(api, CLAP_WINDOW_API_COCOA) == 0;
}
bool gui_get_preferred_api(const clap_plugin_t*, const char** api, bool* is_floating) {
    *api = CLAP_WINDOW_API_COCOA;
    *is_floating = false;
    return true;
}
bool gui_create(const clap_plugin_t* plug, const char* api, bool is_floating) {
    if (!gui_is_api_supported(plug, api, is_floating)) return false;
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    if (!self->gui) self->gui = create_native_gui(self);
    return self->gui != nullptr;
}
void gui_destroy(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    if (self->gui) { destroy_native_gui(self->gui); self->gui = nullptr; }
}
bool gui_set_scale(const clap_plugin_t*, double) { return false; }
bool gui_get_size(const clap_plugin_t* plug, uint32_t* w, uint32_t* h) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    return native_gui_get_size(self->gui, w, h);
}
bool gui_can_resize(const clap_plugin_t*) { return false; }
bool gui_get_resize_hints(const clap_plugin_t*, clap_gui_resize_hints_t*) { return false; }
bool gui_adjust_size(const clap_plugin_t*, uint32_t*, uint32_t*) { return false; }
bool gui_set_size(const clap_plugin_t*, uint32_t, uint32_t) { return false; }
bool gui_set_parent(const clap_plugin_t* plug, const clap_window_t* win) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    return native_gui_set_parent(self->gui, win);
}
bool gui_set_transient(const clap_plugin_t*, const clap_window_t*) { return false; }
void gui_suggest_title(const clap_plugin_t*, const char*) {}
bool gui_show(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    return native_gui_show(self->gui);
}
bool gui_hide(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    return native_gui_hide(self->gui);
}

const clap_plugin_gui_t kGuiExt = {
    gui_is_api_supported, gui_get_preferred_api, gui_create, gui_destroy,
    gui_set_scale, gui_get_size, gui_can_resize, gui_get_resize_hints,
    gui_adjust_size, gui_set_size, gui_set_parent, gui_set_transient,
    gui_suggest_title, gui_show, gui_hide,
};
#endif

// --- ARA2 Plugin Extension ---
const ARA::ARAFactory* ara_get_factory(const clap_plugin_t*) {
    return PhaseMatchAraDocumentController::get_ara_factory();
}

const ARA::ARAPlugInExtensionInstance* ara_bind_dc(const clap_plugin_t* plug,
                                                   ARA::ARADocumentControllerRef dc_ref,
                                                   ARA::ARAPlugInInstanceRoleFlags known,
                                                   ARA::ARAPlugInInstanceRoleFlags assigned) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    const auto* inst = self->ara_extension.bindToARA(dc_ref, known, assigned);
    if (auto* dc = self->ara_extension.getDocumentController<PhaseMatchAraDocumentController>()) {
        dc->set_params(self->get_params_snapshot());
    }
    self->host_meta_dirty.store(true, std::memory_order_release);
    if (self->host && self->host->request_callback) self->host->request_callback(self->host);
    return inst;
}

const clap_ara_plugin_extension_t kAraPlugExt = {ara_get_factory, ara_bind_dc};

// --- Core CLAP Lifecycle ---
bool plug_init(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    if (self->host && self->host->get_extension) {
        self->host_params = static_cast<const clap_host_params_t*>(self->host->get_extension(self->host, CLAP_EXT_PARAMS));
        self->host_latency = static_cast<const clap_host_latency_t*>(self->host->get_extension(self->host, CLAP_EXT_LATENCY));
    }
    return true;
}

void plug_destroy(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    delete self;
}

bool plug_activate(const clap_plugin_t* plug, double sr, uint32_t, uint32_t max_frames) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    std::lock_guard<std::mutex> pause_lk(self->worker_pause_mutex);

    self->active.store(false, std::memory_order_release);
    double safe_sr = std::max(8000.0, std::min(384000.0, std::isfinite(sr) ? sr : 48000.0));
    self->sample_rate.store(safe_sr, std::memory_order_release);
    self->max_frames = std::max<uint32_t>(64, max_frames);
    int isr = static_cast<int>(std::llround(safe_sr));

    self->rt_aligner.prepare(isr);
    self->prepare_bypass_ring();
    size_t cap = std::max<size_t>(4096, self->max_frames);
    self->rt_ref_buf.assign(cap, 0.0);
    self->rt_tgt_buf.assign(cap, 0.0);
    self->rt_ref_out.assign(cap, 0.0);
    self->rt_tgt_out.assign(cap, 0.0);

    self->active.store(true, std::memory_order_release);
    if (auto* pr = self->ara_extension.getPlaybackRenderer<PhaseMatchAraPlaybackRenderer>()) {
        pr->enable_rendering(safe_sr, 2, max_frames);
    }
    return true;
}

void plug_deactivate(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    std::lock_guard<std::mutex> pause_lk(self->worker_pause_mutex);
    self->active.store(false, std::memory_order_release);
    if (auto* pr = self->ara_extension.getPlaybackRenderer<PhaseMatchAraPlaybackRenderer>()) {
        pr->disable_rendering();
    }
}

bool plug_start_processing(const clap_plugin_t*) { return true; }
void plug_stop_processing(const clap_plugin_t*) {}

void plug_reset(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    self->rt_aligner.reset();
    self->reset_bypass_ring();
}

clap_process_status plug_process(const clap_plugin_t* plug, const clap_process_t* proc) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    self->handle_events(proc->in_events, proc->out_events);

    const uint32_t n_frames = proc->frames_count;
    if (n_frames == 0 || proc->audio_outputs_count == 0 || !proc->audio_outputs[0].data32) {
        return CLAP_PROCESS_CONTINUE;
    }

    float* const* out_ptrs = proc->audio_outputs[0].data32;
    const uint32_t out_ch = std::min<uint32_t>(2, proc->audio_outputs[0].channel_count);
    const double cur_sr = self->sample_rate.load(std::memory_order_relaxed);

    // 0. ARA2 PlaybackRenderer path (zero-latency offline full-clip alignment, mono & stereo safe!)
    if (auto* pr = self->ara_extension.getPlaybackRenderer<PhaseMatchAraPlaybackRenderer>()) {
        bool playing = proc->transport && (proc->transport->flags & CLAP_TRANSPORT_IS_PLAYING);
        int64_t song_pos = 0;
        if (proc->transport && (proc->transport->flags & CLAP_TRANSPORT_HAS_SECONDS_TIMELINE)) {
            double sec = static_cast<double>(proc->transport->song_pos_seconds) / static_cast<double>(CLAP_SECTIME_FACTOR);
            song_pos = static_cast<int64_t>(std::llround(sec * cur_sr));
        }
        pr->render_playback_regions(out_ptrs, static_cast<int>(out_ch), song_pos,
                                    static_cast<int64_t>(n_frames), playing);
        return CLAP_PROCESS_CONTINUE;
    }

    // 1. Live insert path (strictly lock-free & allocation-free!)
    float* const* in_ptrs = (proc->audio_inputs_count > 0) ? proc->audio_inputs[0].data32 : nullptr;
    const uint32_t in_ch = (proc->audio_inputs_count > 0) ? std::min<uint32_t>(2, proc->audio_inputs[0].channel_count) : 0;
    float* const* sc_ptrs = (proc->audio_inputs_count > 1) ? proc->audio_inputs[1].data32 : nullptr;
    const uint32_t sc_ch = (proc->audio_inputs_count > 1) ? std::min<uint32_t>(2, proc->audio_inputs[1].channel_count) : 0;

    PluginParams p = self->get_params_snapshot();
    const bool is_az = (p.mode >= 0.5);
    const bool bypassed = (p.bypass >= 0.5);
    const bool mon_sum = (p.monitor >= 0.5);
    const size_t pdc_lat = static_cast<size_t>(std::max(0, self->rt_aligner.latency_samples()));
    const size_t bmask = self->bypass_ring_mask;

    auto safe_float = [](double v) -> float {
        return std::isfinite(v) ? static_cast<float>(std::max(-4.0, std::min(4.0, v))) : 0.0f;
    };

    if (bypassed) {
        for (uint32_t i = 0; i < n_frames; ++i) {
            float l_in = (in_ptrs && in_ch >= 1 && in_ptrs[0] && std::isfinite(in_ptrs[0][i])) ? in_ptrs[0][i] : 0.0f;
            float r_in = (in_ptrs && in_ch >= 2 && in_ptrs[1] && std::isfinite(in_ptrs[1][i])) ? in_ptrs[1][i] : l_in;
            self->bypass_ring_l[self->bypass_ring_write] = l_in;
            self->bypass_ring_r[self->bypass_ring_write] = r_in;
            size_t rpos = (self->bypass_ring_write - pdc_lat) & bmask;
            self->bypass_ring_write = (self->bypass_ring_write + 1) & bmask;
            if (out_ch >= 1 && out_ptrs[0]) out_ptrs[0][i] = self->bypass_ring_l[rpos];
            if (out_ch >= 2 && out_ptrs[1]) out_ptrs[1][i] = self->bypass_ring_r[rpos];
        }
        return CLAP_PROCESS_CONTINUE;
    }

    const size_t chunk_cap = self->rt_ref_buf.size();
    uint32_t pos = 0;
    while (pos < n_frames) {
        uint32_t blk = static_cast<uint32_t>(std::min<size_t>(chunk_cap, n_frames - pos));
        for (uint32_t i = 0; i < blk; ++i) {
            // Keep PDC bypass delay line continuously warm so live bypass toggles are phase-locked & glitch-free
            float b_l = (in_ptrs && in_ch >= 1 && in_ptrs[0] && std::isfinite(in_ptrs[0][pos + i])) ? in_ptrs[0][pos + i] : 0.0f;
            float b_r = (in_ptrs && in_ch >= 2 && in_ptrs[1] && std::isfinite(in_ptrs[1][pos + i])) ? in_ptrs[1][pos + i] : b_l;
            self->bypass_ring_l[self->bypass_ring_write] = b_l;
            self->bypass_ring_r[self->bypass_ring_write] = b_r;
            self->bypass_ring_write = (self->bypass_ring_write + 1) & bmask;

            double r_in = 0.0, t_in = 0.0;
            if (is_az) {
                // Stereo Azimuth: Ch0 = Left (Ref), Ch1 = Right (Target)
                if (in_ptrs && in_ch >= 1 && in_ptrs[0]) r_in = in_ptrs[0][pos + i];
                if (in_ptrs && in_ch >= 2 && in_ptrs[1]) t_in = in_ptrs[1][pos + i];
                else t_in = r_in;
            } else {
                // Boom+Lav Sidechain: Bus 1 = Reference, Bus 0 = Target
                if (sc_ptrs && sc_ch >= 1 && sc_ptrs[0]) {
                    r_in = (sc_ch >= 2 && sc_ptrs[1])
                               ? 0.5 * (sc_ptrs[0][pos + i] + sc_ptrs[1][pos + i])
                               : sc_ptrs[0][pos + i];
                }
                if (in_ptrs && in_ch >= 1 && in_ptrs[0]) {
                    t_in = (in_ch >= 2 && in_ptrs[1])
                               ? 0.5 * (in_ptrs[0][pos + i] + in_ptrs[1][pos + i])
                               : in_ptrs[0][pos + i];
                }
            }
            self->rt_ref_buf[i] = std::isfinite(r_in) ? r_in : 0.0;
            self->rt_tgt_buf[i] = std::isfinite(t_in) ? t_in : 0.0;
        }

        self->rt_aligner.process_block(self->rt_ref_buf.data(), self->rt_tgt_buf.data(),
                                       self->rt_ref_out.data(), self->rt_tgt_out.data(),
                                       blk, p);

        if (is_az) {
            for (uint32_t i = 0; i < blk; ++i) {
                double l_out = self->rt_ref_out[i];
                double r_out = self->rt_tgt_out[i];
                if (mon_sum) {
                    double m = 0.5 * (l_out + r_out);
                    l_out = m;
                    r_out = m;
                }
                if (out_ch >= 1 && out_ptrs[0]) out_ptrs[0][pos + i] = safe_float(l_out);
                if (out_ch >= 2 && out_ptrs[1]) out_ptrs[1][pos + i] = safe_float(r_out);
            }
        } else {
            for (uint32_t i = 0; i < blk; ++i) {
                double y = mon_sum ? (0.5 * (self->rt_ref_out[i] + self->rt_tgt_out[i]))
                                   : self->rt_tgt_out[i];
                float yf = safe_float(y);
                for (uint32_t c = 0; c < out_ch; ++c) {
                    if (out_ptrs[c]) out_ptrs[c][pos + i] = yf;
                }
            }
        }
        pos += blk;
    }
    return CLAP_PROCESS_CONTINUE;
}

const void* plug_get_extension(const clap_plugin_t*, const char* id) {
    if (!id) return nullptr;
    if (std::strcmp(id, CLAP_EXT_AUDIO_PORTS) == 0) return &kAudioPortsExt;
    if (std::strcmp(id, CLAP_EXT_PARAMS) == 0) return &kParamsExt;
    if (std::strcmp(id, CLAP_EXT_STATE) == 0) return &kStateExt;
    if (std::strcmp(id, CLAP_EXT_LATENCY) == 0) return &kLatencyExt;
    if (std::strcmp(id, CLAP_EXT_ARA_PLUGINEXTENSION) == 0 ||
        std::strcmp(id, CLAP_EXT_ARA_PLUGINEXTENSION_COMPAT) == 0) {
        return &kAraPlugExt;
    }
#ifdef __APPLE__
    if (std::strcmp(id, CLAP_EXT_GUI) == 0) return &kGuiExt;
#endif
    return nullptr;
}

void plug_on_main_thread(const clap_plugin_t* plug) {
    auto* self = static_cast<PhaseMatchPlugin*>(plug->plugin_data);
    if (self->host_meta_dirty.exchange(false, std::memory_order_acq_rel)) {
        if (self->host_latency && self->host_latency->changed) self->host_latency->changed(self->host);
    }
}

// --- CLAP Factory ---
uint32_t factory_count(const clap_plugin_factory_t*) { return 1; }
const clap_plugin_descriptor_t* factory_get_desc(const clap_plugin_factory_t*, uint32_t idx) {
    return idx == 0 ? &kDescriptor : nullptr;
}
const clap_plugin_t* factory_create(const clap_plugin_factory_t*, const clap_host_t* host, const char* id) {
    if (!id || std::strcmp(id, kPluginId) != 0) return nullptr;
    auto* self = new PhaseMatchPlugin(host);
    self->clap_plug.desc = &kDescriptor;
    self->clap_plug.plugin_data = self;
    self->clap_plug.init = plug_init;
    self->clap_plug.destroy = plug_destroy;
    self->clap_plug.activate = plug_activate;
    self->clap_plug.deactivate = plug_deactivate;
    self->clap_plug.start_processing = plug_start_processing;
    self->clap_plug.stop_processing = plug_stop_processing;
    self->clap_plug.reset = plug_reset;
    self->clap_plug.process = plug_process;
    self->clap_plug.get_extension = plug_get_extension;
    self->clap_plug.on_main_thread = plug_on_main_thread;
    return &self->clap_plug;
}

const clap_plugin_factory_t kPluginFactory = {factory_count, factory_get_desc, factory_create};

// --- ARA2 Factory ---
uint32_t ara_factory_count(const clap_ara_factory_t*) { return 1; }
const ARA::ARAFactory* ara_factory_get(const clap_ara_factory_t*, uint32_t idx) {
    return idx == 0 ? PhaseMatchAraDocumentController::get_ara_factory() : nullptr;
}
const char* ara_factory_plugin_id(const clap_ara_factory_t*, uint32_t idx) {
    return idx == 0 ? kPluginId : nullptr;
}
const clap_ara_factory_t kAraFactory = {ara_factory_count, ara_factory_get, ara_factory_plugin_id};

// --- AUv2 Factory Info ---
bool auv2_get_info(const clap_plugin_factory_as_auv2_t*, uint32_t idx, clap_plugin_info_as_auv2_t* info) {
    if (idx != 0 || !info) return false;
    std::memcpy(info->au_type, "aufx", 5);
    std::memcpy(info->au_subt, "PhMt", 5);
    return true;
}
const clap_plugin_factory_as_auv2_t kAuv2FactoryInfo = {"Lumo", "Lumonopolis", auv2_get_info};

}  // namespace
}  // namespace phase_match

extern "C" {

bool phase_match_entry_init(const char*) { return true; }
void phase_match_entry_deinit(void) {}

const void* phase_match_entry_get_factory(const char* factory_id) {
    if (!factory_id) return nullptr;
    if (std::strcmp(factory_id, CLAP_PLUGIN_FACTORY_ID) == 0) return &phase_match::kPluginFactory;
    if (std::strcmp(factory_id, CLAP_PLUGIN_FACTORY_INFO_AUV2) == 0) return &phase_match::kAuv2FactoryInfo;
    if (std::strcmp(factory_id, CLAP_EXT_ARA_FACTORY) == 0 ||
        std::strcmp(factory_id, CLAP_EXT_ARA_FACTORY_COMPAT) == 0) {
        return &phase_match::kAraFactory;
    }
    return nullptr;
}

}  // extern "C"
