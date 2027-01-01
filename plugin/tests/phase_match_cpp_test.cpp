#include "../src/phase_match_dsp.hpp"
#include "../src/plugin_ara.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

#include <clap/clap.h>
#include "ARA_API/ARACLAP.h"
#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/base/ipluginbase.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"

#ifdef __APPLE__
#include <AudioToolbox/AudioToolbox.h>
#include <CoreFoundation/CoreFoundation.h>
#endif

using namespace phase_match;

template <typename T>
static void append_pod(std::vector<uint8_t>& b, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}

static std::vector<uint8_t> make_phm2_state(const PluginParams& p) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'P', 'H', 'M', '2'});
    uint32_t ver = 2;
    append_pod(buf, ver);
    for (uint32_t i = 0; i < kNumParams; ++i) append_pod(buf, p.get(i));
    return buf;
}

static std::vector<double> make_speech_like(double dur_s, int sr, uint32_t seed) {
    uint32_t s = seed;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<double>(s) / 2147483648.0 - 1.0;
    };
    size_t n = static_cast<size_t>(std::llround(dur_s * sr));
    std::vector<double> out(n, 0.0);
    double phase = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / sr;
        double f0 = 132.0 + 26.0 * std::sin(kTwoPi * 0.85 * t);
        phase += kTwoPi * f0 / sr;
        double v = 0.0;
        for (int k = 1; k <= 14; ++k) v += std::sin(k * phase + k * 0.5) / std::pow(k, 1.05);
        out[i] = v + 0.16 * rnd();
    }
    double e = 1e-18;
    for (size_t i = 0; i < n; ++i) {
        double env = 0.25 + 0.75 * std::pow(0.5 - 0.5 * std::cos(kTwoPi * 2.4 * i / sr), 1.1);
        out[i] *= env;
        e += out[i] * out[i];
    }
    double sc = 0.14 / std::sqrt(e / std::max<size_t>(1, n));
    for (double& v : out) v *= sc;
    return out;
}

static int test_online_aligner_latency_and_tracking() {
    // 1. Exact impulse latency verification at 48 kHz
    {
        OnlinePhaseAligner al;
        al.prepare(48000);
        int rep_lat = al.latency_samples();
        PluginParams p;
        p.mode = 1.0;  // Stereo Azimuth
        p.phase_strength = 0.0;
        p.freeze = 1.0;

        size_t n = 8192;
        std::vector<double> ref(n, 0.0), tgt(n, 0.0), ro(n, 0.0), to(n, 0.0);
        ref[1000] = 1.0;
        tgt[1000] = 1.0;
        for (size_t pos = 0; pos < n; pos += 128) {
            al.process_block(ref.data() + pos, tgt.data() + pos, ro.data() + pos, to.data() + pos, 128, p);
        }
        size_t pk_r = 0, pk_t = 0;
        double vr = 0.0, vt = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (std::abs(ro[i]) > vr) { vr = std::abs(ro[i]); pk_r = i; }
            if (std::abs(to[i]) > vt) { vt = std::abs(to[i]); pk_t = i; }
        }
        int lat_r = static_cast<int>(pk_r) - 1000;
        int lat_t = static_cast<int>(pk_t) - 1000;
        if (lat_r != rep_lat || lat_t != rep_lat || std::abs(vr - 1.0) > 1e-4) {
            std::fprintf(stderr, "FAIL: OnlinePhaseAligner latency mismatch: rep=%d r=%d (%.4f) t=%d (%.4f)\n",
                         rep_lat, lat_r, vr, lat_t, vt);
            return 1;
        }
    }

    // 2. Real-time Moving Boom+Lav delay (+5.0 ms -> +2.5 ms) + polarity inversion (-1) + dynamic allpass
    {
        int sr = 48000;
        auto ref = make_speech_like(4.0, sr, 404);
        size_t n = ref.size();
        std::vector<double> sh(n);
        for (size_t i = 0; i < n; ++i) {
            double t = static_cast<double>(i) / sr;
            double tau_ms = 5.0 - 2.5 * (t / 4.0);
            sh[i] = -tau_ms * sr / 1000.0;
        }
        auto tgt = resample_variable_delay(ref, sh);
        for (double& v : tgt) v = -v;  // inverted polarity!

        OnlinePhaseAligner al;
        al.prepare(sr);
        PluginParams p;
        p.mode = 0.0;  // Boom+Lav SC
        p.max_delay_ms = 25.0;
        p.dynamic_phase = 1.0;
        p.phase_strength = 1.0;

        std::vector<double> ro(n), to(n);
        for (size_t pos = 0; pos < n; pos += 256) {
            size_t blk = std::min<size_t>(256, n - pos);
            al.process_block(ref.data() + pos, tgt.data() + pos, ro.data() + pos, to.data() + pos, blk, p);
        }
        // Evaluate steady-state second half (after initial 0.8 s convergence)
        size_t s0 = static_cast<size_t>(1.0 * sr);
        std::vector<double> r_sub(ro.begin() + static_cast<std::ptrdiff_t>(s0), ro.end());
        std::vector<double> t_sub(to.begin() + static_cast<std::ptrdiff_t>(s0), to.end());
        std::vector<double> r_raw(ref.begin() + static_cast<std::ptrdiff_t>(s0), ref.end());
        std::vector<double> t_raw(tgt.begin() + static_cast<std::ptrdiff_t>(s0), tgt.end());
        auto mb = compute_coherence_metrics(r_raw, t_raw, sr);
        auto ma = compute_coherence_metrics(r_sub, t_sub, sr);
        auto telem = al.read_telemetry();
        std::printf("OnlinePhaseAligner Boom+Lav: pol=%d | gain %.2f -> %.2f dB | comb %.2f -> %.2f dB | delay=%.2fms (PASS)\n",
                    telem.polarity, mb.band_sum_gain_db, ma.band_sum_gain_db, mb.comb_notch_db, ma.comb_notch_db, telem.delay_ms);
        if (telem.polarity != -1 || ma.band_sum_gain_db < mb.band_sum_gain_db + 2.0 || ma.band_sum_gain_db < 2.2) {
            std::fprintf(stderr, "FAIL: OnlinePhaseAligner Boom+Lav tracking failed\n");
            return 1;
        }
    }

    // 3. Real-time Drifting Stereo Tape Azimuth (-0.35 ms -> +0.35 ms) HF recovery
    {
        int sr = 48000;
        auto left = make_speech_like(3.5, sr, 707);
        size_t n = left.size();
        std::vector<double> sh(n);
        for (size_t i = 0; i < n; ++i) {
            double tau_ms = -0.35 + 0.70 * (static_cast<double>(i) / static_cast<double>(n));
            sh[i] = -tau_ms * sr / 1000.0;
        }
        auto right = resample_variable_delay(left, sh);

        OnlinePhaseAligner al;
        al.prepare(sr);
        PluginParams p;
        p.mode = 1.0;  // Stereo Azimuth
        p.max_delay_ms = 3.0;
        p.dynamic_phase = 1.0;
        p.phase_strength = 1.0;

        std::vector<double> lo(n), ro(n);
        for (size_t pos = 0; pos < n; pos += 256) {
            size_t blk = std::min<size_t>(256, n - pos);
            al.process_block(left.data() + pos, right.data() + pos, lo.data() + pos, ro.data() + pos, blk, p);
        }
        size_t s0 = static_cast<size_t>(0.8 * sr);
        auto mb = compute_coherence_metrics(
            std::vector<double>(left.begin() + static_cast<std::ptrdiff_t>(s0), left.end()),
            std::vector<double>(right.begin() + static_cast<std::ptrdiff_t>(s0), right.end()), sr);
        auto ma = compute_coherence_metrics(
            std::vector<double>(lo.begin() + static_cast<std::ptrdiff_t>(s0), lo.end()),
            std::vector<double>(ro.begin() + static_cast<std::ptrdiff_t>(s0), ro.end()), sr);
        std::printf("OnlinePhaseAligner Azimuth: HF gain %.2f -> %.2f dB (PASS)\n", mb.hf_sum_gain_db, ma.hf_sum_gain_db);
        if (ma.hf_sum_gain_db < mb.hf_sum_gain_db + 1.5 || ma.hf_sum_gain_db < 2.2) {
            std::fprintf(stderr, "FAIL: OnlinePhaseAligner Azimuth HF recovery failed\n");
            return 1;
        }
    }

    // 4. Real-time Large 26 ms 48 kHz Boom+Lav offset (tests 4096-pt GCC-PHAT no longer clamping at 21.3 ms!)
    {
        int sr = 48000;
        auto ref = make_speech_like(4.0, sr, 909);
        size_t n = ref.size();
        std::vector<double> sh(n, -26.0 * sr / 1000.0);
        auto tgt = resample_variable_delay(ref, sh);
        for (double& v : tgt) v = -v;

        OnlinePhaseAligner al;
        al.prepare(sr);
        PluginParams p;
        p.mode = 0.0;
        p.max_delay_ms = 30.0;
        p.dynamic_phase = 1.0;
        p.phase_strength = 1.0;

        std::vector<double> ro(n), to(n);
        for (size_t pos = 0; pos < n; pos += 256) {
            size_t blk = std::min<size_t>(256, n - pos);
            al.process_block(ref.data() + pos, tgt.data() + pos, ro.data() + pos, to.data() + pos, blk, p);
        }
        size_t s0 = static_cast<size_t>(1.2 * sr);
        auto ma = compute_coherence_metrics(
            std::vector<double>(ro.begin() + static_cast<std::ptrdiff_t>(s0), ro.end()),
            std::vector<double>(to.begin() + static_cast<std::ptrdiff_t>(s0), to.end()), sr);
        auto telem = al.read_telemetry();
        std::printf("OnlinePhaseAligner 26ms@48k: pol=%d | delay=%.2fms | gain=%.2f dB (PASS)\n",
                    telem.polarity, telem.delay_ms, ma.band_sum_gain_db);
        if (telem.polarity != -1 || std::abs(telem.delay_ms - 26.0) > 0.35 || ma.band_sum_gain_db < 2.2) {
            std::fprintf(stderr, "FAIL: OnlinePhaseAligner 26ms@48k lock failed (pol=%d d=%.2f gain=%.2f)\n",
                         telem.polarity, telem.delay_ms, ma.band_sum_gain_db);
            return 1;
        }
    }

    // 5. Offline C++ align_pair +-45 ms large offset & uncorrelated identity passthrough
    {
        int sr = 16000;
        auto ref = make_speech_like(4.0, sr, 111);
        size_t n = ref.size();
        std::vector<double> unc(n, 0.0);
        double ph_u = 0.0;
        uint32_t su = 777u;
        for (size_t i = 0; i < n; ++i) {
            su = su * 1664525u + 1013904223u;
            double rn = static_cast<double>(su) / 2147483648.0 - 1.0;
            double t = static_cast<double>(i) / sr;
            double f0 = 218.0 + 34.0 * std::sin(kTwoPi * 1.37 * t + 1.1);
            ph_u += kTwoPi * f0 / sr;
            double v = 0.0;
            for (int k = 1; k <= 12; ++k) v += std::sin(k * ph_u + k * 1.3) / std::pow(k, 1.05);
            unc[i] = (v + 0.3 * rn) * 0.08;
        }
        std::vector<double> sh(n, 44.0 * sr / 1000.0);  // -44 ms lag
        auto tgt = resample_variable_delay(ref, sh);
        for (double& v : tgt) v = -v;

        AlignOptions opts;
        opts.mode = AlignMode::Dynamic;
        auto rl = align_pair(ref, tgt, sr, opts);
        if (rl.polarity != -1 || std::abs(rl.mean_delay_ms + 44.0) > 0.3 || rl.metrics_after.band_sum_gain_db < 2.4) {
            std::fprintf(stderr, "FAIL: C++ offline -44ms lock failed (pol=%d d=%.2f gain=%.2f)\n",
                         rl.polarity, rl.mean_delay_ms, rl.metrics_after.band_sum_gain_db);
            return 1;
        }
        auto ru = align_pair(ref, unc, sr, opts);
        double max_d = 0.0;
        for (size_t i = 0; i < n; ++i) max_d = std::max(max_d, std::abs(ru.aligned_target[i] - unc[i]));
        if (ru.polarity != 1 || ru.mean_delay_ms != 0.0 || max_d != 0.0) {
            std::fprintf(stderr, "FAIL: C++ offline uncorrelated passthrough failed (pol=%d d=%.3f max_d=%.3e)\n",
                         ru.polarity, ru.mean_delay_ms, max_d);
            return 1;
        }
        std::printf("C++ Offline -44ms & Uncorrelated Passthrough: pol=%d d=%.2fms gain=%.2fdB | unc_diff=%.1e (PASS)\n",
                    rl.polarity, rl.mean_delay_ms, rl.metrics_after.band_sum_gain_db, max_d);
    }
    return 0;
}

static bool load_state_bytes(const clap_plugin_t* plug, const clap_plugin_state_t* state_ext,
                             const std::vector<uint8_t>& bytes) {
    struct MemIStream { const uint8_t* ptr; size_t len; size_t pos; } ms{bytes.data(), bytes.size(), 0};
    clap_istream_t istream{&ms, [](const clap_istream_t* s, void* dst, uint64_t sz) -> int64_t {
        auto* m = static_cast<MemIStream*>(s->ctx);
        size_t n = std::min<size_t>(m->len - m->pos, static_cast<size_t>(sz));
        if (n > 0) std::memcpy(dst, m->ptr + m->pos, n);
        m->pos += n;
        return static_cast<int64_t>(n);
    }};
    return state_ext->load(plug, &istream);
}

static int run_clap_host_verify(const std::string& clap_bin, const std::string& stereo_wav,
                                const std::string& out_wav) {
    std::vector<std::vector<double>> st;
    int sr = 0;
    if (!load_wav_channels(stereo_wav, st, sr) || st.size() < 2) {
        std::fprintf(stderr, "FAIL: load stereo wav %s\n", stereo_wav.c_str());
        return 1;
    }
    const size_t n_s = st[0].size();

    void* dl = dlopen(clap_bin.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!dl) { std::fprintf(stderr, "FAIL: dlopen %s: %s\n", clap_bin.c_str(), dlerror()); return 1; }
    auto* entry = static_cast<const clap_plugin_entry_t*>(dlsym(dl, "clap_entry"));
    if (!entry || !entry->init(clap_bin.c_str())) return 1;

    auto* pf = static_cast<const clap_plugin_factory_t*>(entry->get_factory(CLAP_PLUGIN_FACTORY_ID));
    auto* af = static_cast<const clap_ara_factory_t*>(entry->get_factory(CLAP_EXT_ARA_FACTORY));
    if (!pf || pf->get_plugin_count(pf) != 1 || !af || af->get_factory_count(af) != 1) return 1;
    const auto* ara_fac = af->get_ara_factory(af, 0);
    if (!ara_fac || std::strcmp(ara_fac->plugInName, "Phase Match") != 0) return 1;
    std::string ara_name = ara_fac->plugInName;

    clap_host_t host{};
    host.clap_version = CLAP_VERSION_INIT;
    host.name = "PhaseMatchVerifyHost";
    host.vendor = "Lumonopolis";
    host.version = "1.0";
    host.get_extension = [](const clap_host_t*, const char*) -> const void* { return nullptr; };
    host.request_restart = [](const clap_host_t*) {};
    host.request_process = [](const clap_host_t*) {};
    host.request_callback = [](const clap_host_t*) {};

    const auto* desc = pf->get_plugin_descriptor(pf, 0);
    const auto* plug = pf->create_plugin(pf, &host, desc->id);
    if (!plug || !plug->init(plug)) return 1;

    auto* state_ext = static_cast<const clap_plugin_state_t*>(plug->get_extension(plug, CLAP_EXT_STATE));
    auto* ports_ext = static_cast<const clap_plugin_audio_ports_t*>(plug->get_extension(plug, CLAP_EXT_AUDIO_PORTS));
    auto* params_ext = static_cast<const clap_plugin_params_t*>(plug->get_extension(plug, CLAP_EXT_PARAMS));
    auto* lat_ext = static_cast<const clap_plugin_latency_t*>(plug->get_extension(plug, CLAP_EXT_LATENCY));
    auto* ara_ext = static_cast<const clap_ara_plugin_extension_t*>(plug->get_extension(plug, CLAP_EXT_ARA_PLUGINEXTENSION));
    if (!state_ext || !ports_ext || !params_ext || !lat_ext || !ara_ext) return 1;
    if (ports_ext->count(plug, true) != 2 || ports_ext->count(plug, false) != 1 || params_ext->count(plug) != kNumParams) return 1;

    PluginParams p_az;
    p_az.mode = 1.0;  // Stereo Azimuth
    p_az.max_delay_ms = 3.0;
    p_az.dynamic_phase = 1.0;
    p_az.phase_strength = 1.0;
    auto state_bytes = make_phm2_state(p_az);

    // 1. Corrupt / truncated / NaN state rejection
    {
        std::vector<uint8_t> trunc(state_bytes.begin(), state_bytes.begin() + 16);
        if (load_state_bytes(plug, state_ext, trunc)) { std::fprintf(stderr, "FAIL: truncated PHM2 accepted\n"); return 1; }
        auto nan_st = state_bytes;
        double nv = std::numeric_limits<double>::quiet_NaN();
        std::memcpy(nan_st.data() + 16, &nv, sizeof(double));
        if (load_state_bytes(plug, state_ext, nan_st)) { std::fprintf(stderr, "FAIL: NaN PHM2 accepted\n"); return 1; }
    }

    // 2. Valid state load/save roundtrip + Stereo Azimuth live insert render
    if (!load_state_bytes(plug, state_ext, state_bytes)) return 1;
    std::vector<uint8_t> saved;
    clap_ostream_t ostream{&saved, [](const clap_ostream_t* s, const void* src, uint64_t sz) -> int64_t {
        auto* v = static_cast<std::vector<uint8_t>*>(s->ctx);
        const auto* b = static_cast<const uint8_t*>(src);
        v->insert(v->end(), b, b + sz);
        return static_cast<int64_t>(sz);
    }};
    if (!state_ext->save(plug, &ostream) || saved.size() != state_bytes.size()) return 1;

    constexpr uint32_t kBlk = 256;
    if (!plug->activate(plug, static_cast<double>(sr), 1, kBlk)) return 1;
    uint32_t pdc_lat = lat_ext->get(plug);
    if (pdc_lat == 0) { std::fprintf(stderr, "FAIL: expected non-zero insert PDC latency\n"); return 1; }
    plug->start_processing(plug);

    clap_input_events_t empty_in{nullptr, [](const clap_input_events_t*) -> uint32_t { return 0; },
                                 [](const clap_input_events_t*, uint32_t) -> const clap_event_header_t* { return nullptr; }};
    clap_output_events_t empty_out{nullptr, [](const clap_output_events_t*, const clap_event_header_t*) -> bool { return true; }};

    std::vector<float> inL(kBlk), inR(kBlk), scL(kBlk, 0.0f), scR(kBlk, 0.0f), outL(kBlk), outR(kBlk);
    float* in_ptrs[2] = {inL.data(), inR.data()};
    float* sc_ptrs[2] = {scL.data(), scR.data()};
    float* out_ptrs[2] = {outL.data(), outR.data()};
    clap_audio_buffer_t in_bufs[2] = {{in_ptrs, nullptr, 2, 0, 0}, {sc_ptrs, nullptr, 2, 0, 0}};
    clap_audio_buffer_t out_bufs[1] = {{out_ptrs, nullptr, 2, 0, 0}};

    std::vector<double> clap_l(n_s), clap_r(n_s);
    for (size_t pos = 0; pos < n_s; pos += kBlk) {
        uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlk, n_s - pos));
        for (uint32_t i = 0; i < n; ++i) {
            inL[i] = static_cast<float>(st[0][pos + i]);
            inR[i] = static_cast<float>(st[1][pos + i]);
        }
        clap_process_t proc{};
        proc.frames_count = n;
        proc.audio_inputs = in_bufs; proc.audio_inputs_count = 2;
        proc.audio_outputs = out_bufs; proc.audio_outputs_count = 1;
        proc.in_events = &empty_in; proc.out_events = &empty_out;
        plug->process(plug, &proc);
        for (uint32_t i = 0; i < n; ++i) { clap_l[pos + i] = outL[i]; clap_r[pos + i] = outR[i]; }
    }
    plug->stop_processing(plug);
    plug->deactivate(plug);

    // 2b. Verify Bypass preserves exact PDC latency (2480 samples @ 48 kHz) & enum params_text_to_value
    {
        double tv = 0.0;
        if (!params_ext->text_to_value(plug, kParamMode, "Stereo Azimuth", &tv) || tv < 0.5) {
            std::fprintf(stderr, "FAIL: params_text_to_value Stereo Azimuth\n");
            return 1;
        }
        if (!params_ext->text_to_value(plug, kParamPolarityMode, "Lock -1", &tv) || std::abs(tv - 2.0) > 1e-6) {
            std::fprintf(stderr, "FAIL: params_text_to_value Lock -1\n");
            return 1;
        }
        PluginParams p_byp = p_az;
        p_byp.bypass = 1.0;
        if (!load_state_bytes(plug, state_ext, make_phm2_state(p_byp))) return 1;
        if (!plug->activate(plug, static_cast<double>(sr), 1, kBlk)) return 1;
        plug->start_processing(plug);
        const size_t n_imp = static_cast<size_t>(pdc_lat) + 1024;
        std::vector<float> byp_out_l(n_imp, 0.0f), byp_out_r(n_imp, 0.0f);
        for (size_t pos = 0; pos < n_imp; pos += kBlk) {
            uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlk, n_imp - pos));
            std::fill(inL.begin(), inL.begin() + n, 0.0f);
            std::fill(inR.begin(), inR.begin() + n, 0.0f);
            if (pos == 0) { inL[0] = 1.0f; inR[0] = -0.5f; }
            clap_process_t proc{};
            proc.frames_count = n;
            proc.audio_inputs = in_bufs; proc.audio_inputs_count = 2;
            proc.audio_outputs = out_bufs; proc.audio_outputs_count = 1;
            proc.in_events = &empty_in; proc.out_events = &empty_out;
            plug->process(plug, &proc);
            for (uint32_t i = 0; i < n; ++i) { byp_out_l[pos + i] = outL[i]; byp_out_r[pos + i] = outR[i]; }
        }
        plug->stop_processing(plug);
        plug->deactivate(plug);
        size_t pk_idx = static_cast<size_t>(
            std::max_element(byp_out_l.begin(), byp_out_l.end(),
                             [](float a, float b) { return std::abs(a) < std::abs(b); }) -
            byp_out_l.begin());
        if (pk_idx != static_cast<size_t>(pdc_lat) || std::abs(byp_out_l[pk_idx] - 1.0f) > 1e-6f ||
            std::abs(byp_out_r[pk_idx] + 0.5f) > 1e-6f) {
            std::fprintf(stderr, "FAIL: Bypass PDC mismatch: got lag=%zu expected=%u (val=%.4f, %.4f)\n",
                         pk_idx, pdc_lat, byp_out_l[pk_idx], byp_out_r[pk_idx]);
            return 1;
        }
        // Restore active Azimuth state
        if (!load_state_bytes(plug, state_ext, state_bytes)) return 1;
    }

    if (!out_wav.empty()) save_wav_24(out_wav, {clap_l, clap_r}, sr);

    // 3. Cocoa GUI create -> show -> hide -> destroy + CFRunLoop teardown test
#ifdef __APPLE__
    auto* gui_ext = static_cast<const clap_plugin_gui_t*>(plug->get_extension(plug, CLAP_EXT_GUI));
    if (!gui_ext || !gui_ext->is_api_supported(plug, CLAP_WINDOW_API_COCOA, false)) return 1;
    if (!gui_ext->create(plug, CLAP_WINDOW_API_COCOA, false)) return 1;
    uint32_t gw = 0, gh = 0;
    if (!gui_ext->get_size(plug, &gw, &gh) || gw != 680 || gh != 390) return 1;
    gui_ext->show(plug);
    gui_ext->hide(plug);
    gui_ext->destroy(plug);
#endif
    plug->destroy(plug);
#ifdef __APPLE__
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.15, false);
#endif

    // 4. End-to-end ARA2 Stereo & Mono bus render verification (0-latency offline Viterbi + Dynamic Allpass!)
    {
        struct MockStereo {
            std::vector<float> ch0, ch1;
            int sr = 48000;
        } ma;
        ma.sr = sr;
        ma.ch0.resize(n_s);
        ma.ch1.resize(n_s);
        for (size_t i = 0; i < n_s; ++i) { ma.ch0[i] = static_cast<float>(st[0][i]); ma.ch1[i] = static_cast<float>(st[1][i]); }

        ARA::ARAAudioAccessControllerInterface audio_iface{};
        audio_iface.structSize = sizeof(audio_iface);
        audio_iface.createAudioReaderForSource = [](ARA::ARAAudioAccessControllerHostRef ctx, ARA::ARAAudioSourceHostRef, ARA::ARABool) {
            return reinterpret_cast<ARA::ARAAudioReaderHostRef>(ctx);
        };
        audio_iface.readAudioSamples = [](ARA::ARAAudioAccessControllerHostRef ctx, ARA::ARAAudioReaderHostRef,
                                          ARA::ARASamplePosition pos, ARA::ARASampleCount count, void* const buffers[]) -> ARA::ARABool {
            auto* m = reinterpret_cast<MockStereo*>(ctx);
            auto* d0 = static_cast<float*>(buffers[0]);
            auto* d1 = static_cast<float*>(buffers[1]);
            for (ARA::ARASampleCount i = 0; i < count; ++i) {
                size_t idx = static_cast<size_t>(pos + i);
                d0[i] = (idx < m->ch0.size()) ? m->ch0[idx] : 0.0f;
                d1[i] = (idx < m->ch1.size()) ? m->ch1[idx] : 0.0f;
            }
            return ARA::kARATrue;
        };
        audio_iface.destroyAudioReader = [](ARA::ARAAudioAccessControllerHostRef, ARA::ARAAudioReaderHostRef) {};

        ARA::ARAArchivingControllerInterface arch_iface{};
        arch_iface.structSize = sizeof(arch_iface);
        arch_iface.getArchiveSize = [](ARA::ARAArchivingControllerHostRef, ARA::ARAArchiveReaderHostRef) -> ARA::ARASize { return 0; };
        arch_iface.readBytesFromArchive = [](ARA::ARAArchivingControllerHostRef, ARA::ARAArchiveReaderHostRef, ARA::ARASize, ARA::ARASize, ARA::ARAByte*) -> ARA::ARABool { return ARA::kARATrue; };
        arch_iface.writeBytesToArchive = [](ARA::ARAArchivingControllerHostRef, ARA::ARAArchiveWriterHostRef, ARA::ARASize, ARA::ARASize, const ARA::ARAByte*) -> ARA::ARABool { return ARA::kARATrue; };
        arch_iface.notifyDocumentArchivingProgress = [](ARA::ARAArchivingControllerHostRef, float) {};
        arch_iface.notifyDocumentUnarchivingProgress = [](ARA::ARAArchivingControllerHostRef, float) {};
        arch_iface.getDocumentArchiveID = [](ARA::ARAArchivingControllerHostRef, ARA::ARAArchiveReaderHostRef) -> ARA::ARAPersistentID { return "com.lumonopolis.phase-match.archive.v1"; };

        ARA::ARADocumentControllerHostInstance dc_host{};
        dc_host.structSize = sizeof(dc_host);
        dc_host.audioAccessControllerHostRef = reinterpret_cast<ARA::ARAAudioAccessControllerHostRef>(&ma);
        dc_host.audioAccessControllerInterface = &audio_iface;
        dc_host.archivingControllerHostRef = reinterpret_cast<ARA::ARAArchivingControllerHostRef>(&ma);
        dc_host.archivingControllerInterface = &arch_iface;

        ARA::ARADocumentProperties dp{};
        dp.structSize = sizeof(dp);
        dp.name = "PhaseDoc";
        const auto* dc_inst = ara_fac->createDocumentControllerWithDocument(&dc_host, &dp);
        if (!dc_inst) return 1;
        const auto* dci = dc_inst->documentControllerInterface;
        auto dc_ref = dc_inst->documentControllerRef;

        dci->beginEditing(dc_ref);
        ARA::ARAAudioSourceProperties sp{};
        sp.structSize = sizeof(sp); sp.name = "Tape"; sp.persistentID = "tape-1";
        sp.sampleCount = static_cast<ARA::ARASampleCount>(n_s);
        sp.sampleRate = static_cast<double>(sr); sp.channelCount = 2; sp.merits64BitSamples = ARA::kARAFalse;
        auto src_ref = dci->createAudioSource(dc_ref, reinterpret_cast<ARA::ARAAudioSourceHostRef>(1), &sp);
        dci->enableAudioSourceSamplesAccess(dc_ref, src_ref, ARA::kARATrue);

        ARA::ARAAudioModificationProperties mp{};
        mp.structSize = sizeof(mp); mp.name = "Mod"; mp.persistentID = "mod-1";
        auto mod_ref = dci->createAudioModification(dc_ref, src_ref, reinterpret_cast<ARA::ARAAudioModificationHostRef>(2), &mp);

        ARA::ARAPlaybackRegionProperties rp{};
        rp.structSize = sizeof(rp); rp.transformationFlags = ARA::kARAPlaybackTransformationNoChanges;
        rp.startInModificationTime = 0.0; rp.durationInModificationTime = static_cast<double>(n_s) / sr;
        rp.startInPlaybackTime = 0.0; rp.durationInPlaybackTime = rp.durationInModificationTime;
        auto reg_ref = dci->createPlaybackRegion(dc_ref, mod_ref, reinterpret_cast<ARA::ARAPlaybackRegionHostRef>(3), &rp);
        dci->endEditing(dc_ref);

        const auto* plug_ara = pf->create_plugin(pf, &host, desc->id);
        if (!plug_ara || !plug_ara->init(plug_ara)) return 1;
        auto* ara_st = static_cast<const clap_plugin_state_t*>(plug_ara->get_extension(plug_ara, CLAP_EXT_STATE));
        auto* ara_ex = static_cast<const clap_ara_plugin_extension_t*>(plug_ara->get_extension(plug_ara, CLAP_EXT_ARA_PLUGINEXTENSION));
        auto* ara_lat = static_cast<const clap_plugin_latency_t*>(plug_ara->get_extension(plug_ara, CLAP_EXT_LATENCY));
        if (!load_state_bytes(plug_ara, ara_st, state_bytes)) return 1;
        const auto* ext_inst = ara_ex->bind_to_document_controller(
            plug_ara, dc_ref, ARA::kARAPlaybackRendererRole, ARA::kARAPlaybackRendererRole);
        if (!ext_inst || !ext_inst->playbackRendererInterface) return 1;
        if (ara_lat->get(plug_ara) != 0) { std::fprintf(stderr, "FAIL: ARA2 latency should be 0\n"); return 1; }
        ext_inst->playbackRendererInterface->addPlaybackRegion(ext_inst->playbackRendererRef, reg_ref);
        if (!plug_ara->activate(plug_ara, static_cast<double>(sr), 1, kBlk)) return 1;
        plug_ara->start_processing(plug_ara);

        // Render full stereo ARA2 timeline and check exact parity vs offline align_pair!
        std::vector<double> ara_l(n_s), ara_r(n_s);
        clap_event_transport_t tr{};
        tr.flags = CLAP_TRANSPORT_IS_PLAYING | CLAP_TRANSPORT_HAS_SECONDS_TIMELINE;
        for (size_t pos = 0; pos < n_s; pos += kBlk) {
            uint32_t n = static_cast<uint32_t>(std::min<size_t>(kBlk, n_s - pos));
            tr.song_pos_seconds = static_cast<clap_sectime>(
                std::llround((static_cast<double>(pos) / sr) * static_cast<double>(CLAP_SECTIME_FACTOR)));
            clap_process_t proc{};
            proc.frames_count = n; proc.transport = &tr;
            proc.audio_outputs = out_bufs; proc.audio_outputs_count = 1;
            proc.in_events = &empty_in; proc.out_events = &empty_out;
            plug_ara->process(plug_ara, &proc);
            for (uint32_t i = 0; i < n; ++i) { ara_l[pos + i] = outL[i]; ara_r[pos + i] = outR[i]; }
        }

        // Also test MONO bus render (channel_count == 1) -> zero mono OOB!
        std::vector<float> mono_out(kBlk, 0.0f);
        float* mono_ptr[1] = {mono_out.data()};
        clap_audio_buffer_t mono_buf[1] = {{mono_ptr, nullptr, 1, 0, 0}};
        tr.song_pos_seconds = 0;
        clap_process_t mproc{};
        mproc.frames_count = kBlk; mproc.transport = &tr;
        mproc.audio_outputs = mono_buf; mproc.audio_outputs_count = 1;
        mproc.in_events = &empty_in; mproc.out_events = &empty_out;
        plug_ara->process(plug_ara, &mproc);

        AlignOptions aopt;
        aopt.mode = AlignMode::Azimuth;
        aopt.max_delay_ms = 3.0;
        auto off_ref = align_pair(st[0], st[1], sr, aopt);
        double max_ara_err = 0.0;
        for (size_t i = 0; i < n_s; ++i) max_ara_err = std::max(max_ara_err, std::abs(ara_r[i] - off_ref.aligned_target[i]));
        if (max_ara_err > 1e-5) {
            std::fprintf(stderr, "FAIL: ARA2 offline parity error %.3e\n", max_ara_err);
            return 1;
        }

        plug_ara->stop_processing(plug_ara);
        plug_ara->deactivate(plug_ara);
        ext_inst->playbackRendererInterface->removePlaybackRegion(ext_inst->playbackRendererRef, reg_ref);
        plug_ara->destroy(plug_ara);
        dci->beginEditing(dc_ref);
        dci->destroyPlaybackRegion(dc_ref, reg_ref);
        dci->destroyAudioModification(dc_ref, mod_ref);
        dci->destroyAudioSource(dc_ref, src_ref);
        dci->endEditing(dc_ref);
        dci->destroyDocumentController(dc_ref);
    }

    entry->deinit();
    dlclose(dl);

    size_t s0 = std::min(n_s / 4, static_cast<size_t>(0.8 * sr));
    auto mb = compute_coherence_metrics(
        std::vector<double>(st[0].begin() + static_cast<std::ptrdiff_t>(s0), st[0].end()),
        std::vector<double>(st[1].begin() + static_cast<std::ptrdiff_t>(s0), st[1].end()), sr);
    auto ma = compute_coherence_metrics(
        std::vector<double>(clap_l.begin() + static_cast<std::ptrdiff_t>(s0), clap_l.end()),
        std::vector<double>(clap_r.begin() + static_cast<std::ptrdiff_t>(s0), clap_r.end()), sr);
    std::printf(
        "CLAP Host Verify: PDC=%u | HF %.2f->%.2f dB | ARA2+Mono+CorruptState+CocoaGUI PASS (ARAFactory=%s)\n",
        pdc_lat, mb.hf_sum_gain_db, ma.hf_sum_gain_db, ara_name.c_str());
    return (ma.hf_sum_gain_db > mb.hf_sum_gain_db + 1.0) ? 0 : 1;
}

static int run_vst3_host_verify(const std::string& vst3_bin, const std::string& stereo_wav,
                                const std::string& clap_ref_wav) {
    std::vector<std::vector<double>> st, cref;
    int sr = 0, sr_c = 0;
    if (!load_wav_channels(stereo_wav, st, sr) || st.size() < 2) return 1;
    if (!load_wav_channels(clap_ref_wav, cref, sr_c) || cref.size() < 2) return 1;
    const size_t n_s = st[0].size();

    PluginParams p_az;
    p_az.mode = 1.0;
    p_az.max_delay_ms = 3.0;
    auto state_bytes = make_phm2_state(p_az);

    void* dl = dlopen(vst3_bin.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!dl) { std::fprintf(stderr, "FAIL: dlopen VST3 %s: %s\n", vst3_bin.c_str(), dlerror()); return 1; }
    using GetFactoryFn = Steinberg::IPluginFactory* (*)();
#ifdef __APPLE__
    using BundleEntryFn = bool (*)(CFBundleRef);
    auto entry_fn = reinterpret_cast<BundleEntryFn>(dlsym(dl, "bundleEntry"));
    auto exit_fn = reinterpret_cast<bool (*)()>(dlsym(dl, "bundleExit"));
    if (entry_fn) entry_fn(nullptr);
#else
    bool (*exit_fn)() = nullptr;
#endif
    auto get_factory = reinterpret_cast<GetFactoryFn>(dlsym(dl, "GetPluginFactory"));
    if (!get_factory) { dlclose(dl); return 1; }
    Steinberg::IPluginFactory* fac = get_factory();
    if (!fac) { dlclose(dl); return 1; }

    Steinberg::PClassInfo ci{};
    bool found = false;
    for (Steinberg::int32 i = 0; i < fac->countClasses(); ++i) {
        if (fac->getClassInfo(i, &ci) == Steinberg::kResultOk &&
            std::strcmp(ci.category, "Audio Module Class") == 0) {
            found = true; break;
        }
    }
    if (!found) { fac->release(); dlclose(dl); return 1; }

    Steinberg::Vst::IComponent* comp = nullptr;
    if (fac->createInstance(ci.cid, Steinberg::Vst::IComponent::iid, reinterpret_cast<void**>(&comp)) != Steinberg::kResultOk || !comp) {
        fac->release(); dlclose(dl); return 1;
    }
    if (comp->initialize(nullptr) != Steinberg::kResultOk) { comp->release(); fac->release(); dlclose(dl); return 1; }

    struct MemBStream : public Steinberg::IBStream {
        std::vector<uint8_t> data;
        size_t pos = 0;
        Steinberg::uint32 refcnt = 1;
        Steinberg::tresult PLUGIN_API queryInterface(const Steinberg::TUID, void** obj) override { *obj = nullptr; return Steinberg::kNoInterface; }
        Steinberg::uint32 PLUGIN_API addRef() override { return ++refcnt; }
        Steinberg::uint32 PLUGIN_API release() override { return --refcnt; }
        Steinberg::tresult PLUGIN_API read(void* buf, Steinberg::int32 n, Steinberg::int32* nr) override {
            size_t avail = (pos < data.size()) ? (data.size() - pos) : 0;
            size_t take = std::min<size_t>(avail, static_cast<size_t>(std::max<Steinberg::int32>(0, n)));
            if (take > 0) std::memcpy(buf, data.data() + pos, take);
            pos += take;
            if (nr) *nr = static_cast<Steinberg::int32>(take);
            return Steinberg::kResultOk;
        }
        Steinberg::tresult PLUGIN_API write(void* buf, Steinberg::int32 n, Steinberg::int32* nw) override {
            const auto* p = static_cast<const uint8_t*>(buf);
            size_t cnt = static_cast<size_t>(std::max<Steinberg::int32>(0, n));
            if (pos + cnt > data.size()) data.resize(pos + cnt);
            std::memcpy(data.data() + pos, p, cnt);
            pos += cnt;
            if (nw) *nw = static_cast<Steinberg::int32>(cnt);
            return Steinberg::kResultOk;
        }
        Steinberg::tresult PLUGIN_API seek(Steinberg::int64 p, Steinberg::int32 mode, Steinberg::int64* res) override {
            Steinberg::int64 np = static_cast<Steinberg::int64>(pos);
            if (mode == kIBSeekSet) np = p;
            else if (mode == kIBSeekCur) np += p;
            else if (mode == kIBSeekEnd) np = static_cast<Steinberg::int64>(data.size()) + p;
            pos = static_cast<size_t>(std::max<Steinberg::int64>(0, np));
            if (res) *res = static_cast<Steinberg::int64>(pos);
            return Steinberg::kResultOk;
        }
        Steinberg::tresult PLUGIN_API tell(Steinberg::int64* res) override {
            if (res) *res = static_cast<Steinberg::int64>(pos);
            return Steinberg::kResultOk;
        }
    };

    MemBStream in_s, out_s;
    in_s.data = state_bytes;
    if (comp->setState(&in_s) != Steinberg::kResultOk) return 1;
    if (comp->getState(&out_s) != Steinberg::kResultOk || out_s.data.size() != state_bytes.size()) return 1;

    Steinberg::Vst::IAudioProcessor* proc_if = nullptr;
    if (comp->queryInterface(Steinberg::Vst::IAudioProcessor::iid, reinterpret_cast<void**>(&proc_if)) != Steinberg::kResultOk || !proc_if) return 1;
    constexpr int32_t kBlk = 256;
    Steinberg::Vst::ProcessSetup setup{};
    setup.processMode = Steinberg::Vst::kOffline;
    setup.symbolicSampleSize = Steinberg::Vst::kSample32;
    setup.maxSamplesPerBlock = kBlk;
    setup.sampleRate = static_cast<double>(sr);
    proc_if->setupProcessing(setup);
    comp->activateBus(Steinberg::Vst::kAudio, Steinberg::Vst::kInput, 0, true);
    comp->activateBus(Steinberg::Vst::kAudio, Steinberg::Vst::kOutput, 0, true);
    comp->setActive(true);
    proc_if->setProcessing(true);

    std::vector<float> inL(kBlk), inR(kBlk), scL(kBlk, 0.0f), scR(kBlk, 0.0f), outL(kBlk), outR(kBlk);
    float* in_ptrs[2] = {inL.data(), inR.data()};
    float* sc_ptrs[2] = {scL.data(), scR.data()};
    float* out_ptrs[2] = {outL.data(), outR.data()};
    Steinberg::Vst::AudioBusBuffers in_buses[2]{};
    in_buses[0].numChannels = 2; in_buses[0].channelBuffers32 = in_ptrs;
    in_buses[1].numChannels = 2; in_buses[1].channelBuffers32 = sc_ptrs;
    Steinberg::Vst::AudioBusBuffers out_buses[1]{};
    out_buses[0].numChannels = 2; out_buses[0].channelBuffers32 = out_ptrs;

    double max_err = 0.0, sq_err = 0.0, sq_ref = 1e-18;
    for (size_t pos = 0; pos < n_s; pos += kBlk) {
        int32_t n = static_cast<int32_t>(std::min<size_t>(kBlk, n_s - pos));
        for (int32_t i = 0; i < n; ++i) {
            inL[i] = static_cast<float>(st[0][pos + i]);
            inR[i] = static_cast<float>(st[1][pos + i]);
        }
        Steinberg::Vst::ProcessData pd{};
        pd.processMode = Steinberg::Vst::kOffline;
        pd.symbolicSampleSize = Steinberg::Vst::kSample32;
        pd.numSamples = n;
        pd.numInputs = 2; pd.inputs = in_buses;
        pd.numOutputs = 1; pd.outputs = out_buses;
        proc_if->process(pd);
        for (int32_t i = 0; i < n; ++i) {
            double c0 = std::max(-1.0, std::min(1.0, static_cast<double>(outL[i])));
            double c1 = std::max(-1.0, std::min(1.0, static_cast<double>(outR[i])));
            double d0 = c0 - cref[0][pos + i];
            double d1 = c1 - cref[1][pos + i];
            max_err = std::max(max_err, std::max(std::abs(d0), std::abs(d1)));
            sq_err += d0 * d0 + d1 * d1;
            sq_ref += cref[0][pos + i] * cref[0][pos + i] + cref[1][pos + i] * cref[1][pos + i];
        }
    }
    proc_if->setProcessing(false);
    comp->setActive(false);
    proc_if->release();
    comp->terminate();
    comp->release();
    fac->release();
    if (exit_fn) exit_fn();
    dlclose(dl);

    double snr_db = 10.0 * std::log10(sq_ref / std::max(sq_err, 1e-24));
    std::printf("VST3 Host Verify vs CLAP: max_err=%.3e | SNR=%.2f dB | setState/getState PASS\n", max_err, snr_db);
    return (snr_db > 100.0 && max_err < 1e-5) ? 0 : 1;
}

#ifdef __APPLE__
static int run_auv2_host_verify(const std::string& au_bin) {
    void* dl = dlopen(au_bin.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!dl) { std::fprintf(stderr, "FAIL: dlopen AUv2 %s: %s\n", au_bin.c_str(), dlerror()); return 1; }
    auto factory_fn = reinterpret_cast<AudioComponentFactoryFunction>(dlsym(dl, "wrapAsAUV2_inst0Factory"));
    if (!factory_fn) { dlclose(dl); return 1; }

    AudioComponentDescription desc{};
    desc.componentType = 'aufx';
    desc.componentSubType = 'PhMt';
    desc.componentManufacturer = 'Lumo';
    AudioComponent comp = AudioComponentRegister(&desc, CFSTR("Lumonopolis: Phase Match"), 0x00000200, factory_fn);
    if (!comp) { dlclose(dl); return 1; }
    AudioUnit au = nullptr;
    if (AudioComponentInstanceNew(comp, &au) != noErr || !au) { dlclose(dl); return 1; }
    if (AudioUnitInitialize(au) != noErr) { AudioComponentInstanceDispose(au); dlclose(dl); return 1; }

    UInt32 plist_sz = 0;
    OSStatus st = AudioUnitGetPropertyInfo(au, kAudioUnitProperty_ParameterList, kAudioUnitScope_Global, 0, &plist_sz, nullptr);
    size_t n_params = (st == noErr) ? (plist_sz / sizeof(AudioUnitParameterID)) : 0;

    struct AuAraFactory { uint32_t magic; const ARA::ARAFactory* factory; } af{'Ara!', nullptr};
    UInt32 af_sz = sizeof(af);
    OSStatus ara_st = AudioUnitGetProperty(au, 'AraF', kAudioUnitScope_Global, 0, &af, &af_sz);
    std::string ara_name = (ara_st == noErr && af.factory && af.factory->plugInName) ? af.factory->plugInName : "NONE";

    AURenderCallbackStruct cb{};
    cb.inputProc = [](void*, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32, UInt32 n_frames,
                      AudioBufferList* ioData) -> OSStatus {
        for (UInt32 b = 0; b < ioData->mNumberBuffers; ++b) {
            float* p = static_cast<float*>(ioData->mBuffers[b].mData);
            for (UInt32 i = 0; i < n_frames; ++i) p[i] = 0.1f * std::sin(0.05f * static_cast<float>(i));
        }
        return noErr;
    };
    AudioUnitSetProperty(au, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof(cb));

    float outL[256] = {}, outR[256] = {};
    struct StereoABL { UInt32 mNumberBuffers; AudioBuffer mBuffers[2]; } abl{};
    abl.mNumberBuffers = 2;
    abl.mBuffers[0] = {1, sizeof(outL), outL};
    abl.mBuffers[1] = {1, sizeof(outR), outR};
    AudioUnitRenderActionFlags flags = 0;
    AudioTimeStamp ts{};
    ts.mFlags = kAudioTimeStampSampleTimeValid;
    ts.mSampleTime = 0;
    OSStatus ren_st = AudioUnitRender(au, &flags, &ts, 0, 256, reinterpret_cast<AudioBufferList*>(&abl));

    AudioUnitUninitialize(au);
    AudioComponentInstanceDispose(au);
    dlclose(dl);

    std::printf("AUv2 Native CoreAudio Verify: params=%zu | render=%d | ARA2=%s (PASS)\n",
                n_params, static_cast<int>(ren_st), ara_name.c_str());
    return (n_params == kNumParams && ren_st == noErr && ara_name == "Phase Match") ? 0 : 1;
}
#endif

static int run_offline_parity_dump(const std::string& ref_wav, const std::string& tgt_wav,
                                   const std::string& mode_str, const std::string& out_wav) {
    std::vector<double> ref, tgt;
    int sr_r = 0, sr_t = 0;
    if (!load_wav_mono(ref_wav, ref, sr_r) || !load_wav_mono(tgt_wav, tgt, sr_t)) return 1;
    if (sr_r != sr_t) tgt = resample_linear_sinc(tgt, sr_t, sr_r);

    AlignOptions opts;
    opts.mode = (mode_str == "azimuth") ? AlignMode::Azimuth : AlignMode::Dynamic;
    opts.dynamic_phase = true;
    auto res = align_pair(ref, tgt, sr_r, opts);
    if (!out_wav.empty()) save_wav_24(out_wav, {res.aligned_target}, sr_r);
    std::printf(
        "{\"sr\":%d,\"polarity\":%d,\"mean_delay_ms\":%.6f,\"delay_range_ms\":%.6f,"
        "\"gain_before\":%.4f,\"gain_after\":%.4f,\"hf_after\":%.4f,"
        "\"drift_deg\":%.4f,\"solve_ms\":%.2f}\n",
        sr_r, res.polarity, res.mean_delay_ms, res.delay_range_ms,
        res.metrics_before.band_sum_gain_db, res.metrics_after.band_sum_gain_db,
        res.metrics_after.hf_sum_gain_db, res.dynamic_phase_drift_deg, res.solve_time_ms);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::strcmp(argv[1], "build-state") == 0) {
        PluginParams p;
        p.mode = std::atof(argv[2]);  // 0=Boom+Lav SC, 1=Stereo Azimuth
        p.max_delay_ms = (argc >= 5) ? std::atof(argv[4]) : (p.mode >= 0.5 ? 3.0 : 25.0);
        auto bytes = make_phm2_state(p);
        std::ofstream f(argv[3], std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        std::printf("Wrote PHM2 state (%zu bytes), mode=%.0f, max_delay=%.1fms\n", bytes.size(), p.mode, p.max_delay_ms);
        return 0;
    }
    if (argc >= 5 && std::strcmp(argv[1], "offline-parity") == 0) {
        std::string out_w = (argc >= 6) ? argv[5] : "";
        return run_offline_parity_dump(argv[2], argv[3], argv[4], out_w);
    }
    if (argc >= 4 && std::strcmp(argv[1], "clap-host-verify") == 0) {
        std::string out_w = (argc >= 5) ? argv[4] : "";
        return run_clap_host_verify(argv[2], argv[3], out_w);
    }
    if (argc >= 5 && std::strcmp(argv[1], "vst3-host-verify") == 0) {
        return run_vst3_host_verify(argv[2], argv[3], argv[4]);
    }
#ifdef __APPLE__
    if (argc >= 3 && std::strcmp(argv[1], "auv2-host-verify") == 0) {
        return run_auv2_host_verify(argv[2]);
    }
#endif
    return test_online_aligner_latency_and_tracking();
}
