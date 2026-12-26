# Benchmarks & Evaluation Methodology

All results below are measured on real `CC-BY 4.0` speech, multi-mic meetings, and `48 kHz` acoustic instruments with strictly disjoint `dev` and held-out `test` splits (zero test-set tuning). Run `python3 bench/fetch_corpora.py`, then `PYTHONPATH=python python3 bench/evaluate_gate1.py test` and `PYTHONPATH=python python3 bench/evaluate_v2.py test`.

## Datasets & Split Hygiene

- **Track A — Real Simultaneous Multi-Mic Speech (`edinburghcstr/ami`, `CC-BY 4.0`):** Exact time-matched close-talking Individual Headset (`ihm`) paired with distant room Array (`sdm`) recordings.
  - `dev` (`n=16` clips): meetings `ES2011a`, `ES2011b`, `ES2011c`, `IB4001`, `IB4010`.
  - `test` (`n=14` clips): strictly disjoint meetings and speakers (`EN2002a`, `EN2002c`, `ES2004c`).
- **Track B — Physically-Modeled Moving Boom + Lav (`48 kHz` & `16 kHz`):** Real dry speech (`OpenAIR` `adult_female_speech.wav` disjoint slices, `singing.wav`, disjoint AMI `dev`/`test` speakers) + real measured room IR (`terrys_typing_omni.wav`), continuous moving trajectories, `90–140 Hz` 2nd/4th-order Butterworth boom HPFs, polarity flips, and colored ambient room beds (`16–24 dB` SNR).
- **Track C — Dynamic Stereo Tape Azimuth (`48 kHz`):** Strictly disjoint `48 kHz` OpenAIR audio (`dev`: `flute_music.wav`, `tuba_music.wav`; `test`: `drums.wav`, `singing.wav`, `trumpet.wav`, `viola.wav`) through stereo ORTF IR (`stairwell_ortf.wav`, `-8.5 dB`) degraded with continuous analog azimuth drift (`±0.55 ms`).
- **Track D1 — Time-Varying Spectral Phase (`n=12` `dev`, `n=12` held-out `test`):** Real moving dialogue subjected to sweeping 2nd-order allpass head turns (`260 → 1700 Hz`), moving nearby-wall comb bounces (`0.6 → 2.4 ms`), and dual allpass shifts + walking delay + polarity inversion.
- **Track D2 — Multi-Mic Crosstalk (`1 Boom + 2/3 Actor Lavs`, `n=5` `dev`, `n=5` held-out `test`):** Real multi-actor dialogue scenes (2-actor and 3-actor roundtables with overlapping turns, `-9.5 dB` acoustic bleed between lavaliers, independent walking trajectories, and inverted polarities).

## Held-Out `test` & `dev` Results (`bench/results/gate1_*.json`, `v2_*.json`)

### Track A — Real AMI Simultaneous Close + Distant

| Split | Unaligned (dB) | `static_gcc_phat` (dB) | `static + phase` (dB) | **`phase-match` v2 (dB)** | Phase Cos (`un → stat → v2`) | Wins vs Static | Timbre Drift (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`n=16`) | -0.667 | +1.394 | +1.893 | **+1.986** | `-0.155 → 0.425 → 0.642` | **16/16** | **0.031** |
| **`test` (`n=14`)** | -0.622 | +1.242 | +1.789 | **+1.913** | `-0.136 → 0.375 → 0.621` | **14/14** | **0.037** |

### Track B — Moving Boom + Lav

| Split | Polarity Acc | Moving RMSE (`static → v2`) | Moving Gain (`un → static → v2`) | Comb Notch (`static → v2`) | Timbre Drift (dB) |
|---|---:|---:|---:|---:|---:|
| `dev` (`n=15`, 12 moving) | **100.0%** | `4.4471 ms → 0.0231 ms` | `-0.178 → +0.535 → +2.789 dB` (`+2.255 dB`) | `4.131 → 0.578 dB` (**-86.0%**) | **0.072** |
| **`test` (`n=20`, 16 moving)** | **100.0%** | `3.2923 ms → 0.0738 ms` | `-0.117 → +0.454 → +2.761 dB` (`+2.306 dB`) | `4.077 → 0.812 dB` (**-80.1%**) | **0.091** |

### Track C — `48 kHz` Real Stereo Tape Azimuth Drift

| Split | Polarity Acc | Azimuth RMSE (ms) | `2–12 kHz` HF Mono Gain (`un → static → v2`, GT) | Residual HF Loss (dB) | HF Recovery |
|---|---:|---:|---:|---:|---:|
| `dev` (`n=6`) | **100.0%** | **0.00175** | `-0.522 → -0.280 → +2.809 dB` (GT `+2.798`) | **0.000** | **100.0%** |
| **`test` (`n=12`)** | **100.0%** | **0.00207** | `-0.055 → -0.220 → +2.829 dB` (GT `+2.812`) | **0.002** | **99.9%** |

### Track D1 — Time-Varying Spectral Phase (Head Turns & Moving Wall Reflections)

| Split | Unaligned (dB) | Static (dB) | v1 Global Allpass (dB) | **v2 Dynamic Allpass (dB)** | Comb (`v1 → v2`) | Phase Cos (`v1 → v2`) | Wins vs v1 | Timbre Drift (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`n=12`) | -0.325 | +0.448 | +2.359 | **+2.754** (`+0.395 dB`) | `1.123 → 0.792 dB` | `0.748 → 0.899` | **12/12** | **0.101** |
| **`test` (`n=12`)** | -0.633 | +0.691 | +2.506 | **+2.763** (`+0.257 dB`) | `1.275 → 0.993 dB` | `0.801 → 0.904` | **12/12** | **0.130** |

### Track D2 — Crosstalk-Immune Multi-Mic (`1 Boom + 2/3 Actor Lavs`, `-9.5 dB` Bleed)

| Split | Naive Pairwise RMSE (ms) | **Multi-Mic RMSE (ms)** | Active-Actor Gain (`Naive → Multi-Mic`) | Mix Gain (`Raw → Lavs2Boom / Boom2Lavs`) | RMSE Wins vs Naive |
|---|---:|---:|---:|---:|---:|
| `dev` (`n=5` scenes) | 2.3650 | **0.0207** (`114×` lower) | `+2.397 → +2.617 dB` | `-0.121 → +3.355 / +1.796 dB` | **5/5** |
| **`test` (`n=5` scenes)** | 3.2397 | **0.8437** (`48k 2-actor: 5.657 → 0.013 ms`) | `+2.287 → +2.509 dB` | `-0.493 → +3.527 / +1.598 dB` | **5/5** |

## Native C++17 DAW Plugin & Live REAPER 7.79 Verification (`bench/results/plugin_reaper_verify.json`)

- **Formats Built & Verified (100% MIT / Apache-2.0, zero GPL):** `PhaseMatch.clap`, `PhaseMatch.vst3`, `PhaseMatch.component` (AUv2 `aufx`/`PhMt`/`Lumo` + ARA2 `<string>ARA</string>`, `plutil -lint OK`, ad-hoc `codesign OK`).
- **Offline C++17 ↔ Python Parity:** Real AMI `16 kHz` dynamic (+ dynamic spectral allpass) **`127.8 dB` SNR** (`max_err = 1.64e-7`, `83.9 ms` native C++ solve); `48 kHz` stereo azimuth **`127.6 dB` SNR** (`max_err = 2.94e-7`, `139.5 ms` solve).
- **Real-Time Lock-Free `OnlinePhaseAligner` (`phase_match_cpp_test`):**
  - Exact constant PDC impulse latency verified (`2480` samples @ `48 kHz` = `1456` lookahead + `1024` 75%-COLA STFT), preserved sample-for-sample under live Bypass toggle via a continuously fed lock-free bypass delay ring; wait-free triple-buffered telemetry (zero ARM64 data races).
  - Real-time moving Boom+Lav (`+5.0 → +2.5 ms` + inverted polarity): locks `pol = -1`, gain `+0.59 → +2.76 dB`, comb notch `3.97 → 0.45 dB` (`-88.7%`), end delay `2.53 ms`.
  - Real-time drifting stereo azimuth: `2–12 kHz` HF sum gain `-0.09 → +3.01 dB`.
- **Direct CLAP / Steinberg VST3 / Apple AUv2 Host Verification:**
  - Direct CLAP host: corrupt/truncated/NaN `"PHM2"` state rejected, valid state round-trip exact, Bypass exact `2480`-sample PDC impulse & enum `params_text_to_value` verified, real tape drums HF `-0.24 → +2.30 dB`, ARA2 stereo + mono bus `0`-latency offline parity `< 1e-5`, macOS Cocoa GUI (`680×390`, live Delay Trajectory + Comb Spectrum) `CFRunLoopRunInMode` teardown verified (`PASS`).
  - Direct Steinberg VST3 host vs CLAP: **`131.22 dB` SNR** (`max_err = 1.192e-7`), `setState`/`getState` round-trip (`PASS`).
  - Native Apple `AudioToolbox` AUv2 + ARA2 (`'AraF'`): `8` params, `AudioUnitRender == noErr`, `ARA2 = Phase Match` (`PASS`).
- **Live REAPER 7.79/macOS-arm64 (`-batchconvert`):**
  - Both `PhaseMatch.clap` and `PhaseMatch.vst3` indexed cleanly.
  - REAPER CLAP Stereo Azimuth render vs direct C++ CLAP host: **`134.13 dB` SNR** (`max_err = 1.192e-7`, exact `-2480` PDC lag), lifting real drifting tape drums HF mono sum from **`-0.236 dB → +2.320 dB`**. REAPER VST3 smoke render verified finite (`PASS`).

## Parity, Speed, Studio QA & Honest Limitations

- **Python ↔ TypeScript Parity (`packages/phase-match-core/tests/parity.test.mjs`, `4/4` passing):** `< 1e-10` on `16 kHz` dynamic Boom+Lav, `48 kHz` stereo azimuth, and `48 kHz` dynamic spectral allpass phase; `< 1e-9` (`-185 dB`) on 3-track Multi-Mic `lavs_to_boom` & `boom_to_lavs`; NaN/Inf sanitization verified across Python (`10/10` pytest) & TS (`4/4` tests).
- **10 s `48 kHz` CPU Solve Speed (`nice -n 10`, Apple Silicon):**
  - Python (`gate1_test.json`): **`280.4 ms`** dynamic (with time-varying allpass phase!), **`174.1 ms`** azimuth.
  - Pure TypeScript / Node V8: **`369.1 ms` wall (`494.8 ms` CPU)** dynamic, **`297.5 ms` wall (`386.4 ms` CPU)** azimuth.
- **Browser Studio.** The [Playwright report](web/qa/frontend-review.json) covers 16 desktop steps at 1280×900 and 14 touch steps at 390×844 with 3× pixel density. All 28 targets measured at least 44×44 CSS pixels. Both runs had zero horizontal overflow, missed targets or browser errors. The four preset solves took 242–431 ms on desktop and 127–285 ms under mobile emulation while the film was rendering on the same machine. The app loads 31.9 KiB of gzipped HTML, JavaScript and CSS plus 58.1 KiB of WOFF2 fonts, excluding audio.
- **Exports.** Both runs produced byte-identical sets of eight 24-bit WAVs and one delay JSON. The BWF fixtures retained sample references of 172800000 on aligned and summed dialogue and 259200000 on stereo tape. The phase impulse response has no source timecode.
- **Showcase.** The [Studio film](docs/assets/phase-match-showcase.mp4) runs 40.90 s at 1280×720 and 30 fps. The encoder uses H.264 Main Level 4.0, `yuv420p`, 48 kHz AAC at a target of 224 kb/s and faststart. The four audio sections keep the original PCM samples before encoding. Only the silent gaps changed. To render with the benchmark recordings cached and the Studio built, run `python bench/render_showcase_video.py --review-dir /tmp/phase-review`. Add `--preview` for stills only. The [audio comparison](docs/assets/showcase-demo.mp3) and [diagnostic clip](docs/assets/ab-demo.mp3) have independent timelines.
- **Honest Residual Notes:** On `Track B` `test`, `15/16` moving cases hit `0.005–0.034 ms` RMSE while `operatic_voice_48k__pacing_sine_inv` reaches `0.9358 ms` due to momentary ±1 pitch-period ambiguity on sustained sinusoidal vibrato. On `Track D2` `test`, `test_ami_3actor_roundtable` still cuts naive RMSE nearly in half (`6.203 → 3.726 ms`) with higher residual RMSE on a sparsely voiced 3rd speaker.
