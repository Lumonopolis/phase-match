# Benchmarks & Evaluation Methodology

All results below are measured on primary-verified `CC-BY-4.0` and `CC0-1.0` speech, multi-mic meetings, measured room impulse responses, and `48 kHz` acoustic instruments with strictly disjoint `dev` and held-out `test` splits (zero test-set tuning, zero OpenAIR files). Run `python3 bench/fetch_corpora.py`, then `PYTHONPATH=python python3 bench/evaluate_gate1.py test`, `PYTHONPATH=python python3 bench/evaluate_v2.py test`, and `PYTHONPATH=python python3 bench/evaluate_real_multimic_audit.py`.

## Datasets & Split Hygiene

- **Track A — Real Simultaneous Multi-Mic Speech (`edinburghcstr/ami`, `CC-BY-4.0`):** Exact time-matched close-talking Individual Headset (`ihm`) paired with distant room Array (`sdm`) recordings.
  - `dev` (`n=16` clips): meetings `ES2011a`, `ES2011b`, `ES2011c`, `IB4001`, `IB4010`.
  - `test` (`n=14` clips): strictly disjoint meetings and speakers (`EN2002a`, `EN2002c`, `ES2004c`).
- **Real Multi-Mic Rival Audit (`bench/results/real_multimic_audit.json`):** Head-to-head comparison against `static_gcc_phat`, `nomonosound/fast-align-audio`, and `sebedard-creator/OttoAlign2` across three independent real-recorded multi-mic domains plus uncorrelated passthrough safety:
  - Real AMI `test` (`n=14`, `CC-BY-4.0`).
  - Real ICSI Meeting Corpus Headset `↔` PZM (`n=8`, meetings `Bdb001`, `Bns001`, `Bro003`, `6.8–16.2 dB` SNR, native `-17` to `-47 ms` wireless headset lags).
  - Real 4-mic simultaneous acoustic jazz drum kit (`sfzinstruments/virtuosity_drums`, `CC0-1.0`, `48 kHz`: `kickmic`, `snaremic`, `oh`, `room`, both native physical lags and `±35–42 ms` inverted studio routing offsets).
- **Track B — Physically-Modeled Moving Boom + Lav (`48 kHz` & `16 kHz`):** Strictly disjoint `CC-BY-4.0` speech (`mythicinfinity/libritts_r` `dev.clean` speakers `1673`/`251` vs `test.clean` speakers `4446`/`8455`, plus disjoint AMI `dev`/`test` speakers) + `48 kHz` real measured room IR (`Lumonopolis/openrir-ccby`, `CC-BY-4.0`: `darmstadt_helsinki__exc221mediumclassroomlinkki__0000`, `RT60 = 0.38 s`), continuous moving trajectories, `90–140 Hz` 2nd/4th-order Butterworth boom HPFs, polarity flips, and colored ambient room beds (`16–24 dB` SNR).
- **Track C — Dynamic Stereo Tape Azimuth (`48 kHz`):** Strictly disjoint `CC0-1.0` `48 kHz` acoustic instruments (`dev`: VCSL `Baroque Alto Recorder`, `Pipe Organ`; `test`: `Virtuosity Drums`, VCSL `Concert Harp`, `Harpsichord`, `Marimba`) through measured `48 kHz` stereo room IR pair (`Lumonopolis/openrir-ccby`, `CC-BY-4.0`: `tu_ilmenau_srir__h3520__0000` & `__0001`, `-8.5 dB`) degraded with continuous analog azimuth drift (`±0.55 ms`).
- **Track D1 — Time-Varying Spectral Phase (`n=12` `dev`, `n=12` held-out `test`):** Real moving dialogue (`LibriTTS-R` + AMI + `openrir-ccby`) subjected to sweeping 2nd-order allpass head turns (`240 → 1900 Hz`), moving nearby-wall comb bounces (`0.9 → 3.2 ms`), and dual allpass shifts + walking delay + polarity inversion.
- **Track D2 — Multi-Mic Crosstalk (`1 Boom + 2/3 Actor Lavs`, `n=5` `dev`, `n=5` held-out `test`):** Real multi-actor dialogue scenes (2-actor `48 kHz` `LibriTTS-R` and 2/3-actor `16 kHz` AMI roundtables with overlapping turns, `-9.5 dB` acoustic bleed between lavaliers, independent walking trajectories, and inverted polarities).

## Held-Out Real Multi-Mic Rival Audit (`bench/results/real_multimic_audit.json`)

| Real Multi-Mic Suite | Unaligned (dB) | `static_gcc_phat` (dB) | `fast-align-audio` (dB) | `OttoAlign2` (dB) | **`phase-match`** (dB) | Wins vs All Rivals | Timbre Drift (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real AMI `test` (`n=14`, `16 kHz`) | -0.630 | +1.245 | +1.586 | +1.654 | **+1.916** | **14/14** | **0.037** |
| Real ICSI native wireless lags (`n=8`, `-17..-47 ms`) | -0.116 | +1.285 | +1.629 | +1.683 | **+1.893** | **8/8** | **0.166** |
| Real 4-mic Virtuosity Drums (`n=6`, `48 kHz`) | -0.203 | +1.102 | +1.467 | +1.470 | **+1.555** | **6/6** | **0.172** |

- **Polarity-Flip Symmetry (AMI `test`):** `14/14` exact sign inversion when target polarity is flipped.
- **Uncorrelated Safety (`libritts_diff_speakers_16k`, `white_noise_16k`, `white_noise_48k`):** `3/3` exact identity passthrough (`polarity = +1`, `mean_delay_ms = 0.0`, `delay_range_ms = 0.0`, `max_abs_diff = 0.0`).

## Held-Out `test` & `dev` Results (`bench/results/gate1_*.json`, `v2_*.json`)

### Track A — Real AMI Simultaneous Close + Distant

| Split | Unaligned (dB) | `static_gcc_phat` (dB) | `static + phase` (dB) | **`phase-match`** (dB) | Phase Cos (`un → stat → dyn`) | Wins vs Static | Timbre Drift (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`n=16`) | -0.673 | +1.393 | +1.887 | **+1.988** | `-0.156 → 0.424 → 0.643` | **16/16** | **0.031** |
| **`test` (`n=14`)** | -0.630 | +1.245 | +1.788 | **+1.916** | `-0.137 → 0.375 → 0.620` | **14/14** | **0.037** |

### Track B — Moving Boom + Lav (`LibriTTS-R` + AMI + `openrir-ccby`)

| Split | Polarity Acc | Moving RMSE (`static → dyn`) | Moving Gain (`un → static → dyn`) | Comb Notch (`static → dyn`) | Timbre Drift (dB) |
|---|---:|---:|---:|---:|---:|
| `dev` (`n=20`, 16 moving) | **100.0%** | `4.2875 ms → 0.0273 ms` | `-0.026 → +0.462 → +2.687 dB` (`+2.225 dB`) | `4.071 → 2.374 dB` (**-41.7%**) | **0.067** |
| **`test` (`n=20`, 16 moving)** | **100.0%** | `3.4369 ms → 0.0278 ms` | `-0.227 → +0.639 → +2.698 dB` (`+2.059 dB`) | `3.992 → 2.279 dB` (**-42.9%**) | **0.098** |

### Track C — `48 kHz` Real Stereo Tape Azimuth Drift (`Virtuosity Drums` + `VCSL` + `openrir-ccby`)

| Split | Polarity Acc | Azimuth RMSE (ms) | `2–12 kHz` HF Mono Gain (`un → static → dyn`, GT) | Residual HF Loss (dB) | HF Recovery |
|---|---:|---:|---:|---:|---:|
| `dev` (`n=6`) | **100.0%** | **0.00091** | `+0.020 → -0.035 → +2.952 dB` (GT `+2.952`) | **0.000** | **100.0%** |
| **`test` (`n=12`)** | **100.0%** | **0.00149** | `-0.225 → +0.591 → +2.998 dB` (GT `+3.002`) | **0.003** | **99.9%** |

### Track D1 — Time-Varying Spectral Phase (Head Turns & Moving Wall Reflections)

| Split | Unaligned (dB) | Static (dB) | Global Allpass (dB) | **Dynamic Allpass (dB)** | Comb (`Global → Dyn`) | Phase Cos (`Global → Dyn`) | Wins vs Global | Timbre Drift (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` (`n=12`) | -0.101 | +0.429 | +2.220 | **+2.672** (`+0.452 dB`) | `2.661 → 2.222 dB` | `0.708 → 0.889` | **12/12** | **0.072** |
| **`test` (`n=12`)** | -0.208 | +0.619 | +2.337 | **+2.706** (`+0.370 dB`) | `2.490 → 2.203 dB` | `0.751 → 0.901` | **12/12** | **0.106** |

### Track D2 — Crosstalk-Immune Multi-Mic (`1 Boom + 2/3 Actor Lavs`, `-9.5 dB` Bleed)

| Split | Naive Pairwise RMSE (ms) | **Multi-Mic RMSE (ms)** | Active-Actor Gain (`Naive → Multi-Mic`) | Mix Gain (`Raw → Lavs2Boom / Boom2Lavs`) | RMSE Wins vs Naive |
|---|---:|---:|---:|---:|---:|
| `dev` (`n=5` scenes) | 1.3251 | **0.0246** (`54×` lower) | `+2.478 → +2.534 dB` | `-0.255 → +3.317 / +1.820 dB` | **5/5** |
| **`test` (`n=5` scenes)** | 0.6565 | **0.1188** (`48k 2-actor: 0.015 → 0.009 ms`; `3-actor roundtable: 0.257 → 0.043 ms`) | `+2.415 → +2.386 dB` | `-0.607 → +3.444 / +1.641 dB` | **5/5** |

## Native C++17 DAW Plugin & Live REAPER 7.79 Verification (`bench/results/plugin_reaper_verify.json`)

- **Formats Built & Verified (100% MIT / Apache-2.0, zero GPL):** `PhaseMatch.clap`, `PhaseMatch.vst3`, `PhaseMatch.component` (AUv2 `aufx`/`PhMt`/`Lumo` + ARA2 `<string>ARA</string>`, `plutil -lint OK`, ad-hoc `codesign OK`).
- **Offline C++17 ↔ Python Parity:** Real AMI `16 kHz` dynamic (+ dynamic spectral allpass) **`127.79 dB` SNR** (`max_err = 1.674e-7`, `16.55 ms` native C++ solve); `48 kHz` Virtuosity Drums stereo azimuth **`125.00 dB` SNR** (`max_err = 9.429e-6`, `25.39 ms` solve); offline `-44 ms` large wireless lag + uncorrelated identity passthrough verified (`unc_diff = 0.0`).
- **Real-Time Lock-Free `OnlinePhaseAligner` (`phase_match_cpp_test`):**
  - Exact constant PDC impulse latency verified (`2480` samples @ `48 kHz` = `1456` lookahead + `1024` 75%-COLA STFT), preserved sample-for-sample under live Bypass toggle via a continuously fed lock-free bypass delay ring; wait-free triple-buffered telemetry (zero ARM64 data races).
  - Upgraded `8192`-point causal GCC-PHAT window at `48 kHz` (`4096` at `≤ 24 kHz`) eliminates wraparound and Hann-window pitch-alias bias across the full `±30 ms` `Max Delay` parameter range without increasing PDC latency (`26.00 ms` `48 kHz` lock verified at `+3.01 dB`).
  - Real-time moving Boom+Lav (`+5.0 → +2.5 ms` + inverted polarity): locks `pol = -1`, gain `+0.58 → +3.01 dB`, comb notch `3.97 → 0.01 dB`, end delay `2.57 ms`.
  - Real-time drifting stereo azimuth: `2–12 kHz` HF sum gain `-0.09 → +3.01 dB`.
- **Direct CLAP / Steinberg VST3 / Apple AUv2 Host Verification:**
  - Direct CLAP host: corrupt/truncated/NaN `"PHM2"` state rejected, valid state round-trip exact, Bypass exact `2480`-sample PDC impulse & enum `params_text_to_value` verified, Virtuosity Drums tape azimuth HF `+0.57 → +2.88 dB`, ARA2 stereo + mono bus `0`-latency offline parity `< 1e-5`, macOS Cocoa GUI (`680×390`, live Delay Trajectory + Comb Spectrum) `CFRunLoopRunInMode` teardown verified (`PASS`).
  - Direct Steinberg VST3 host vs CLAP: **`129.89 dB` SNR** (`max_err = 1.192e-7`), `setState`/`getState` round-trip (`PASS`).
  - Native Apple `AudioToolbox` AUv2 + ARA2 (`'AraF'`): `8` params, `AudioUnitRender == noErr`, `ARA2 = Phase Match` (`PASS`).
- **Live REAPER 7.79/macOS-arm64 (`-batchconvert`):**
  - Both `PhaseMatch.clap` and `PhaseMatch.vst3` indexed cleanly.
  - REAPER CLAP Stereo Azimuth render vs direct C++ CLAP host: **`133.23 dB` SNR** (`max_err = 1.192e-7`, exact `-2480` PDC lag), lifting drifting Virtuosity Drums tape HF mono sum from **`+0.571 dB → +2.871 dB`**. REAPER VST3 smoke render verified finite (`PASS`).

## Parity, Speed, Studio QA & Showcase

- **Python ↔ TypeScript Parity (`packages/phase-match-core/tests/parity.test.mjs`, `6/6` passing):** `< 1e-10` on `16 kHz` dynamic Boom+Lav, `48 kHz` stereo azimuth, `48 kHz` dynamic spectral allpass phase, `±45 ms` large wireless offsets, and uncorrelated identity passthrough; `< 1e-9` on 3-track Multi-Mic `lavs_to_boom`, `boom_to_lavs`, and sparse quiet 3-actor bleed calibration; NaN/Inf sanitization verified across Python (`12/12` pytest) & TS (`6/6` tests).
- **10 s `48 kHz` CPU Solve Speed (`nice -n 10`, single-threaded BLAS, Apple Silicon):**
  - Python (`gate1_test.json`): **`82.8 ms`** dynamic (`8.2×` faster than `681.2 ms`; coarse-to-fine `±55 ms` + coherent lock guard + time-varying allpass), **`68.1 ms`** azimuth (`7.3×` faster than `496.2 ms`).
  - Pure TypeScript / Node V8: **`81.0 ms` med wall (`77.6 ms` min; `99.4 ms` med CPU)** dynamic (`10.1×` faster wall than `814.6 ms`), **`74.2 ms` med wall (`73.5 ms` min; `82.9 ms` med CPU)** azimuth.
  - Native C++17 offline (`phase_match_cpp_test`): **`57.0 ms` med (`55.3 ms` min)** dynamic, **`55.6 ms` med (`54.7 ms` min)** azimuth.
- **Browser Studio.** The [Playwright report](web/qa/frontend-review.json) covers 16 desktop steps at 1280×900 and 14 touch steps at 390×844 with 3× pixel density. All 28 targets measured at least 44×44 CSS pixels. Both runs had zero horizontal overflow, missed targets, or browser/HTTP errors. The four preset solves took `38–86 ms` on desktop and `37–98 ms` under mobile emulation. The app loads `36.0 KiB` (`36,874 B`) of gzip-9 HTML, JavaScript, and CSS plus `58.1 KiB` of WOFF2 fonts, excluding audio.
- **Exports.** Both runs produced byte-identical sets of eight 24-bit WAVs and one 322-point delay JSON. The BWF fixtures retained sample references of `172800000` on aligned and summed dialogue and `259200000` on stereo tape. The phase impulse response has no source timecode.
- **Showcase.** The [Studio film](docs/assets/phase-match-showcase.mp4) runs `40.90 s` at `1280×720` and `30 fps` (H.264 Main Level 4.0, `yuv420p`, `48 kHz` AAC at `224 kb/s`, `+faststart`), paired with an animated `800×450` WebP preview (`< 4.5 MB`). All preset, demo, and film audio uses strictly primary-verified `CC-BY-4.0` (`AMI`, `LibriTTS-R`, `openrir-ccby`) and `CC0-1.0` (`Virtuosity Drums`, `VCSL`) sources.
