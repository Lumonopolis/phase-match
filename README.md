# phase-match

Dynamic multi-mic, multi-actor crosstalk, and stereo tape azimuth phase aligner — native **CLAP / VST3 / AUv2 / ARA2 DAW plugins**, Python CLI, and a zero-upload browser Studio (`31.9 KiB` gzipped HTML/JS/CSS) that runs locally without model weights.

**Try it:** [Browser Studio](https://lumonopolis.github.io/phase-match/) · [Watch Film (40.9 s, audio)](https://lumonopolis.github.io/phase-match/showcase/) · [Benchmarks](BENCHMARKS.md)

<p align="center">
  <a href="https://lumonopolis.github.io/phase-match/showcase/">
    <img src="docs/assets/phase-match-showcase.webp" alt="phase-match browser studio — animated preview of moving boom + lavalier, 2-actor multi-mic crosstalk, and stereo tape azimuth — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/phase-match/showcase/">click to watch the full 40.9 s film with audio</a> · <a href="https://lumonopolis.github.io/phase-match/">Open Studio</a></em>
</p>

When an actor walks under a boom mic, turns their head near reflective walls, shares a scene with other lavalier mics, or plays back off a drifting stereo tape deck, static delay plugins leave metallic comb filtering, phaser sweeps, crosstalk pull, and collapsed mono highs. Commercial dynamic aligners cost `$399` (Sound Radix Auto-Align Post 2) to `$1,199` (iZotope RX Advanced Azimuth). `phase-match` tracks continuous sub-sample delay `tau(t)`, polarity, and **time-varying unit-magnitude spectral allpass phase `Delta phi(t, f)`** in `< 0.3 s` per 10 s `48 kHz` clip on CPU, runs live or non-destructively via ARA2 in REAPER, and exports DAW-ready `48 kHz 24-bit` WAVs with exact `uint64` BWF `bext` `TimeReference`.

## How It Works

1. **Coherence-Weighted Regularized GCC-PHAT Volume:** Band-limited Welch-smoothed GCC-PHAT weighted by coherence, peak-to-sidelobe ratio, and per-frame speaker dominance masking (rejecting inter-actor bleed across `1 Boom + N Lavs`).
2. **Viterbi DP + Cubic Whittaker Spline + 16-Tap Kaiser-Sinc Resampling:** Solves the globally optimal continuous lag trajectory for both polarities (`+1 / -1`), bridges silent pauses cleanly, and resamples with zero zippers or pitch warble.
3. **Time-Varying Spectral Allpass Phase `Delta phi(t, f)`:** Tracks head turns, moving wall reflections, and boom HPF phase shifts continuously via `O(T)` zero-phase exponential Welch smoothing + 36 log-spaced frequency knots (`|H(t, f)| == 1.0`, `< 0.13 dB` solo timbre drift).
4. **Native MIT/Apache-2.0 C++17 DAW Plugin (`CLAP + VST3 + AUv2 + ARA2`):** Lock-free real-time insert (`OnlinePhaseAligner` with Boom+Lav Sidechain & Stereo Azimuth modes, constant PDC, CoreGraphics delay & comb-notch visualizer) plus zero-latency non-destructive **ARA2** timeline rendering verified live in REAPER 7.79.

<p align="center">
  <img src="docs/assets/studio-desktop-multimic.png" alt="phase-match browser studio — 2-Actor Multi-Mic Crosstalk" width="100%" />
</p>

## Held-Out Real-Audio Results (Zero Test-Set Tuning)

Full `dev`/`test` splits, plugin/REAPER verification, and methodology: [BENCHMARKS.md](BENCHMARKS.md).

| Track (Strictly Held-Out `test`, `CC-BY 4.0`) | Baseline | `phase-match` v2 | Gain / Reduction |
|---|---:|---:|---:|
| **A. Real AMI Close+Distant (`n=14` disjoint meetings)** | `+1.242 dB` static (`0.375` cos) | **`+1.913 dB` (`0.621` cos)** | **`14/14` wins vs static**, `+2.54 dB` vs raw (`0.037 dB` timbre) |
| **B. Moving Boom + Lav (`n=20`, 16 moving)** | `3.292 ms` RMSE, `+0.454 dB` | **`0.074 ms` RMSE, `+2.761 dB`** | **`+2.306 dB` over static**, **`-80.1%`** comb notch, **`100%`** polarity |
| **C. `48 kHz` Stereo Tape Azimuth (`n=12`)** | `-0.220 dB` static HF mono sum | **`0.0021 ms` RMSE, `+2.829 dB` HF** | **`99.9%` HF recovery**, **`100%`** polarity |
| **D1. Time-Varying Spectral Phase (`n=12` head turns/walls)** | `+2.506 dB` v1 global allpass | **`+2.763 dB` (`0.904` cos)** | **`12/12` wins vs v1**, Comb `1.275 → 0.993 dB`, `0.130 dB` timbre |
| **D2. `1 Boom + N Lavs` Crosstalk (`n=5` scenes, `-9.5 dB` bleed)** | `3.240 ms` naive pairwise RMSE | **`0.844 ms` RMSE (`+3.527 dB` mix)** | **`5/5` wins vs naive** (`dev`: `2.365 → 0.021 ms`, `5/5`) |
| **10 s `48 kHz` CPU Solve (Python / Pure TS)** | — | **`280 ms / 369 ms` dyn · `174 ms / 298 ms` az** | `< 1e-10` Python ↔ TS parity (`127.8 dB` C++ ↔ Python SNR) |

## Quick Start

### Python CLI

```bash
pip install -e python/   # or install the .whl from GitHub Releases

# Moving Boom + Lav with dynamic spectral allpass phase & BWF timecode preservation
phase-match align lav.wav boom.wav -o boom_aligned.wav \
  --sum dialogue_sum.wav --allpass-ir phase_ir.wav --trajectory delay.json

# Crosstalk-immune 1 Boom + N Actor Lavs (lavs-to-boom or boom-to-lavs)
phase-match multimic boom.wav lav1.wav lav2.wav -o scene_out/ --strategy lavs-to-boom --sum

# Drifting stereo tape azimuth + folder batching
phase-match azimuth tape_transfer.wav -o tape_fixed.wav --sum mono_check.wav --trajectory azimuth.csv
phase-match batch lav_dir/ boom_dir/ -o aligned_dir/ --sum --trajectory json
```

### Native DAW Plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`)

Requires CMake `>= 3.21` and a C++17 compiler (FetchContent pulls permissive MIT/Apache-2.0 SDKs automatically on first configure):

```bash
cmake -S plugin -B plugin/build -DCMAKE_BUILD_TYPE=Release
cmake --build plugin/build -j
# Outputs: plugin/build/plugins/{PhaseMatch.clap, PhaseMatch.vst3, PhaseMatch.component (macOS)}
```

Copy the built bundle(s) into your DAW plugin folder and rescan:
- **macOS:** `~/Library/Audio/Plug-Ins/CLAP/`, `~/Library/Audio/Plug-Ins/VST3/`, `~/Library/Audio/Plug-Ins/Components/` (AUv2)
- **Linux:** `~/.clap/`, `~/.vst3/`
- **Windows:** `%COMMONPROGRAMFILES%\CLAP\`, `%COMMONPROGRAMFILES%\VST3\`

### TypeScript / Browser Studio

```ts
import { alignMultimic, alignPair, decodeWav, encodeWav } from "@lumonopolis/phase-match";

const boom = decodeWav(boomWavBytes);
const res = alignPair(lavSamples, boom.mono, boom.sampleRate, { mode: "dynamic", dynamicPhase: true });
const wav24 = encodeWav(res.alignedTarget, boom.sampleRate, 24, { bextChunk: boom.meta.bextChunk });
```

```bash
cd packages/phase-match-core && npm ci && npm run build
cd ../../web && npm ci && npm run dev
```

Choose a source or load your own reference and target. Select **PLAY**, then switch **MONITOR** between Unaligned, Static, and Aligned without losing your place. Tap the delay trace to seek, or drag BLEND / PHASE vertically (`1%` steps via mouse wheel or arrow keys). The correlation dial and goniometer compare the pre-sum pair (in tape mode, filtered to 2–12 kHz for display only). **OUT** saves 24-bit WAVs (preserving BWF `bext` `TimeReference`) or delay JSON.

## Workflow Scope

- Use **`phase-match`** for moving boom+lav dialogue, time-varying spectral phase (head turns/walls), crosstalk-immune multi-actor `1 Boom + N Lavs`, drifting stereo tape azimuth, native **CLAP/VST3/AUv2/ARA2** DAW inserts, BWF batch folders, or zero-upload browser previews.
- For **static per-clip Pro Tools `.ptx` / `.aaf` session relinking**, see [`OttoAlign2`](https://github.com/sebedard-creator/OttoAlign2). For minimal static drum/amp inserts, see [`ConjureAlign`](https://github.com/michaeljancsy/ConjureAlign) or [`PhaseAlign`](https://github.com/tehguitarist/PhaseAlign).

## License & Data Attribution

- **Code:** [MIT](LICENSE). Native DAW plugin builds wrap permissive SDKs: `clap` (`1.2.9`, MIT), `clap-wrapper` (`v0.18.0`, MIT), `vst3sdk` (`v3.8.0`, MIT), `AudioUnitSDK` (`1.1.0`, Apache-2.0), and `ARA_SDK` (`2.3.0`, Apache-2.0).
- **Studio Fonts:** Unmodified D-DIN fonts by Datto under the [SIL Open Font License 1.1](web/public/fonts/COPYING.txt).
- **Audio & Evaluation Corpora (`CC-BY 4.0`):** AMI Meeting Corpus (`edinburghcstr/ami`) and the OpenAIR Library, University of York ([BENCHMARKS.md](BENCHMARKS.md)).
