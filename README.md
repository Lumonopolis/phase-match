# phase-match

Dynamic phase aligner for moving boom + lavalier dialogue, multi-actor crosstalk scenes, and drifting stereo tape azimuth — in Python, TypeScript, a zero-upload Browser Studio, or native DAW plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`).

**Try it:** [Browser Studio](https://lumonopolis.github.io/phase-match/) · [Watch Film (40.9 s, audio)](https://lumonopolis.github.io/phase-match/showcase/) · [Benchmarks](BENCHMARKS.md)

<p align="center">
  <a href="https://lumonopolis.github.io/phase-match/showcase/">
    <img src="docs/assets/phase-match-showcase.webp" alt="phase-match browser studio — animated preview of moving boom + lavalier, 2-actor multi-mic crosstalk, and stereo tape azimuth — click to watch full film with audio" width="100%" />
  </a>
  <br />
  <em>Silent preview — <a href="https://lumonopolis.github.io/phase-match/showcase/">click to watch the full 40.9 s film with audio</a> · <a href="https://lumonopolis.github.io/phase-match/">Open Studio</a></em>
</p>

## Why use it

- **Follows movement continuously:** Tracks sub-sample delay, polarity, and frequency-dependent phase shifts as actors walk or turn near walls, removing metallic comb filtering and phaser sweeps without pitch warble or zipper noise.
- **Multi-actor scenes (`1 Boom + N Lavs`):** Aligns a boom and multiple lavaliers together, weighting each frame toward the active speaker to reduce the effect of bleed.
- **Stereo tape azimuth restoration:** Tracks drifting tape-head azimuth continuously so stereo transfers sum cleanly to mono without high-frequency collapse.
- **Your files stay on your device:** Runs on CPU with no model weights or cloud uploads — as native C++17 `CLAP`, `VST3`, `AUv2`, and `ARA2` plugins, a Python CLI, a TypeScript package, or a Browser Studio that exports 24-bit WAVs at the source sample rate with BWF `bext` `TimeReference` when supplied.

## Using the Studio

Choose a demo or load your own reference and target. Select **PLAY**, then switch **MONITOR** between Unaligned, Static, and Aligned without losing your place. Tap the delay trace to seek, or drag **BLEND** / **PHASE** vertically (`1%` steps via mouse wheel or arrow keys). The correlation dial and goniometer compare the pre-sum pair (filtered to 2–12 kHz for display in tape mode). **OUT** saves 24-bit WAVs with BWF timecode preserved, or delay JSON.

## Quickstart

### Python CLI

```bash
pip install phase-match

# Moving Boom + Lav with dynamic phase correction and BWF timecode preservation
phase-match align lav.wav boom.wav -o boom_aligned.wav \
  --sum dialogue_sum.wav --allpass-ir phase_ir.wav --trajectory delay.json

# Multi-actor 1 Boom + N Lavs (lavs-to-boom or boom-to-lavs)
phase-match multimic boom.wav lav1.wav lav2.wav -o scene_out/ --strategy lavs-to-boom --sum

# Drifting stereo tape azimuth + folder batching
phase-match azimuth tape_transfer.wav -o tape_fixed.wav --sum mono_check.wav --trajectory azimuth.csv
phase-match batch lav_dir/ boom_dir/ -o aligned_dir/ --sum --trajectory json
```

### TypeScript (`@lumonopolis/phase-match`)

Install with `npm install @lumonopolis/phase-match`.

```ts
import { alignMultimic, alignPair, decodeWav, encodeWav } from "@lumonopolis/phase-match";

const boom = decodeWav(boomWavBytes);
const res = alignPair(lavSamples, boom.mono, boom.sampleRate, { mode: "dynamic", dynamicPhase: true });
const wav24 = encodeWav(res.alignedTarget, boom.sampleRate, 24, { bextChunk: boom.meta.bextChunk });
```

### Native DAW plugins (`CLAP`, `VST3`, `AUv2`, `ARA2`)

Requires CMake `>= 3.21` and a C++17 compiler (FetchContent pulls the MIT/Apache-2.0 plugin SDKs on first configure):

```bash
cmake -S plugin -B plugin/build -DCMAKE_BUILD_TYPE=Release
cmake --build plugin/build -j
# Outputs plugin/build/plugins/{PhaseMatch.clap, PhaseMatch.vst3, PhaseMatch.component (macOS)}
```

Copy the built plugin into your DAW folder (`~/Library/Audio/Plug-Ins/{CLAP,VST3,Components}` on macOS, `~/.clap` or `~/.vst3` on Linux, `%COMMONPROGRAMFILES%\{CLAP,VST3}` on Windows) and rescan. Runs as a real-time sidechain/stereo insert or as a non-destructive ARA2 timeline processor.

## Benchmarks (held-out audio)

Real multi-mic recordings (AMI close + distant meetings, ICSI native wireless-lag meetings, and 4-mic Virtuosity Drums) alongside real speech and instruments with simulated motion, tape drift, and multi-actor bleed:

| Track | Static / Strongest Rival | **`phase-match`** | Gain |
| --- | ---: | ---: | --- |
| Real AMI close + distant meetings (`n=14`) | `+1.25 dB` static · `+1.65 dB` OttoAlign2 | **`+1.92 dB`** | Wins `14/14` vs. all rivals (`+2.55 dB` vs. raw) |
| Real ICSI wireless-lag meetings (`n=8`, `-17..-47 ms`) | `+1.29 dB` static · `+1.68 dB` OttoAlign2 | **`+1.89 dB`** | Wins `8/8` vs. all rivals (coarse-to-fine `±55 ms`) |
| Real 4-mic acoustic drums (`n=6`, `48 kHz`) | `+1.10 dB` static · `+1.47 dB` OttoAlign2 | **`+1.56 dB`** | Wins `6/6` vs. all rivals (`0.17 dB` timbre drift) |
| Moving boom + lavalier (`n=20`, `16/20` moving, simulated motion) | `3.44 ms` RMSE · `+0.64 dB` | **`0.03 ms` RMSE · `+2.70 dB`** | `-42.9%` comb notch · `100%` polarity |
| `48 kHz` stereo tape azimuth (`n=12`, simulated drift) | `+0.59 dB` HF mono sum | **`0.0015 ms` RMSE · `+3.00 dB`** | `99.9%` HF recovery · `100%` polarity |
| `1 Boom + N Lavs` scenes (`n=5`, simulated bleed) | `0.66 ms` RMSE | **`0.12 ms` RMSE (`+3.44 dB` mix)** | Wins `5/5` test (`5/5` dev) vs. pairwise |

On CPU (`nice -n 10`, single-threaded BLAS), a 10 s `48 kHz` core solve runs in `82.8 ms` (Python) / `81.0 ms` wall (`99.4 ms` CPU, TypeScript) / `57.0 ms` (native C++17). Uncorrelated speaker and white-noise pairs pass through untouched (`0.0` sample diff). Full splits, time-varying phase ablations, Browser Studio timings, and REAPER DAW parity: [BENCHMARKS.md](BENCHMARKS.md).

## Limits and license

`phase-match` targets moving boom+lav dialogue, multi-actor crosstalk scenes, and drifting stereo tape azimuth. For static per-clip Pro Tools `.ptx` / `.aaf` session relinking, see [`OttoAlign2`](https://github.com/sebedard-creator/OttoAlign2). For minimal static drum or guitar-amp inserts, see [`ConjureAlign`](https://github.com/michaeljancsy/ConjureAlign) or [`PhaseAlign`](https://github.com/tehguitarist/PhaseAlign).

- **Code:** [MIT](LICENSE). Native DAW plugin builds wrap permissive SDKs: `clap` (`1.2.9`, MIT), `clap-wrapper` (`v0.18.0`, MIT), `vst3sdk` (`v3.8.0`, MIT), `AudioUnitSDK` (`1.1.0`, Apache-2.0), and `ARA_SDK` (`2.3.0`, Apache-2.0).
- **Studio fonts:** Unmodified D-DIN fonts by Datto under the [SIL Open Font License 1.1](web/public/fonts/COPYING.txt).
- **Audio & evaluation corpora:** `CC-BY-4.0` — AMI Meeting Corpus (`edinburghcstr/ami`), LibriTTS-R (`mythicinfinity/libritts_r`), and `Lumonopolis/openrir-ccby`; `CC0-1.0` — Virtuosity Drums (`sfzinstruments/virtuosity_drums`) and Versilian Community Sample Library (`sgossner/VCSL`) ([BENCHMARKS.md](BENCHMARKS.md)).
