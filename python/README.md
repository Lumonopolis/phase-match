# phase-match

Dynamic multi-mic, crosstalk-immune `1 Boom + N Lavs`, and drifting stereo tape azimuth phase aligner — pure physics DSP (zero ML weights), with exact `uint64` BWF `bext` `TimeReference` preservation.

- **Browser Studio:** https://lumonopolis.github.io/phase-match/
- **Repository, Native DAW Plugins (`CLAP`/`VST3`/`AUv2`/`ARA2`) & Benchmarks:** https://github.com/Lumonopolis/phase-match

## Install

```bash
pip install phase-match
```

## Quick Start

```bash
# Moving Boom + Lav with dynamic spectral allpass phase & BWF timecode preservation
phase-match align lav.wav boom.wav -o boom_aligned.wav \
  --sum dialogue_sum.wav --allpass-ir phase_ir.wav --trajectory delay.json

# Crosstalk-immune 1 Boom + N Actor Lavs (lavs-to-boom or boom-to-lavs)
phase-match multimic boom.wav lav1.wav lav2.wav -o scene_out/ --strategy lavs-to-boom --sum

# Drifting stereo tape azimuth + folder batching
phase-match azimuth tape_transfer.wav -o tape_fixed.wav --sum mono_check.wav --trajectory azimuth.csv
phase-match batch lav_dir/ boom_dir/ -o aligned_dir/ --sum --trajectory json
```

## License

MIT
