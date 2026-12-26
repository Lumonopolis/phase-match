# phase-match

Dynamic phase aligner for moving boom + lavalier dialogue, multi-actor `1 Boom + N Lavs` scenes, and drifting stereo tape azimuth — runs locally on CPU and preserves BWF `bext` `TimeReference`.

- **Browser Studio:** https://lumonopolis.github.io/phase-match/
- **Repository, Native DAW Plugins (`CLAP`/`VST3`/`AUv2`/`ARA2`) & Benchmarks:** https://github.com/Lumonopolis/phase-match

## Install

Download `phase_match-0.1.0-py3-none-any.whl` from [GitHub Releases](https://github.com/Lumonopolis/phase-match/releases) (or install from a local checkout):

```bash
pip install ./phase_match-0.1.0-py3-none-any.whl
# or from a checkout: pip install -e python/
```

## Quickstart

```bash
# Moving Boom + Lav with dynamic phase correction and BWF timecode preservation
phase-match align lav.wav boom.wav -o boom_aligned.wav \
  --sum dialogue_sum.wav --allpass-ir phase_ir.wav --trajectory delay.json

# Multi-actor 1 Boom + N Lavs (lavs-to-boom or boom-to-lavs)
phase-match multimic boom.wav lav1.wav lav2.wav -o scene_out/ --strategy lavs-to-boom --sum

# Drifting stereo tape azimuth + folder batching
phase-match azimuth tape_transfer.wav -o tape_fixed.wav --sum mono_check.wav --trajectory azimuth.csv
phase-match batch lav_dir/ boom_dir/ -o aligned_dir/ --sum --trajectory json
```

## License

MIT
