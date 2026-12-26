# @lumonopolis/phase-match

Zero-dependency TypeScript / JavaScript phase aligner for moving boom + lavalier dialogue, multi-actor `1 Boom + N Lavs` scenes, and drifting stereo tape azimuth, matching the Python `phase-match` CLI.

- **Browser Studio:** https://lumonopolis.github.io/phase-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/phase-match

## Install

Download `lumonopolis-phase-match-0.1.0.tgz` from [GitHub Releases](https://github.com/Lumonopolis/phase-match/releases):

```bash
npm install ./lumonopolis-phase-match-0.1.0.tgz
```

## Quickstart

```ts
import { alignMultimic, alignPair, decodeWav, encodeWav } from "@lumonopolis/phase-match";

const boom = decodeWav(boomWavBytes);
const lav = decodeWav(lavWavBytes);
const res = alignPair(lav.mono, boom.mono, boom.sampleRate, { mode: "dynamic", dynamicPhase: true });
const wav24 = encodeWav(res.alignedTarget, boom.sampleRate, 24, { bextChunk: boom.meta.bextChunk });
```

## License

MIT
