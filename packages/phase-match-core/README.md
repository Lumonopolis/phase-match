# @lumonopolis/phase-match

Zero-dependency TypeScript / JavaScript engine for dynamic moving Boom+Lav alignment, crosstalk-immune `1 Boom + N Lavs` multi-actor scenes, time-varying unit-magnitude spectral allpass phase `Delta phi(t, f)`, and drifting stereo tape azimuth restoration — with `< 1e-10` numerical parity against Python `phase-match`.

- **Browser Studio:** https://lumonopolis.github.io/phase-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/phase-match

## Install

```bash
npm install @lumonopolis/phase-match
```

## Quick Start

```ts
import { alignMultimic, alignPair, decodeWav, encodeWav } from "@lumonopolis/phase-match";

const boom = decodeWav(boomWavBytes);
const lav = decodeWav(lavWavBytes);
const res = alignPair(lav.mono, boom.mono, boom.sampleRate, { mode: "dynamic", dynamicPhase: true });
const wav24 = encodeWav(res.alignedTarget, boom.sampleRate, 24, { bextChunk: boom.meta.bextChunk });
```

## License

MIT
