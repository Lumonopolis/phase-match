const BEXT_MIN_SIZE = 602;
const BEXT_TIME_REF_OFFSET = 338;
const MAX_U64 = 0xffffffffffffffffn;
const EXTENSIBLE_GUID_TAIL = [0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71];

export interface WavMeta {
  sampleRate: number;
  channels: number;
  bitDepth: number;
  bextChunk: Uint8Array | null;
  timeReference: bigint | null;
}

export interface EncodeWavOptions {
  bextChunk?: Uint8Array | null;
}

export function parseBextTimeReference(bextChunk: Uint8Array | null | undefined): bigint | null {
  if (!bextChunk || bextChunk.byteLength < BEXT_TIME_REF_OFFSET + 8) return null;
  const view = new DataView(bextChunk.buffer, bextChunk.byteOffset, bextChunk.byteLength);
  return view.getBigUint64(BEXT_TIME_REF_OFFSET, true);
}

export function rescaleBextChunk(
  bextChunk: Uint8Array | null | undefined,
  origSr: number,
  targetSr: number
): Uint8Array | null {
  if (!bextChunk) return null;
  const copy = new Uint8Array(bextChunk);
  if (
    !Number.isFinite(origSr) ||
    !Number.isFinite(targetSr) ||
    origSr === targetSr ||
    copy.byteLength < BEXT_TIME_REF_OFFSET + 8
  ) {
    return copy;
  }
  const origBig = BigInt(Math.round(origSr));
  const tgtBig = BigInt(Math.round(targetSr));
  if (origBig <= 0n || tgtBig <= 0n) return copy;
  const view = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);
  const oldRef = view.getBigUint64(BEXT_TIME_REF_OFFSET, true);
  const scaled = (oldRef * tgtBig + (origBig >> 1n)) / origBig;
  view.setBigUint64(BEXT_TIME_REF_OFFSET, scaled > MAX_U64 ? MAX_U64 : scaled, true);
  return copy;
}

export function makeBextChunk(
  timeReference: number | bigint = 0n,
  description = "",
  originator = "phase-match"
): Uint8Array {
  const buf = new Uint8Array(BEXT_MIN_SIZE);
  const view = new DataView(buf.buffer);
  const writeAscii = (off: number, s: string, maxLen: number) => {
    let written = 0;
    for (let i = 0; i < s.length && written < maxLen; i++) {
      const code = s.charCodeAt(i);
      if (code < 0x80) {
        buf[off + written] = code;
        written++;
      }
    }
  };
  writeAscii(0, description, 256);
  writeAscii(256, originator, 32);
  let tr = typeof timeReference === "bigint" ? timeReference : BigInt(Math.max(0, Math.round(timeReference)));
  if (tr < 0n) tr = 0n;
  if (tr > MAX_U64) tr = MAX_U64;
  view.setBigUint64(BEXT_TIME_REF_OFFSET, tr, true);
  view.setUint16(BEXT_TIME_REF_OFFSET + 8, 1, true);
  return buf;
}

export function extractRiffBextAndRate(bytes: Uint8Array): { bextChunk: Uint8Array | null; sampleRate: number } {
  if (bytes.byteLength < 12) return { bextChunk: null, sampleRate: 0 };
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (o: number) =>
    String.fromCharCode(view.getUint8(o), view.getUint8(o + 1), view.getUint8(o + 2), view.getUint8(o + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") return { bextChunk: null, sampleRate: 0 };

  let sampleRate = 0;
  let bextChunk: Uint8Array | null = null;
  let pos = 12;
  while (pos + 8 <= bytes.byteLength) {
    const id = tag(pos);
    const size = view.getUint32(pos + 4, true);
    const body = pos + 8;
    const chunkEnd = Math.min(bytes.byteLength, body + size);
    if (id === "fmt " && size >= 16 && body + 16 <= bytes.byteLength) {
      sampleRate = view.getUint32(body + 4, true);
    } else if (id === "bext" && chunkEnd > body) {
      bextChunk = bytes.slice(body, chunkEnd);
    }
    pos = body + size + (size & 1);
  }
  return { bextChunk, sampleRate };
}

export function encodeWav(
  channels: Float64Array | Float32Array | Array<Float64Array | Float32Array>,
  sampleRate = 48000,
  bitDepth: 16 | 24 = 24,
  opts: EncodeWavOptions = {}
): Uint8Array {
  const chs = Array.isArray(channels) ? channels : [channels];
  const nChannels = chs.length;
  if (nChannels <= 0) throw new Error("At least one channel required");
  const nFrames = chs[0].length;
  for (let c = 1; c < nChannels; c++) {
    if (chs[c].length !== nFrames) throw new Error("All channels must have equal length");
  }

  const bps = bitDepth === 24 ? 3 : 2;
  const blockAlign = nChannels * bps;
  const dataSize = nFrames * blockAlign;
  const dataPad = dataSize & 1;

  const bext = opts.bextChunk && opts.bextChunk.byteLength > 0 ? opts.bextChunk : null;
  const bextSize = bext ? bext.byteLength : 0;
  const bextPad = bextSize & 1;
  const bextBlock = bext ? 8 + bextSize + bextPad : 0;

  const totalSize = 12 + bextBlock + 24 + 8 + dataSize + dataPad;
  const buf = new ArrayBuffer(totalSize);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);

  const wrStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  const sr = Math.round(sampleRate);
  wrStr(0, "RIFF");
  view.setUint32(4, totalSize - 8, true);
  wrStr(8, "WAVE");

  let off = 12;
  if (bext) {
    wrStr(off, "bext");
    view.setUint32(off + 4, bextSize, true);
    bytes.set(bext, off + 8);
    off += 8 + bextSize + bextPad;
  }

  wrStr(off, "fmt ");
  view.setUint32(off + 4, 16, true);
  view.setUint16(off + 8, 1, true);
  view.setUint16(off + 10, nChannels, true);
  view.setUint32(off + 12, sr, true);
  view.setUint32(off + 16, sr * blockAlign, true);
  view.setUint16(off + 20, blockAlign, true);
  view.setUint16(off + 22, bitDepth, true);
  off += 24;

  wrStr(off, "data");
  view.setUint32(off + 4, dataSize, true);
  off += 8;

  if (bitDepth === 16) {
    for (let i = 0; i < nFrames; i++) {
      for (let c = 0; c < nChannels; c++) {
        const x = Math.max(-0.999999, Math.min(0.999999, chs[c][i]));
        view.setInt16(off, Math.round(x * 32767), true);
        off += 2;
      }
    }
  } else {
    for (let i = 0; i < nFrames; i++) {
      for (let c = 0; c < nChannels; c++) {
        const x = Math.max(-0.999999, Math.min(0.999999, chs[c][i]));
        let v = Math.round(x * 8388607);
        if (v < 0) v += 0x1000000;
        bytes[off] = v & 0xff;
        bytes[off + 1] = (v >> 8) & 0xff;
        bytes[off + 2] = (v >> 16) & 0xff;
        off += 3;
      }
    }
  }
  return bytes;
}

export interface DecodedWav {
  channels: Float64Array[];
  mono: Float64Array;
  sampleRate: number;
  meta: WavMeta;
}

function matchesExtensibleTail(bytes: Uint8Array, guidTailOffset: number): boolean {
  for (let i = 0; i < EXTENSIBLE_GUID_TAIL.length; i++) {
    if (bytes[guidTailOffset + i] !== EXTENSIBLE_GUID_TAIL[i]) return false;
  }
  return true;
}

export function decodeWav(bytes: Uint8Array): DecodedWav {
  if (bytes.byteLength < 44) throw new Error("Invalid WAV header");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (o: number) =>
    String.fromCharCode(view.getUint8(o), view.getUint8(o + 1), view.getUint8(o + 2), view.getUint8(o + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("Invalid WAV header");

  let fmt = 0;
  let nCh = 0;
  let sampleRate = 0;
  let bits = 0;
  let hasFmt = false;
  let dataOffset = -1;
  let dataSize = 0;
  let bextChunk: Uint8Array | null = null;

  let pos = 12;
  while (pos + 8 <= bytes.byteLength) {
    const id = tag(pos);
    const size = view.getUint32(pos + 4, true);
    const body = pos + 8;
    const chunkEnd = Math.min(bytes.byteLength, body + size);
    if (id === "fmt ") {
      if (size < 16 || body + 16 > bytes.byteLength) throw new Error("Truncated WAV fmt chunk");
      fmt = view.getUint16(body, true);
      nCh = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      bits = view.getUint16(body + 14, true);
      if (fmt === 0xfffe && size >= 40 && body + 40 <= bytes.byteLength && matchesExtensibleTail(bytes, body + 26)) {
        fmt = view.getUint16(body + 24, true);
      }
      hasFmt = true;
    } else if (id === "bext") {
      bextChunk = chunkEnd > body ? bytes.slice(body, chunkEnd) : null;
    } else if (id === "data") {
      dataOffset = body;
      dataSize = chunkEnd - body;
    }
    pos = body + size + (size & 1);
  }

  if (!hasFmt) throw new Error("WAV file missing fmt chunk");
  if (dataOffset < 0 || dataSize <= 0) throw new Error("WAV file missing data chunk");
  if (nCh <= 0 || sampleRate <= 0) {
    throw new Error(`Invalid WAV format header: ch=${nCh} sr=${sampleRate} bits=${bits}`);
  }
  if (fmt !== 1 && fmt !== 3) throw new Error(`Unsupported WAV format fmt=${fmt} bits=${bits}`);
  if (bits <= 0 || (bits & 7) !== 0) {
    throw new Error(`Invalid WAV format header: ch=${nCh} sr=${sampleRate} bits=${bits}`);
  }

  const bps = bits >> 3;
  const nFrames = Math.floor(dataSize / (bps * nCh));
  const channels = Array.from({ length: nCh }, () => new Float64Array(nFrames));
  const mono = new Float64Array(nFrames);
  let p = dataOffset;

  for (let i = 0; i < nFrames; i++) {
    let acc = 0;
    for (let c = 0; c < nCh; c++) {
      let s = 0;
      if (fmt === 3 && bits === 32) {
        s = view.getFloat32(p, true);
      } else if (fmt === 3 && bits === 64) {
        s = view.getFloat64(p, true);
      } else if (fmt === 1 && bits === 16) {
        s = view.getInt16(p, true) / 32768;
      } else if (fmt === 1 && bits === 24) {
        let v = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
        if (v >= 0x800000) v -= 0x1000000;
        s = v / 8388608;
      } else if (fmt === 1 && bits === 32) {
        s = view.getInt32(p, true) / 2147483648;
      } else if (fmt === 1 && bits === 8) {
        s = (bytes[p] - 128) / 128;
      } else {
        throw new Error(`Unsupported WAV format fmt=${fmt} bits=${bits}`);
      }
      channels[c][i] = s;
      acc += s;
      p += bps;
    }
    mono[i] = acc / nCh;
  }
  return {
    channels,
    mono,
    sampleRate,
    meta: {
      sampleRate,
      channels: nCh,
      bitDepth: bits,
      bextChunk,
      timeReference: parseBextTimeReference(bextChunk),
    },
  };
}

export function formatTrajectoryJson(timesS: Float64Array, delayMs: Float64Array, confidence: Float64Array): string {
  const points = [];
  for (let i = 0; i < timesS.length; i++) {
    points.push({
      time_s: Math.round(timesS[i] * 10000) / 10000,
      delay_ms: Math.round(delayMs[i] * 10000) / 10000,
      confidence: Math.round(confidence[i] * 10000) / 10000,
    });
  }
  return JSON.stringify({ format: "phase-match-trajectory-v1", points }, null, 2);
}

export function formatTrajectoryCsv(timesS: Float64Array, delayMs: Float64Array, confidence: Float64Array): string {
  const lines = ["time_s,delay_ms,confidence"];
  for (let i = 0; i < timesS.length; i++) {
    lines.push(`${timesS[i].toFixed(4)},${delayMs[i].toFixed(4)},${confidence[i].toFixed(4)}`);
  }
  return lines.join("\n") + "\n";
}
