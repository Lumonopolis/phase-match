import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  alignMultimic,
  alignPair,
  alignStereoAzimuth,
  applyDynamicAllpassPhase,
  computeCombSpectrum,
  decodeWav,
  encodeWav,
  extractRiffBextAndRate,
  formatTrajectoryCsv,
  formatTrajectoryJson,
  makeBextChunk,
  parseBextTimeReference,
  resampleVariableDelay,
  rescaleBextChunk,
  staticGccPhatBaseline,
} from "../dist/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = resolve(__dirname, "../../..");

function makeSpeechLike(durS, sr, seed) {
  let s = seed >>> 0;
  const rand = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const n = Math.round(durS * sr);
  const out = new Float64Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const f0 = 132 + 26 * Math.sin(2 * Math.PI * 0.85 * t);
    phase += (2 * Math.PI * f0) / sr;
    let v = 0;
    for (let k = 1; k <= 12; k++) v += Math.sin(k * phase + k * 0.6) / Math.pow(k, 1.05);
    out[i] = v + (rand() - 0.5) * 0.25;
  }
  const env = new Float64Array(n);
  let pos = Math.round(0.12 * sr);
  while (pos < n - Math.round(0.2 * sr)) {
    const syll = Math.round((0.18 + 0.2 * rand()) * sr);
    const end = Math.min(n - Math.round(0.15 * sr), pos + syll);
    const amp = 0.6 + 0.4 * rand();
    for (let i = pos; i < end; i++) {
      const w = Math.max(0, Math.sin((Math.PI * (i - pos)) / Math.max(end - pos - 1, 1)));
      env[i] = Math.pow(w, 1.15) * amp;
    }
    pos = end + Math.round((0.08 + 0.22 * rand()) * sr);
  }
  let e = 0;
  for (let i = 0; i < n; i++) {
    out[i] *= env[i];
    e += out[i] * out[i];
  }
  const sc = 0.14 / (Math.sqrt(e / n) + 1e-12);
  for (let i = 0; i < n; i++) out[i] = out[i] * sc + (rand() - 0.5) * 0.003;
  return out;
}

test("Python <-> TypeScript <1e-10 exact numerical parity on dynamic (16 kHz) & azimuth (48 kHz)", () => {
  // Case 1: 16 kHz dynamic moving sweep + polarity flip
  const sr16 = 16000;
  const ref16 = makeSpeechLike(3.6, sr16, 42);
  const n16 = ref16.length;
  const shifts16 = new Float64Array(n16);
  for (let i = 0; i < n16; i++) {
    const t = i / sr16;
    shifts16[i] = -(4.5 + 3.0 * Math.sin(2 * Math.PI * 0.25 * t - 0.4)) * (sr16 / 1000);
  }
  const tgt16 = resampleVariableDelay(ref16, shifts16);
  for (let i = 0; i < n16; i++) tgt16[i] = -tgt16[i];

  // Case 2: 48 kHz stereo tape azimuth drift
  const sr48 = 48000;
  const ref48 = makeSpeechLike(2.2, sr48, 77);
  const n48 = ref48.length;
  const shifts48 = new Float64Array(n48);
  for (let i = 0; i < n48; i++) shifts48[i] = -(-0.4 + 0.8 * (i / n48)) * (sr48 / 1000);
  const tgt48 = resampleVariableDelay(ref48, shifts48);

  // Quantize to 24-bit WAV so Python & TS receive bit-identical samples
  const wRef16 = encodeWav(ref16, sr16, 24);
  const wTgt16 = encodeWav(tgt16, sr16, 24);
  const wSt48 = encodeWav([ref48, tgt48], sr48, 24);

  const pyScript = `
import base64, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from phase_match import align_pair, align_stereo_azimuth, load_wav

payload = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    p = Path(td)
    (p / "r16.wav").write_bytes(base64.b64decode(payload["r16"]))
    (p / "t16.wav").write_bytes(base64.b64decode(payload["t16"]))
    (p / "st48.wav").write_bytes(base64.b64decode(payload["st48"]))
    r16, _ = load_wav(p / "r16.wav", mono=True)
    t16, _ = load_wav(p / "t16.wav", mono=True)
    st48, _ = load_wav(p / "st48.wav", mono=False)

    res16 = align_pair(r16, t16, sr=16000, mode="dynamic", spectral_phase=True)
    _, res48 = align_stereo_azimuth(st48, sr=48000, spectral_phase=True)
    print(json.dumps({
        "dyn": {
            "pol": res16.polarity,
            "delay_ms": res16.delay_ms.tolist(),
            "conf": res16.confidence.tolist(),
            "fir": res16.allpass_fir.tolist(),
            "audio_sample": res16.aligned_target[::37].tolist(),
            "gain_after": res16.metrics_after["band_sum_gain_db"],
        },
        "az": {
            "pol": res48.polarity,
            "delay_ms": res48.delay_ms.tolist(),
            "fir": res48.allpass_fir.tolist(),
            "audio_sample": res48.aligned_target[::97].tolist(),
            "hf_after": res48.metrics_after["hf_sum_gain_db"],
        },
    }))
`;
  const raw = execFileSync("python3", ["-c", pyScript], {
    input: JSON.stringify({
      r16: Buffer.from(wRef16).toString("base64"),
      t16: Buffer.from(wTgt16).toString("base64"),
      st48: Buffer.from(wSt48).toString("base64"),
    }),
    encoding: "utf8",
  });
  const py = JSON.parse(raw);

  const dRef16 = decodeWav(wRef16).mono;
  const dTgt16 = decodeWav(wTgt16).mono;
  const dSt48 = decodeWav(wSt48);

  const ts16 = alignPair(dRef16, dTgt16, sr16, { mode: "dynamic", spectralPhase: true });
  const { result: ts48 } = alignStereoAzimuth(dSt48.channels[0], dSt48.channels[1], sr48, { spectralPhase: true });

  // Dynamic 16 kHz exact parity
  assert.equal(ts16.polarity, py.dyn.pol);
  assert.equal(ts16.delayMs.length, py.dyn.delay_ms.length);
  let maxDelayDiff = 0;
  let maxConfDiff = 0;
  for (let i = 0; i < py.dyn.delay_ms.length; i++) {
    maxDelayDiff = Math.max(maxDelayDiff, Math.abs(ts16.delayMs[i] - py.dyn.delay_ms[i]));
    maxConfDiff = Math.max(maxConfDiff, Math.abs(ts16.confidence[i] - py.dyn.conf[i]));
  }
  assert.ok(maxDelayDiff < 1e-10, `Dynamic delayMs parity diff=${maxDelayDiff}`);
  assert.ok(maxConfDiff < 1e-10, `Dynamic conf parity diff=${maxConfDiff}`);

  let maxFirDiff = 0;
  assert.equal(ts16.allpassFir.length, py.dyn.fir.length);
  for (let i = 0; i < py.dyn.fir.length; i++) maxFirDiff = Math.max(maxFirDiff, Math.abs(ts16.allpassFir[i] - py.dyn.fir[i]));
  assert.ok(maxFirDiff < 1e-10, `Dynamic allpassFir parity diff=${maxFirDiff}`);

  let maxAudDiff = 0;
  for (let i = 0; i < py.dyn.audio_sample.length; i++) {
    maxAudDiff = Math.max(maxAudDiff, Math.abs(ts16.alignedTarget[i * 37] - py.dyn.audio_sample[i]));
  }
  assert.ok(maxAudDiff < 1e-10, `Dynamic audio parity diff=${maxAudDiff}`);
  assert.equal(ts16.metricsAfter.bandSumGainDb, py.dyn.gain_after);

  // Azimuth 48 kHz exact parity
  assert.equal(ts48.polarity, py.az.pol);
  let maxAzDelay = 0;
  for (let i = 0; i < py.az.delay_ms.length; i++) {
    maxAzDelay = Math.max(maxAzDelay, Math.abs(ts48.delayMs[i] - py.az.delay_ms[i]));
  }
  assert.ok(maxAzDelay < 1e-10, `Azimuth delayMs parity diff=${maxAzDelay}`);
  let maxAzFir = 0;
  for (let i = 0; i < py.az.fir.length; i++) maxAzFir = Math.max(maxAzFir, Math.abs(ts48.allpassFir[i] - py.az.fir[i]));
  assert.ok(maxAzFir < 1e-10, `Azimuth allpassFir parity diff=${maxAzFir}`);
  let maxAzAud = 0;
  for (let i = 0; i < py.az.audio_sample.length; i++) {
    maxAzAud = Math.max(maxAzAud, Math.abs(ts48.alignedTarget[i * 97] - py.az.audio_sample[i]));
  }
  assert.ok(maxAzAud < 1e-10, `Azimuth audio parity diff=${maxAzAud}`);
  assert.equal(ts48.metricsAfter.hfSumGainDb, py.az.hf_after);
});

test("10s @ 48 kHz solves in <250ms CPU for both dynamic and azimuth, exports & edge guards", () => {
  const sr = 48000;
  const ref = makeSpeechLike(10.0, sr, 9);
  const n = ref.length;
  const shiftsDyn = new Float64Array(n);
  const shiftsAz = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    shiftsDyn[i] = -(4.0 + 3.0 * Math.sin(2 * Math.PI * 0.2 * t)) * (sr / 1000);
    shiftsAz[i] = -(-0.4 + 0.8 * (t / 10.0)) * (sr / 1000);
  }
  const tgtDyn = resampleVariableDelay(ref, shiftsDyn);
  const tgtAz = resampleVariableDelay(ref, shiftsAz);

  // Warm V8 JIT cleanly before timing CPU usage
  for (let w = 0; w < 3; w++) {
    alignPair(ref.subarray(0, sr), tgtDyn.subarray(0, sr), sr, { mode: "dynamic" });
    alignStereoAzimuth(ref.subarray(0, sr), tgtAz.subarray(0, sr), sr);
  }

  const cpuBudgetMs = process.env.CI ? 1500 : 250;
  const c0 = process.cpuUsage();
  const resDyn = alignPair(ref, tgtDyn, sr, { mode: "dynamic" });
  const u0 = process.cpuUsage(c0);
  const dynCpuMs = (u0.user + u0.system) / 1000;
  assert.ok(dynCpuMs < cpuBudgetMs, `10s @ 48kHz dynamic took ${dynCpuMs.toFixed(1)} ms CPU (${resDyn.solveTimeMs.toFixed(1)} ms wall)`);
  assert.ok(resDyn.metricsAfter.bandSumGainDb > 2.5);

  const c1 = process.cpuUsage();
  const { right, result: resAz } = alignStereoAzimuth(ref, tgtAz, sr);
  const u1 = process.cpuUsage(c1);
  const azCpuMs = (u1.user + u1.system) / 1000;
  assert.ok(azCpuMs < cpuBudgetMs, `10s @ 48kHz azimuth took ${azCpuMs.toFixed(1)} ms CPU (${resAz.solveTimeMs.toFixed(1)} ms wall)`);
  assert.ok(resAz.metricsAfter.hfSumGainDb > 2.5);

  // Comb spectrum visualizer sanity
  const spec = computeCombSpectrum(ref.subarray(0, sr), resDyn.alignedTarget.subarray(0, sr), sr);
  assert.ok(spec.freqsHz.length > 60);

  // Stereo 24-bit WAV roundtrip & trajectory exports
  const stWav = encodeWav([ref.subarray(0, 4096), right.subarray(0, 4096)], sr, 24);
  const dec = decodeWav(stWav);
  assert.equal(dec.channels.length, 2);
  assert.equal(dec.sampleRate, sr);
  const traj = JSON.parse(formatTrajectoryJson(resDyn.delayTimesS, resDyn.delayMs, resDyn.confidence));
  assert.equal(traj.format, "phase-match-trajectory-v1");
  assert.ok(formatTrajectoryCsv(resDyn.delayTimesS, resDyn.delayMs, resDyn.confidence).includes("time_s,delay_ms,confidence"));

  // Edge guards: silence static, sr<=0, short buffer, WAVE_FORMAT_EXTENSIBLE float32
  const z = new Float64Array(16000);
  const stZ = staticGccPhatBaseline(z, z, 16000);
  assert.equal(stZ.delayMs, 0);
  assert.equal(stZ.polarity, 1);
  assert.throws(() => alignPair(z, z, 0), /Sample rate/);
  assert.throws(() => decodeWav(new Uint8Array(12)), /Invalid WAV header/);
});

test("BWF bext exact uint64/BigInt parity with Python, trailing bext, odd padding, and overflow clamp", () => {
  const sr = 48000;
  const tr = 172_800_000n; // 01:00:00 @ 48 kHz
  const bext = makeBextChunk(tr, "Scene 14 Take 3", "SoundDevices 888");
  // Odd sample count (101 samples @ 24-bit = 303 bytes -> requires word padding!)
  const sig = new Float64Array(101);
  for (let i = 0; i < 101; i++) sig[i] = ((i - 50) / 50) * 0.25;
  const wavBytes = encodeWav(sig, sr, 24, { bextChunk: bext });
  assert.equal(wavBytes.byteLength % 2, 0);
  const view = new DataView(wavBytes.buffer, wavBytes.byteOffset, wavBytes.byteLength);
  assert.equal(view.getUint32(4, true), wavBytes.byteLength - 8);

  const dec = decodeWav(wavBytes);
  assert.equal(dec.sampleRate, sr);
  assert.equal(dec.mono.length, 101);
  assert.equal(dec.meta.timeReference, tr);
  assert.deepEqual(dec.meta.bextChunk, bext);

  // Trailing bext chunk placed AFTER data chunk must still be parsed
  const fmtPayload = new Uint8Array(16);
  const fv = new DataView(fmtPayload.buffer);
  fv.setUint16(0, 1, true);
  fv.setUint16(2, 1, true);
  fv.setUint32(4, sr, true);
  fv.setUint32(8, sr * 2, true);
  fv.setUint16(12, 2, true);
  fv.setUint16(14, 16, true);
  const dataPayload = new Uint8Array(202); // 101 x 16-bit
  const chunk = (id, payload) => {
    const pad = payload.byteLength & 1;
    const out = new Uint8Array(8 + payload.byteLength + pad);
    for (let i = 0; i < 4; i++) out[i] = id.charCodeAt(i);
    new DataView(out.buffer).setUint32(4, payload.byteLength, true);
    out.set(payload, 8);
    return out;
  };
  const cFmt = chunk("fmt ", fmtPayload);
  const cData = chunk("data", dataPayload);
  const cBext = chunk("bext", bext);
  const trailing = new Uint8Array(12 + cFmt.length + cData.length + cBext.length);
  const tv = new DataView(trailing.buffer);
  for (let i = 0; i < 4; i++) trailing[i] = "RIFF".charCodeAt(i);
  tv.setUint32(4, trailing.byteLength - 8, true);
  for (let i = 0; i < 4; i++) trailing[8 + i] = "WAVE".charCodeAt(i);
  trailing.set(cFmt, 12);
  trailing.set(cData, 12 + cFmt.length);
  trailing.set(cBext, 12 + cFmt.length + cData.length);
  const decTr = decodeWav(trailing);
  assert.equal(decTr.meta.timeReference, tr);

  // Exact uint64 precision above 2^53 & overflow clamp at 2^64 - 1
  const bigTr = 9_007_199_254_740_993n; // 2^53 + 1
  const rescaled = rescaleBextChunk(makeBextChunk(bigTr), 48000, 44100);
  const expected = (bigTr * 44100n + 24000n) / 48000n;
  assert.equal(parseBextTimeReference(rescaled), expected);

  const maxU64 = 0xffffffffffffffffn;
  const clamped = rescaleBextChunk(makeBextChunk(maxU64), 48000, 96000);
  assert.equal(parseBextTimeReference(clamped), maxU64);

  // Odd-sized 603-byte bext chunk round-trips cleanly with RIFF word-padding
  const oddBext = new Uint8Array(bext.length + 1);
  oddBext.set(bext);
  oddBext[bext.length] = 0x58;
  const oddWav = encodeWav(sig, sr, 24, { bextChunk: oddBext });
  assert.equal(oddWav.byteLength % 2, 0);
  const decOdd = decodeWav(oddWav);
  assert.deepEqual(decOdd.meta.bextChunk, oddBext);

  // Non-finite and fractional (0, 0.5) sample rates must never throw in rescaleBextChunk
  assert.equal(parseBextTimeReference(rescaleBextChunk(bext, 0.4, 48000)), tr);
  assert.equal(parseBextTimeReference(rescaleBextChunk(bext, Number.NaN, 48000)), tr);
  assert.equal(parseBextTimeReference(rescaleBextChunk(bext, 48000, Number.POSITIVE_INFINITY)), tr);

  // Non-ASCII characters are skipped identically to Python ascii ignore ("café" -> "caf")
  const asciiBext = makeBextChunk(100n, "café", "Røde");
  assert.equal(String.fromCharCode(asciiBext[0], asciiBext[1], asciiBext[2], asciiBext[3]), "caf\0");
  assert.equal(String.fromCharCode(asciiBext[256], asciiBext[257], asciiBext[258], asciiBext[259]), "Rde\0");

  // Compressed WAVs (ADPCM fmt=17 bits=4, MP3-in-WAV fmt=0x55 bits=0) throw Unsupported WAV format & preserve bext via extractRiffBextAndRate
  for (const [fmtCode, bits] of [[17, 4], [0x55, 0]]) {
    const cf = new Uint8Array(16);
    const cfv = new DataView(cf.buffer);
    cfv.setUint16(0, fmtCode, true);
    cfv.setUint16(2, 1, true);
    cfv.setUint32(4, 44100, true);
    cfv.setUint32(8, 22050, true);
    cfv.setUint16(12, 1, true);
    cfv.setUint16(14, bits, true);
    const c1 = chunk("bext", bext);
    const c2 = chunk("fmt ", cf);
    const c3 = chunk("data", new Uint8Array(16));
    const compWav = new Uint8Array(12 + c1.length + c2.length + c3.length);
    const cv = new DataView(compWav.buffer);
    for (let i = 0; i < 4; i++) compWav[i] = "RIFF".charCodeAt(i);
    cv.setUint32(4, compWav.byteLength - 8, true);
    for (let i = 0; i < 4; i++) compWav[8 + i] = "WAVE".charCodeAt(i);
    compWav.set(c1, 12);
    compWav.set(c2, 12 + c1.length);
    compWav.set(c3, 12 + c1.length + c2.length);
    assert.throws(() => decodeWav(compWav), /Unsupported WAV format/);
    const ext = extractRiffBextAndRate(compWav);
    assert.equal(ext.sampleRate, 44100);
    assert.equal(parseBextTimeReference(ext.bextChunk), tr);
  }

  // Zero-byte data chunk throws matching Python
  const cEmptyData = chunk("data", new Uint8Array(0));
  const emptyDataWav = new Uint8Array(12 + cFmt.length + cEmptyData.length);
  const ev = new DataView(emptyDataWav.buffer);
  for (let i = 0; i < 4; i++) emptyDataWav[i] = "RIFF".charCodeAt(i);
  ev.setUint32(4, emptyDataWav.byteLength - 8, true);
  for (let i = 0; i < 4; i++) emptyDataWav[8 + i] = "WAVE".charCodeAt(i);
  emptyDataWav.set(cFmt, 12);
  emptyDataWav.set(cEmptyData, 12 + cFmt.length);
  assert.throws(() => decodeWav(emptyDataWav), /missing data chunk/);

  // Cross-verify TS-written BWF WAV directly in Python load_wav_with_meta + rescale_bext_chunk
  const pyCheck = `
import base64, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from phase_match import load_wav_with_meta, make_bext_chunk, parse_bext_time_reference, rescale_bext_chunk

payload = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "ts_bwf.wav"
    p.write_bytes(base64.b64decode(payload["wav"]))
    arr, sr, meta = load_wav_with_meta(p, mono=True)
    rescaled_py = parse_bext_time_reference(rescale_bext_chunk(make_bext_chunk(9_007_199_254_740_993), 48000, 44100))
    print(json.dumps({"sr": sr, "len": int(arr.size), "tr": str(meta.time_reference), "rescaled_big": str(rescaled_py)}))
`;
  const pyOut = JSON.parse(
    execFileSync("python3", ["-c", pyCheck], {
      input: JSON.stringify({ wav: Buffer.from(wavBytes).toString("base64") }),
      encoding: "utf8",
    })
  );
  assert.equal(pyOut.sr, sr);
  assert.equal(pyOut.len, 101);
  assert.equal(pyOut.tr, tr.toString());
  assert.equal(pyOut.rescaled_big, expected.toString());
});

test("v2 Python <-> TypeScript <1e-10 parity on Dynamic Spectral Allpass (48kHz), Multi-Mic Crosstalk, and NaN/Inf sanitization", () => {
  // 1. Direct 48 kHz dynamic spectral allpass phase sweep parity
  const sr48 = 48000;
  const r48 = makeSpeechLike(2.4, sr48, 123);
  const n48 = r48.length;
  const y48 = new Float64Array(n48);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  const poleR = 0.85;
  for (let i = 0; i < n48; i++) {
    const f0 = 280 * Math.pow(1600 / 280, i / Math.max(n48 - 1, 1));
    const w0 = (2 * Math.PI * f0) / sr48;
    const a1 = -2 * poleR * Math.cos(w0);
    const a2 = poleR * poleR;
    const xi = r48[i];
    const yi = a2 * xi + a1 * x1 + x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = xi; y2 = y1; y1 = yi;
    y48[i] = yi;
  }

  // 2. 16 kHz 1 Boom + 2 Actor Lavs with -9.5 dB crosstalk bleed + polarity flip
  const sr16 = 16000;
  const dur = 4.2;
  const n16 = Math.round(dur * sr16);
  const a1 = makeSpeechLike(dur, sr16, 201);
  const a2 = makeSpeechLike(dur, sr16, 202);
  const s1 = new Float64Array(n16);
  const s2 = new Float64Array(n16);
  const sh1 = new Float64Array(n16);
  const sh2 = new Float64Array(n16);
  const shB = new Float64Array(n16);
  for (let i = 0; i < n16; i++) {
    const t = i / sr16;
    const g1 = Math.max(0, Math.min(1, 1 - (t - 2.0) / 0.25));
    const g2 = Math.max(0, Math.min(1, (t - 1.85) / 0.25));
    s1[i] = a1[i] * g1;
    s2[i] = a2[i] * g2;
    sh1[i] = -(2.2 + 1.4 * Math.sin(2 * Math.PI * 0.3 * t)) * (sr16 / 1000);
    sh2[i] = -(7.8 - 1.8 * Math.cos(2 * Math.PI * 0.25 * t)) * (sr16 / 1000);
    shB[i] = -1.7 * (sr16 / 1000);
  }
  const bleed = Math.pow(10, -9.5 / 20);
  const b1 = resampleVariableDelay(s1, sh1);
  const b2 = resampleVariableDelay(s2, sh2);
  const bl1 = resampleVariableDelay(s2, shB);
  const bl2 = resampleVariableDelay(s1, shB);
  const boom = new Float64Array(n16);
  const lav1 = new Float64Array(n16);
  const lav2 = new Float64Array(n16);
  for (let i = 0; i < n16; i++) {
    boom[i] = b1[i] + b2[i];
    lav1[i] = s1[i] + bleed * bl1[i];
    lav2[i] = -s2[i] + bleed * bl2[i];
  }

  const wR48 = encodeWav(r48, sr48, 24);
  const wY48 = encodeWav(y48, sr48, 24);
  const wBoom = encodeWav(boom, sr16, 24);
  const wL1 = encodeWav(lav1, sr16, 24);
  const wL2 = encodeWav(lav2, sr16, 24);

  const pyScript = `
import base64, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from phase_match import align_multimic, apply_dynamic_allpass_phase, load_wav

payload = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    p = Path(td)
    for k in ("r48", "y48", "boom", "l1", "l2"):
        (p / f"{k}.wav").write_bytes(base64.b64decode(payload[k]))
    r48, _ = load_wav(p / "r48.wav", mono=True)
    y48, _ = load_wav(p / "y48.wav", mono=True)
    bm, _ = load_wav(p / "boom.wav", mono=True)
    l1, _ = load_wav(p / "l1.wav", mono=True)
    l2, _ = load_wav(p / "l2.wav", mono=True)

    ap_y, _, _, _, _, drift = apply_dynamic_allpass_phase(r48, y48, sr=48000, f_lo=55.0, f_hi=7500.0, strength=1.0)
    mm_l2b = align_multimic(bm, [l1, l2], sr=16000, strategy="lavs_to_boom", dynamic_phase=True)
    mm_b2l = align_multimic(bm, [l1, l2], sr=16000, strategy="boom_to_lavs", dynamic_phase=True)
    print(json.dumps({
        "ap_drift": drift,
        "ap_sample": ap_y[::113].tolist(),
        "l2b_pols": [r.polarity for r in mm_l2b.lav_results],
        "l2b_gain": mm_l2b.mix_gain_after_db,
        "l2b_mix": mm_l2b.aligned_mix[::53].tolist(),
        "l2b_l2": mm_l2b.aligned_lavs[1][::53].tolist(),
        "b2l_gain": mm_b2l.mix_gain_after_db,
        "b2l_boom": mm_b2l.aligned_boom[::53].tolist(),
        "b2l_delay": mm_b2l.boom_delay_ms.tolist(),
    }))
`;
  const py = JSON.parse(
    execFileSync("python3", ["-c", pyScript], {
      input: JSON.stringify({
        r48: Buffer.from(wR48).toString("base64"),
        y48: Buffer.from(wY48).toString("base64"),
        boom: Buffer.from(wBoom).toString("base64"),
        l1: Buffer.from(wL1).toString("base64"),
        l2: Buffer.from(wL2).toString("base64"),
      }),
      encoding: "utf8",
    })
  );

  const dR48 = decodeWav(wR48).mono;
  const dY48 = decodeWav(wY48).mono;
  const dBm = decodeWav(wBoom).mono;
  const dL1 = decodeWav(wL1).mono;
  const dL2 = decodeWav(wL2).mono;

  const tsAp = applyDynamicAllpassPhase(dR48, dY48, sr48, 55.0, 7500.0, 1.0);
  assert.ok(tsAp.driftDeg > 5.0, `Expected non-trivial dynamic drift, got ${tsAp.driftDeg}`);
  assert.ok(Math.abs(tsAp.driftDeg - py.ap_drift) < 1e-10, `Drift diff=${Math.abs(tsAp.driftDeg - py.ap_drift)}`);
  let maxApDiff = 0;
  for (let i = 0; i < py.ap_sample.length; i++) {
    maxApDiff = Math.max(maxApDiff, Math.abs(tsAp.aligned[i * 113] - py.ap_sample[i]));
  }
  assert.ok(maxApDiff < 1e-10, `48kHz dynamic allpass parity diff=${maxApDiff}`);

  const tsL2b = alignMultimic(dBm, [dL1, dL2], sr16, { strategy: "lavs_to_boom", dynamicPhase: true });
  assert.deepEqual(tsL2b.lavResults.map((r) => r.polarity), py.l2b_pols);
  assert.equal(tsL2b.mixGainAfterDb, py.l2b_gain);
  let maxMixDiff = 0;
  let maxL2Diff = 0;
  for (let i = 0; i < py.l2b_mix.length; i++) {
    maxMixDiff = Math.max(maxMixDiff, Math.abs(tsL2b.alignedMix[i * 53] - py.l2b_mix[i]));
    maxL2Diff = Math.max(maxL2Diff, Math.abs(tsL2b.alignedLavs[1][i * 53] - py.l2b_l2[i]));
  }
  assert.ok(maxMixDiff < 1e-9, `MultiMic lavs_to_boom mix diff=${maxMixDiff}`);
  assert.ok(maxL2Diff < 1e-9, `MultiMic lavs_to_boom lav2 diff=${maxL2Diff}`);

  const tsB2l = alignMultimic(dBm, [dL1, dL2], sr16, { strategy: "boom_to_lavs", dynamicPhase: true });
  assert.equal(tsB2l.mixGainAfterDb, py.b2l_gain);
  let maxBmDiff = 0;
  for (let i = 0; i < py.b2l_boom.length; i++) {
    maxBmDiff = Math.max(maxBmDiff, Math.abs(tsB2l.alignedBoom[i * 53] - py.b2l_boom[i]));
  }
  assert.ok(maxBmDiff < 1e-9, `MultiMic boom_to_lavs boom diff=${maxBmDiff}`);
  let maxBdDiff = 0;
  for (let i = 0; i < py.b2l_delay.length; i++) {
    maxBdDiff = Math.max(maxBdDiff, Math.abs(tsB2l.boomDelayMs[i] - py.b2l_delay[i]));
  }
  assert.ok(maxBdDiff < 1e-9, `MultiMic boom_to_lavs delay diff=${maxBdDiff}`);

  // NaN/Inf audio sanitization guard
  const badRef = dBm.slice(0, sr16);
  const badTgt = dL1.slice(0, sr16);
  badRef[50] = Number.NaN;
  badTgt[120] = Number.POSITIVE_INFINITY;
  badTgt[121] = Number.NEGATIVE_INFINITY;
  const resSan = alignPair(badRef, badTgt, sr16, { mode: "dynamic", dynamicPhase: true });
  for (let i = 0; i < resSan.alignedTarget.length; i++) assert.ok(Number.isFinite(resSan.alignedTarget[i]));
});

test("Large +-45 ms wireless offset & uncorrelated passthrough <1e-10 parity with Python", () => {
  const sr = 16000;
  const ref = makeSpeechLike(4.2, sr, 501);
  const n = ref.length;
  const shifts = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    shifts[i] = -(-44.0 - 1.5 * Math.sin(2 * Math.PI * 0.25 * t)) * (sr / 1000);
  }
  const tgtLarge = resampleVariableDelay(ref, shifts);
  for (let i = 0; i < n; i++) tgtLarge[i] = -tgtLarge[i];
  // Distinct F0 trajectory + independent PRNG noise -> genuinely uncorrelated second speaker
  const uncorr = new Float64Array(n);
  let phU = 0;
  let su = 999 >>> 0;
  for (let i = 0; i < n; i++) {
    su = (su + 0x6d2b79f5) | 0;
    let tu = Math.imul(su ^ (su >>> 15), 1 | su);
    tu = (tu + Math.imul(tu ^ (tu >>> 7), 61 | tu)) ^ tu;
    const rn = ((tu ^ (tu >>> 14)) >>> 0) / 4294967296 - 0.5;
    const f0 = 218 + 34 * Math.sin(2 * Math.PI * 1.37 * (i / sr) + 1.1);
    phU += (2 * Math.PI * f0) / sr;
    let v = 0;
    for (let k = 1; k <= 12; k++) v += Math.sin(k * phU + k * 1.3) / Math.pow(k, 1.05);
    uncorr[i] = (v + rn * 0.4) * 0.08;
  }

  const wRef = encodeWav(ref, sr, 24);
  const wLarge = encodeWav(tgtLarge, sr, 24);
  const wUnc = encodeWav(uncorr, sr, 24);

  const pyScript = `
import base64, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from phase_match import align_pair, load_wav

payload = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    p = Path(td)
    for k in ("ref", "large", "unc"):
        (p / f"{k}.wav").write_bytes(base64.b64decode(payload[k]))
    r, _ = load_wav(p / "ref.wav", mono=True)
    tl, _ = load_wav(p / "large.wav", mono=True)
    tu, _ = load_wav(p / "unc.wav", mono=True)
    rl = align_pair(r, tl, sr=16000, mode="dynamic", spectral_phase=True)
    ru = align_pair(r, tu, sr=16000, mode="dynamic", spectral_phase=True)
    print(json.dumps({
        "l_pol": rl.polarity,
        "l_mean": rl.mean_delay_ms,
        "l_gain": rl.metrics_after["band_sum_gain_db"],
        "l_sample": rl.aligned_target[::41].tolist(),
        "u_pol": ru.polarity,
        "u_mean": ru.mean_delay_ms,
        "u_max_diff": float(max(abs(a - b) for a, b in zip(ru.aligned_target, tu))),
    }))
`;
  const py = JSON.parse(
    execFileSync("python3", ["-c", pyScript], {
      input: JSON.stringify({
        ref: Buffer.from(wRef).toString("base64"),
        large: Buffer.from(wLarge).toString("base64"),
        unc: Buffer.from(wUnc).toString("base64"),
      }),
      encoding: "utf8",
    })
  );

  const dRef = decodeWav(wRef).mono;
  const dLarge = decodeWav(wLarge).mono;
  const dUnc = decodeWav(wUnc).mono;

  const tsL = alignPair(dRef, dLarge, sr, { mode: "dynamic", spectralPhase: true });
  assert.equal(tsL.polarity, -1);
  assert.equal(tsL.polarity, py.l_pol);
  assert.ok(Math.abs(tsL.meanDelayMs + 44.0) < 0.3, `Large lag mean=${tsL.meanDelayMs}`);
  assert.ok(Math.abs(tsL.meanDelayMs - py.l_mean) < 1e-10);
  assert.ok(tsL.metricsAfter.bandSumGainDb > 2.4);
  let maxDiff = 0;
  for (let i = 0; i < py.l_sample.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(tsL.alignedTarget[i * 41] - py.l_sample[i]));
  }
  assert.ok(maxDiff < 1e-10, `Large lag Py<->TS audio diff=${maxDiff}`);

  const tsU = alignPair(dRef, dUnc, sr, { mode: "dynamic", spectralPhase: true });
  assert.equal(tsU.polarity, 1);
  assert.equal(py.u_pol, 1);
  assert.equal(tsU.meanDelayMs, 0);
  assert.equal(tsU.delayRangeMs, 0);
  let uncDiff = 0;
  for (let i = 0; i < dUnc.length; i++) uncDiff = Math.max(uncDiff, Math.abs(tsU.alignedTarget[i] - dUnc[i]));
  assert.equal(uncDiff, 0);
  assert.equal(py.u_max_diff, 0);
});

test("Sparse quiet 3-actor Multi-Mic bleed calibration <1e-9 Python <-> TypeScript parity", () => {
  const sr = 16000;
  const dur = 6.0;
  const n = Math.round(dur * sr);
  const a0 = makeSpeechLike(dur, sr, 501);
  const a1 = makeSpeechLike(dur, sr, 502);
  const a2 = makeSpeechLike(dur, sr, 503);
  const s0 = new Float64Array(n);
  const s1 = new Float64Array(n);
  const s2 = new Float64Array(n);
  const sh0 = new Float64Array(n);
  const sh1 = new Float64Array(n);
  const sh2 = new Float64Array(n);
  const shB = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const g0 = (t >= 0.2 && t <= 1.8) || (t >= 4.2 && t <= 5.7) ? 1.0 : 0.0;
    const g1 = t >= 1.9 && t <= 2.9 ? 0.25 : 0.0; // brief -12 dB quieter turn!
    const g2 = t >= 3.0 && t <= 4.1 ? 1.0 : 0.0;
    s0[i] = a0[i] * g0;
    s1[i] = a1[i] * g1;
    s2[i] = a2[i] * g2;
    sh0[i] = -(2.0 + 0.4 * t) * (sr / 1000);
    sh1[i] = -(10.5 + 0.3 * t) * (sr / 1000);
    sh2[i] = -(15.5 - 0.4 * t) * (sr / 1000);
    shB[i] = -3.5 * (sr / 1000);
  }
  const bleed = Math.pow(10, -9.5 / 20);
  const b0 = resampleVariableDelay(s0, sh0);
  const b1 = resampleVariableDelay(s1, sh1);
  const b2 = resampleVariableDelay(s2, sh2);
  const s12 = new Float64Array(n), s02 = new Float64Array(n), s01 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    s12[i] = s1[i] + s2[i];
    s02[i] = s0[i] + s2[i];
    s01[i] = s0[i] + s1[i];
  }
  const bl0 = resampleVariableDelay(s12, shB);
  const bl1 = resampleVariableDelay(s02, shB);
  const bl2 = resampleVariableDelay(s01, shB);
  const boom = new Float64Array(n), l0 = new Float64Array(n), l1 = new Float64Array(n), l2 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    boom[i] = b0[i] - b1[i] + b2[i]; // Actor 1 inverted!
    l0[i] = s0[i] + bleed * bl0[i];
    l1[i] = s1[i] + bleed * bl1[i];
    l2[i] = s2[i] + bleed * bl2[i];
  }
  const wB = encodeWav(boom, sr, 24), w0 = encodeWav(l0, sr, 24), w1 = encodeWav(l1, sr, 24), w2 = encodeWav(l2, sr, 24);
  const pyScript = `
import base64, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(resolve(PROJECT_ROOT, "python"))})
from phase_match import align_multimic, load_wav
payload = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as td:
    p = Path(td)
    for k in ("b", "l0", "l1", "l2"):
        (p / f"{k}.wav").write_bytes(base64.b64decode(payload[k]))
    bm, _ = load_wav(p / "b.wav", mono=True)
    lavs = [load_wav(p / f"l{i}.wav", mono=True)[0] for i in range(3)]
    res = align_multimic(bm, lavs, sr=16000, strategy="lavs_to_boom", dynamic_phase=True)
    print(json.dumps({
        "pols": [r.polarity for r in res.lav_results],
        "d1": res.lav_results[1].delay_ms.tolist(),
        "mix_sample": res.aligned_mix[::47].tolist(),
    }))
`;
  const py = JSON.parse(
    execFileSync("python3", ["-c", pyScript], {
      input: JSON.stringify({
        b: Buffer.from(wB).toString("base64"),
        l0: Buffer.from(w0).toString("base64"),
        l1: Buffer.from(w1).toString("base64"),
        l2: Buffer.from(w2).toString("base64"),
      }),
      encoding: "utf8",
    })
  );
  const ts = alignMultimic(
    decodeWav(wB).mono,
    [decodeWav(w0).mono, decodeWav(w1).mono, decodeWav(w2).mono],
    sr,
    { strategy: "lavs_to_boom", dynamicPhase: true }
  );
  assert.deepEqual(ts.lavResults.map((r) => r.polarity), [1, -1, 1]);
  assert.deepEqual(py.pols, [1, -1, 1]);
  let maxD = 0, maxM = 0;
  for (let i = 0; i < py.d1.length; i++) maxD = Math.max(maxD, Math.abs(ts.lavResults[1].delayMs[i] - py.d1[i]));
  for (let i = 0; i < py.mix_sample.length; i++) maxM = Math.max(maxM, Math.abs(ts.alignedMix[i * 47] - py.mix_sample[i]));
  assert.ok(maxD < 1e-9, `Sparse 3-actor delay parity diff=${maxD}`);
  assert.ok(maxM < 1e-9, `Sparse 3-actor mix parity diff=${maxM}`);
  // Verify Actor 1 delay is locked accurately near -11.2 ms during [2.0..2.8s]
  const tsTimes = ts.lavResults[1].delayTimesS;
  let sq = 0, cnt = 0;
  for (let i = 0; i < tsTimes.length; i++) {
    if (tsTimes[i] >= 2.05 && tsTimes[i] <= 2.75) {
      const truth = -(10.5 + 0.3 * tsTimes[i]);
      const e = ts.lavResults[1].delayMs[i] - truth;
      sq += e * e;
      cnt++;
    }
  }
  const rmse1 = Math.sqrt(sq / Math.max(1, cnt));
  assert.ok(rmse1 < 0.08, `Sparse quiet Actor 1 RMSE=${rmse1.toFixed(4)} ms`);
});
