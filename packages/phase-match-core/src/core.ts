import { fftConvolveSame, getHann, irfft, irfftInto, rfftFreqs, rfftInto, rfftWindowedInto } from "./fft.js";

export type AlignMode = "dynamic" | "static" | "azimuth";
export type MultiMicStrategy = "lavs_to_boom" | "boom_to_lavs";

export function sanitizeAudio(audio: Float64Array | Float32Array): Float64Array {
  const n = audio.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = audio[i];
    if (!Number.isFinite(v)) out[i] = 0;
    else if (v > 1e6) out[i] = 1e6;
    else if (v < -1e6) out[i] = -1e6;
    else out[i] = v;
  }
  return out;
}

export interface CoherenceMetrics {
  sumGainDb: number;
  bandSumGainDb: number;
  phaseCos: number;
  combNotchDb: number;
  hfSumGainDb: number;
}

export interface CombSpectrum {
  freqsHz: Float64Array;
  ratioDb: Float64Array;
}

export interface AlignOptions {
  mode?: AlignMode;
  maxDelayMs?: number;
  spectralPhase?: boolean;
  dynamicPhase?: boolean;
  phaseStrength?: number;
  blendTarget?: number;
  externalWeights?: Float64Array;
  cachedDelay?: {
    delayTimesS: Float64Array;
    delayMs: Float64Array;
    confidence: Float64Array;
    polarity: number;
    timeAlignedTarget: Float64Array;
  };
}

export interface PhaseMatchResult {
  alignedTarget: Float64Array;
  timeAlignedTarget: Float64Array;
  alignedSum: Float64Array;
  delayTimesS: Float64Array;
  delayMs: Float64Array;
  confidence: Float64Array;
  polarity: number;
  meanDelayMs: number;
  delayRangeMs: number;
  allpassFir: Float64Array;
  phaseFreqsHz: Float64Array;
  phaseCorrDeg: Float64Array;
  coherence: Float64Array;
  metricsBefore: CoherenceMetrics;
  metricsAfter: CoherenceMetrics;
  solveTimeMs: number;
  mode: AlignMode;
  maxSlopeMsS: number;
  dynamicPhaseDriftDeg: number;
}

export interface MultiMicOptions {
  strategy?: MultiMicStrategy;
  maxDelayMs?: number;
  spectralPhase?: boolean;
  dynamicPhase?: boolean;
  phaseStrength?: number;
}

export interface MultiMicResult {
  strategy: MultiMicStrategy;
  alignedBoom: Float64Array;
  alignedLavs: Float64Array[];
  alignedMix: Float64Array;
  unalignedMix: Float64Array;
  lavResults: PhaseMatchResult[];
  dominanceMasks: Float64Array[];
  crosstalkRejectedPct: number[];
  boomDelayMs: Float64Array | null;
  mixGainBeforeDb: number;
  mixGainAfterDb: number;
  solveTimeMs: number;
}

const SINC_TABLE_CACHE = new Map<string, Float64Array>();
const DECIM_KERNEL_CACHE = new Map<string, Float64Array>();
const SQRT_HANN_CACHE = new Map<number, Float64Array>();

interface LogKnotPlan {
  nK: number;
  kLim: number;
  kLo: Int32Array;
  kLen: Int32Array;
  kWeights: Float64Array[];
  jIdx: Int32Array;
  tW: Float64Array;
  omT: Float64Array;
}
const LOG_KNOT_CACHE = new Map<string, LogKnotPlan>();

function getSqrtHann(n: number): Float64Array {
  let w = SQRT_HANN_CACHE.get(n);
  if (!w) {
    const h = getHann(n);
    w = new Float64Array(n);
    for (let i = 0; i < n; i++) w[i] = Math.sqrt(h[i]);
    SQRT_HANN_CACHE.set(n, w);
  }
  return w;
}

function getDecimKernel(step: number, halfK: number): Float64Array {
  const key = `${step}_${halfK}`;
  let k = DECIM_KERNEL_CACHE.get(key);
  if (k) return k;
  const len = 2 * halfK + 1;
  k = new Float64Array(len);
  const cutoff = 0.9 / step;
  let wSum = 0;
  for (let m = -halfK; m <= halfK; m++) {
    const u = Math.PI * cutoff * m;
    const sinc = m === 0 ? 1.0 : Math.sin(u) / u;
    const win = 0.54 + 0.46 * Math.cos((Math.PI * m) / (halfK + 1));
    const v = sinc * win;
    k[m + halfK] = v;
    wSum += v;
  }
  const inv = 1.0 / wSum;
  for (let i = 0; i < len; i++) k[i] *= inv;
  DECIM_KERNEL_CACHE.set(key, k);
  return k;
}

function decimateFir(x: Float64Array, step: number, halfK = 8): Float64Array {
  const n = x.length;
  if (step <= 1 || n === 0) return x.slice();
  const k = getDecimKernel(step, halfK);
  const outLen = Math.floor((n + step - 1) / step);
  const out = new Float64Array(outLen);
  const k0 = k[halfK];
  const last = n - 1;
  if (halfK === 8) {
    const k1 = k[9], k2 = k[10], k3 = k[11], k4 = k[12], k5 = k[13], k6 = k[14], k7 = k[15], k8 = k[16];
    const iStart = Math.min(outLen, Math.ceil(8 / step));
    const iEnd = Math.max(iStart, Math.min(outLen, Math.floor((last - 8) / step) + 1));
    for (let i = 0; i < iStart; i++) {
      const c = i * step;
      let acc = k0 * x[c > last ? last : c];
      for (let j = 1; j <= 8; j++) {
        const iL = c - j < 0 ? 0 : c - j > last ? last : c - j;
        const iR = c + j < 0 ? 0 : c + j > last ? last : c + j;
        acc += k[8 + j] * (x[iL] + x[iR]);
      }
      out[i] = acc;
    }
    for (let i = iStart; i < iEnd; i++) {
      const c = i * step;
      out[i] =
        k0 * x[c] +
        k1 * (x[c - 1] + x[c + 1]) +
        k2 * (x[c - 2] + x[c + 2]) +
        k3 * (x[c - 3] + x[c + 3]) +
        k4 * (x[c - 4] + x[c + 4]) +
        k5 * (x[c - 5] + x[c + 5]) +
        k6 * (x[c - 6] + x[c + 6]) +
        k7 * (x[c - 7] + x[c + 7]) +
        k8 * (x[c - 8] + x[c + 8]);
    }
    for (let i = iEnd; i < outLen; i++) {
      const c = i * step;
      let acc = k0 * x[c > last ? last : c];
      for (let j = 1; j <= 8; j++) {
        const iL = c - j < 0 ? 0 : c - j > last ? last : c - j;
        const iR = c + j < 0 ? 0 : c + j > last ? last : c + j;
        acc += k[8 + j] * (x[iL] + x[iR]);
      }
      out[i] = acc;
    }
    return out;
  }
  for (let i = 0; i < outLen; i++) {
    const c = i * step;
    if (c >= halfK && c + halfK <= last) {
      let acc = k0 * x[c];
      for (let j = 1; j <= halfK; j++) acc += k[halfK + j] * (x[c - j] + x[c + j]);
      out[i] = acc;
    } else {
      let acc = k0 * x[c > last ? last : c];
      for (let j = 1; j <= halfK; j++) {
        const iL = c - j < 0 ? 0 : c - j > last ? last : c - j;
        const iR = c + j < 0 ? 0 : c + j > last ? last : c + j;
        acc += k[halfK + j] * (x[iL] + x[iR]);
      }
      out[i] = acc;
    }
  }
  return out;
}

function downsampleTo(x: Float64Array, sr: number, srWork: number): Float64Array {
  if (srWork === sr) return x;
  if (sr > srWork && sr % srWork === 0) return decimateFir(x, sr / srWork, 8);
  return resampleLinearSinc(x, sr, srWork);
}

/** O(n) Hoare quickselect (matches exact float64 median without full O(n log n) sort). */
function quickselect(a: Float64Array, k: number, left = 0, right = a.length - 1): number {
  let lo = left;
  let hi = right;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    const pivot = a[mid];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) {
        const tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
        i++;
        j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else break;
  }
  return a[k];
}

function fastMedianScratch(buf: Float64Array, len: number): number {
  if (len === 0) return 0;
  const mid = len >> 1;
  const hi = quickselect(buf, mid, 0, len - 1);
  if (len & 1) return hi;
  let lo = -Infinity;
  for (let i = 0; i < mid; i++) if (buf[i] > lo) lo = buf[i];
  return 0.5 * (lo + hi);
}

function besselI0(x: number): number {
  const halfX = 0.5 * x;
  const sq = halfX * halfX;
  let sum = 1.0;
  let term = 1.0;
  for (let k = 1; k <= 24; k++) {
    term *= sq / (k * k);
    sum += term;
    if (term < 1e-16 * sum) break;
  }
  return sum;
}

function getKaiserSincTable(nPhases = 256, halfWidth = 8, beta = 5.0): Float64Array {
  const key = `${nPhases}_${halfWidth}_${beta}`;
  let tbl = SINC_TABLE_CACHE.get(key);
  if (tbl) return tbl;
  const taps = 2 * halfWidth;
  const rows = nPhases + 1;
  tbl = new Float64Array(rows * taps);
  const invI0 = 1 / besselI0(beta);
  for (let p = 0; p < rows; p++) {
    const frac = p / nPhases;
    const base = p * taps;
    let sum = 0;
    for (let j = 0; j < taps; j++) {
      const off = -halfWidth + 1 + j;
      const d = off - frac;
      const sinc = Math.abs(d) < 1e-12 ? 1.0 : Math.sin(Math.PI * d) / (Math.PI * d);
      const u = d / halfWidth;
      const win = Math.abs(u) < 1.0 ? besselI0(beta * Math.sqrt(Math.max(0, 1 - u * u))) * invI0 : 0.0;
      const v = sinc * win;
      tbl[base + j] = v;
      sum += v;
    }
    const invS = 1 / Math.max(sum, 1e-12);
    for (let j = 0; j < taps; j++) tbl[base + j] *= invS;
  }
  SINC_TABLE_CACHE.set(key, tbl);
  return tbl;
}

export function resampleVariableDelay(audioIn: Float64Array | Float32Array, delaySamplesIn: Float64Array | Float32Array): Float64Array {
  const audio = sanitizeAudio(audioIn);
  const delaySamples = sanitizeAudio(delaySamplesIn);
  const n = audio.length;
  if (delaySamples.length !== n) throw new Error(`delaySamples length ${delaySamples.length} != audio length ${n}`);
  if (n === 0) return new Float64Array(0);

  const halfW = 8;
  const taps = 16;
  const nPhases = 2048;
  const tbl = getKaiserSincTable(nPhases, halfW, 5.0);
  const pad = 2 * halfW + 4;
  const xPad = new Float64Array(n + 2 * pad);
  xPad.set(audio, pad);

  const out = new Float64Array(n);
  const uMin = -halfW;
  const uMax = n - 1 + halfW;
  const baseShift = pad - halfW + 1;

  for (let i = 0; i < n; i++) {
    let u = i + delaySamples[i];
    if (u < uMin) u = uMin;
    else if (u > uMax) u = uMax;
    const i0 = Math.floor(u);
    const p = Math.floor((u - i0) * nPhases + 0.5);
    const row = p * taps;
    const xb = i0 + baseShift;
    out[i] =
      xPad[xb] * tbl[row] +
      xPad[xb + 1] * tbl[row + 1] +
      xPad[xb + 2] * tbl[row + 2] +
      xPad[xb + 3] * tbl[row + 3] +
      xPad[xb + 4] * tbl[row + 4] +
      xPad[xb + 5] * tbl[row + 5] +
      xPad[xb + 6] * tbl[row + 6] +
      xPad[xb + 7] * tbl[row + 7] +
      xPad[xb + 8] * tbl[row + 8] +
      xPad[xb + 9] * tbl[row + 9] +
      xPad[xb + 10] * tbl[row + 10] +
      xPad[xb + 11] * tbl[row + 11] +
      xPad[xb + 12] * tbl[row + 12] +
      xPad[xb + 13] * tbl[row + 13] +
      xPad[xb + 14] * tbl[row + 14] +
      xPad[xb + 15] * tbl[row + 15];
  }
  return out;
}

export function resampleLinearSinc(x: Float64Array, origSr: number, targetSr: number): Float64Array {
  if (origSr === targetSr || x.length === 0) return x.slice();
  const ratio = targetSr / origSr;
  const outLen = Math.max(1, Math.round(x.length * ratio));
  const out = new Float64Array(outLen);
  const cutoff = Math.min(1.0, ratio) * 0.94;
  const halfK = ratio < 1 ? Math.min(24, Math.ceil(8 / ratio)) : 8;

  if (origSr > targetSr && origSr % targetSr === 0) {
    const step = origSr / targetSr;
    const kLen = 2 * halfK + 1;
    const kernel = new Float64Array(kLen);
    let wSumAll = 0;
    for (let m = -halfK; m <= halfK; m++) {
      const u = Math.PI * cutoff * m;
      const sinc = m === 0 ? 1 : Math.sin(u) / u;
      const win = 0.54 + 0.46 * Math.cos((Math.PI * m) / (halfK + 1));
      const v = sinc * win;
      kernel[m + halfK] = v;
      wSumAll += v;
    }
    const invAll = 1 / Math.max(wSumAll, 1e-12);
    const n = x.length;
    for (let i = 0; i < outLen; i++) {
      const center = i * step;
      if (center >= halfK && center + halfK < n) {
        let acc = 0;
        const base = center - halfK;
        for (let k = 0; k < kLen; k++) acc += x[base + k] * kernel[k];
        out[i] = acc * invAll;
      } else {
        let acc = 0;
        let wSum = 0;
        const j0 = Math.max(0, center - halfK);
        const j1 = Math.min(n - 1, center + halfK);
        for (let j = j0; j <= j1; j++) {
          const w = kernel[j - center + halfK];
          acc += x[j] * w;
          wSum += w;
        }
        out[i] = wSum > 1e-12 ? acc / wSum : 0;
      }
    }
    return out;
  }

  const invRatio = origSr / targetSr;
  for (let i = 0; i < outLen; i++) {
    const center = i * invRatio;
    const cInt = Math.floor(center);
    let acc = 0;
    let wSum = 0;
    const j0 = Math.max(0, cInt - halfK);
    const j1 = Math.min(x.length - 1, cInt + halfK);
    for (let j = j0; j <= j1; j++) {
      const d = center - j;
      const u = Math.PI * cutoff * d;
      const sinc = Math.abs(u) < 1e-8 ? 1 : Math.sin(u) / u;
      const win = 0.54 + 0.46 * Math.cos((Math.PI * d) / (halfK + 1));
      const w = sinc * win;
      acc += x[j] * w;
      wSum += w;
    }
    out[i] = wSum > 1e-12 ? acc / wSum : 0;
  }
  return out;
}

function percentile(arr: ArrayLike<number>, q: number): number {
  const n = arr.length;
  if (n === 0) return 0;
  const s = new Float64Array(n);
  for (let i = 0; i < n; i++) s[i] = arr[i];
  s.sort();
  const idx = (q / 100) * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(n - 1, lo + 1);
  const f = idx - lo;
  return s[lo] * (1 - f) + s[hi] * f;
}

function median(arr: ArrayLike<number>): number {
  return percentile(arr, 50);
}

function stftFrames(xIn: Float64Array, nFft: number, hop: number): { re: Float64Array; im: Float64Array; nFrames: number; nBins: number } {
  let x = xIn;
  if (x.length < nFft) {
    const padded = new Float64Array(nFft);
    padded.set(x);
    x = padded;
  }
  const nFrames = 1 + Math.floor((x.length - nFft) / hop);
  const nBins = (nFft >> 1) + 1;
  const m = nFft >> 1;
  const win = getHann(nFft);
  const re = new Float64Array(nFrames * nBins);
  const im = new Float64Array(nFrames * nBins);
  const zRe = new Float64Array(m);
  const zIm = new Float64Array(m);

  for (let f = 0; f < nFrames; f++) {
    rfftWindowedInto(x, f * hop, win, nFft, zRe, zIm, re, im, f * nBins);
  }
  return { re, im, nFrames, nBins };
}

function cosineBandMask(freqs: Float64Array, fLo: number, fHi: number): Float64Array {
  const mask = new Float64Array(freqs.length);
  const loEdge = Math.max(20.0, fLo * 0.7);
  const hiEdge = Math.min(freqs[freqs.length - 1], fHi * 1.18);
  for (let i = 0; i < freqs.length; i++) {
    const f = freqs[i];
    if (f >= fLo && f <= fHi) mask[i] = 1.0;
    else if (f > loEdge && f < fLo) mask[i] = 0.5 * (1 - Math.cos((Math.PI * (f - loEdge)) / Math.max(fLo - loEdge, 1e-9)));
    else if (f > fHi && f < hiEdge) mask[i] = 0.5 * (1 + Math.cos((Math.PI * (f - fHi)) / Math.max(hiEdge - fHi, 1e-9)));
  }
  return mask;
}

function smoothWelch3(arr: Float64Array, nFrames: number, nBins: number): Float64Array {
  if (nFrames < 3) return arr.slice();
  const out = new Float64Array(nFrames * nBins);
  for (let f = 0; f < nFrames; f++) {
    const row = f * nBins;
    const prev = (f > 0 ? f - 1 : 0) * nBins;
    const next = (f < nFrames - 1 ? f + 1 : nFrames - 1) * nBins;
    for (let k = 0; k < nBins; k++) {
      out[row + k] = 0.2 * arr[prev + k] + 0.6 * arr[row + k] + 0.2 * arr[next + k];
    }
  }
  return out;
}

interface GccVolume {
  C: Float64Array; // flat [nFrames * nLags]
  nFrames: number;
  nLags: number;
  lagS: Float64Array;
  w: Float64Array;
  timesS: Float64Array;
  hopS: number;
}

function shiftIntegerSamples(x: Float64Array, shift: number): Float64Array {
  const n = x.length;
  if (shift === 0 || n === 0) return x.slice();
  const out = new Float64Array(n);
  if (shift > 0) {
    if (shift < n) out.set(x.subarray(shift), 0);
  } else {
    const ash = -shift;
    if (ash < n) out.set(x.subarray(0, n - ash), ash);
  }
  return out;
}

function estimateCoarseLagSamples(
  ref: Float64Array,
  tgt: Float64Array,
  sr: number,
  maxDelayMs: number,
  fLo: number,
  fHi: number,
  externalWeights?: Float64Array
): { lagSamples: number; psr: number } {
  const nOrig = Math.min(ref.length, tgt.length);
  if (nOrig < 64 || maxDelayMs <= 0) return { lagSamples: 0, psr: 0 };
  const dec = sr >= 16000 ? 2 : 1;
  const r = dec > 1 ? decimateFir(ref.subarray(0, nOrig), dec, 4) : ref.subarray(0, nOrig);
  const t = dec > 1 ? decimateFir(tgt.subarray(0, nOrig), dec, 4) : tgt.subarray(0, nOrig);
  const srC = sr / dec;
  const n = Math.min(r.length, t.length);
  const needWin = Math.max(2048, Math.ceil((4.0 * maxDelayMs * srC) / 1000));
  const winC = Math.min(8192, 1 << Math.ceil(Math.log2(Math.max(256, needWin))));
  const nFftC = 2 * winC;
  const hopC = winC;
  const nBins = (nFftC >> 1) + 1;
  const hw = getHann(winC);
  const freqs = rfftFreqs(nFftC, srC);
  const bmask = cosineBandMask(freqs, fLo, Math.min(fHi, srC * 0.44));
  const bandBins: number[] = [];
  for (let k = 0; k < nBins; k++) if (bmask[k] > 0.5) bandBins.push(k);

  const nFrames = n < winC ? 1 : 1 + Math.floor((n - winC) / hopC);
  const ewFrames = new Float64Array(nFrames).fill(1.0);
  if (externalWeights && externalWeights.length > 1) {
    const spanE = Math.max(n / srC, 1e-6);
    const eLen = externalWeights.length;
    for (let f = 0; f < nFrames; f++) {
      const tc = (f * hopC + 0.5 * winC) / srC;
      const pos = (tc / spanE) * (eLen - 1);
      const i0 = Math.max(0, Math.min(eLen - 2, Math.floor(pos)));
      const fr = Math.max(0, Math.min(1, pos - i0));
      ewFrames[f] = Math.max(0, Math.min(1, externalWeights[i0] * (1 - fr) + externalWeights[i0 + 1] * fr));
    }
  }

  const xrRe = new Float64Array(nFrames * nBins);
  const xrIm = new Float64Array(nFrames * nBins);
  const ytRe = new Float64Array(nFrames * nBins);
  const ytIm = new Float64Array(nFrames * nBins);
  const er = new Float64Array(nFrames);
  const et = new Float64Array(nFrames);
  const frameBuf = new Float64Array(winC);
  const zRe = new Float64Array(nFftC >> 1);
  const zIm = new Float64Array(nFftC >> 1);
  const reRow = new Float64Array(nBins);
  const imRow = new Float64Array(nBins);

  for (let f = 0; f < nFrames; f++) {
    const s = f * hopC;
    const avail = Math.min(winC, Math.max(0, n - s));
    if (avail < winC) frameBuf.fill(0);
    for (let i = 0; i < avail; i++) frameBuf[i] = r[s + i] * hw[i];
    rfftInto(frameBuf, winC, nFftC, zRe, zIm, reRow, imRow);
    const row = f * nBins;
    xrRe.set(reRow, row);
    xrIm.set(imRow, row);
    let px = 1e-18;
    for (let bi = 0; bi < bandBins.length; bi++) {
      const k = bandBins[bi];
      px += reRow[k] * reRow[k] + imRow[k] * imRow[k];
    }
    er[f] = 10 * Math.log10(px);

    if (avail < winC) frameBuf.fill(0);
    for (let i = 0; i < avail; i++) frameBuf[i] = t[s + i] * hw[i];
    rfftInto(frameBuf, winC, nFftC, zRe, zIm, reRow, imRow);
    ytRe.set(reRow, row);
    ytIm.set(imRow, row);
    let py = 1e-18;
    for (let bi = 0; bi < bandBins.length; bi++) {
      const k = bandBins[bi];
      py += reRow[k] * reRow[k] + imRow[k] * imRow[k];
    }
    et[f] = 10 * Math.log10(py);
  }

  let p95R: number;
  let p95T: number;
  if (externalWeights) {
    const erSel: number[] = [];
    const etSel: number[] = [];
    for (let f = 0; f < nFrames; f++) {
      if (ewFrames[f] > 0.25) {
        erSel.push(er[f]);
        etSel.push(et[f]);
      }
    }
    p95R = erSel.length > 0 ? percentile(erSel, 95) : percentile(er, 95);
    p95T = etSel.length > 0 ? percentile(etSel, 95) : percentile(et, 95);
  } else {
    p95R = percentile(er, 95);
    p95T = percentile(et, 95);
  }

  const sxyRe = new Float64Array(nBins);
  const sxyIm = new Float64Array(nBins);
  const sxx = new Float64Array(nBins);
  const syy = new Float64Array(nBins);
  let wSum = 0;
  for (let f = 0; f < nFrames; f++) {
    const wf =
      Math.max(0, Math.min(1, (er[f] - (p95R - 24.0)) / 10.0)) *
      Math.max(0, Math.min(1, (et[f] - (p95T - 24.0)) / 10.0)) *
      ewFrames[f];
    if (wf <= 1e-6) continue;
    const row = f * nBins;
    for (let k = 0; k < nBins; k++) {
      const xr = xrRe[row + k], xi = xrIm[row + k], yr = ytRe[row + k], yi = ytIm[row + k];
      sxyRe[k] += wf * (xr * yr + xi * yi);
      sxyIm[k] += wf * (xr * yi - xi * yr);
      sxx[k] += wf * (xr * xr + xi * xi);
      syy[k] += wf * (yr * yr + yi * yi);
    }
    wSum += wf;
  }
  if (wSum <= 1e-6) {
    let ewSum = 0;
    for (let f = 0; f < nFrames; f++) ewSum += ewFrames[f];
    const useEw = ewSum > 1e-6;
    for (let f = 0; f < nFrames; f++) {
      const wf = useEw ? ewFrames[f] : 1.0;
      const row = f * nBins;
      for (let k = 0; k < nBins; k++) {
        const xr = xrRe[row + k], xi = xrIm[row + k], yr = ytRe[row + k], yi = ytIm[row + k];
        sxyRe[k] += wf * (xr * yr + xi * yi);
        sxyIm[k] += wf * (xr * yi - xi * yr);
        sxx[k] += wf * (xr * xr + xi * xi);
        syy[k] += wf * (yr * yr + yi * yi);
      }
    }
  }

  const bandMags = new Float64Array(bandBins.length);
  for (let bi = 0; bi < bandBins.length; bi++) {
    const k = bandBins[bi];
    bandMags[bi] = Math.sqrt(sxyRe[k] * sxyRe[k] + sxyIm[k] * sxyIm[k]);
  }
  const medMag = (bandBins.length > 0 ? fastMedianScratch(bandMags, bandBins.length) : 0) + 1e-12;
  const gRe = new Float64Array(nBins);
  const gIm = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    const bm = bmask[k];
    if (bm <= 0) continue;
    const mag = Math.sqrt(sxyRe[k] * sxyRe[k] + sxyIm[k] * sxyIm[k]);
    const coh = Math.max(0, Math.min(1, (mag * mag) / (sxx[k] * syy[k] + 1e-18)));
    const gain = (Math.sqrt(coh) * bm) / (mag + 0.15 * medMag + 1e-12);
    gRe[k] = sxyRe[k] * gain;
    gIm[k] = sxyIm[k] * gain;
  }
  const corr = new Float64Array(nFftC);
  irfftInto(gRe, gIm, nFftC, zRe, zIm, corr);

  const kMax = Math.min(winC - 2, Math.max(8, Math.ceil((maxDelayMs * srC) / 1000)));
  const nLags = 2 * kMax + 1;
  const absSub = new Float64Array(nLags);
  let pk = 0;
  let pkI = kMax;
  for (let i = 0; i < kMax; i++) {
    const a = Math.abs(corr[nFftC - kMax + i]);
    absSub[i] = a;
    if (a > pk) { pk = a; pkI = i; }
  }
  for (let i = 0; i <= kMax; i++) {
    const a = Math.abs(corr[i]);
    absSub[kMax + i] = a;
    if (a > pk) { pk = a; pkI = kMax + i; }
  }
  const scratch = absSub.slice();
  const med = fastMedianScratch(scratch, nLags);
  for (let i = 0; i < nLags; i++) scratch[i] = Math.abs(absSub[i] - med);
  const mad = fastMedianScratch(scratch, nLags) + 1e-12;
  return { lagSamples: (pkI - kMax) * dec, psr: (pk - med) / mad };
}

function checkCoherentLock(
  ref: Float64Array,
  tgtTime: Float64Array,
  sr: number,
  fLo: number,
  fHi: number
): boolean {
  const srL = sr > 20000 ? 16000 : sr;
  const r = srL !== sr ? downsampleTo(ref, sr, srL) : ref;
  const t = srL !== sr ? downsampleTo(tgtTime, sr, srL) : tgtTime;
  const n = Math.min(r.length, t.length);
  const win = 1024;
  const nFft = 2 * win;
  const hop = win;
  const nBins = (nFft >> 1) + 1;
  const hw = getHann(win);
  const freqs = rfftFreqs(nFft, srL);
  const bmask = cosineBandMask(freqs, fLo, Math.min(fHi, srL * 0.44));
  const bandBins: number[] = [];
  for (let k = 0; k < nBins; k++) if (bmask[k] > 0.5) bandBins.push(k);

  const nFrames = n < win ? 1 : 1 + Math.floor((n - win) / hop);
  const sxyRe = new Float64Array(nBins);
  const sxyIm = new Float64Array(nBins);
  const sxx = new Float64Array(nBins);
  const syy = new Float64Array(nBins);
  const frameBuf = new Float64Array(win);
  const zRe = new Float64Array(nFft >> 1);
  const zIm = new Float64Array(nFft >> 1);
  const xRe = new Float64Array(nBins);
  const xIm = new Float64Array(nBins);
  const yRe = new Float64Array(nBins);
  const yIm = new Float64Array(nBins);
  let nAct = 0;

  for (let f = 0; f < nFrames; f++) {
    const s = f * hop;
    const avail = Math.min(win, Math.max(0, n - s));
    let ex = 0, ey = 0;
    for (let i = 0; i < avail; i++) {
      const a = r[s + i], b = t[s + i];
      ex += a * a;
      ey += b * b;
    }
    if (ex / win < 1e-12 || ey / win < 1e-12) continue;
    if (avail < win) frameBuf.fill(0);
    for (let i = 0; i < avail; i++) frameBuf[i] = r[s + i] * hw[i];
    rfftInto(frameBuf, win, nFft, zRe, zIm, xRe, xIm);
    if (avail < win) frameBuf.fill(0);
    for (let i = 0; i < avail; i++) frameBuf[i] = t[s + i] * hw[i];
    rfftInto(frameBuf, win, nFft, zRe, zIm, yRe, yIm);
    for (let k = 0; k < nBins; k++) {
      const xr = xRe[k], xi = xIm[k], yr = yRe[k], yi = yIm[k];
      sxyRe[k] += xr * yr + xi * yi;
      sxyIm[k] += xr * yi - xi * yr;
      sxx[k] += xr * xr + xi * xi;
      syy[k] += yr * yr + yi * yi;
    }
    nAct++;
  }
  if (nAct === 0) return false;

  let cohSum = 0;
  let magSum = 0;
  for (let bi = 0; bi < bandBins.length; bi++) {
    const k = bandBins[bi];
    const mag = Math.sqrt(sxyRe[k] * sxyRe[k] + sxyIm[k] * sxyIm[k]);
    magSum += mag;
    cohSum += Math.max(0, Math.min(1, (mag * mag) / (sxx[k] * syy[k] + 1e-18)));
  }
  const meanCoh = bandBins.length > 0 ? cohSum / bandBins.length : 0;
  const meanMag = (bandBins.length > 0 ? magSum / bandBins.length : 0) + 1e-12;
  const gRe = new Float64Array(nBins);
  const gIm = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    const bm = bmask[k];
    if (bm <= 0) continue;
    const mag = Math.sqrt(sxyRe[k] * sxyRe[k] + sxyIm[k] * sxyIm[k]);
    const coh = Math.max(0, Math.min(1, (mag * mag) / (sxx[k] * syy[k] + 1e-18)));
    const gain = (Math.sqrt(coh) * bm) / (mag + 0.15 * meanMag + 1e-12);
    gRe[k] = sxyRe[k] * gain;
    gIm[k] = sxyIm[k] * gain;
  }
  const corr = new Float64Array(nFft);
  irfftInto(gRe, gIm, nFft, zRe, zIm, corr);

  const kMax = Math.min(win - 2, Math.max(16, Math.round(0.025 * srL)));
  const nLags = 2 * kMax + 1;
  const absSub = new Float64Array(nLags);
  for (let i = 0; i < kMax; i++) absSub[i] = Math.abs(corr[nFft - kMax + i]);
  for (let i = 0; i <= kMax; i++) absSub[kMax + i] = Math.abs(corr[i]);
  const scratch = absSub.slice();
  const med = fastMedianScratch(scratch, nLags);
  for (let i = 0; i < nLags; i++) scratch[i] = Math.abs(absSub[i] - med);
  const mad = fastMedianScratch(scratch, nLags) + 1e-12;
  const r0 = Math.min(kMax, Math.max(2, Math.round(0.0025 * srL)));
  let pk0 = 0;
  for (let i = kMax - r0; i <= kMax + r0; i++) if (absSub[i] > pk0) pk0 = absSub[i];
  const psr0 = (pk0 - med) / mad;
  const cohFloor = Math.max(0.08, 1.5 / Math.max(nAct, 1));
  return !(psr0 < 8.5 || meanCoh < 0.04 || (psr0 < 22.0 && meanCoh < cohFloor));
}

function computeGccCostVolume(
  ref: Float64Array,
  tgt: Float64Array,
  sr: number,
  maxDelayMs: number,
  fLo: number,
  fHi: number,
  winMs: number,
  hopMs: number,
  upsampleLag = 2,
  externalWeights?: Float64Array
): GccVolume {
  const nFftBase = 1 << Math.round(Math.log2(Math.max(256, Math.round((winMs * sr) / 1000))));
  const minNfftLag = 1 << Math.ceil(Math.log2(Math.max(256, Math.ceil((2.5 * maxDelayMs * sr) / 1000))));
  const nFft = Math.max(nFftBase, minNfftLag);
  const hop = Math.max(64, Math.round((hopMs * sr) / 1000));
  const hopS = hop / sr;

  const X = stftFrames(ref, nFft, hop);
  const Y = stftFrames(tgt, nFft, hop);
  const nFrames = X.nFrames;
  const nBins = X.nBins;
  const freqs = rfftFreqs(nFft, sr);
  const bmask = cosineBandMask(freqs, fLo, fHi);

  const rawXyRe = new Float64Array(nFrames * nBins);
  const rawXyIm = new Float64Array(nFrames * nBins);
  const rawXx = new Float64Array(nFrames * nBins);
  const rawYy = new Float64Array(nFrames * nBins);
  for (let i = 0; i < rawXx.length; i++) {
    const xr = X.re[i], xi = X.im[i], yr = Y.re[i], yi = Y.im[i];
    rawXyRe[i] = xr * yr + xi * yi;
    rawXyIm[i] = xr * yi - xi * yr;
    rawXx[i] = xr * xr + xi * xi;
    rawYy[i] = yr * yr + yi * yi;
  }

  const SxyRe = smoothWelch3(rawXyRe, nFrames, nBins);
  const SxyIm = smoothWelch3(rawXyIm, nFrames, nBins);
  const Sxx = smoothWelch3(rawXx, nFrames, nBins);
  const Syy = smoothWelch3(rawYy, nFrames, nBins);

  const bandBins: number[] = [];
  for (let k = 0; k < nBins; k++) if (bmask[k] > 0.5) bandBins.push(k);
  const nBand = bandBins.length;

  const nLagFft = nFft * upsampleLag;
  const nLagBins = (nLagFft >> 1) + 1;
  const srLag = sr * upsampleLag;
  const kMax = Math.min((nLagFft >> 1) - 2, Math.max(8, Math.ceil((maxDelayMs * srLag) / 1000)));
  const nLags = 2 * kMax + 1;
  const C = new Float64Array(nFrames * nLags);
  const lagS = new Float64Array(nLags);
  for (let i = 0; i < nLags; i++) lagS[i] = (i - kMax) / srLag;

  const gPadRe = new Float64Array(nLagBins);
  const gPadIm = new Float64Array(nLagBins);
  const zRe = new Float64Array(nLagFft >> 1);
  const zIm = new Float64Array(nLagFft >> 1);
  const corrRow = new Float64Array(nLagFft);
  const bandMags = new Float64Array(nBand);

  const eRefDb = new Float64Array(nFrames);
  const eTgtDb = new Float64Array(nFrames);

  for (let f = 0; f < nFrames; f++) {
    const row = f * nBins;
    let ex = 1e-18;
    let ey = 1e-18;
    for (let bi = 0; bi < nBand; bi++) {
      const k = bandBins[bi];
      const idx = row + k;
      const rr = SxyRe[idx], ii = SxyIm[idx];
      bandMags[bi] = Math.sqrt(rr * rr + ii * ii);
      ex += Sxx[idx];
      ey += Syy[idx];
    }
    eRefDb[f] = 10 * Math.log10(ex);
    eTgtDb[f] = 10 * Math.log10(ey);

    const medMag = (nBand > 0 ? fastMedianScratch(bandMags, nBand) : 0) + 1e-12;
    gPadRe.fill(0);
    gPadIm.fill(0);
    for (let k = 0; k < nBins; k++) {
      const bm = bmask[k];
      if (bm <= 0) continue;
      const idx = row + k;
      const srRe = SxyRe[idx];
      const srIm = SxyIm[idx];
      const mag = Math.sqrt(srRe * srRe + srIm * srIm);
      const coh = Math.max(0, Math.min(1, (mag * mag) / (Sxx[idx] * Syy[idx] + 1e-18)));
      const gain = (Math.sqrt(coh) * bm) / (mag + 0.15 * medMag + 1e-12);
      gPadRe[k] = srRe * gain;
      gPadIm[k] = srIm * gain;
    }
    irfftInto(gPadRe, gPadIm, nLagFft, zRe, zIm, corrRow);
    const cRow = f * nLags;
    for (let i = 0; i < kMax; i++) C[cRow + i] = corrRow[nLagFft - kMax + i] * upsampleLag;
    for (let i = 0; i <= kMax; i++) C[cRow + kMax + i] = corrRow[i] * upsampleLag;
  }

  const timesS = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) timesS[f] = (f * hop + 0.5 * nFft) / sr;

  let ewVec: Float64Array | null = null;
  if (externalWeights) {
    if (externalWeights.length === nFrames) {
      ewVec = new Float64Array(nFrames);
      for (let f = 0; f < nFrames; f++) ewVec[f] = Math.max(0, Math.min(1, externalWeights[f]));
    } else if (externalWeights.length > 1) {
      ewVec = new Float64Array(nFrames);
      const t0w = timesS[0];
      const spanW = Math.max(timesS[nFrames - 1] - t0w, 1e-18);
      for (let f = 0; f < nFrames; f++) {
        const pos = ((timesS[f] - t0w) / spanW) * (externalWeights.length - 1);
        const i0 = Math.max(0, Math.min(externalWeights.length - 2, Math.floor(pos)));
        const fr = Math.max(0, Math.min(1, pos - i0));
        ewVec[f] = Math.max(0, Math.min(1, externalWeights[i0] * (1 - fr) + externalWeights[i0 + 1] * fr));
      }
    }
  }

  const w = new Float64Array(nFrames);
  if (ewVec) {
    const rSel: number[] = [];
    const tSel: number[] = [];
    for (let f = 0; f < nFrames; f++) {
      if (ewVec[f] > 0.25) {
        rSel.push(eRefDb[f]);
        tSel.push(eTgtDb[f]);
      }
    }
    const p95Ref = rSel.length > 0 ? percentile(rSel, 95) : percentile(eRefDb, 95);
    const p95Tgt = tSel.length > 0 ? percentile(tSel, 95) : percentile(eTgtDb, 95);
    for (let f = 0; f < nFrames; f++) {
      const actRef = Math.max(0, Math.min(1, (eRefDb[f] - (p95Ref - 24.0)) / 10.0));
      const actTgt = Math.max(0, Math.min(1, (eTgtDb[f] - (p95Tgt - 24.0)) / 10.0));
      w[f] = actRef * actTgt * ewVec[f];
    }
  } else {
    const p95Ref = percentile(eRefDb, 95);
    const p95Tgt = percentile(eTgtDb, 95);
    const ratioDb = new Float64Array(nFrames);
    const strongRatios: number[] = [];
    for (let f = 0; f < nFrames; f++) {
      ratioDb[f] = eRefDb[f] - eTgtDb[f];
      if (eRefDb[f] >= p95Ref - 14.0 && eTgtDb[f] >= p95Tgt - 18.0) strongRatios.push(ratioDb[f]);
    }
    const medRatio = strongRatios.length > 0 ? median(strongRatios) : median(ratioDb);
    for (let f = 0; f < nFrames; f++) {
      const actRef = Math.max(0, Math.min(1, (eRefDb[f] - (p95Ref - 24.0)) / 10.0));
      const actTgt = Math.max(0, Math.min(1, (eTgtDb[f] - (p95Tgt - 24.0)) / 10.0));
      const wDom = Math.max(0, Math.min(1, (ratioDb[f] - (medRatio - 12.0)) / 6.0));
      w[f] = actRef * actTgt * wDom;
    }
  }

  const invLags = 1 / nLags;
  for (let f = 0; f < nFrames; f++) {
    const cRow = f * nLags;
    let pk = 0;
    let sumA = 0;
    for (let i = 0; i < nLags; i++) {
      const a = Math.abs(C[cRow + i]);
      if (a > pk) pk = a;
      sumA += a;
    }
    const mu = sumA * invLags;
    let sumSq = 0;
    for (let i = 0; i < nLags; i++) {
      const d = Math.abs(C[cRow + i]) - mu;
      sumSq += d * d;
    }
    const sd = Math.sqrt(sumSq * invLags) + 1e-12;
    const psr = (pk - mu) / sd;
    const wPsr = Math.max(0, Math.min(1, (psr - 2.2) / 5.5));
    w[f] *= wPsr;
  }

  return { C, nFrames, nLags, lagS, w, timesS, hopS };
}

/** Exact pentadiagonal symmetric positive-definite Cholesky (L D L^T, bandwidth 2) for Whittaker spline. */
function solveWhittakerSpline(obs: Float64Array, weights: Float64Array, lam2: number, lam1 = 0.05): Float64Array {
  const n = obs.length;
  if (n < 4) return obs.slice();

  const d0 = new Float64Array(n);
  const d1 = new Float64Array(n);
  const d2 = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const c1 = i === 0 || i === n - 1 ? 1.0 : 2.0;
    const c2 = i === 0 || i === n - 1 ? 1.0 : i === 1 || i === n - 2 ? 5.0 : 6.0;
    d0[i] = weights[i] + 1e-9 + lam1 * c1 + lam2 * c2;
  }
  for (let i = 0; i < n - 1; i++) {
    const c2 = i === 0 || i === n - 2 ? -2.0 : -4.0;
    d1[i] = -lam1 + lam2 * c2;
  }
  for (let i = 0; i < n - 2; i++) d2[i] = lam2;

  // Banded LDL^T factorization (bandwidth 2)
  const D = new Float64Array(n);
  const L1 = new Float64Array(n); // L[i+1, i]
  const L2 = new Float64Array(n); // L[i+2, i]
  for (let i = 0; i < n; i++) {
    let diag = d0[i];
    if (i >= 1) diag -= L1[i - 1] * L1[i - 1] * D[i - 1];
    if (i >= 2) diag -= L2[i - 2] * L2[i - 2] * D[i - 2];
    D[i] = diag;
    if (i + 1 < n) {
      let s1 = d1[i];
      if (i >= 1) s1 -= L2[i - 1] * L1[i - 1] * D[i - 1];
      L1[i] = s1 / diag;
    }
    if (i + 2 < n) {
      L2[i] = d2[i] / diag;
    }
  }

  // Forward solve L * y = w * obs
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = weights[i] * obs[i];
    if (i >= 1) s -= L1[i - 1] * y[i - 1];
    if (i >= 2) s -= L2[i - 2] * y[i - 2];
    y[i] = s;
  }
  // Backward solve L^T * x = D^-1 * y
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i] / D[i];
    if (i + 1 < n) s -= L1[i] * x[i + 1];
    if (i + 2 < n) s -= L2[i] * x[i + 2];
    x[i] = s;
  }
  return x;
}

function viterbiDelayTrack(
  vol: GccVolume,
  maxVelMsS: number,
  lamVel = 0.22,
  vRefMsS = 10.0
): { tauObs: Float64Array; polarity: number; wObs: Float64Array } {
  const { C, nFrames, nLags, lagS, w, hopS } = vol;
  const dtLagMs = (lagS[1] - lagS[0]) * 1000;
  const rStep = Math.max(3, Math.min(nLags >> 2, Math.ceil((maxVelMsS * 1.8 * hopS) / Math.max(dtLagMs, 1e-6))));

  const frameScale = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    let mx = 0;
    const row = f * nLags;
    for (let k = 0; k < nLags; k++) {
      const a = Math.abs(C[row + k]);
      if (a > mx) mx = a;
    }
    frameScale[f] = mx + 1e-12;
  }

  // Stage 1: Exact 4x max-pooled coarse Viterbi (both polarities)
  const pool = nLags >= 64 ? 4 : 2;
  const nC = Math.floor((nLags + pool - 1) / pool);
  const scPosC = new Float64Array(nFrames * nC);
  const scNegC = new Float64Array(nFrames * nC);
  for (let f = 0; f < nFrames; f++) {
    const row = f * nLags;
    const cRow = f * nC;
    const sc = w[f] / frameScale[f];
    for (let j = 0; j < nC; j++) {
      const k0 = j * pool;
      const k1 = Math.min(nLags, k0 + pool);
      let mp = -1e18;
      let mn = -1e18;
      for (let k = k0; k < k1; k++) {
        const v = C[row + k];
        if (v > mp) mp = v;
        if (-v > mn) mn = -v;
      }
      scPosC[cRow + j] = mp * sc;
      scNegC[cRow + j] = mn * sc;
    }
  }

  const dtCMs = dtLagMs * pool;
  const rC = Math.max(2, Math.min(nC >> 2, Math.ceil((maxVelMsS * 1.8 * hopS) / Math.max(dtCMs, 1e-6))));
  const nShC = 2 * rC + 1;
  const penC = new Float64Array(nShC);
  for (let m = 0; m < nShC; m++) {
    const dk = m - rC;
    const vel = (dk * dtCMs) / Math.max(hopS, 1e-6);
    penC[m] = lamVel * (vel / vRefMsS) * (vel / vRefMsS);
  }

  const runCoarse = (scArr: Float64Array): { endK: number; total: number; bp: Int16Array } => {
    const dpPrev = new Float64Array(nC);
    const dpCur = new Float64Array(nC);
    const bp = new Int16Array(nFrames * nC);
    for (let k = 0; k < nC; k++) dpPrev[k] = scArr[k];
    for (let t = 1; t < nFrames; t++) {
      const row = t * nC;
      for (let k = 0; k < nC; k++) {
        const dkLo = Math.max(-rC, k - (nC - 1));
        const dkHi = Math.min(rC, k);
        let bestV = -1e18;
        let bestDk = 0;
        for (let dk = dkLo; dk <= dkHi; dk++) {
          const cand = dpPrev[k - dk] - penC[dk + rC];
          if (cand > bestV) {
            bestV = cand;
            bestDk = dk;
          }
        }
        dpCur[k] = scArr[row + k] + bestV;
        bp[row + k] = bestDk;
      }
      dpPrev.set(dpCur);
    }
    let endK = 0;
    let total = dpPrev[0];
    for (let k = 1; k < nC; k++) {
      if (dpPrev[k] > total) {
        total = dpPrev[k];
        endK = k;
      }
    }
    return { endK, total, bp };
  };

  const resPos = runCoarse(scPosC);
  const resNeg = runCoarse(scNegC);

  const refineList: Array<{ pol: number; endK: number; bp: Int16Array }> =
    resPos.total >= resNeg.total
      ? [{ pol: 1, endK: resPos.endK, bp: resPos.bp }]
      : [{ pol: -1, endK: resNeg.endK, bp: resNeg.bp }];
  if (Math.abs(resPos.total - resNeg.total) <= 0.12 * Math.max(Math.abs(resPos.total), Math.abs(resNeg.total), 1e-6)) {
    refineList.length = 0;
    refineList.push({ pol: 1, endK: resPos.endK, bp: resPos.bp }, { pol: -1, endK: resNeg.endK, bp: resNeg.bp });
  }

  // Stage 2: Exact full-resolution up=2 corridor Viterbi (+-6 bins around coarse path * pool + pool//2)
  const halfW = 6;
  const kWin = 2 * halfW + 1;
  const penF = new Float64Array(2 * rStep + 1);
  for (let m = 0; m < 2 * rStep + 1; m++) {
    const dk = m - rStep;
    const vel = (dk * dtLagMs) / Math.max(hopS, 1e-6);
    penF[m] = lamVel * (vel / vRefMsS) * (vel / vRefMsS);
  }

  let bestPol = 1;
  let bestTotal = -1e18;
  const bestPath = new Int32Array(nFrames);
  const coarsePath = new Int32Array(nFrames);
  const centers = new Int32Array(nFrames);
  const dpFPrev = new Float64Array(kWin);
  const dpFCur = new Float64Array(kWin);
  const bpF = new Int16Array(nFrames * kWin);

  for (const item of refineList) {
    let kc = item.endK;
    for (let t = nFrames - 1; t >= 0; t--) {
      coarsePath[t] = kc;
      const sh = item.bp[t * nC + kc];
      kc = Math.max(0, Math.min(nC - 1, kc - sh));
    }
    const halfPool = pool >> 1;
    for (let t = 0; t < nFrames; t++) {
      centers[t] = Math.max(0, Math.min(nLags - 1, coarsePath[t] * pool + halfPool));
    }

    const sc0 = (item.pol * w[0]) / frameScale[0];
    const c0 = centers[0];
    for (let q = 0; q < kWin; q++) {
      const idx = c0 + q - halfW;
      dpFPrev[q] = idx >= 0 && idx < nLags ? C[idx] * sc0 : -1e18;
    }

    for (let t = 1; t < nFrames; t++) {
      const row = t * nLags;
      const bpRow = t * kWin;
      const sc = (item.pol * w[t]) / frameScale[t];
      const ct = centers[t];
      const cp = centers[t - 1];
      for (let q = 0; q < kWin; q++) {
        const curIdx = ct + q - halfW;
        const obs = curIdx >= 0 && curIdx < nLags ? C[row + curIdx] * sc : -1e18;
        let bestV = -1e18;
        let bestP = 0;
        for (let p = 0; p < kWin; p++) {
          const prevIdx = cp + p - halfW;
          const dk = curIdx - prevIdx;
          const cand = dk >= -rStep && dk <= rStep ? dpFPrev[p] - penF[dk + rStep] : -1e18;
          if (cand > bestV) {
            bestV = cand;
            bestP = p;
          }
        }
        dpFCur[q] = obs + bestV;
        bpF[bpRow + q] = bestP;
      }
      dpFPrev.set(dpFCur);
    }

    let qCur = 0;
    let totF = dpFPrev[0];
    for (let q = 1; q < kWin; q++) {
      if (dpFPrev[q] > totF) {
        totF = dpFPrev[q];
        qCur = q;
      }
    }
    if (totF > bestTotal) {
      bestTotal = totF;
      bestPol = item.pol;
      for (let t = nFrames - 1; t >= 0; t--) {
        const idx = centers[t] + qCur - halfW;
        bestPath[t] = Math.max(0, Math.min(nLags - 1, idx));
        qCur = bpF[t * kWin + qCur];
      }
    }
  }

  const tauObs = new Float64Array(nFrames);
  const wObs = new Float64Array(nFrames);
  const dtLagS = lagS[1] - lagS[0];
  for (let t = 0; t < nFrames; t++) {
    const k = bestPath[t];
    const row = t * nLags;
    const val = bestPol * C[row + k];
    let frac = 0;
    if (k > 0 && k < nLags - 1) {
      const cm = bestPol * C[row + k - 1];
      const cp = bestPol * C[row + k + 1];
      const denom = cm - 2 * val + cp;
      if (denom < -1e-12) frac = Math.max(-0.5, Math.min(0.5, (0.5 * (cm - cp)) / denom));
    }
    tauObs[t] = lagS[k] + frac * dtLagS;
    const nv = Math.max(0, val / frameScale[t]);
    wObs[t] = w[t] * nv * nv;
  }
  return { tauObs, polarity: bestPol, wObs };
}

function getLogKnotPlan(kLim: number, df: number, relBw = 0.14, minHz = 45.0): LogKnotPlan {
  const key = `${kLim}_${df.toFixed(8)}_${relBw}_${minHz}`;
  let plan = LOG_KNOT_CACHE.get(key);
  if (plan) return plan;

  const nK = 36;
  const fStart = Math.max(30.0, df);
  const fTop = Math.max(200.0, (kLim - 1) * df);
  const knotsHz = new Float64Array(nK);
  const logStart = Math.log(fStart);
  const logSpan = Math.log(fTop) - logStart;
  for (let m = 0; m < nK; m++) {
    knotsHz[m] = m === 0 ? fStart : m === nK - 1 ? fTop : Math.exp(logStart + (m / (nK - 1)) * logSpan);
  }

  const kLo = new Int32Array(nK);
  const kLen = new Int32Array(nK);
  const kWeights: Float64Array[] = new Array(nK);
  const safeDf = Math.max(df, 1e-12);
  for (let m = 0; m < nK; m++) {
    const fk = knotsHz[m];
    const kb = fk / safeDf;
    const sigB = Math.max(1.0, Math.max(minHz, relBw * fk) / safeDf);
    const inv2Sig2 = -0.5 / (sigB * sigB);
    const rad = Math.min(kLim - 1, Math.ceil(2.3 * sigB));
    const kbInt = pyRound(kb);
    const lo = Math.max(0, kbInt - rad);
    const hi = Math.min(kLim, kbInt + rad + 1);
    const wLen = hi - lo;
    const gw = new Float64Array(wLen);
    let wSum = 1e-18;
    for (let j = lo; j < hi; j++) {
      const d = j - kb;
      const g = Math.exp(d * d * inv2Sig2);
      gw[j - lo] = g;
      wSum += g;
    }
    const invW = 1.0 / wSum;
    for (let j = 0; j < wLen; j++) gw[j] *= invW;
    kLo[m] = lo;
    kLen[m] = wLen;
    kWeights[m] = gw;
  }

  const logKnots = new Float64Array(nK);
  for (let m = 0; m < nK; m++) logKnots[m] = Math.log2(knotsHz[m]);
  const jIdx = new Int32Array(kLim);
  const tW = new Float64Array(kLim);
  const omT = new Float64Array(kLim);
  for (let k = 0; k < kLim; k++) {
    const lf = Math.log2(Math.max(k * df, knotsHz[0]));
    if (lf <= logKnots[0]) {
      jIdx[k] = 0;
      tW[k] = 0;
      omT[k] = 1;
    } else if (lf >= logKnots[nK - 1]) {
      jIdx[k] = nK - 2;
      tW[k] = 1;
      omT[k] = 0;
    } else {
      let lo = 0;
      let hi = nK - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (logKnots[mid] < lf) lo = mid + 1;
        else hi = mid;
      }
      const j = Math.max(0, Math.min(nK - 2, lo - 1));
      const t = Math.max(0, Math.min(1, (lf - logKnots[j]) / Math.max(logKnots[j + 1] - logKnots[j], 1e-12)));
      jIdx[k] = j;
      tW[k] = t;
      omT[k] = 1 - t;
    }
  }
  plan = { nK, kLim, kLo, kLen, kWeights, jIdx, tW, omT };
  LOG_KNOT_CACHE.set(key, plan);
  return plan;
}

function smoothComplexLogFreq(
  zRe: Float64Array,
  zIm: Float64Array,
  freqs: Float64Array,
  relBw = 0.14,
  minHz = 40.0,
  kMax?: number
) {
  const nBins = freqs.length;
  const kLim = kMax === undefined ? nBins : Math.min(nBins, kMax + 1);
  if (kLim <= 2) return { re: zRe.slice(), im: zIm.slice() };
  const df = nBins > 1 ? freqs[1] - freqs[0] : 1.0;
  const plan = getLogKnotPlan(kLim, df, relBw, minHz);
  const kr = new Float64Array(plan.nK);
  const ki = new Float64Array(plan.nK);
  for (let m = 0; m < plan.nK; m++) {
    const lo = plan.kLo[m];
    const wLen = plan.kLen[m];
    const gw = plan.kWeights[m];
    let ar = 0;
    let ai = 0;
    for (let j = 0; j < wLen; j++) {
      const w = gw[j];
      ar += zRe[lo + j] * w;
      ai += zIm[lo + j] * w;
    }
    kr[m] = ar;
    ki[m] = ai;
  }
  const outRe = new Float64Array(nBins).fill(1.0);
  const outIm = new Float64Array(nBins);
  for (let k = 0; k < kLim; k++) {
    const j = plan.jIdx[k];
    const omt = plan.omT[k];
    const tw = plan.tW[k];
    outRe[k] = omt * kr[j] + tw * kr[j + 1];
    outIm[k] = omt * ki[j] + tw * ki[j + 1];
  }
  return { re: outRe, im: outIm };
}

function allpassFirFromUnitSpectrum(hRe: Float64Array, hIm: Float64Array, nFft: number, nTaps: number): Float64Array {
  const hFull = irfft(hRe, hIm, nFft);
  const mid = nFft >> 1;
  const half = nTaps >> 1;
  const win = tukeyWindow(nTaps, 0.25);
  const fir = new Float64Array(nTaps);
  let e = 1e-18;
  for (let i = 0; i < nTaps; i++) {
    const shiftedIdx = mid - half + i;
    const origIdx = shiftedIdx < mid ? shiftedIdx + mid : shiftedIdx - mid;
    const v = hFull[origIdx] * win[i];
    fir[i] = v;
    e += v * v;
  }
  const invNorm = 1 / Math.sqrt(e);
  for (let i = 0; i < nTaps; i++) fir[i] *= invNorm;
  return fir;
}

function tukeyWindow(n: number, alpha = 0.25): Float64Array {
  const w = new Float64Array(n);
  if (n <= 1) {
    if (n === 1) w[0] = 1;
    return w;
  }
  const edge = (alpha * (n - 1)) / 2;
  for (let i = 0; i < n; i++) {
    if (i < edge) w[i] = 0.5 * (1 - Math.cos((Math.PI * i) / edge));
    else if (i > n - 1 - edge) w[i] = 0.5 * (1 - Math.cos((Math.PI * (n - 1 - i)) / edge));
    else w[i] = 1.0;
  }
  return w;
}

export function estimateAllpassPhaseFir(
  ref: Float64Array,
  tgtTimeAligned: Float64Array,
  sr: number,
  fLo = 55.0,
  fHi = 7500.0,
  strength = 1.0
): { fir: Float64Array; freqs: Float64Array; phaseCorrDeg: Float64Array; coherence: Float64Array } {
  const nFft = sr <= 24000 ? 2048 : 4096;
  const hop = nFft >> 1;
  const X = stftFrames(ref, nFft, hop);
  const Y = stftFrames(tgtTimeAligned, nFft, hop);
  const nFrames = X.nFrames;
  const nBins = X.nBins;
  const freqs = rfftFreqs(nFft, sr);

  const exDb = new Float64Array(nFrames);
  const eyDb = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    const row = f * nBins;
    let px = 1e-18;
    let py = 1e-18;
    for (let k = 0; k < nBins; k++) {
      const idx = row + k;
      px += X.re[idx] * X.re[idx] + X.im[idx] * X.im[idx];
      py += Y.re[idx] * Y.re[idx] + Y.im[idx] * Y.im[idx];
    }
    exDb[f] = 10 * Math.log10(px);
    eyDb[f] = 10 * Math.log10(py);
  }
  const thX = percentile(exDb, 95) - 24.0;
  const thY = percentile(eyDb, 95) - 24.0;
  const actFrames: number[] = [];
  for (let f = 0; f < nFrames; f++) if (exDb[f] >= thX && eyDb[f] >= thY) actFrames.push(f);
  if (actFrames.length < 3) {
    actFrames.length = 0;
    for (let f = 0; f < nFrames; f++) actFrames.push(f);
  }

  const invA = 1 / actFrames.length;
  const sxyRe = new Float64Array(nBins);
  const sxyIm = new Float64Array(nBins);
  const sxx = new Float64Array(nBins);
  const syy = new Float64Array(nBins);
  for (let ai = 0; ai < actFrames.length; ai++) {
    const row = actFrames[ai] * nBins;
    for (let k = 0; k < nBins; k++) {
      const idx = row + k;
      const xr = X.re[idx], xi = X.im[idx], yr = Y.re[idx], yi = Y.im[idx];
      sxyRe[k] += xr * yr + xi * yi;
      sxyIm[k] += xr * yi - xi * yr;
      sxx[k] += xr * xr + xi * xi;
      syy[k] += yr * yr + yi * yi;
    }
  }
  for (let k = 0; k < nBins; k++) {
    sxyRe[k] *= invA;
    sxyIm[k] *= invA;
    sxx[k] *= invA;
    syy[k] *= invA;
  }

  const bmask = cosineBandMask(freqs, fLo, Math.min(fHi, sr * 0.44));
  let lastNz = -1;
  for (let k = 0; k < nBins; k++) if (bmask[k] > 1e-6) lastNz = k;
  const kMax = Math.min(nBins - 1, lastNz >= 0 ? lastNz + 2 : nBins - 1);
  const str = Math.max(0, Math.min(1, strength));
  const coh = new Float64Array(nBins);
  const zRe = new Float64Array(nBins);
  const zIm = new Float64Array(nBins);

  for (let k = 0; k < nBins; k++) {
    const mag = Math.sqrt(sxyRe[k] * sxyRe[k] + sxyIm[k] * sxyIm[k]);
    const c = Math.max(0, Math.min(1, (mag * mag) / (sxx[k] * syy[k] + 1e-18)));
    coh[k] = c;
    const wc = Math.pow(Math.max(0, Math.min(1, (c - 0.12) / 0.35)), 1.2) * bmask[k] * str;
    const uRe = sxyRe[k] / (mag + 1e-18);
    const uIm = -sxyIm[k] / (mag + 1e-18);
    zRe[k] = wc * uRe + (1 - wc);
    zIm[k] = wc * uIm;
  }

  const sm = smoothComplexLogFreq(zRe, zIm, freqs, 0.14, 40.0, kMax);
  const hRe = new Float64Array(nBins);
  const hIm = new Float64Array(nBins);
  const phaseCorrDeg = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    const sr_ = sm.re[k], si_ = sm.im[k];
    const m = Math.max(Math.sqrt(sr_ * sr_ + si_ * si_), 1e-12);
    hRe[k] = sr_ / m;
    hIm[k] = si_ / m;
  }
  hRe[0] = 1;
  hIm[0] = 0;
  hRe[nBins - 1] = 1;
  hIm[nBins - 1] = 0;
  for (let k = 0; k < nBins; k++) phaseCorrDeg[k] = (Math.atan2(hIm[k], hRe[k]) * 180) / Math.PI;

  const nTaps = sr <= 24000 ? 1025 : 2049;
  const fir = allpassFirFromUnitSpectrum(hRe, hIm, nFft, nTaps);
  return { fir, freqs, phaseCorrDeg, coherence: coh };
}

function pyRound(x: number): number {
  const fl = Math.floor(x);
  const frac = x - fl;
  if (Math.abs(frac - 0.5) < 1e-12) return fl % 2 === 0 ? fl : fl + 1;
  return Math.round(x);
}

function expZeroPhaseSmoothInPlace(arr: Float64Array, nFrames: number, cols: number, tauFrames: number): Float64Array {
  if (nFrames <= 1 || tauFrames <= 0.25) return arr;
  const a = Math.exp(-1.0 / tauFrames);
  const b = 1.0 - a;
  for (let t = 1; t < nFrames; t++) {
    const row = t * cols;
    const prev = row - cols;
    for (let k = 0; k < cols; k++) arr[row + k] = a * arr[prev + k] + b * arr[row + k];
  }
  for (let t = nFrames - 2; t >= 0; t--) {
    const row = t * cols;
    const next = row + cols;
    for (let k = 0; k < cols; k++) arr[row + k] = a * arr[next + k] + b * arr[row + k];
  }
  return arr;
}

function logFreqSmoothMatrixBanded(
  zRe: Float64Array,
  zIm: Float64Array,
  nFrames: number,
  nBins: number,
  freqs: Float64Array,
  kMax: number,
  relBw = 0.14,
  minHz = 45.0
): { re: Float64Array; im: Float64Array } {
  const outR = new Float64Array(nFrames * nBins).fill(1.0);
  const outI = new Float64Array(nFrames * nBins);
  const kLim = Math.min(nBins, kMax + 1);
  if (kLim <= 2) return { re: outR, im: outI };

  const df = nBins > 1 ? freqs[1] - freqs[0] : 1.0;
  const plan = getLogKnotPlan(kLim, df, relBw, minHz);
  const { nK, kLo, kLen, kWeights, jIdx, tW, omT } = plan;
  const kr = new Float64Array(nK);
  const ki = new Float64Array(nK);

  // Stream frame-by-frame inside L1 cache (zero (nFrames * nK) intermediate buffer!)
  for (let f = 0; f < nFrames; f++) {
    const zRow = f * nBins;
    for (let m = 0; m < nK; m++) {
      const row = zRow + kLo[m];
      const wLen = kLen[m];
      const gw = kWeights[m];
      let ar = 0;
      let ai = 0;
      for (let j = 0; j < wLen; j++) {
        const w = gw[j];
        ar += zRe[row + j] * w;
        ai += zIm[row + j] * w;
      }
      kr[m] = ar;
      ki[m] = ai;
    }
    for (let k = 0; k < kLim; k++) {
      const j = jIdx[k];
      const omt = omT[k];
      const tw = tW[k];
      outR[zRow + k] = omt * kr[j] + tw * kr[j + 1];
      outI[zRow + k] = omt * ki[j] + tw * ki[j + 1];
    }
  }
  return { re: outR, im: outI };
}

export function applyDynamicAllpassPhase(
  refIn: Float64Array | Float32Array,
  tgtTimeAlignedIn: Float64Array | Float32Array,
  sr: number,
  fLo = 55.0,
  fHi = 7500.0,
  strength = 1.0,
  sigmaS = 0.28
): {
  aligned: Float64Array;
  fir: Float64Array;
  freqs: Float64Array;
  phaseCorrDeg: Float64Array;
  coherence: Float64Array;
  driftDeg: number;
} {
  const n = Math.min(refIn.length, tgtTimeAlignedIn.length);
  const r = sanitizeAudio(refIn).subarray(0, n);
  const y = sanitizeAudio(tgtTimeAlignedIn).subarray(0, n);

  const nFftFir = sr <= 24000 ? 2048 : 4096;
  const nTaps = sr <= 24000 ? 1025 : 2049;
  const freqsGlob = rfftFreqs(nFftFir, sr);
  if (strength <= 1e-4 || n < Math.floor(0.15 * sr)) {
    const idFir = new Float64Array(nTaps);
    idFir[nTaps >> 1] = 1.0;
    return {
      aligned: y.slice(),
      fir: idFir,
      freqs: freqsGlob,
      phaseCorrDeg: new Float64Array(freqsGlob.length),
      coherence: new Float64Array(freqsGlob.length),
      driftDeg: 0.0,
    };
  }

  const nFft = sr <= 24000 ? 1024 : 2048;
  const hop = nFft >> 1;
  const win = getSqrtHann(nFft);
  const freqs = rfftFreqs(nFft, sr);
  const nBins = freqs.length;

  const padLen = n + 2 * nFft;
  const rp = new Float64Array(padLen);
  const yp = new Float64Array(padLen);
  rp.set(r, nFft);
  yp.set(y, nFft);

  const nFrames = 1 + Math.floor((padLen - nFft) / hop);
  const m = nFft >> 1;
  const zRe = new Float64Array(m);
  const zIm = new Float64Array(m);
  const reRow = new Float64Array(nBins);
  const imRow = new Float64Array(nBins);

  const fHiCl = Math.min(fHi, sr * 0.44);
  const bmask = cosineBandMask(freqs, fLo, fHiCl);
  let lastNz = -1;
  for (let k = 0; k < nBins; k++) if (bmask[k] > 1e-6) lastNz = k;
  const kMax = Math.min(nBins - 1, lastNz >= 0 ? lastNz + 2 : nBins - 1);
  const kLim = kMax + 1;

  const XbRe = new Float64Array(nFrames * kLim);
  const XbIm = new Float64Array(nFrames * kLim);
  const YRe = new Float64Array(nFrames * nBins);
  const YIm = new Float64Array(nFrames * nBins);
  const exDb = new Float64Array(nFrames);
  const eyDb = new Float64Array(nFrames);

  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    rfftWindowedInto(rp, start, win, nFft, zRe, zIm, reRow, imRow, 0);
    let px = 1e-18;
    for (let k = 0; k < nBins; k++) px += reRow[k] * reRow[k] + imRow[k] * imRow[k];
    exDb[f] = 10 * Math.log10(px);
    const xbRow = f * kLim;
    for (let k = 0; k < kLim; k++) {
      XbRe[xbRow + k] = reRow[k];
      XbIm[xbRow + k] = imRow[k];
    }

    const yRow = f * nBins;
    rfftWindowedInto(yp, start, win, nFft, zRe, zIm, YRe, YIm, yRow);
    let py = 1e-18;
    for (let k = 0; k < nBins; k++) {
      const yr = YRe[yRow + k];
      const yi = YIm[yRow + k];
      py += yr * yr + yi * yi;
    }
    eyDb[f] = 10 * Math.log10(py);
  }

  const p95X = percentile(exDb, 95);
  const p95Y = percentile(eyDb, 95);
  const actW = new Float64Array(nFrames);
  let wSum = 0;
  for (let f = 0; f < nFrames; f++) {
    const ax = Math.max(0, Math.min(1, (exDb[f] - (p95X - 24.0)) / 8.0));
    const ay = Math.max(0, Math.min(1, (eyDb[f] - (p95Y - 24.0)) / 8.0));
    const aw = ax * ay;
    actW[f] = aw;
    wSum += aw;
  }
  if (wSum < 2.0) {
    actW.fill(1.0);
    wSum = nFrames;
  }
  const invWSum = 1.0 / Math.max(wSum, 1e-12);

  const SxyInstRe = new Float64Array(nFrames * kLim);
  const SxyInstIm = new Float64Array(nFrames * kLim);
  const SxxInst = new Float64Array(nFrames * kLim);
  const SyyInst = new Float64Array(nFrames * kLim);
  const SxyGRe = new Float64Array(kLim);
  const SxyGIm = new Float64Array(kLim);
  const SxxG = new Float64Array(kLim);
  const SyyG = new Float64Array(kLim);

  for (let f = 0; f < nFrames; f++) {
    const aw = actW[f];
    const xbRow = f * kLim;
    const yRow = f * nBins;
    for (let k = 0; k < kLim; k++) {
      const xr = XbRe[xbRow + k];
      const xi = XbIm[xbRow + k];
      const yr = YRe[yRow + k];
      const yi = YIm[yRow + k];
      const rxy = (xr * yr + xi * yi) * aw;
      const ixy = (xr * yi - xi * yr) * aw;
      const pxx = (xr * xr + xi * xi) * aw;
      const pyy = (yr * yr + yi * yi) * aw;
      SxyInstRe[xbRow + k] = rxy;
      SxyInstIm[xbRow + k] = ixy;
      SxxInst[xbRow + k] = pxx;
      SyyInst[xbRow + k] = pyy;
      SxyGRe[k] += rxy;
      SxyGIm[k] += ixy;
      SxxG[k] += pxx;
      SyyG[k] += pyy;
    }
  }

  const strCl = Math.max(0, Math.min(1, strength));
  const zgRe = new Float64Array(kLim);
  const zgIm = new Float64Array(kLim);
  const cohG = new Float64Array(nBins);
  for (let k = 0; k < kLim; k++) {
    const srRe = SxyGRe[k] * invWSum;
    const srIm = SxyGIm[k] * invWSum;
    const sxx = SxxG[k] * invWSum;
    const syy = SyyG[k] * invWSum;
    const mag = Math.sqrt(srRe * srRe + srIm * srIm);
    const coh = Math.max(0, Math.min(1, (mag * mag) / (sxx * syy + 1e-18)));
    cohG[k] = coh;
    const wg = Math.pow(Math.max(0, Math.min(1, (coh - 0.12) / 0.35)), 1.2) * bmask[k] * strCl;
    const invM = 1.0 / (mag + 1e-18);
    zgRe[k] = wg * (srRe * invM) + (1.0 - wg);
    zgIm[k] = wg * (-srIm * invM);
  }
  const smG = smoothComplexLogFreq(zgRe, zgIm, freqs.subarray(0, kLim), 0.14, 45.0);
  const hGlobRe = new Float64Array(kLim);
  const hGlobIm = new Float64Array(kLim);
  for (let k = 0; k < kLim; k++) {
    const sr_ = smG.re[k], si_ = smG.im[k];
    const mg = Math.max(Math.sqrt(sr_ * sr_ + si_ * si_), 1e-12);
    hGlobRe[k] = sr_ / mg;
    hGlobIm[k] = si_ / mg;
  }
  hGlobRe[0] = 1.0;
  hGlobIm[0] = 0.0;

  // Derive global allpass FIR & diagnostics directly from hGlob (zero redundant 4096-pt STFT!)
  const nBinsGlob = freqsGlob.length;
  const hFullCRe = new Float64Array(nBins).fill(1.0);
  const hFullCIm = new Float64Array(nBins);
  hFullCRe.set(hGlobRe, 0);
  hFullCIm.set(hGlobIm, 0);
  hFullCRe[nBins - 1] = 1.0;
  hFullCIm[nBins - 1] = 0.0;

  const hUpRe = new Float64Array(nBinsGlob);
  const hUpIm = new Float64Array(nBinsGlob);
  const cohGlob = new Float64Array(nBinsGlob);
  const phaseGlobDeg = new Float64Array(nBinsGlob);
  for (let k = 0; k < nBinsGlob; k++) {
    const pos = k * 0.5;
    const k0 = Math.min(nBins - 1, Math.floor(pos));
    const k1 = Math.min(nBins - 1, k0 + 1);
    const fr = pos - k0;
    const hr = hFullCRe[k0] * (1 - fr) + hFullCRe[k1] * fr;
    const hi = hFullCIm[k0] * (1 - fr) + hFullCIm[k1] * fr;
    const mg = Math.max(Math.sqrt(hr * hr + hi * hi), 1e-12);
    hUpRe[k] = hr / mg;
    hUpIm[k] = hi / mg;
    cohGlob[k] = cohG[k0] * (1 - fr) + cohG[k1] * fr;
  }
  hUpRe[0] = 1.0;
  hUpIm[0] = 0.0;
  hUpRe[nBinsGlob - 1] = 1.0;
  hUpIm[nBinsGlob - 1] = 0.0;
  for (let k = 0; k < nBinsGlob; k++) phaseGlobDeg[k] = (Math.atan2(hUpIm[k], hUpRe[k]) * 180) / Math.PI;
  const hGlobFir = allpassFirFromUnitSpectrum(hUpRe, hUpIm, nFftFir, nTaps);

  const hopS = hop / sr;
  const tauF = Math.max(1.5, (0.72 * sigmaS) / Math.max(hopS, 1e-6));
  const SxyLr = expZeroPhaseSmoothInPlace(SxyInstRe, nFrames, kLim, tauF);
  const SxyLi = expZeroPhaseSmoothInPlace(SxyInstIm, nFrames, kLim, tauF);
  const SxxLoc = expZeroPhaseSmoothInPlace(SxxInst, nFrames, kLim, tauF);
  const SyyLoc = expZeroPhaseSmoothInPlace(SyyInst, nFrames, kLim, tauF);
  const actLoc = expZeroPhaseSmoothInPlace(actW, nFrames, 1, tauF);

  const zbR = SxyLr;
  const zbI = SxyLi;
  const wLocMat = SxxLoc;
  for (let f = 0; f < nFrames; f++) {
    const wAct = Math.max(0, Math.min(1, actLoc[f] / 0.25));
    const row = f * kLim;
    for (let k = 0; k < kLim; k++) {
      const idx = row + k;
      const lr = SxyLr[idx];
      const li = SxyLi[idx];
      const mag = Math.sqrt(lr * lr + li * li);
      const coh = Math.max(0, Math.min(1, (mag * mag) / (SxxLoc[idx] * SyyLoc[idx] + 1e-18)));
      const u = (coh - 0.14) / 0.32;
      const bm = bmask[k];
      const wl =
        u <= 0 || wAct <= 0 || bm <= 0
          ? 0.0
          : (u >= 1.0 ? 1.0 : Math.pow(u, 1.15)) * wAct * bm * strCl;
      wLocMat[idx] = wl;
      if (wl > 0) {
        const invM = 1.0 / (mag + 1e-18);
        zbR[idx] = wl * (lr * invM) + (1.0 - wl) * hGlobRe[k];
        zbI[idx] = wl * (-li * invM) + (1.0 - wl) * hGlobIm[k];
      } else {
        zbR[idx] = hGlobRe[k];
        zbI[idx] = hGlobIm[k];
      }
    }
  }

  const zs = logFreqSmoothMatrixBanded(zbR, zbI, nFrames, kLim, freqs.subarray(0, kLim), kMax, 0.14, 45.0);

  let driftSqSum = 0;
  let driftCnt = 0;
  const outPad = new Float64Array(padLen);
  const frameOut = new Float64Array(nFft);

  for (let f = 0; f < nFrames; f++) {
    const row = f * kLim;
    const yRow = f * nBins;
    for (let k = 0; k < nBins; k++) {
      reRow[k] = YRe[yRow + k];
      imRow[k] = YIm[yRow + k];
    }
    for (let k = 0; k < kLim; k++) {
      let hr: number;
      let hi: number;
      if (k === 0 || (kLim === nBins && k === nBins - 1)) {
        hr = 1.0;
        hi = 0.0;
      } else {
        const srZ = zs.re[row + k];
        const siZ = zs.im[row + k];
        const zm = Math.sqrt(srZ * srZ + siZ * siZ);
        if (zm >= 1e-12) {
          hr = srZ / zm;
          hi = siZ / zm;
        } else {
          hr = 1.0;
          hi = 0.0;
        }
      }
      if (wLocMat[row + k] > 0.25 && bmask[k] > 0.5) {
        const relR = hr * hGlobRe[k] + hi * hGlobIm[k];
        const relI = hi * hGlobRe[k] - hr * hGlobIm[k];
        const angDeg = (Math.atan2(relI, relR) * 180) / Math.PI;
        driftSqSum += angDeg * angDeg;
        driftCnt++;
      }
      const yr = reRow[k];
      const yi = imRow[k];
      reRow[k] = yr * hr - yi * hi;
      imRow[k] = yr * hi + yi * hr;
    }
    irfftInto(reRow, imRow, nFft, zRe, zIm, frameOut);
    const start = f * hop;
    for (let i = 0; i < nFft; i++) {
      outPad[start + i] += frameOut[i] * win[i];
    }
  }

  // Exact 50% sqrt-Hann COLA: w^2[n] + w^2[n + N/2] == 1.0 identically inside [nFft .. nFft+n)
  const aligned = outPad.slice(nFft, nFft + n);
  const driftDeg = driftCnt > 0 ? Math.sqrt(driftSqSum / driftCnt) : 0.0;
  return {
    aligned,
    fir: hGlobFir,
    freqs: freqsGlob,
    phaseCorrDeg: phaseGlobDeg,
    coherence: cohGlob,
    driftDeg,
  };
}

interface PrecomputedRefStft {
  invR: number;
  rrN: number;
  X: { re: Float64Array; im: Float64Array; nFrames: number; nBins: number };
  exDb: Float64Array;
  thX: number;
}

function precomputeRefStft(ref: Float64Array, n: number, sr: number): PrecomputedRefStft {
  let er = 0;
  for (let i = 0; i < n; i++) er += ref[i] * ref[i];
  const invR = 1.0 / Math.sqrt(er / Math.max(n, 1) + 1e-18);
  const rrN = er * (invR * invR);
  const nFft = sr <= 24000 ? 1024 : 2048;
  const hop = nFft >> 1;
  const X = stftFrames(ref.subarray(0, n), nFft, hop);
  for (let i = 0; i < X.re.length; i++) {
    X.re[i] *= invR;
    X.im[i] *= invR;
  }
  const exDb = new Float64Array(X.nFrames);
  for (let f = 0; f < X.nFrames; f++) {
    const row = f * X.nBins;
    let px = 1e-18;
    for (let k = 0; k < X.nBins; k++) {
      const idx = row + k;
      px += X.re[idx] * X.re[idx] + X.im[idx] * X.im[idx];
    }
    exDb[f] = 10 * Math.log10(px);
  }
  return { invR, rrN, X, exDb, thX: percentile(exDb, 95) - 22.0 };
}

export function computeCoherenceMetrics(
  ref: Float64Array,
  tgt: Float64Array,
  sr: number,
  fLo = 150.0,
  fHi = 4500.0,
  cachedRef?: PrecomputedRefStft
): CoherenceMetrics {
  const n = Math.min(ref.length, tgt.length);
  const refData = cachedRef ?? precomputeRefStft(ref, n, sr);
  const { invR, rrN, X, exDb, thX } = refData;
  let et = 0;
  let rt = 0;
  for (let i = 0; i < n; i++) {
    const b = tgt[i];
    et += b * b;
    rt += ref[i] * b;
  }
  const invT = 1.0 / Math.sqrt(et / Math.max(n, 1) + 1e-18);
  const ttN = et * (invT * invT);
  const rtN = rt * (invR * invT);
  const invN = 1.0 / Math.max(n, 1);
  const eSum = (rrN + ttN + 2.0 * rtN) * invN;
  const eIncoh = (rrN + ttN) * invN;
  const sumGainDb = 10 * Math.log10((eSum + 1e-18) / (eIncoh + 1e-18));

  const nFft = sr <= 24000 ? 1024 : 2048;
  const hop = nFft >> 1;
  const Y = stftFrames(tgt.subarray(0, n), nFft, hop);
  for (let i = 0; i < Y.re.length; i++) {
    Y.re[i] *= invT;
    Y.im[i] *= invT;
  }
  const nFrames = X.nFrames;
  const nBins = X.nBins;
  const freqs = rfftFreqs(nFft, sr);
  const fHiLim = Math.min(fHi, sr * 0.45);
  const hfHiLim = Math.min(12000.0, sr * 0.45);

  const eyDb = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    const row = f * nBins;
    let py = 1e-18;
    for (let k = 0; k < nBins; k++) {
      const idx = row + k;
      py += Y.re[idx] * Y.re[idx] + Y.im[idx] * Y.im[idx];
    }
    eyDb[f] = 10 * Math.log10(py);
  }
  const thY = percentile(eyDb, 95) - 22.0;
  const act: number[] = [];
  for (let f = 0; f < nFrames; f++) if (exDb[f] >= thX && eyDb[f] >= thY) act.push(f);
  if (act.length < 2) {
    act.length = 0;
    for (let f = 0; f < nFrames; f++) act.push(f);
  }

  const invA = 1 / act.length;
  const sxyReArr = new Float64Array(nBins);
  const sxxArr = new Float64Array(nBins);
  const syyArr = new Float64Array(nBins);
  const sssArr = new Float64Array(nBins);
  for (let ai = 0; ai < act.length; ai++) {
    const row = act[ai] * nBins;
    for (let k = 0; k < nBins; k++) {
      const idx = row + k;
      const xr = X.re[idx], xi = X.im[idx], yr = Y.re[idx], yi = Y.im[idx];
      sxyReArr[k] += xr * yr + xi * yi;
      sxxArr[k] += xr * xr + xi * xi;
      syyArr[k] += yr * yr + yi * yi;
      const srS = xr + yr;
      const siS = xi + yi;
      sssArr[k] += srS * srS + siS * siS;
    }
  }

  let numCos = 0;
  let denCos = 0;
  let sumSssB = 0;
  let sumIncohB = 0;
  let sumSssHf = 0;
  let sumIncohHf = 0;
  let hasHf = false;
  const ratiosB: number[] = [];

  for (let k = 0; k < nBins; k++) {
    const sxyRe = sxyReArr[k] * invA;
    const sxx = sxxArr[k] * invA;
    const syy = syyArr[k] * invA;
    const sss = sssArr[k] * invA;

    const fk = freqs[k];
    if (fk >= fLo && fk <= fHiLim) {
      numCos += sxyRe;
      denCos += Math.sqrt(sxx * syy) + 1e-18;
      sumSssB += sss;
      sumIncohB += sxx + syy;
      ratiosB.push(10 * Math.log10((sss + 1e-18) / (sxx + syy + 1e-18)));
    }
    if (fk >= 2000.0 && fk <= hfHiLim) {
      hasHf = true;
      sumSssHf += sss;
      sumIncohHf += sxx + syy;
    }
  }

  const phaseCos = numCos / Math.max(denCos, 1e-18);
  const bandSumGainDb = 10 * Math.log10((sumSssB + 1e-18) / (sumIncohB + 1e-18));
  const combNotchDb = ratiosB.length > 0 ? Math.max(0, 3.0103 - percentile(ratiosB, 10)) : 0;
  const hfSumGainDb = hasHf ? 10 * Math.log10((sumSssHf + 1e-18) / (sumIncohHf + 1e-18)) : bandSumGainDb;

  const r3 = (v: number) => Math.round(v * 1000) / 1000;
  const r4 = (v: number) => Math.round(v * 10000) / 10000;
  return {
    sumGainDb: r3(sumGainDb),
    bandSumGainDb: r3(bandSumGainDb),
    phaseCos: r4(phaseCos),
    combNotchDb: r3(combNotchDb),
    hfSumGainDb: r3(hfSumGainDb),
  };
}

/** Compute 1/12-octave summation ratio 10 log10(S_sum / (S_x + S_y)) across 80 Hz..12 kHz for comb-filter visualization. */
export function computeCombSpectrum(ref: Float64Array, tgt: Float64Array, sr: number): CombSpectrum {
  const n = Math.min(ref.length, tgt.length);
  let er = 1e-18, et = 1e-18;
  for (let i = 0; i < n; i++) {
    er += ref[i] * ref[i];
    et += tgt[i] * tgt[i];
  }
  const rRms = Math.sqrt(er / Math.max(n, 1));
  const tRms = Math.sqrt(et / Math.max(n, 1));
  const rn = new Float64Array(n);
  const tn = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    rn[i] = ref[i] / rRms;
    tn[i] = tgt[i] / tRms;
  }

  const nFft = sr <= 24000 ? 1024 : 2048;
  const hop = nFft >> 2;
  const X = stftFrames(rn, nFft, hop);
  const Y = stftFrames(tn, nFft, hop);
  const nFrames = X.nFrames;
  const nBins = X.nBins;
  const freqs = rfftFreqs(nFft, sr);

  const exDb = new Float64Array(nFrames);
  const eyDb = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    const row = f * nBins;
    let px = 1e-18, py = 1e-18;
    for (let k = 0; k < nBins; k++) {
      const idx = row + k;
      px += X.re[idx] * X.re[idx] + X.im[idx] * X.im[idx];
      py += Y.re[idx] * Y.re[idx] + Y.im[idx] * Y.im[idx];
    }
    exDb[f] = 10 * Math.log10(px);
    eyDb[f] = 10 * Math.log10(py);
  }
  const thX = percentile(exDb, 95) - 22.0;
  const thY = percentile(eyDb, 95) - 22.0;
  const act: number[] = [];
  for (let f = 0; f < nFrames; f++) if (exDb[f] >= thX && eyDb[f] >= thY) act.push(f);
  if (act.length < 2) {
    act.length = 0;
    for (let f = 0; f < nFrames; f++) act.push(f);
  }

  const sss = new Float64Array(nBins);
  const incoh = new Float64Array(nBins);
  for (let ai = 0; ai < act.length; ai++) {
    const row = act[ai] * nBins;
    for (let k = 0; k < nBins; k++) {
      const idx = row + k;
      const xr = X.re[idx], xi = X.im[idx], yr = Y.re[idx], yi = Y.im[idx];
      const srS = xr + yr, siS = xi + yi;
      sss[k] += srS * srS + siS * siS;
      incoh[k] += xr * xr + xi * xi + yr * yr + yi * yi;
    }
  }

  const fMax = Math.min(12000, sr * 0.44);
  const centers: number[] = [];
  const step = Math.pow(2, 1 / 12);
  for (let fc = 80; fc <= fMax; fc *= step) centers.push(fc);
  const halfStep = Math.pow(2, 1 / 24);
  const ratioDb = new Float64Array(centers.length);
  for (let bi = 0; bi < centers.length; bi++) {
    const fc = centers[bi];
    const lo = fc / halfStep;
    const hi = fc * halfStep;
    let num = 0;
    let den = 0;
    let bestK = 0;
    let bestD = Infinity;
    for (let k = 0; k < nBins; k++) {
      const fk = freqs[k];
      const d = Math.abs(fk - fc);
      if (d < bestD) {
        bestD = d;
        bestK = k;
      }
      if (fk >= lo && fk <= hi) {
        num += sss[k];
        den += incoh[k];
      }
    }
    if (den <= 0) {
      num = sss[bestK];
      den = incoh[bestK];
    }
    ratioDb[bi] = Math.max(-14, Math.min(3.5, 10 * Math.log10((num + 1e-18) / (den + 1e-18))));
  }
  return { freqsHz: Float64Array.from(centers), ratioDb };
}

export function staticGccPhatBaseline(
  refAudio: Float64Array | Float32Array,
  tgtAudio: Float64Array | Float32Array,
  sr: number,
  maxDelayMs = 55.0,
  fLo = 150.0,
  fHi = 4500.0
): { aligned: Float64Array; delayMs: number; polarity: number } {
  if (sr <= 0) throw new Error(`Sample rate must be positive, got ${sr}`);
  const refFull = sanitizeAudio(refAudio);
  const tgtFull = sanitizeAudio(tgtAudio);
  const n = Math.min(refFull.length, tgtFull.length);
  const ref = refFull.subarray(0, n);
  const tgt = tgtFull.subarray(0, n);

  const srWork = sr > 20000 && fHi <= 6000 ? 16000 : sr;
  const refW = downsampleTo(ref, sr, srWork);
  let tgtW = downsampleTo(tgt, sr, srWork);

  let coarseShiftS = 0;
  let fineMaxD = maxDelayMs;
  if (maxDelayMs > 15.0) {
    const c = estimateCoarseLagSamples(refW, tgtW, srWork, maxDelayMs, fLo, fHi);
    if (c.psr >= 5.5) {
      if ((Math.abs(c.lagSamples) * 1000) / srWork > 10.0) {
        tgtW = shiftIntegerSamples(tgtW, c.lagSamples);
        coarseShiftS = c.lagSamples / srWork;
      }
      fineMaxD = Math.min(maxDelayMs, 20.0);
    }
  }

  const vol = computeGccCostVolume(refW, tgtW, srWork, fineMaxD, fLo, fHi, 64.0, 16.0, 2);
  let wSum = 0;
  for (let f = 0; f < vol.nFrames; f++) wSum += vol.w[f];
  const useUniform = wSum < 1e-6;
  const cGlob = new Float64Array(vol.nLags);
  for (let f = 0; f < vol.nFrames; f++) {
    const wf = useUniform ? 1 : vol.w[f];
    const row = f * vol.nLags;
    for (let k = 0; k < vol.nLags; k++) cGlob[k] += vol.C[row + k] * wf;
  }
  const invW = 1 / (useUniform ? vol.nFrames : wSum);
  let maxAbs = 0;
  let bestK = 0;
  for (let k = 0; k < vol.nLags; k++) {
    cGlob[k] *= invW;
    const a = Math.abs(cGlob[k]);
    if (a > maxAbs) {
      maxAbs = a;
      bestK = k;
    }
  }
  if (maxAbs < 1e-12) return { aligned: tgt.slice(), delayMs: 0, polarity: 1 };
  const pol = cGlob[bestK] >= 0 ? 1 : -1;
  const val = pol * cGlob[bestK];
  let frac = 0;
  if (bestK > 0 && bestK < vol.nLags - 1) {
    const cm = pol * cGlob[bestK - 1];
    const cp = pol * cGlob[bestK + 1];
    const denom = cm - 2 * val + cp;
    if (denom < -1e-12) frac = Math.max(-0.5, Math.min(0.5, (0.5 * (cm - cp)) / denom));
  }
  const tauS = coarseShiftS + vol.lagS[bestK] + frac * (vol.lagS[1] - vol.lagS[0]);
  const shifts = new Float64Array(n).fill(tauS * sr);
  const aligned = resampleVariableDelay(tgt, shifts);
  if (pol < 0) for (let i = 0; i < n; i++) aligned[i] = -aligned[i];
  return { aligned, delayMs: tauS * 1000, polarity: pol };
}

export function alignPair(
  refAudio: Float64Array | Float32Array,
  tgtAudio: Float64Array | Float32Array,
  sr: number,
  opts: AlignOptions = {}
): PhaseMatchResult {
  const t0 = performance.now();
  if (sr <= 0) throw new Error(`Sample rate must be positive, got ${sr}`);
  const refFull = sanitizeAudio(refAudio);
  const tgtFull = sanitizeAudio(tgtAudio);
  const n = Math.min(refFull.length, tgtFull.length);
  if (n < Math.floor(0.25 * sr)) throw new Error("Audio clips must be at least 0.25 s long");
  const ref = refFull.subarray(0, n);
  const tgt = tgtFull.subarray(0, n);

  const mode: AlignMode = opts.mode ?? "dynamic";
  const spectralPhase = opts.spectralPhase ?? true;
  const dynamicPhase = opts.dynamicPhase ?? true;
  const phaseStrength = opts.phaseStrength ?? 1.0;
  const blendTarget = Math.max(0, Math.min(1, opts.blendTarget ?? 0.5));

  let maxD: number, fLo: number, fHi: number, winMs: number, hopMs: number;
  let maxVel: number, vRef: number, lamVel: number, lam2: number, phaseFhi: number, srWork: number;
  if (mode === "azimuth") {
    maxD = opts.maxDelayMs ?? 3.0;
    fLo = 200.0;
    fHi = Math.min(10000.0, sr * 0.44);
    winMs = 85.0;
    hopMs = 42.0;
    maxVel = 1.5;
    vRef = 2.0;
    lamVel = 0.25;
    lam2 = 12.0;
    phaseFhi = Math.min(14000.0, sr * 0.44);
    srWork = sr;
  } else if (mode === "static") {
    maxD = opts.maxDelayMs ?? 55.0;
    fLo = 120.0;
    fHi = Math.min(5500.0, sr * 0.44);
    winMs = 64.0;
    hopMs = 16.0;
    maxVel = 0.5;
    vRef = 1.0;
    lamVel = 1.0;
    lam2 = 1e6;
    phaseFhi = Math.min(8000.0, sr * 0.44);
    srWork = sr > 20000 ? 16000 : sr;
  } else {
    maxD = opts.maxDelayMs ?? 55.0;
    fLo = 150.0;
    fHi = Math.min(4500.0, sr * 0.44);
    winMs = 64.0;
    hopMs = 16.0;
    maxVel = 8.0;
    vRef = 10.0;
    lamVel = 0.22;
    lam2 = 18.0;
    phaseFhi = Math.min(7500.0, sr * 0.44);
    srWork = sr > 20000 ? 16000 : sr;
  }

  const cachedRefStft = precomputeRefStft(ref, n, sr);
  const metricsBefore = computeCoherenceMetrics(ref, tgt, sr, fLo, fHi, cachedRefStft);

  let delayTimesS: Float64Array;
  let delayMs: Float64Array;
  let confidence: Float64Array;
  let polarity: number;
  let tgtTime: Float64Array;
  let hopS: number;
  let locked = true;

  if (opts.cachedDelay) {
    delayTimesS = opts.cachedDelay.delayTimesS;
    delayMs = opts.cachedDelay.delayMs;
    confidence = opts.cachedDelay.confidence;
    polarity = opts.cachedDelay.polarity;
    tgtTime = opts.cachedDelay.timeAlignedTarget;
    hopS = delayTimesS.length > 1 ? delayTimesS[1] - delayTimesS[0] : 0.016;
    let cMax = 0;
    for (let i = 0; i < confidence.length; i++) if (confidence[i] > cMax) cMax = confidence[i];
    if (cMax <= 0) locked = false;
  } else {
    const refW = downsampleTo(ref, sr, srWork);
    const tgtWOrig = downsampleTo(tgt, sr, srWork);
    let tgtW = tgtWOrig;
    let coarseShiftS = 0;
    let fineMaxD = maxD;
    if (mode !== "azimuth" && maxD > 15.0) {
      const c = estimateCoarseLagSamples(refW, tgtWOrig, srWork, maxD, fLo, fHi, opts.externalWeights);
      if (c.psr >= 5.5) {
        if ((Math.abs(c.lagSamples) * 1000) / srWork > 3.0) {
          tgtW = shiftIntegerSamples(tgtWOrig, c.lagSamples);
          coarseShiftS = c.lagSamples / srWork;
        }
        fineMaxD = Math.min(maxD, 15.0);
      }
    }
    const vol = computeGccCostVolume(refW, tgtW, srWork, fineMaxD, fLo, fHi, winMs, hopMs, 2, opts.externalWeights);
    delayTimesS = vol.timesS;
    hopS = vol.hopS;

    let tauSmoothS: Float64Array;
    if (mode === "static") {
      let wSum = 0;
      for (let f = 0; f < vol.nFrames; f++) wSum += vol.w[f];
      const useUni = wSum < 1e-6;
      const cGlob = new Float64Array(vol.nLags);
      for (let f = 0; f < vol.nFrames; f++) {
        const wf = useUni ? 1 : vol.w[f];
        const row = f * vol.nLags;
        for (let k = 0; k < vol.nLags; k++) cGlob[k] += vol.C[row + k] * wf;
      }
      const invW = 1 / (useUni ? vol.nFrames : wSum);
      let maxAbs = 0;
      let bestK = 0;
      for (let k = 0; k < vol.nLags; k++) {
        cGlob[k] *= invW;
        const a = Math.abs(cGlob[k]);
        if (a > maxAbs) {
          maxAbs = a;
          bestK = k;
        }
      }
      let tauConst = 0;
      if (maxAbs < 1e-12) {
        polarity = 1;
        tauConst = 0;
      } else {
        polarity = cGlob[bestK] >= 0 ? 1 : -1;
        const val = polarity * cGlob[bestK];
        let frac = 0;
        if (bestK > 0 && bestK < vol.nLags - 1) {
          const cm = polarity * cGlob[bestK - 1];
          const cp = polarity * cGlob[bestK + 1];
          const denom = cm - 2 * val + cp;
          if (denom < -1e-12) frac = Math.max(-0.5, Math.min(0.5, (0.5 * (cm - cp)) / denom));
        }
        tauConst = coarseShiftS + vol.lagS[bestK] + frac * (vol.lagS[1] - vol.lagS[0]);
      }
      tauSmoothS = new Float64Array(vol.nFrames).fill(tauConst);
      confidence = useUni ? new Float64Array(vol.nFrames).fill(1) : vol.w;
    } else {
      const vit = viterbiDelayTrack(vol, maxVel, lamVel, vRef);
      polarity = vit.polarity;
      confidence = vit.wObs;
      let wTot = 0;
      for (let i = 0; i < confidence.length; i++) wTot += confidence[i];
      if (wTot < 1e-6) {
        tauSmoothS = new Float64Array(vol.nFrames);
      } else {
        tauSmoothS = solveWhittakerSpline(vit.tauObs, confidence, lam2, 0.04);
        if (coarseShiftS !== 0) for (let i = 0; i < tauSmoothS.length; i++) tauSmoothS[i] += coarseShiftS;
      }
    }

    delayMs = new Float64Array(tauSmoothS.length);
    for (let i = 0; i < tauSmoothS.length; i++) delayMs[i] = tauSmoothS[i] * 1000;

    // Linear sample-grid interpolation matching np.interp(sample_t, times_s, tau_smooth_s)
    const tauSamples = new Float64Array(n);
    const nT = delayTimesS.length;
    const tFirst = delayTimesS[0];
    const tLast = delayTimesS[nT - 1];
    let fi = 0;
    for (let i = 0; i < n; i++) {
      const ti = i / sr;
      let tauS: number;
      if (ti <= tFirst) tauS = tauSmoothS[0];
      else if (ti >= tLast) tauS = tauSmoothS[nT - 1];
      else {
        while (fi + 1 < nT && delayTimesS[fi + 1] < ti) fi++;
        const frac = (ti - delayTimesS[fi]) / Math.max(delayTimesS[fi + 1] - delayTimesS[fi], 1e-18);
        tauS = tauSmoothS[fi] * (1 - frac) + tauSmoothS[fi + 1] * frac;
      }
      tauSamples[i] = tauS * sr;
    }

    tgtTime = resampleVariableDelay(tgt, tauSamples);
    if (polarity < 0) for (let i = 0; i < n; i++) tgtTime[i] = -tgtTime[i];

    if (!opts.externalWeights) {
      if (srWork === 16000 && sr > 20000) {
        const lockTgt = downsampleTo(tgtTime, sr, srWork);
        locked = checkCoherentLock(refW, lockTgt, srWork, fLo, fHi);
      } else {
        locked = checkCoherentLock(ref, tgtTime, sr, fLo, fHi);
      }
      if (!locked) {
        polarity = 1;
        delayMs.fill(0);
        confidence.fill(0);
        tgtTime = tgt.slice();
      }
    }
  }

  let allpassFir: Float64Array;
  let phaseFreqsHz: Float64Array;
  let phaseCorrDeg: Float64Array;
  let coherence: Float64Array;
  let alignedTarget: Float64Array;
  let dynamicPhaseDriftDeg = 0;

  if (!locked) {
    const nTaps = sr <= 24000 ? 1025 : 2049;
    allpassFir = new Float64Array(nTaps);
    allpassFir[nTaps >> 1] = 1.0;
    phaseFreqsHz = rfftFreqs(sr <= 24000 ? 2048 : 4096, sr);
    phaseCorrDeg = new Float64Array(phaseFreqsHz.length);
    coherence = new Float64Array(phaseFreqsHz.length);
    alignedTarget = tgtTime.slice();
  } else if (spectralPhase && phaseStrength > 0) {
    if (dynamicPhase && mode === "dynamic") {
      const dyn = applyDynamicAllpassPhase(ref, tgtTime, sr, 55.0, phaseFhi, phaseStrength);
      allpassFir = dyn.fir;
      phaseFreqsHz = dyn.freqs;
      phaseCorrDeg = dyn.phaseCorrDeg;
      coherence = dyn.coherence;
      alignedTarget = dyn.aligned;
      dynamicPhaseDriftDeg = dyn.driftDeg;
    } else {
      const ap = estimateAllpassPhaseFir(ref, tgtTime, sr, 55.0, phaseFhi, phaseStrength);
      allpassFir = ap.fir;
      phaseFreqsHz = ap.freqs;
      phaseCorrDeg = ap.phaseCorrDeg;
      coherence = ap.coherence;
      alignedTarget = fftConvolveSame(tgtTime, allpassFir);
    }
  } else {
    const nTaps = sr <= 24000 ? 1025 : 2049;
    allpassFir = new Float64Array(nTaps);
    allpassFir[nTaps >> 1] = 1.0;
    phaseFreqsHz = rfftFreqs(sr <= 24000 ? 2048 : 4096, sr);
    phaseCorrDeg = new Float64Array(phaseFreqsHz.length);
    coherence = new Float64Array(phaseFreqsHz.length);
    alignedTarget = tgtTime.slice();
  }

  const alignedSum = new Float64Array(n);
  let pk = 0;
  for (let i = 0; i < n; i++) {
    const v = (1 - blendTarget) * ref[i] + blendTarget * alignedTarget[i];
    alignedSum[i] = v;
    const a = Math.abs(v);
    if (a > pk) pk = a;
  }
  if (pk > 0.98) {
    const sc = 0.98 / pk;
    for (let i = 0; i < n; i++) alignedSum[i] *= sc;
  }

  const metricsAfter = computeCoherenceMetrics(ref, alignedTarget, sr, fLo, fHi, cachedRefStft);

  let wSum = 0;
  let dSum = 0;
  let maxC = 0;
  for (let i = 0; i < delayMs.length; i++) {
    wSum += confidence[i];
    dSum += delayMs[i] * confidence[i];
    if (confidence[i] > maxC) maxC = confidence[i];
  }
  const meanDelayMs = wSum > 1e-6 ? dSum / wSum : delayMs.reduce((a, b) => a + b, 0) / Math.max(delayMs.length, 1);
  let dMin = Infinity;
  let dMax = -Infinity;
  const cTh = 0.1 * (maxC + 1e-12);
  for (let i = 0; i < delayMs.length; i++) {
    if (confidence[i] > cTh) {
      if (delayMs[i] < dMin) dMin = delayMs[i];
      if (delayMs[i] > dMax) dMax = delayMs[i];
    }
  }
  const delayRangeMs = dMax >= dMin ? dMax - dMin : 0;
  let maxSlope = 0;
  for (let i = 1; i < delayMs.length; i++) {
    const sl = Math.abs(delayMs[i] - delayMs[i - 1]) / Math.max(hopS, 1e-6);
    if (sl > maxSlope) maxSlope = sl;
  }

  return {
    alignedTarget,
    timeAlignedTarget: tgtTime,
    alignedSum,
    delayTimesS,
    delayMs,
    confidence,
    polarity,
    meanDelayMs,
    delayRangeMs,
    allpassFir,
    phaseFreqsHz,
    phaseCorrDeg,
    coherence,
    metricsBefore,
    metricsAfter,
    solveTimeMs: performance.now() - t0,
    mode,
    maxSlopeMsS: Math.round(maxSlope * 1000) / 1000,
    dynamicPhaseDriftDeg: Math.round(dynamicPhaseDriftDeg * 100) / 100,
  };
}

export function computeCrosstalkDominanceMasks(
  lavsIn: Array<Float64Array | Float32Array>,
  sr: number,
  fLo = 150.0,
  fHi = 4500.0,
  winMs = 64.0,
  hopMs = 16.0
): { masks: Float64Array[]; timesS: Float64Array } {
  const nLavs = lavsIn.length;
  const srWork = sr > 20000 ? 16000 : sr;
  const lavsW: Float64Array[] = [];
  let nMin = Infinity;
  for (let i = 0; i < nLavs; i++) {
    const s = sanitizeAudio(lavsIn[i]);
    const w = downsampleTo(s, sr, srWork);
    lavsW.push(w);
    if (w.length < nMin) nMin = w.length;
  }
  const nFft = 1 << Math.round(Math.log2(Math.max(256, Math.round((winMs * srWork) / 1000))));
  const hop = Math.max(64, Math.round((hopMs * srWork) / 1000));
  const freqs = rfftFreqs(nFft, srWork);
  const fHiCl = Math.min(fHi, srWork * 0.44);
  const bandBins: number[] = [];
  for (let k = 0; k < freqs.length; k++) if (freqs[k] >= fLo && freqs[k] <= fHiCl) bandBins.push(k);

  const eList: Float64Array[] = [];
  const floors = new Float64Array(nLavs);
  let nFrames = 0;
  for (let i = 0; i < nLavs; i++) {
    const X = stftFrames(lavsW[i].subarray(0, nMin), nFft, hop);
    nFrames = X.nFrames;
    const rawP = new Float64Array(nFrames * X.nBins);
    for (let idx = 0; idx < rawP.length; idx++) rawP[idx] = X.re[idx] * X.re[idx] + X.im[idx] * X.im[idx];
    const P = smoothWelch3(rawP, nFrames, X.nBins);
    const eDb = new Float64Array(nFrames);
    for (let f = 0; f < nFrames; f++) {
      const row = f * X.nBins;
      let s = 1e-18;
      for (let bi = 0; bi < bandBins.length; bi++) s += P[row + bandBins[bi]];
      eDb[f] = 10 * Math.log10(s);
    }
    eList.push(eDb);
    floors[i] = percentile(eDb, 10);
  }

  const timesS = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) timesS[f] = (f * hop + 0.5 * nFft) / srWork;

  // Antisymmetric pairwise preamp gain offset calibration via bimodal bleed symmetry
  const dgMat = new Float64Array(nLavs * nLavs);
  for (let i = 0; i < nLavs; i++) {
    for (let j = i + 1; j < nLavs; j++) {
      const ei = eList[i];
      const ej = eList[j];
      const actDiffs: number[] = [];
      const allDiffs = new Float64Array(nFrames);
      for (let f = 0; f < nFrames; f++) {
        const d = ei[f] - ej[f];
        allDiffs[f] = d;
        if (ei[f] >= floors[i] + 8.0 || ej[f] >= floors[j] + 8.0) actDiffs.push(d);
      }
      const src = actDiffs.length >= 8 ? actDiffs : allDiffs;
      const pLo = percentile(src, 1);
      const pHi = percentile(src, 99);
      const dg = pHi - pLo >= 6.0 ? Math.max(-18.0, Math.min(18.0, 0.5 * (pLo + pHi))) : 0.0;
      dgMat[i * nLavs + j] = dg;
      dgMat[j * nLavs + i] = -dg;
    }
  }

  const masks: Float64Array[] = [];
  for (let i = 0; i < nLavs; i++) {
    const m = new Float64Array(nFrames);
    if (nLavs === 1) {
      m.fill(1.0);
    } else {
      const ei = eList[i];
      const fi = floors[i];
      for (let f = 0; f < nFrames; f++) {
        let minMargin = Infinity;
        for (let j = 0; j < nLavs; j++) {
          if (j === i) continue;
          const mg = ei[f] - eList[j][f] - dgMat[i * nLavs + j];
          if (mg < minMargin) minMargin = mg;
        }
        const wDom = Math.max(0, Math.min(1, (minMargin + 1.5) / 7.5));
        const wAct = Math.max(0, Math.min(1, (ei[f] - (fi + 4.0)) / 6.0));
        m[f] = wDom * wAct;
      }
    }
    masks.push(m);
  }
  return { masks, timesS };
}

function multiSumGainDb(boom: Float64Array, lavs: Float64Array[]): number {
  const n = boom.length;
  const tracks = [boom, ...lavs];
  const mix = new Float64Array(n);
  let eIncoh = 0;
  for (const tr of tracks) {
    let e = 1e-18;
    for (let i = 0; i < n; i++) e += tr[i] * tr[i];
    const invRms = 1 / Math.sqrt(e / Math.max(n, 1));
    let eNorm = 0;
    for (let i = 0; i < n; i++) {
      const v = tr[i] * invRms;
      mix[i] += v;
      eNorm += v * v;
    }
    eIncoh += eNorm / Math.max(n, 1);
  }
  let eMix = 0;
  for (let i = 0; i < n; i++) eMix += mix[i] * mix[i];
  const g = 10 * Math.log10((eMix / Math.max(n, 1) + 1e-18) / (eIncoh + 1e-18));
  return Math.round(g * 1000) / 1000;
}

export function alignMultimic(
  boomAudio: Float64Array | Float32Array,
  lavAudios: Array<Float64Array | Float32Array>,
  sr: number,
  opts: MultiMicOptions = {}
): MultiMicResult {
  const t0 = performance.now();
  if (sr <= 0) throw new Error(`Sample rate must be positive, got ${sr}`);
  if (lavAudios.length === 0) throw new Error("lavAudios must contain at least one lavalier track");

  const strategy: MultiMicStrategy = opts.strategy ?? "lavs_to_boom";
  const maxDelayMs = opts.maxDelayMs ?? 25.0;
  const spectralPhase = opts.spectralPhase ?? true;
  const dynamicPhase = opts.dynamicPhase ?? true;
  const phaseStrength = opts.phaseStrength ?? 1.0;

  const boomFull = sanitizeAudio(boomAudio);
  const lavsFull = lavAudios.map((x) => sanitizeAudio(x));
  let n = boomFull.length;
  for (const lv of lavsFull) if (lv.length < n) n = lv.length;
  if (n < Math.floor(0.25 * sr)) throw new Error("Audio clips must be at least 0.25 s long");
  const boom = boomFull.subarray(0, n);
  const lavs = lavsFull.map((lv) => lv.subarray(0, n));

  const { masks: domMasks } = computeCrosstalkDominanceMasks(lavs, sr);

  const unalignedMix = new Float64Array(n);
  let pkU = 0;
  for (let i = 0; i < n; i++) {
    let v = boom[i];
    for (let j = 0; j < lavs.length; j++) v += lavs[j][i];
    unalignedMix[i] = v;
    const a = Math.abs(v);
    if (a > pkU) pkU = a;
  }
  if (pkU > 0.98) {
    const sc = 0.98 / pkU;
    for (let i = 0; i < n; i++) unalignedMix[i] *= sc;
  }
  const mixGainBeforeDb = multiSumGainDb(boom, lavs);

  const nF = domMasks[0].length;
  const lavResults: PhaseMatchResult[] = [];
  const crosstalkRejectedPct: number[] = [];
  for (let i = 0; i < lavs.length; i++) {
    const mask = domMasks[i];
    let otherActCnt = 0;
    let rejCnt = 0;
    for (let f = 0; f < nF; f++) {
      let mx = 0;
      for (let j = 0; j < domMasks.length; j++) if (domMasks[j][f] > mx) mx = domMasks[j][f];
      if (mx > 0.35) {
        otherActCnt++;
        if (mask[f] < 0.2) rejCnt++;
      }
    }
    crosstalkRejectedPct.push(otherActCnt > 0 ? Math.round(((rejCnt / otherActCnt) * 100) * 10) / 10 : 0);
    lavResults.push(
      alignPair(boom, lavs[i], sr, {
        mode: "dynamic",
        maxDelayMs,
        spectralPhase,
        dynamicPhase,
        phaseStrength,
        externalWeights: mask,
      })
    );
  }

  let alignedBoom: Float64Array;
  let alignedLavs: Float64Array[];
  let boomDelayMs: Float64Array | null = null;

  if (strategy === "lavs_to_boom") {
    alignedBoom = boom.slice();
    alignedLavs = lavResults.map((r) => r.alignedTarget);
  } else {
    const timesS = lavResults[0].delayTimesS;
    const nf = timesS.length;
    const obsBoom = new Float64Array(nf);
    const wTot = new Float64Array(nf);
    let polVotes = 0;
    for (let i = 0; i < lavResults.length; i++) {
      const r = lavResults[i];
      const dm = domMasks[i];
      let wSumI = 0;
      for (let f = 0; f < nf; f++) {
        const wi = r.confidence[f] * dm[f];
        obsBoom[f] += wi * (-r.delayMs[f] / 1000);
        wTot[f] += wi;
        wSumI += wi;
      }
      polVotes += wSumI * r.polarity;
    }
    let hasValid = false;
    const obsSafe = new Float64Array(nf);
    for (let f = 0; f < nf; f++) {
      if (wTot[f] > 1e-6) {
        obsSafe[f] = obsBoom[f] / Math.max(wTot[f], 1e-12);
        hasValid = true;
      }
    }
    const tauBoomS = hasValid ? solveWhittakerSpline(obsSafe, wTot, 14.0, 0.05) : new Float64Array(nf);
    const boomPol = polVotes >= 0 ? 1 : -1;

    const tauSamp = new Float64Array(n);
    const tFirst = timesS[0];
    const tLast = timesS[nf - 1];
    let fi = 0;
    for (let i = 0; i < n; i++) {
      const ti = i / sr;
      let ts: number;
      if (ti <= tFirst) ts = tauBoomS[0];
      else if (ti >= tLast) ts = tauBoomS[nf - 1];
      else {
        while (fi + 1 < nf && timesS[fi + 1] < ti) fi++;
        const fr = (ti - timesS[fi]) / Math.max(timesS[fi + 1] - timesS[fi], 1e-18);
        ts = tauBoomS[fi] * (1 - fr) + tauBoomS[fi + 1] * fr;
      }
      tauSamp[i] = ts * sr;
    }
    const boomTime = resampleVariableDelay(boom, tauSamp);
    if (boomPol < 0) for (let i = 0; i < n; i++) boomTime[i] = -boomTime[i];

    const lavRefComp = new Float64Array(n);
    for (let j = 0; j < lavs.length; j++) {
      const dm = domMasks[j];
      const lv = lavs[j];
      let fj = 0;
      for (let i = 0; i < n; i++) {
        const ti = i / sr;
        let ev: number;
        if (ti <= tFirst) ev = dm[0];
        else if (ti >= tLast) ev = dm[nf - 1];
        else {
          while (fj + 1 < nf && timesS[fj + 1] < ti) fj++;
          const fr = (ti - timesS[fj]) / Math.max(timesS[fj + 1] - timesS[fj], 1e-18);
          ev = dm[fj] * (1 - fr) + dm[fj + 1] * fr;
        }
        lavRefComp[i] += ev * lv[i];
      }
    }

    if (spectralPhase && phaseStrength > 0) {
      const fHi = Math.min(7500.0, sr * 0.44);
      if (dynamicPhase) {
        alignedBoom = applyDynamicAllpassPhase(lavRefComp, boomTime, sr, 55.0, fHi, phaseStrength).aligned;
      } else {
        const ap = estimateAllpassPhaseFir(lavRefComp, boomTime, sr, 55.0, fHi, phaseStrength);
        alignedBoom = fftConvolveSame(boomTime, ap.fir);
      }
    } else {
      alignedBoom = boomTime;
    }
    alignedLavs = lavs.map((lv) => lv.slice());
    boomDelayMs = new Float64Array(nf);
    for (let f = 0; f < nf; f++) boomDelayMs[f] = tauBoomS[f] * 1000;
  }

  const alignedMix = new Float64Array(n);
  let pkA = 0;
  for (let i = 0; i < n; i++) {
    let v = alignedBoom[i];
    for (let j = 0; j < alignedLavs.length; j++) v += alignedLavs[j][i];
    alignedMix[i] = v;
    const a = Math.abs(v);
    if (a > pkA) pkA = a;
  }
  if (pkA > 0.98) {
    const sc = 0.98 / pkA;
    for (let i = 0; i < n; i++) alignedMix[i] *= sc;
  }
  const mixGainAfterDb = multiSumGainDb(alignedBoom, alignedLavs);

  return {
    strategy,
    alignedBoom,
    alignedLavs,
    alignedMix,
    unalignedMix,
    lavResults,
    dominanceMasks: domMasks,
    crosstalkRejectedPct,
    boomDelayMs,
    mixGainBeforeDb,
    mixGainAfterDb,
    solveTimeMs: performance.now() - t0,
  };
}

export function alignStereoAzimuth(
  left: Float64Array | Float32Array,
  right: Float64Array | Float32Array,
  sr: number,
  opts: Omit<AlignOptions, "mode"> = {}
): { left: Float64Array; right: Float64Array; result: PhaseMatchResult } {
  const l = sanitizeAudio(left);
  const r = sanitizeAudio(right);
  const n = Math.min(l.length, r.length);
  const res = alignPair(l.subarray(0, n), r.subarray(0, n), sr, { ...opts, mode: "azimuth" });
  return { left: l.slice(0, n), right: res.alignedTarget, result: res };
}
