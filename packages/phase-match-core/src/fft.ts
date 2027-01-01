interface FftPlan {
  n: number;
  bitRev: Uint32Array;
  cos: Float64Array;
  sin: Float64Array;
  sinInv: Float64Array;
}

interface RealTwiddle {
  cos: Float64Array;
  sin: Float64Array;
}

const PLAN_CACHE = new Map<number, FftPlan>();
const REAL_TWIDDLE_CACHE = new Map<number, RealTwiddle>();
const HANN_CACHE = new Map<number, Float64Array>();

export function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

export function getHann(n: number): Float64Array {
  let w = HANN_CACHE.get(n);
  if (!w) {
    w = new Float64Array(n);
    const f = (2 * Math.PI) / n;
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(f * i);
    HANN_CACHE.set(n, w);
  }
  return w;
}

function getRealTwiddle(n: number): RealTwiddle {
  let tw = REAL_TWIDDLE_CACHE.get(n);
  if (tw) return tw;
  const half = n >> 1;
  const cos = new Float64Array(half);
  const sin = new Float64Array(half);
  const ang = (-2 * Math.PI) / n;
  for (let k = 0; k < half; k++) {
    cos[k] = Math.cos(ang * k);
    sin[k] = Math.sin(ang * k);
  }
  tw = { cos, sin };
  REAL_TWIDDLE_CACHE.set(n, tw);
  return tw;
}

function getPlan(n: number): FftPlan {
  let plan = PLAN_CACHE.get(n);
  if (plan) return plan;
  const bits = Math.round(Math.log2(n));
  if (1 << bits !== n) throw new Error(`FFT size must be power of 2, got ${n}`);
  const bitRev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
  }
  const half = n >> 1;
  const cos = new Float64Array(half);
  const sin = new Float64Array(half);
  const sinInv = new Float64Array(half);
  const ang = (-2 * Math.PI) / n;
  for (let i = 0; i < half; i++) {
    cos[i] = Math.cos(ang * i);
    const s = Math.sin(ang * i);
    sin[i] = s;
    sinInv[i] = -s;
  }
  plan = { n, bitRev, cos, sin, sinInv };
  PLAN_CACHE.set(n, plan);
  return plan;
}

function fftStagesInPlace(re: Float64Array, im: Float64Array, plan: FftPlan, inverse: boolean): void {
  const { n, cos, sin, sinInv } = plan;
  if (n >= 2) {
    for (let i = 0; i < n; i += 2) {
      const r0 = re[i], i0 = im[i];
      const r1 = re[i + 1], i1 = im[i + 1];
      re[i] = r0 + r1;
      im[i] = i0 + i1;
      re[i + 1] = r0 - r1;
      im[i + 1] = i0 - i1;
    }
  }
  if (n >= 4) {
    const s = inverse ? -1 : 1;
    for (let i = 0; i < n; i += 4) {
      const r0 = re[i], i0 = im[i];
      const r2 = re[i + 2], i2 = im[i + 2];
      re[i] = r0 + r2;
      im[i] = i0 + i2;
      re[i + 2] = r0 - r2;
      im[i + 2] = i0 - i2;

      const r1 = re[i + 1], i1 = im[i + 1];
      const vr = s * im[i + 3];
      const vi = -s * re[i + 3];
      re[i + 1] = r1 + vr;
      im[i + 1] = i1 + vi;
      re[i + 3] = r1 - vr;
      im[i + 3] = i1 - vi;
    }
  }
  const sinArr = inverse ? sinInv : sin;
  const s = inverse ? -1 : 1;
  let size = 8;
  for (; size * 2 <= n; size <<= 2) {
    const block = size << 1;
    const q = size >> 1;
    const step2 = n / block;
    const step1 = step2 << 1;
    for (let i = 0; i < n; i += block) {
      let t1 = 0;
      let t2 = 0;
      for (let j = 0; j < q; j++) {
        const i0 = i + j;
        const i1 = i0 + q;
        const i2 = i1 + q;
        const i3 = i2 + q;

        const wr1 = cos[t1], wi1 = sinArr[t1];
        const wr2 = cos[t2], wi2 = sinArr[t2];

        const r0 = re[i0], m0 = im[i0];
        const r1 = re[i1], m1 = im[i1];
        const vr1 = r1 * wr1 - m1 * wi1;
        const vi1 = r1 * wi1 + m1 * wr1;
        const a0r = r0 + vr1, a0i = m0 + vi1;
        const a1r = r0 - vr1, a1i = m0 - vi1;

        const r2 = re[i2], m2 = im[i2];
        const r3 = re[i3], m3 = im[i3];
        const vr3 = r3 * wr1 - m3 * wi1;
        const vi3 = r3 * wi1 + m3 * wr1;
        const a2r = r2 + vr3, a2i = m2 + vi3;
        const a3r = r2 - vr3, a3i = m2 - vi3;

        const u2r = a2r * wr2 - a2i * wi2;
        const u2i = a2r * wi2 + a2i * wr2;
        const v3r = a3r * wr2 - a3i * wi2;
        const v3i = a3r * wi2 + a3i * wr2;
        const u3r = s * v3i;
        const u3i = -s * v3r;

        re[i0] = a0r + u2r; im[i0] = a0i + u2i;
        re[i2] = a0r - u2r; im[i2] = a0i - u2i;
        re[i1] = a1r + u3r; im[i1] = a1i + u3i;
        re[i3] = a1r - u3r; im[i3] = a1i - u3i;

        t1 += step1;
        t2 += step2;
      }
    }
  }
  if (size <= n) {
    const half = size >> 1;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      let tIdx = 0;
      for (let j = 0; j < half; j++) {
        const u = i + j;
        const v = u + half;
        const wr = cos[tIdx];
        const wi = sinArr[tIdx];
        const rv = re[v];
        const iv = im[v];
        const vr = rv * wr - iv * wi;
        const vi = rv * wi + iv * wr;
        re[v] = re[u] - vr;
        im[v] = im[u] - vi;
        re[u] += vr;
        im[u] += vi;
        tIdx += step;
      }
    }
  }
  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

export function fftInPlace(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  const plan = getPlan(n);
  const { bitRev } = plan;
  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (i < j) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }
  fftStagesInPlace(re, im, plan, inverse);
}

export function rfftWindowedInto(
  x: Float64Array,
  srcOffset: number,
  win: Float64Array,
  nFft: number,
  zRe: Float64Array,
  zIm: Float64Array,
  reOut: Float64Array,
  imOut: Float64Array,
  dstOffset = 0
): void {
  const m = nFft >> 1;
  const plan = getPlan(m);
  const { bitRev } = plan;
  for (let i = 0; i < m; i++) {
    const p = i << 1;
    const j = bitRev[i];
    zRe[j] = x[srcOffset + p] * win[p];
    zIm[j] = x[srcOffset + p + 1] * win[p + 1];
  }
  fftStagesInPlace(zRe, zIm, plan, false);
  const { cos, sin } = getRealTwiddle(nFft);
  reOut[dstOffset] = zRe[0] + zIm[0];
  imOut[dstOffset] = 0;
  reOut[dstOffset + m] = zRe[0] - zIm[0];
  imOut[dstOffset + m] = 0;
  for (let k = 1; k < m; k++) {
    const mk = m - k;
    const a = zRe[k], b = zIm[k], c = zRe[mk], d = zIm[mk];
    const eRe = 0.5 * (a + c);
    const eIm = 0.5 * (b - d);
    const oRe = 0.5 * (b + d);
    const oIm = 0.5 * (c - a);
    const wr = cos[k], wi = sin[k];
    reOut[dstOffset + k] = eRe + wr * oRe - wi * oIm;
    imOut[dstOffset + k] = eIm + wr * oIm + wi * oRe;
  }
}

export function rfftInto(
  x: Float64Array,
  copyLenRaw: number,
  nFft: number,
  zRe: Float64Array,
  zIm: Float64Array,
  reOut: Float64Array,
  imOut: Float64Array,
  srcOffset = 0
): void {
  const m = nFft >> 1;
  const copyLen = Math.min(copyLenRaw, nFft);
  const pairs = copyLen >> 1;
  for (let i = 0; i < pairs; i++) {
    const p = srcOffset + (i << 1);
    zRe[i] = x[p];
    zIm[i] = x[p + 1];
  }
  let fillStart = pairs;
  if (copyLen & 1) {
    zRe[pairs] = x[srcOffset + copyLen - 1];
    zIm[pairs] = 0;
    fillStart = pairs + 1;
  }
  for (let i = fillStart; i < m; i++) {
    zRe[i] = 0;
    zIm[i] = 0;
  }
  fftInPlace(zRe, zIm, false);
  const { cos, sin } = getRealTwiddle(nFft);
  reOut[0] = zRe[0] + zIm[0];
  imOut[0] = 0;
  reOut[m] = zRe[0] - zIm[0];
  imOut[m] = 0;
  for (let k = 1; k < m; k++) {
    const mk = m - k;
    const a = zRe[k], b = zIm[k], c = zRe[mk], d = zIm[mk];
    const eRe = 0.5 * (a + c);
    const eIm = 0.5 * (b - d);
    const oRe = 0.5 * (b + d);
    const oIm = 0.5 * (c - a);
    const wr = cos[k], wi = sin[k];
    reOut[k] = eRe + wr * oRe - wi * oIm;
    imOut[k] = eIm + wr * oIm + wi * oRe;
  }
}

export function rfft(x: Float64Array, nFft: number): { re: Float64Array; im: Float64Array } {
  const m = nFft >> 1;
  const re = new Float64Array(m + 1);
  const im = new Float64Array(m + 1);
  const zRe = new Float64Array(m);
  const zIm = new Float64Array(m);
  rfftInto(x, x.length, nFft, zRe, zIm, re, im);
  return { re, im };
}

export function irfftInto(
  reHalf: Float64Array,
  imHalf: Float64Array,
  nFft: number,
  zRe: Float64Array,
  zIm: Float64Array,
  out: Float64Array
): void {
  const m = nFft >> 1;
  const { cos, sin } = getRealTwiddle(nFft);
  zRe[0] = 0.5 * (reHalf[0] + reHalf[m]);
  zIm[0] = 0.5 * (reHalf[0] - reHalf[m]);
  for (let k = 1; k < m; k++) {
    const mk = m - k;
    const a = reHalf[k], b = imHalf[k], c = reHalf[mk], d = imHalf[mk];
    const eRe = 0.5 * (a + c);
    const eIm = 0.5 * (b - d);
    const dRe = 0.5 * (a - c);
    const dIm = 0.5 * (b + d);
    const wr = cos[k], wi = sin[k];
    const oRe = wr * dRe + wi * dIm;
    const oIm = wr * dIm - wi * dRe;
    zRe[k] = eRe - oIm;
    zIm[k] = eIm + oRe;
  }
  fftInPlace(zRe, zIm, true);
  for (let i = 0; i < m; i++) {
    out[i << 1] = zRe[i];
    out[(i << 1) | 1] = zIm[i];
  }
}

export function irfft(reHalf: Float64Array, imHalf: Float64Array, nFft: number): Float64Array {
  const m = nFft >> 1;
  const zRe = new Float64Array(m);
  const zIm = new Float64Array(m);
  const out = new Float64Array(nFft);
  irfftInto(reHalf, imHalf, nFft, zRe, zIm, out);
  return out;
}

export function rfftFreqs(nFft: number, sr: number): Float64Array {
  const bins = (nFft >> 1) + 1;
  const out = new Float64Array(bins);
  const scale = sr / nFft;
  for (let k = 0; k < bins; k++) out[k] = k * scale;
  return out;
}

/** Exact match to scipy.signal.fftconvolve(x, h, mode="same") using cache-hot OLA for short kernels. */
export function fftConvolveSame(x: Float64Array, h: Float64Array): Float64Array {
  const nx = x.length;
  const nh = h.length;
  const fullLen = nx + nh - 1;
  const start = (nh - 1) >> 1;
  const directFft = nextPow2(Math.max(16, fullLen));
  const olaFft = nextPow2(Math.max(4 * nh, 4096));

  if (directFft > 32768 && olaFft < directFft && nh > 0) {
    const step = olaFft - nh + 1;
    const m = olaFft >> 1;
    const bins = m + 1;
    const H = rfft(h, olaFft);
    const xRe = new Float64Array(bins);
    const xIm = new Float64Array(bins);
    const cRe = new Float64Array(bins);
    const cIm = new Float64Array(bins);
    const zRe = new Float64Array(m);
    const zIm = new Float64Array(m);
    const yBlk = new Float64Array(olaFft);
    const out = new Float64Array(nx);

    for (let pos = 0; pos < nx; pos += step) {
      const blkLen = Math.min(step, nx - pos);
      rfftInto(x, blkLen, olaFft, zRe, zIm, xRe, xIm, pos);
      for (let k = 0; k < bins; k++) {
        cRe[k] = xRe[k] * H.re[k] - xIm[k] * H.im[k];
        cIm[k] = xRe[k] * H.im[k] + xIm[k] * H.re[k];
      }
      irfftInto(cRe, cIm, olaFft, zRe, zIm, yBlk);
      const outStart = pos - start;
      const i0 = Math.max(0, -outStart);
      const i1 = Math.min(olaFft, nx - outStart);
      for (let i = i0; i < i1; i++) out[outStart + i] += yBlk[i];
    }
    return out;
  }

  const X = rfft(x, directFft);
  const H = rfft(h, directFft);
  const bins = X.re.length;
  const cRe = new Float64Array(bins);
  const cIm = new Float64Array(bins);
  for (let k = 0; k < bins; k++) {
    cRe[k] = X.re[k] * H.re[k] - X.im[k] * H.im[k];
    cIm[k] = X.re[k] * H.im[k] + X.im[k] * H.re[k];
  }
  const full = irfft(cRe, cIm, directFft);
  return full.slice(start, start + nx);
}
