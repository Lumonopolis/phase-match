import type { CombSpectrum, PhaseMatchResult } from "@lumonopolis/phase-match";

interface Signals {
  left: Float64Array;
  right: Float64Array;
  sr: number;
  azimuth: boolean;
  result: PhaseMatchResult | null;
  second?: PhaseMatchResult | null;
  specUnaligned: CombSpectrum | null;
  specStatic: CombSpectrum | null;
  specAligned: CombSpectrum | null;
  staticDelayMs: number;
  ab: "unaligned" | "static" | "aligned";
}

const INK = "#1e201f", ORANGE = "#e4572e", PHOS = "#e8f0ec";
const DIM = "rgba(232,240,236,.38)", GRID = "rgba(232,240,236,.14)";
const TAU = Math.PI * 2, ARC = 44 * Math.PI / 180;
const capture = new URLSearchParams(location.search).has("headless");
const limit = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(v, hi));
const filtered = new WeakMap<Float64Array, { sr: number; samples: Float64Array }>();

function tapeBand(input: Float64Array, sr: number) {
  const cached = filtered.get(input);
  if (cached?.sr === sr) return cached.samples;
  const low = 2000 / sr, high = Math.min(12000 / sr, 0.45);
  const taps = new Float64Array(33);
  taps[0] = 2 * (high - low);
  let gain = taps[0];
  for (let k = 1; k <= 32; k++) {
    const window = 0.54 + 0.46 * Math.cos(Math.PI * k / 32);
    taps[k] = window * (Math.sin(TAU * high * k) - Math.sin(TAU * low * k)) / (Math.PI * k);
    gain += 2 * taps[k] * Math.cos(Math.PI * (high + low) * k);
  }
  const samples = new Float64Array(input.length);
  for (let i = 0; i < samples.length; i++) {
    let sum = taps[0] * input[i];
    for (let k = 1; k <= 32; k++) {
      const a = i >= k ? input[i - k] : 0;
      const b = i + k < samples.length ? input[i + k] : 0;
      sum += taps[k] * (a + b);
    }
    samples[i] = sum / gain;
  }
  filtered.set(input, { sr, samples });
  return samples;
}

let data: Signals | undefined;
let count = 0, block = 0, median = 0;
let needle = 0, speed = 0, lastFrame = 0;
let clearTrail = true, redrawComb = true;

function correlation(left: Float64Array, right: Float64Array, start: number) {
  let ll = 0, rr = 0, lr = 0;
  for (let i = start; i < start + block; i++) {
    ll += left[i] * left[i];
    rr += right[i] * right[i];
    lr += left[i] * right[i];
  }
  return ll && rr ? limit(lr / Math.sqrt(ll * rr), -1, 1) : 0;
}

export function setSignals(signals: Signals) {
  const { sr, azimuth } = signals;
  const left = azimuth ? tapeBand(signals.left, sr) : signals.left;
  const right = azimuth ? tapeBand(signals.right, sr) : signals.right;
  redrawComb = true;
  const changed = left !== data?.left || right !== data.right || sr !== data.sr;
  data = { ...signals, left, right };
  if (!changed) return;
  clearTrail = true;
  count = Math.min(left.length, right.length);
  block = Math.min(count, Math.round(sr * 0.1));
  const readings = [];
  for (let i = 0; block && i + block <= count; i += block) readings.push(correlation(left, right, i));
  readings.sort((a, b) => a - b);
  const mid = readings.length >> 1;
  median = !readings.length ? 0 : readings.length % 2 ? readings[mid] : (readings[mid - 1] + readings[mid]) / 2;
}

function advance(target: number, dt: number) {
  const decay = 1 / 0.3, damping = 0.8;
  const omega = decay * Math.sqrt(1 - damping ** 2) / damping;
  const e = Math.exp(-decay * dt), c = Math.cos(omega * dt), s = Math.sin(omega * dt);
  const offset = needle - target, b = (speed + decay * offset) / omega;
  needle = target + e * (offset * c + b * s);
  speed = e * omega * (b * c - offset * s) - decay * (needle - target);
}

type Ctx = CanvasRenderingContext2D;
type Color = string | CanvasGradient;

function surface(canvas: HTMLCanvasElement, w: number, h: number, scale: number) {
  const width = Math.round(w * scale), height = Math.round(h * scale);
  const resized = canvas.width !== width || canvas.height !== height;
  if (resized) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  return { canvas, ctx, w, h, scale, resized };
}

function screen(id: string) {
  const canvas = document.getElementById(id) as HTMLCanvasElement;
  return surface(canvas, canvas.clientWidth, canvas.clientHeight, Math.max(devicePixelRatio, capture ? 3 : 1));
}

type Screen = ReturnType<typeof screen>;

function stroke(ctx: Ctx, color: Color, width: number, dash: number[] = []) {
  ctx.setLineDash(dash);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function line(ctx: Ctx, x: number, y: number, xx: number, yy: number, color: Color, width: number, dash?: number[]) {
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(xx, yy);
  stroke(ctx, color, width, dash);
}

function disc(ctx: Ctx, x: number, y: number, radius: number, color: Color) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, TAU);
  ctx.fillStyle = color;
  ctx.fill();
}

function label(ctx: Ctx, text: string, x: number, y: number, color = DIM, size = 11, align: CanvasTextAlign = "center", font = "DDC") {
  ctx.font = `700 ${size}px ${font}, sans-serif`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
}

function meter({ canvas, ctx, w, h, scale }: Screen, { azimuth, sr }: Signals) {
  if (w < 100 || h < 60) return;
  const cx = w / 2, shelf = h * 0.09, foot = h - shelf;
  const radius = Math.min(h * 0.99, (cx - 14) / Math.sin(ARC) - 28);
  const cy = Math.max(h, h * 0.25 + radius);
  const paper = ctx.createRadialGradient(cx, h * 0.35, 0, cx, h * 0.35, w * 0.75);
  paper.addColorStop(0, "#f7f6f1");
  paper.addColorStop(1, "#e7e5dc");
  ctx.fillStyle = paper;
  ctx.fillRect(0, 0, w, h);
  const arc = (r: number, end: number, color: Color, width: number) => {
    ctx.beginPath();
    ctx.arc(cx, cy, r, -Math.PI / 2 - ARC, -Math.PI / 2 + end);
    stroke(ctx, color, width);
  };
  const mirror = ctx.createLinearGradient(0, cy - radius + 8, 0, cy - (radius - 20) * Math.cos(ARC));
  mirror.addColorStop(0, "#eef1ee");
  mirror.addColorStop(0.4, "#9ba09b");
  mirror.addColorStop(1, "#e4e6e2");
  arc(radius + 2, 0, ORANGE, 7);
  arc(radius - 14, ARC, mirror, 9);
  arc(radius - 2, ARC, INK, 1.4);
  for (let tick = -10; tick <= 10; tick++) {
    const major = tick % 5 === 0;
    const a = ARC * tick / 10, sin = Math.sin(a), cos = Math.cos(a);
    const len = radius + (major ? 13 : 7);
    line(ctx, cx + (radius - 2) * sin, cy - (radius - 2) * cos, cx + len * sin, cy - len * cos, INK, major ? 1.8 : 1);
    if (major) {
      const value = tick === 0 ? "0" : (tick < 0 ? "−" : "+") + (Math.abs(tick) === 10 ? "1" : ".5");
      label(ctx, value, cx + (radius + 28) * sin, cy - (radius + 28) * cos, tick < 0 ? ORANGE : INK, w < 400 ? 15 : 18, "center", "DDX");
    }
  }
  ctx.letterSpacing = "2px";
  const large = h > 250;
  const lettering = large ? 18.25 : 12;
  const baseline = h * (large ? 0.61 : 0.63);
  label(ctx, "CORRELATION", cx, baseline, INK, lettering);
  const band = azimuth ? "2–" + Number(Math.min(12, sr * 0.00045).toFixed(1)) + " kHz" : "";
  if (band) label(ctx, band, cx, baseline + (large ? 25 : 19), ORANGE, lettering);
  ctx.letterSpacing = "0px";
  const a = ARC * limit(needle, -1.04, 1.04);
  ctx.save();
  ctx.shadowBlur = 3 * scale;
  ctx.shadowOffsetX = 1.5 * scale;
  ctx.shadowOffsetY = 2.5 * scale;
  ctx.shadowColor = "rgba(0,0,0,.35)";
  ctx.lineCap = "round";
  line(ctx, cx, cy, cx + (radius + 8) * Math.sin(a), cy - (radius + 8) * Math.cos(a), "#171818", 2.2);
  ctx.restore();
  ctx.fillStyle = "#171818";
  ctx.fillRect(0, foot, w, shelf);
  line(ctx, 0, foot, w, foot, "#3a3c3b", 1.5);
  const screw = ctx.createLinearGradient(cx, foot, cx, h);
  screw.addColorStop(0, "#e4e6e2");
  screw.addColorStop(1, "#5d615d");
  disc(ctx, cx, foot + shelf / 2, shelf * 0.3, screw);
  line(ctx, cx - shelf * 0.22, foot + shelf * 0.42, cx + shelf * 0.22, foot + shelf * 0.58, INK, 1.6);
  canvas.dataset.correlation = needle.toFixed(5);
  canvas.dataset.median = median.toFixed(5);
  canvas.setAttribute("aria-label", `Correlation ${band} ${limit(needle, -1, 1).toFixed(2)}`);
}

const dots = document.createElement("canvas");

function goniometer({ ctx, w, h, scale }: Screen, input: Signals, sample: number, playing: boolean) {
  const r = Math.min(w, h) / 2;
  if (!r) return;
  const trail = surface(dots, w, h, scale).ctx;
  const { left, right } = input;
  const length = Math.min(count, 1200);
  const start = limit(sample - 600, 0, count - length);
  let energy = 0;
  for (let i = start; i < start + length; i++) energy += 2 * (left[i] ** 2 + right[i] ** 2);
  const gain = energy ? 0.42 * r * Math.sqrt(length / energy) : 0;
  if (clearTrail || !playing) trail.clearRect(0, 0, w, h);
  else {
    trail.globalCompositeOperation = "destination-in";
    trail.fillStyle = "rgba(255,255,255,.75)";
    trail.fillRect(0, 0, w, h);
  }
  clearTrail = false;
  trail.globalCompositeOperation = "lighter";
  for (let i = start; i < start + length; i++) {
    const x = r + (right[i] - left[i]) * gain, y = r - (left[i] + right[i]) * gain;
    disc(trail, x, y, 2.6, "rgba(232,240,236,.08)");
    trail.fillStyle = "rgba(232,240,236,.55)";
    trail.fillRect(x - 0.6, y - 0.6, 1.2, 1.2);
  }
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  disc(ctx, r, r, r, "#0a0c0c");
  ctx.clip();
  for (let i = 0; i < 4; i++) {
    const dx = Math.cos(i * Math.PI / 4) * r, dy = Math.sin(i * Math.PI / 4) * r;
    line(ctx, r - dx, r - dy, r + dx, r + dy, GRID, 1);
  }
  for (const fraction of [0.33, 0.66]) {
    ctx.beginPath();
    ctx.arc(r, r, r * fraction, 0, TAU);
    stroke(ctx, GRID, 1);
  }
  ctx.drawImage(dots, 0, 0, w, h);
  const sheen = ctx.createRadialGradient(r * 0.7, r * 0.5, 0, r, r, r);
  sheen.addColorStop(0, "rgba(255,255,255,.07)");
  sheen.addColorStop(0.5, "transparent");
  disc(ctx, r, r, r, sheen);
  ctx.restore();
}

const LEFT = 40, TOP = 27, BOTTOM = 23;
const rightPad = (multi: boolean) => multi ? 26 : 14;

function graticule({ ctx, w, h }: Screen, title: string, right: number) {
  ctx.clearRect(0, 0, w, h);
  ctx.letterSpacing = "1px";
  label(ctx, title, 12, 14, "rgba(232,240,236,.6)", 11, "left");
  ctx.letterSpacing = "0px";
  const bottom = h - BOTTOM;
  ctx.setLineDash([]);
  ctx.strokeStyle = "rgba(232,240,236,.22)";
  ctx.strokeRect(LEFT + 0.5, TOP + 0.5, right - LEFT - 1, bottom - TOP - 1);
}

function trace(ctx: Ctx, color: string, width: number, dash: number[] = []) {
  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  if (color === PHOS) stroke(ctx, "rgba(232,240,236,.18)", width + 5, dash);
  stroke(ctx, color, width, dash);
  ctx.restore();
}

function signed(value: number, digits = 0) {
  const n = Number(value.toFixed(digits));
  return (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n).toFixed(digits);
}

function delayScale(min: number, max: number, minSpan: number) {
  const mid = (max + min) / 2;
  const span = Math.max(minSpan, (max - min) * 1.08);
  const base = 10 ** Math.floor(Math.log10(span / 5));
  for (const m of [1, 2, 2.5, 5, 10, 20, 25]) {
    const step = m * base;
    let low = Math.floor((mid - span / 2) / step);
    let high = Math.ceil((mid + span / 2) / step);
    if (high - low > 5) continue;
    while (high - low < 3) {
      if (mid - low * step < high * step - mid) low--;
      else high++;
    }
    return {low, high, step};
  }
  throw new RangeError("Invalid delay range");
}

function delay(monitor: Screen, input: Signals, pos: number) {
  const { ctx, w, h } = monitor;
  const { result, second, staticDelayMs } = input;
  const right = w - rightPad(!!second), duration = count / input.sr;
  graticule(monitor, "DELAY  MS", right);
  if (!result || !duration) return;
  const series = second ? [result, second] : [result];
  let lo = second ? Infinity : staticDelayMs;
  let hi = second ? -Infinity : staticDelayMs;
  for (const { delayMs } of series) {
    for (const v of delayMs) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  }
  const axis = delayScale(lo, hi, input.azimuth ? 0.6 : 1.5);
  const x = (seconds: number) => LEFT + (right - LEFT) * limit(seconds / duration, 0, 1);
  const y = (ms: number) => TOP + (h - BOTTOM - TOP) * (axis.high - ms / axis.step) / (axis.high - axis.low);
  for (let i = axis.low; i <= axis.high; i++) {
    const v = i * axis.step;
    const digits = Number.isInteger(axis.step) ? 0 : Number.isInteger(axis.step * 10) ? 1 : 2;
    line(ctx, LEFT, y(v), right, y(v), GRID, 1, [1, 3]);
    label(ctx, signed(v, digits), LEFT - 6, y(v), DIM, 11, "right");
  }
  const step = 10 ** Math.floor(Math.log10(duration / 5));
  const tick = step * [1, 2, 5, 10].find(m => m * step >= duration / 6)!;
  for (let i = 0; i * tick <= duration; i++) {
    line(ctx, x(i * tick), TOP, x(i * tick), h - BOTTOM, GRID, 1, [1, 3]);
    label(ctx, Number((i * tick).toPrecision(4)) + "s", x(i * tick), h - 11, DIM, 11, i * tick > duration * 0.96 ? "right" : "center");
  }
  if (!second) line(ctx, LEFT, y(staticDelayMs), right, y(staticDelayMs), DIM, 1.4, [5, 4]);
  const playX = x(pos);
  line(ctx, playX, TOP, playX, h - BOTTOM, "rgba(232,240,236,.75)", 1.2);
  let previousEnd = -Infinity;
  series.forEach(({ delayMs: values, delayTimesS: times }, index) => {
    if (!times.length) return;
    let playY = y(values[0]);
    ctx.beginPath();
    ctx.moveTo(LEFT, playY);
    for (let i = 0; i < times.length; i++) {
      ctx.lineTo(x(times[i]), y(values[i]));
      if (times[i] <= pos) {
        const dt = times[i + 1] - times[i];
        playY = dt > 0 ? y(values[i] + (values[i + 1] - values[i]) * limit((pos - times[i]) / dt, 0, 1)) : y(values[i]);
      }
    }
    const end = y(values[values.length - 1]);
    ctx.lineTo(right, end);
    trace(ctx, PHOS, 2.1, index ? [11, 6] : []);
    disc(ctx, playX, playY, 3.6, PHOS);
    if (second) {
      const offset = Math.abs(end - previousEnd) < 13 ? (end >= previousEnd ? 13 : -13) : 0;
      label(ctx, "L" + (index + 1), right + 13, end + offset, PHOS);
      previousEnd = end;
    }
  });
}

function comb(monitor: Screen, input: Signals) {
  const { ctx, w, h } = monitor;
  const right = w - 16;
  graticule(monitor, "COMB  DB", right);
  const { specAligned, specStatic, specUnaligned } = input;
  if (!specAligned || !specStatic || !specUnaligned) return;
  const curves = { unaligned: specUnaligned, static: specStatic, aligned: specAligned };
  const last = specAligned.freqsHz.length - 1;
  const low = specAligned.freqsHz[0], high = specAligned.freqsHz[last];
  if (!(high > low)) return;
  let floor = -6;
  for (const { ratioDb } of Object.values(curves)) {
    for (const v of ratioDb) floor = Math.min(floor, Math.floor(v / 3) * 3);
  }
  const x = (hz: number) => LEFT + (right - LEFT) * Math.log(hz / low) / Math.log(high / low);
  const y = (db: number) => TOP + (h - TOP - BOTTOM) * (4 - db) / (4 - floor);
  const interval = 3 * Math.max(1, Math.ceil((3 - floor) * 14 / (3 * (h - TOP - BOTTOM))));
  for (let db = 3; db >= floor; db -= interval) {
    line(ctx, LEFT, y(db), right, y(db), db === 3 ? DIM : GRID, 1, db === 3 ? [2, 3] : [1, 3]);
    label(ctx, signed(db), LEFT - 6, y(db), DIM, 11, "right");
  }
  for (const hz of [125, 250, 500, 1000, 2000, 4000, 8000]) {
    if (hz > high || hz < low) continue;
    line(ctx, x(hz), TOP, x(hz), h - BOTTOM, GRID, 1, [1, 3]);
    label(ctx, hz >= 1000 ? hz / 1000 + "k" : String(hz), x(hz), h - 11);
  }
  const draw = (mode: Signals["ab"]) => {
    const { freqsHz, ratioDb } = curves[mode];
    const active = mode === input.ab;
    ctx.beginPath();
    for (let i = 0; i < freqsHz.length; i++) ctx.lineTo(x(freqsHz[i]), y(ratioDb[i]));
    const color = mode === "unaligned" ? ORANGE : mode === "static" ? DIM : PHOS;
    trace(ctx, color, active ? 2.3 : mode === "aligned" ? 1.9 : 1.4, mode === "static" ? [4, 4] : []);
  };
  for (const mode of ["unaligned", "static", "aligned"] as const) {
    if (mode !== input.ab) draw(mode);
  }
  draw(input.ab);
}

export function seekFraction(clientX: number) {
  const canvas = document.getElementById("traj-canvas")!;
  const rect = canvas.getBoundingClientRect();
  const x = (clientX - rect.left) * canvas.clientWidth / rect.width;
  return limit((x - LEFT) / (canvas.clientWidth - LEFT - rightPad(!!data?.second)), 0, 1);
}

export function drawAll(posSec: number, playing: boolean, dt?: number) {
  if (!data || !count) return;
  const now = performance.now() / 1000;
  const sample = limit(Math.round(posSec * data.sr), 0, count - 1);
  if (playing) {
    const start = limit(sample - (block >> 1), 0, count - block);
    advance(correlation(data.left, data.right, start), dt ?? limit(now - lastFrame, 0, 0.1));
  } else {
    needle = median;
    speed = 0;
  }
  lastFrame = now;
  meter(screen("meter"), data);
  goniometer(screen("gonio"), data, sample, playing);
  delay(screen("traj-canvas"), data, posSec);
  const spectrum = screen("spec-canvas");
  if (spectrum.resized || redrawComb || !playing) comb(spectrum, data);
  redrawComb = false;
}
