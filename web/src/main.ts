import { adjust, drum, lever, selector } from "./controls";
import { drawAll as drawInstruments, seekFraction, setSignals } from "./instruments";
import {
  alignMultimic,
  alignPair,
  computeCombSpectrum,
  decodeWav,
  encodeWav,
  extractRiffBextAndRate,
  formatTrajectoryJson,
  parseBextTimeReference,
  resampleLinearSinc,
  rescaleBextChunk,
  staticGccPhatBaseline,
  type AlignMode,
  type CombSpectrum,
  type MultiMicResult,
  type PhaseMatchResult,
} from "@lumonopolis/phase-match";

type PresetId = "boom" | "multimic" | "ami" | "azimuth" | "custom";
type AbMode = "unaligned" | "static" | "aligned";

interface StudioState {
  preset: PresetId;
  mode: AlignMode;
  dynamicPhase: boolean;
  ab: AbMode;
  mono: boolean;
  sr: number;
  ref: Float64Array | null;
  tgt: Float64Array | null;
  lavs: Float64Array[] | null;
  refBext: Uint8Array | null;
  tgtBext: Uint8Array | null;
  staticTgt: Float64Array | null;
  staticDelayMs: number;
  result: PhaseMatchResult | null;
  mmResult: MultiMicResult | null;
  mmStaticMix: Float64Array | null;
  specUnaligned: CombSpectrum | null;
  specStatic: CombSpectrum | null;
  specAligned: CombSpectrum | null;
  playing: boolean;
  playOffset: number;
  playStartCtxTime: number;
}

const state: StudioState = {
  preset: "boom",
  mode: "dynamic",
  dynamicPhase: true,
  ab: "aligned",
  mono: false,
  sr: 48000,
  ref: null,
  tgt: null,
  lavs: null,
  refBext: null,
  tgtBext: null,
  staticTgt: null,
  staticDelayMs: 0,
  result: null,
  mmResult: null,
  mmStaticMix: null,
  specUnaligned: null,
  specStatic: null,
  specAligned: null,
  playing: false,
  playOffset: 0,
  playStartCtxTime: 0,
};

let audioCtx: AudioContext | null = null;
let sourceNode: AudioBufferSourceNode | null = null;
let rafId = 0;
let messageTimer = 0;
let phaseDebounce = 0;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const trajCanvas = $<HTMLCanvasElement>("traj-canvas");
const playBtn = $<HTMLButtonElement>("play-btn");
const monoBtn = $<HTMLButtonElement>("mono-btn");
const dynPhaseBtn = $<HTMLButtonElement>("dyn-phase-btn");
const sBlend = adjust("s-blend", 50);
const sPhase = adjust("s-phase", 100);
const source = selector("source", "preset", 43);
const monitor = selector("monitor", "ab", 58);
const mode = selector("mode", "mode", 55);
const mono = lever(monoBtn);
const dynamic = lever(dynPhaseBtn);
const descriptor = $("status").textContent;
let lavSums: Record<AbMode, Float64Array> | null = null;

function clearMessage() {
  window.clearTimeout(messageTimer);
  $("status").textContent = descriptor;
  $("status").classList.remove("message");
}

function message(msg: string) {
  const status = $("status");
  status.textContent = msg;
  status.classList.add("message");
  window.clearTimeout(messageTimer);
  messageTimer = window.setTimeout(clearMessage, 2500);
}

function getBlend(): number {
  return Number(sBlend.value) / 100;
}

function getPhaseStrength(): number {
  return Number(sPhase.value) / 100;
}

function syncModeUi() {
  document.querySelector<HTMLButtonElement>("[data-mode=azimuth]")!.disabled = Boolean(state.lavs);
  source(state.preset);
  mode(state.mode);
  $("dl-aligned-lbl").textContent = state.mode === "azimuth" ? "STEREO" : "ALIGNED";
  $("dl-aligned").title = state.lavs ? "Aligned Lav 1" : "Aligned audio";
  dynamic(state.mode === "dynamic" && state.dynamicPhase);
  dynPhaseBtn.disabled = state.mode !== "dynamic";
}

function syncSignals() {
  const {ref, tgt, sr, result, mmResult, ab, staticTgt, staticDelayMs, specUnaligned, specStatic, specAligned} = state;
  monitor(ab);
  if (!ref || !tgt || !result) return;
  const right = lavSums ? lavSums[ab] : ab === "unaligned" ? tgt : ab === "static" ? staticTgt : result.alignedTarget;
  if (!right) return;
  setSignals({left: mmResult && ab === "aligned" ? mmResult.alignedBoom : ref, right, sr,
    azimuth: state.mode === "azimuth", result, second: mmResult?.lavResults[1], ab,
    staticDelayMs, specUnaligned, specStatic, specAligned});
}

function equalRmsBlend(a: Float64Array, b: Float64Array, blendB: number): Float64Array {
  const n = Math.min(a.length, b.length);
  let ea = 1e-18;
  let eb = 1e-18;
  for (let i = 0; i < n; i++) {
    ea += a[i] * a[i];
    eb += b[i] * b[i];
  }
  const ra = Math.sqrt(ea / Math.max(n, 1));
  const rb = Math.sqrt(eb / Math.max(n, 1));
  const targetRms = 0.14;
  const wa = (1 - blendB) * (targetRms / ra);
  const wb = blendB * (targetRms / rb);
  const out = new Float64Array(n);
  let pk = 0;
  for (let i = 0; i < n; i++) {
    const v = wa * a[i] + wb * b[i];
    out[i] = v;
    const av = Math.abs(v);
    if (av > pk) pk = av;
  }
  if (pk > 0.96) {
    const sc = 0.96 / pk;
    for (let i = 0; i < n; i++) out[i] *= sc;
  }
  return out;
}

function equalRmsSumMulti(tracks: Float64Array[]): Float64Array {
  const n = tracks[0].length;
  const out = new Float64Array(n);
  const targetRms = 0.14;
  const invCnt = 1 / Math.max(tracks.length, 1);
  for (const tr of tracks) {
    let e = 1e-18;
    for (let i = 0; i < n; i++) e += tr[i] * tr[i];
    const sc = (targetRms / Math.sqrt(e / Math.max(n, 1))) * invCnt;
    for (let i = 0; i < n; i++) out[i] += tr[i] * sc;
  }
  let pk = 0;
  for (let i = 0; i < n; i++) pk = Math.max(pk, Math.abs(out[i]));
  if (pk > 0.96) {
    const sc = 0.96 / pk;
    for (let i = 0; i < n; i++) out[i] *= sc;
  }
  return out;
}

function getMonitorChannels(): { left: Float64Array; right: Float64Array } | null {
  if (state.lavs && state.ref && state.mmResult && state.mmStaticMix) {
    const mix =
      state.ab === "unaligned"
        ? equalRmsSumMulti([state.ref, ...state.lavs])
        : state.ab === "static"
          ? state.mmStaticMix
          : equalRmsSumMulti([state.mmResult.alignedBoom, ...state.mmResult.alignedLavs]);
    return { left: mix, right: mix };
  }
  if (!state.ref || !state.tgt || !state.result || !state.staticTgt) return null;
  const tgt = state.ab === "unaligned" ? state.tgt : state.ab === "static" ? state.staticTgt : state.result.alignedTarget;

  if (state.mode === "azimuth" && !state.mono) {
    return { left: state.ref, right: tgt };
  }
  const sum = equalRmsBlend(state.ref, tgt, state.mode === "azimuth" ? 0.5 : getBlend());
  return { left: sum, right: sum };
}

function runSolve(recomputeDelay: boolean) {
  if (state.lavs && state.ref) {
    if (state.mode === "azimuth") state.mode = "dynamic";
    const phaseStr = getPhaseStrength();
    const isStatic = state.mode === "static";
    const n = state.ref.length;
    const rawLavSum = new Float64Array(n);
    for (let j = 0; j < state.lavs.length; j++) {
      for (let i = 0; i < n; i++) rawLavSum[i] += state.lavs[j][i];
    }

    if (isStatic) {
      const t0 = performance.now();
      const staticPairResults = state.lavs.map((lv) =>
        alignPair(state.ref!, lv, state.sr, {
          mode: "static",
          spectralPhase: phaseStr > 0,
          dynamicPhase: false,
          phaseStrength: phaseStr,
        })
      );
      const statAlignedLavs = staticPairResults.map((r) => r.alignedTarget);
      const alLavSum = new Float64Array(n);
      for (const al of statAlignedLavs) for (let i = 0; i < n; i++) alLavSum[i] += al[i];
      const rawMix = equalRmsSumMulti([state.ref, ...state.lavs]);
      const stMix = equalRmsSumMulti([state.ref, ...statAlignedLavs]);
      const bandGain = (tracks: Float64Array[]) => {
        const lavSum = new Float64Array(n);
        for (let j = 1; j < tracks.length; j++) {
          for (let i = 0; i < n; i++) lavSum[i] += tracks[j][i];
        }
        const sp = computeCombSpectrum(state.ref!, lavSum, state.sr);
        let acc = 0;
        let cnt = 0;
        for (let b = 0; b < sp.freqsHz.length; b++) {
          if (sp.freqsHz[b] >= 150 && sp.freqsHz[b] <= 4500) {
            acc += sp.ratioDb[b];
            cnt++;
          }
        }
        return cnt > 0 ? acc / cnt : 0;
      };
      const gainBefore = bandGain([state.ref, ...state.lavs]);
      const gainAfter = bandGain([state.ref, ...statAlignedLavs]);
      state.mmStaticMix = stMix;
      state.mmResult = {
        strategy: "lavs_to_boom",
        alignedBoom: state.ref,
        alignedLavs: statAlignedLavs,
        alignedMix: stMix,
        unalignedMix: rawMix,
        lavResults: staticPairResults,
        dominanceMasks: state.lavs.map(() => new Float64Array(1).fill(1)),
        crosstalkRejectedPct: state.lavs.map(() => 0),
        boomDelayMs: null,
        mixGainBeforeDb: gainBefore,
        mixGainAfterDb: gainAfter,
        solveTimeMs: performance.now() - t0,
      };
      state.result = staticPairResults[0];
      if (recomputeDelay || !state.specUnaligned) {
        state.specUnaligned = computeCombSpectrum(state.ref, rawLavSum, state.sr);
      }
      state.specStatic = computeCombSpectrum(state.ref, alLavSum, state.sr);
      state.specAligned = state.specStatic;
      state.staticDelayMs = 0;
      lavSums = {unaligned: rawLavSum, static: alLavSum, aligned: alLavSum};
      updateReadouts();
      drawAll();
      publishDebugState();
      return;
    }

    const mm = alignMultimic(state.ref, state.lavs, state.sr, {
      strategy: "lavs_to_boom",
      spectralPhase: phaseStr > 0,
      dynamicPhase: state.dynamicPhase,
      phaseStrength: phaseStr,
    });
    state.mmResult = mm;
    state.result = mm.lavResults[0];
    const alLavSum = new Float64Array(n);
    for (let j = 0; j < state.lavs.length; j++) {
      for (let i = 0; i < n; i++) {
        alLavSum[i] += mm.alignedLavs[j][i];
      }
    }
    if (recomputeDelay || !state.mmStaticMix) {
      const statLavs = state.lavs.map((lv) => staticGccPhatBaseline(state.ref!, lv, state.sr, 25.0).aligned);
      state.mmStaticMix = equalRmsSumMulti([state.ref, ...statLavs]);
      const stLavSum = new Float64Array(n);
      for (const sl of statLavs) for (let i = 0; i < n; i++) stLavSum[i] += sl[i];
      state.specUnaligned = computeCombSpectrum(state.ref, rawLavSum, state.sr);
      lavSums = {unaligned: rawLavSum, static: stLavSum, aligned: alLavSum};
      state.specStatic = computeCombSpectrum(state.ref, stLavSum, state.sr);
      state.staticDelayMs = 0;
    }
    if (lavSums) lavSums.aligned = alLavSum;
    state.specAligned = computeCombSpectrum(state.ref, alLavSum, state.sr);
    updateReadouts();
    drawAll();
    publishDebugState();
    return;
  }

  if (!state.ref || !state.tgt) return;
  lavSums = null;
  state.mmResult = null;
  state.mmStaticMix = null;
  const phaseStr = getPhaseStrength();
  const blend = getBlend();
  const cachedDelay =
    !recomputeDelay && state.result
      ? {
          delayTimesS: state.result.delayTimesS,
          delayMs: state.result.delayMs,
          confidence: state.result.confidence,
          polarity: state.result.polarity,
          timeAlignedTarget: state.result.timeAlignedTarget,
        }
      : undefined;

  const res = alignPair(state.ref, state.tgt, state.sr, {
    mode: state.mode,
    spectralPhase: phaseStr > 0,
    dynamicPhase: state.dynamicPhase,
    phaseStrength: phaseStr,
    blendTarget: blend,
    cachedDelay,
  });
  state.result = res;

  if (recomputeDelay || !state.staticTgt) {
    const fLo = state.mode === "azimuth" ? 200 : 150;
    const fHi = state.mode === "azimuth" ? Math.min(10000, state.sr * 0.44) : Math.min(4500, state.sr * 0.44);
    const maxD = state.mode === "azimuth" ? 3.0 : 55.0;
    const st = staticGccPhatBaseline(state.ref, state.tgt, state.sr, maxD, fLo, fHi);
    state.staticTgt = st.aligned;
    state.staticDelayMs = st.delayMs;
    state.specUnaligned = computeCombSpectrum(state.ref, state.tgt, state.sr);
    state.specStatic = computeCombSpectrum(state.ref, st.aligned, state.sr);
  }
  state.specAligned = computeCombSpectrum(state.ref, res.alignedTarget, state.sr);

  updateReadouts();
  drawAll();
  publishDebugState();
}

function signed(n: number, digits = 1) {
  return (n < 0 ? "-" : "+") + Math.abs(n).toFixed(digits);
}

function updateReadouts() {
  const {result: res, mmResult: mm} = state;
  if (!res) return;
  syncSignals();
  const results = mm?.lavResults ?? [res];
  $("r-pol").setAttribute("aria-label", results.map(r => r.polarity > 0 ? "+" : "-").join("/"));
  $("r-pol").replaceChildren(...results.map(r => {
    const flag = document.createElement("i");
    flag.textContent = r.polarity > 0 ? "+" : "−";
    flag.classList.toggle("inv", r.polarity < 0);
    return flag;
  }));
  const gain = state.mode === "azimuth" ? res.metricsAfter.hfSumGainDb : res.metricsAfter.bandSumGainDb;
  drum($("r-gain"), signed(mm ? mm.mixGainAfterDb : gain));
  const delta = '<svg viewBox="0 0 10 12"><path d="M1 10L5 1l4 9Z"/></svg>';
  $("r-notch-lbl").innerHTML = mm ? delta + "GAIN DB" : "NOTCH DB";
  $("r-phi-lbl").innerHTML = mm ? "XTALK %" : "DRIFT DEG";
  $("r-phi-lbl").setAttribute("aria-label", mm ? "Crosstalk rejection, percent" : "Phase drift, degrees");
  const notch = mm ? mm.mixGainAfterDb - mm.mixGainBeforeDb : res.metricsAfter.combNotchDb - res.metricsBefore.combNotchDb;
  drum($("r-notch"), signed(notch));
  const drift = mm ? mm.crosstalkRejectedPct.reduce((a, b) => a + b, 0) / mm.lavResults.length : res.dynamicPhaseDriftDeg;
  drum($("r-phi"), String(Math.round(drift)));
  const tr = parseBextTimeReference(activeBext());
  let tc = "";
  if (tr !== null) {
    const total = tr / BigInt(state.sr);
    const days = total / 86400n;
    const hms = [total / 3600n % 24n, total / 60n % 60n, total % 60n].map(t => String(t).padStart(2, "0")).join(":");
    tc = days > 0n ? `${days}d+${hms}` : hms;
  }
  drum($("r-tc"), tc);
  trajCanvas.setAttribute("aria-valuemax", String(res.alignedTarget.length / state.sr));
}

function activeBext(): Uint8Array | null {
  if (state.tgtBext && state.tgtBext.byteLength > 0) return state.tgtBext;
  if (state.refBext && state.refBext.byteLength > 0) return state.refBext;
  return null;
}

function ensureCtx(): AudioContext {
  if (!audioCtx) audioCtx = new AudioContext({ sampleRate: state.sr });
  return audioCtx;
}

function resetAudioCtxIfSrChanged() {
  if (audioCtx && audioCtx.sampleRate !== state.sr) {
    void audioCtx.close();
    audioCtx = null;
  }
}

function stopPlayback(resetPos = false) {
  if (sourceNode) {
    try {
      sourceNode.onended = null;
      sourceNode.stop();
      sourceNode.disconnect();
    } catch {
      /* ignore */
    }
    sourceNode = null;
  }
  if (state.playing && audioCtx) {
    state.playOffset = Math.max(0, audioCtx.currentTime - state.playStartCtxTime);
  }
  state.playing = false;
  if (resetPos) state.playOffset = 0;
  window.cancelAnimationFrame(rafId);
  drawAll();
}

function startPlayback(fromSec?: number) {
  const ch = getMonitorChannels();
  if (!ch) return;
  const dur = ch.left.length / state.sr;
  let offset = fromSec !== undefined ? fromSec : state.playOffset;
  if (offset >= dur - 0.02) offset = 0;

  if (sourceNode) {
    try {
      sourceNode.onended = null;
      sourceNode.stop();
      sourceNode.disconnect();
    } catch {
      /* ignore */
    }
    sourceNode = null;
  }

  const ctx = ensureCtx();
  if (ctx.state === "suspended") void ctx.resume();

  const buf = ctx.createBuffer(2, ch.left.length, state.sr);
  const lOut = buf.getChannelData(0);
  const rOut = buf.getChannelData(1);
  for (let i = 0; i < ch.left.length; i++) {
    lOut[i] = ch.left[i];
    rOut[i] = ch.right[i];
  }

  const node = ctx.createBufferSource();
  node.buffer = buf;
  node.connect(ctx.destination);
  node.onended = () => {
    if (sourceNode === node) stopPlayback(true);
  };
  sourceNode = node;
  state.playStartCtxTime = ctx.currentTime - offset;
  state.playOffset = offset;
  state.playing = true;
  node.start(0, offset);
  window.cancelAnimationFrame(rafId);
  tickPlayhead();
}

function getPlayPos(): number {
  if (!state.ref) return 0;
  const dur = state.ref.length / state.sr;
  if (state.playing && audioCtx) {
    return Math.max(0, Math.min(dur, audioCtx.currentTime - state.playStartCtxTime));
  }
  return Math.max(0, Math.min(dur, state.playOffset));
}

function delayAt(res: PhaseMatchResult, pos: number, playing: boolean) {
  const {delayTimesS: t, delayMs: d} = res;
  if (!playing || !t.length) return res.meanDelayMs;
  let lo = 0, hi = t.length - 1;
  if (pos <= t[0]) return d[0];
  if (pos >= t[hi]) return d[hi];
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (t[mid] <= pos) lo = mid;
    else hi = mid;
  }
  return d[lo] + (d[hi] - d[lo]) * (pos - t[lo]) / (t[hi] - t[lo]);
}

function drawAll(playing = state.playing, dt?: number) {
  const t = getPlayPos();
  const tenths = Math.round(t * 10);
  const time = `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
  drum($("r-time"), time);
  playBtn.setAttribute("aria-pressed", String(playing));
  trajCanvas.setAttribute("aria-valuenow", t.toFixed(2));
  if (state.result) {
    const sampleTime = Math.round(t * 5) / 5;
    const delay = state.mmResult
      ? state.mmResult.lavResults.map(r => signed(delayAt(r, sampleTime, playing))).join("/")
      : signed(delayAt(state.result, sampleTime, playing), 2);
    drum($("r-delay"), delay);
  }
  drawInstruments(t, playing, dt);
}

function tickPlayhead() {
  if (!state.playing) return;
  drawAll();
  rafId = window.requestAnimationFrame(tickPlayhead);
}

function triggerDownload(data: Uint8Array | string, filename: string, mime: string) {
  const blob = new Blob([data as BlobPart], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function decodeBytes(
  buf: ArrayBuffer
): Promise<{ channels: Float64Array[]; mono: Float64Array; sampleRate: number; bextChunk: Uint8Array | null }> {
  const bytes = new Uint8Array(buf);
  const isRiffWave =
    bytes.byteLength >= 44 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x41 &&
    bytes[10] === 0x56 &&
    bytes[11] === 0x45;
  let fallbackBext: Uint8Array | null = null;
  let fallbackOrigSr = 0;
  if (isRiffWave) {
    try {
      const dec = decodeWav(bytes);
      return { channels: dec.channels, mono: dec.mono, sampleRate: dec.sampleRate, bextChunk: dec.meta.bextChunk };
    } catch (err) {
      if (!(err instanceof Error) || !err.message.startsWith("Unsupported WAV format")) throw err;
      const meta = extractRiffBextAndRate(bytes);
      fallbackBext = meta.bextChunk;
      fallbackOrigSr = meta.sampleRate;
    }
  }
  const tmpCtx = new AudioContext();
  try {
    const ab = await tmpCtx.decodeAudioData(buf.slice(0));
    const channels: Float64Array[] = [];
    for (let c = 0; c < ab.numberOfChannels; c++) channels.push(Float64Array.from(ab.getChannelData(c)));
    const mono = new Float64Array(ab.length);
    for (let i = 0; i < ab.length; i++) {
      let s = 0;
      for (let c = 0; c < channels.length; c++) s += channels[c][i];
      mono[i] = s / channels.length;
    }
    const bextChunk =
      fallbackBext && fallbackOrigSr > 0 ? rescaleBextChunk(fallbackBext, fallbackOrigSr, ab.sampleRate) : fallbackBext;
    return { channels, mono, sampleRate: ab.sampleRate, bextChunk };
  } finally {
    void tmpCtx.close();
  }
}

let loading = 0;

interface Scene {
  preset: PresetId;
  mode: AlignMode;
  mono: boolean;
  urls: string[];
  isStereoTape?: boolean;
  isMultiMic?: boolean;
}

async function loadScene(cfg: Scene, capture = false) {
  const request = ++loading;
  stopPlayback(true);
  clearMessage();
  source(cfg.preset);
  try {
    const decs = await Promise.all(cfg.urls.map(async url => {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`Preset HTTP ${resp.status}`);
      return decodeWav(new Uint8Array(await resp.arrayBuffer()));
    }));
    if (request !== loading) return;
    state.preset = cfg.preset;
    state.refBext = state.tgtBext = null;
    state.sr = decs[0].sampleRate;
    state.ref = cfg.isStereoTape ? decs[0].channels[0] : decs[0].mono;
    state.tgt = cfg.isStereoTape ? decs[0].channels[1] ?? state.ref : decs[1].mono;
    state.lavs = cfg.isMultiMic ? decs.slice(1).map(d => d.mono) : null;
    state.mode = cfg.mode;
    state.mono = cfg.mono;
    if (!capture) state.ab = "aligned";
    syncModeUi();
    mono(state.mono);
    resetAudioCtxIfSrChanged();
    runSolve(true);
  } catch (error) {
    if (request !== loading) return;
    source(state.preset);
    if (capture) throw error;
    message(error instanceof Error ? error.message : "Preset unavailable");
  }
}

function loadPreset(preset: PresetId) {
  if (preset === "custom") {
    $("ref-file").click();
    return;
  }
  const tape = preset === "azimuth";
  const multi = preset === "multimic";
  const tracks = tape ? ["azimuth-tape"] : multi ? ["multimic-boom", "multimic-lav1", "multimic-lav2"]
    : [preset + "-ref", preset + "-tgt"];
  return loadScene({preset, mode: tape ? "azimuth" : "dynamic", mono: tape, isStereoTape: tape, isMultiMic: multi,
    urls: tracks.map(track => `./presets/${track}.wav`)});
}

function publishDebugState() {
  const res = state.result;
  const bwfTr = parseBextTimeReference(activeBext());
  (window as unknown as Record<string, unknown>).__PHASE_MATCH_STATE__ = res
    ? {
        preset: state.preset,
        mode: state.mode,
        dynamicPhase: state.dynamicPhase,
        dynamicPhaseDriftDeg: res.dynamicPhaseDriftDeg,
        isMultiMic: Boolean(state.mmResult),
        crosstalkRejectedPct: state.mmResult ? state.mmResult.crosstalkRejectedPct : null,
        mixGainBefore: state.mmResult ? state.mmResult.mixGainBeforeDb : null,
        mixGainAfter: state.mmResult ? state.mmResult.mixGainAfterDb : null,
        ab: state.ab,
        mono: state.mono,
        sr: state.sr,
        bwfTimeReference: bwfTr !== null ? bwfTr.toString() : null,
        solveMs: Math.round(res.solveTimeMs),
        polarity: res.polarity,
        meanDelayMs: Math.round(res.meanDelayMs * 1000) / 1000,
        delayRangeMs: Math.round(res.delayRangeMs * 1000) / 1000,
        gainBefore: state.mode === "azimuth" ? res.metricsBefore.hfSumGainDb : res.metricsBefore.bandSumGainDb,
        gainAfter: state.mode === "azimuth" ? res.metricsAfter.hfSumGainDb : res.metricsAfter.bandSumGainDb,
        notchBefore: res.metricsBefore.combNotchDb,
        notchAfter: res.metricsAfter.combNotchDb,
        phaseStrength: getPhaseStrength(),
        blend: getBlend(),
        samples: res.alignedTarget.length,
        firLen: res.allpassFir.length,
      }
    : null;
}

document.querySelectorAll<HTMLButtonElement>("[data-preset]").forEach(btn => {
  btn.onclick = () => void loadPreset(btn.dataset.preset as PresetId);
});

document.querySelectorAll<HTMLButtonElement>("[data-ab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.ab = btn.dataset.ab as AbMode;
    syncSignals();
    drawAll();
    publishDebugState();
    if (state.playing) startPlayback(getPlayPos());
  });
});

document.querySelectorAll<HTMLButtonElement>("[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    const m = btn.dataset.mode as AlignMode;
    if (m === state.mode) return;
    stopPlayback(false);
    state.mode = m;
    syncModeUi();
    runSolve(true);
  });
});

monoBtn.addEventListener("click", () => {
  state.mono = !state.mono;
  mono(state.mono);
  publishDebugState();
  if (state.playing) startPlayback(getPlayPos());
});

dynPhaseBtn.addEventListener("click", () => {
  if (state.mode !== "dynamic") return;
  const wasPlaying = state.playing;
  const pos = getPlayPos();
  state.dynamicPhase = !state.dynamicPhase;
  syncModeUi();
  runSolve(false);
  if (wasPlaying) startPlayback(pos);
});

playBtn.addEventListener("click", () => {
  if (state.playing) stopPlayback(false);
  else startPlayback();
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !(e.target as HTMLElement).closest("button,input")) {
    e.preventDefault();
    if (state.playing) stopPlayback(false);
    else startPlayback();
  }
});

function seek(seconds: number) {
  if (!state.result) return;
  const pos = Math.min(state.result.alignedTarget.length / state.sr, Math.max(0, seconds));
  if (state.playing) startPlayback(pos);
  else {
    state.playOffset = pos;
    drawAll();
  }
}

trajCanvas.onclick = e => seek(seekFraction(e.clientX) * Number(trajCanvas.getAttribute("aria-valuemax")));
trajCanvas.onkeydown = e => {
  if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) return;
  e.preventDefault();
  seek(e.key === "Home" ? 0 : e.key === "End" ? Infinity : getPlayPos() + (e.key === "ArrowRight" ? 1 : -1));
};

sBlend.addEventListener("input", () => {
  publishDebugState();
  if (state.playing) startPlayback(getPlayPos());
});

sPhase.addEventListener("input", () => {
  window.clearTimeout(phaseDebounce);
  phaseDebounce = window.setTimeout(() => {
    const wasPlaying = state.playing;
    const pos = getPlayPos();
    runSolve(false);
    if (wasPlaying) startPlayback(pos);
  }, 55);
});

$("reset-btn").addEventListener("click", () => {
  const wasPlaying = state.playing;
  const pos = getPlayPos();
  sBlend.value = "50";
  sPhase.value = "100";
  state.dynamicPhase = true;
  syncModeUi();
  runSolve(false);
  if (wasPlaying) startPlayback(pos);
});

for (const kind of ["ref", "tgt", "tape"]) {
  const input = $<HTMLInputElement>(kind + "-file");
  $("load-" + kind).onclick = () => input.click();
  input.onchange = async () => {
    const file = input.files?.[0];
    if (!file) return;
    const request = ++loading;
    const previous = {...state, playing: false};
    const sums = lavSums;
    try {
      const dec = await decodeBytes(await file.arrayBuffer());
      if (request !== loading) return;
      if (dec.mono.length < Math.floor(0.25 * dec.sampleRate)) throw new Error("Minimum clip length 0.25 s");
      if (kind === "tape" && dec.channels.length < 2) throw new Error("Tape requires two channels");
      stopPlayback(true);
      if (kind === "tape") {
        state.sr = dec.sampleRate;
        [state.ref, state.tgt] = dec.channels;
        state.refBext = state.tgtBext = dec.bextChunk;
        state.mode = "azimuth";
        state.mono = true;
      } else if (kind === "ref") {
        if (state.tgt && state.sr !== dec.sampleRate) {
          state.tgt = resampleLinearSinc(state.tgt, state.sr, dec.sampleRate);
          state.tgtBext = rescaleBextChunk(state.tgtBext, state.sr, dec.sampleRate);
        }
        state.sr = dec.sampleRate;
        state.ref = dec.mono;
        state.refBext = dec.bextChunk;
      } else if (dec.sampleRate !== state.sr) {
        state.tgt = resampleLinearSinc(dec.mono, dec.sampleRate, state.sr);
        state.tgtBext = rescaleBextChunk(dec.bextChunk, dec.sampleRate, state.sr);
      } else {
        state.tgt = dec.mono;
        state.tgtBext = dec.bextChunk;
      }
      state.lavs = null;
      state.mmResult = null;
      state.mmStaticMix = null;
      state.preset = "custom";
      syncModeUi();
      mono(state.mono);
      resetAudioCtxIfSrChanged();
      runSolve(true);
      message(file.name);
    } catch (err) {
      if (request !== loading) return;
      if (!state.playing) {
        Object.assign(state, previous);
        lavSums = sums;
        syncModeUi();
        mono(state.mono);
        resetAudioCtxIfSrChanged();
        updateReadouts();
        drawAll();
      }
      message(err instanceof Error ? err.message : "Unable to load audio");
    } finally {
      input.value = "";
    }
  };
}

$("dl-aligned").addEventListener("click", () => {
  if (!state.result || !state.ref) return;
  const isAz = state.mode === "azimuth";
  const bext = activeBext();
  const wav = isAz
    ? encodeWav([state.ref.subarray(0, state.result.alignedTarget.length), state.result.alignedTarget], state.sr, 24, {
        bextChunk: bext,
      })
    : encodeWav(state.result.alignedTarget, state.sr, 24, { bextChunk: bext });
  const name = isAz ? `phase-match-${state.preset}-stereo-24b.wav` : `phase-match-${state.preset}-aligned-24b.wav`;
  triggerDownload(wav, name, "audio/wav");
  message(`Saved ${name}`);
});

$("dl-sum").addEventListener("click", () => {
  if (!state.result || !state.ref) return;
  const sum = state.mmResult
    ? equalRmsSumMulti([state.mmResult.alignedBoom, ...state.mmResult.alignedLavs])
    : equalRmsBlend(state.ref, state.result.alignedTarget, state.mode === "azimuth" ? 0.5 : getBlend());
  const wav = encodeWav(sum, state.sr, 24, { bextChunk: activeBext() });
  const name = `phase-match-${state.preset}-sum-24b.wav`;
  triggerDownload(wav, name, "audio/wav");
  message(`Saved ${name}`);
});

$("dl-ir").addEventListener("click", () => {
  if (!state.result) return;
  const wav = encodeWav(state.result.allpassFir, state.sr, 24);
  const name = `phase-match-${state.preset}-phase-ir.wav`;
  triggerDownload(wav, name, "audio/wav");
  message(`Saved ${name}`);
});

$("dl-json").addEventListener("click", () => {
  if (!state.result) return;
  const json = formatTrajectoryJson(state.result.delayTimesS, state.result.delayMs, state.result.confidence);
  const name = `phase-match-${state.preset}-delay.json`;
  triggerDownload(json, name, "application/json");
  message(`Saved ${name}`);
});

(window as unknown as Record<string, unknown>).__PHASE_MATCH_DEMO__ = {
  loadCustomWavUrls: (cfg: Scene) => loadScene(cfg, true),
  setFrame(opts: { posSec: number; ab: AbMode; playing: boolean; mono?: boolean; dt?: number }) {
    if (state.ab !== opts.ab) {
      state.ab = opts.ab;
      syncSignals();
    }
    if (opts.mono !== undefined) mono(state.mono = opts.mono);
    state.playOffset = opts.posSec;
    drawAll(opts.playing, opts.dt);
  },
};

window.addEventListener("resize", () => drawAll());
void document.fonts.ready.then(() => drawAll());
if (!window.location.search.includes("headless=1")) void loadPreset("boom");
