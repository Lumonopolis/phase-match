async ({ fps, marks, duration_s, c1_switch_s, c3_switch_s }) => {
  const studio = window.__PHASE_MATCH_DEMO__;
  const frame = t => Math.round(t * fps);
  const shots = [
    [0, "badge"], [1.2, "pull"], [2, "source"], [2.8, "monitor"],
    [3.3, "meter"], [6, "gonio"], [7.6, "comb"], [8.3, "monitor"],
    [8.9, "meter"], [10.6, "gonio"], [12.2, "delay"], [13.6, "drums"],
    [14.8, "source"], [15.5, "monitor"], [16.1, "meter"], [18.6, "delay"],
    [21.5, "monitor"], [22.4, "meter"], [24.8, "drums"], [26.4, "wide"],
    [27.8, "source"], [28.5, "mono"], [29.4, "meter"], [31.6, "hf"],
    [33.2, "monitor"], [34.4, "meter"], [36.2, "gonio"], [37.8, "drums"],
    [39.4, "wide"],
  ];
  const scenes = new Map([
    [0, {preset: "ami", urls: ["/presets/ami-ref.wav", "/presets/ami-tgt.wav"]}],
    [frame(2.1), {preset: "boom", urls: ["/scenes/c1_lav.wav", "/scenes/c1_boom.wav"]}],
    [frame(14.9), {preset: "multimic", isMultiMic: true,
      urls: ["/scenes/c2_boom.wav", "/scenes/c2_lav1.wav", "/scenes/c2_lav2.wav"]}],
    [frame(27.9), {preset: "azimuth", mode: "azimuth", isStereoTape: true, urls: ["/scenes/c3_tape.wav"]}],
  ]);
  const load = scene => studio.loadCustomWavUrls({mode: "dynamic", mono: false, ...scene});
  await load(scenes.get(0));
  const app = document.querySelector("#app");
  const box = selector => document.querySelector(selector).getBoundingClientRect();
  const center = (rect, z, dx = 0, dy = 0) => [rect.x + rect.width / 2 + dx, rect.y + rect.height / 2 + dy, z];
  const plate = box("#app"), badge = box(".badge"), meter = box("#meter");
  const monitor = box("#monitor"), play = box("#play-btn"), mono = box("#mono-btn");
  const delay = box("#traj-canvas"), comb = box("#spec-canvas");
  const drums = box(".drums");
  const cameras = {
    wide: center(plate, .92 * Math.min(1280 / plate.width, 720 / plate.height)),
    badge: center(badge, 3.4, -27, -11),
    pull: center(badge, 3.6, -27, -11),
    source: center(box("#source"), 4, 0, -11),
    meter: center(meter, Math.min(1230 / meter.width, 690 / meter.height)),
    gonio: center(box("#gonio"), 2.88, 94, -8),
    monitor: [(monitor.left + play.right + 24) / 2, monitor.y + monitor.height / 2 + 6, 2.76],
    mono: [(monitor.left + mono.right) / 2 - 20, monitor.y + monitor.height / 2 + 8, 3.18],
    delay: center(delay, 720 / (delay.height + 12)),
    comb: center(comb, 1250 / comb.width),
    hf: center(comb, 3, comb.width * .125, 9),
    drums: [drums.x + drums.width / 2, meter.y + meter.height / 2 - 18, 2.18],
    digits: [drums.x + drums.width / 2, drums.bottom - 96, 3.38],
  };
  app.style.transformOrigin = "0 0";
  const shoot = i => {
    const shot = shots.findLastIndex(([t]) => i >= frame(t));
    const [start, key] = shots[shot];
    const [x, y, z] = cameras[key];
    let scale = z, cx = x * z, cy = y * z;
    if (key === "delay") {
      const [clipStart, clipEnd] = start < marks.c1_audio[1] ? marks.c1_audio : marks.c2_raw;
      const at = (start - clipStart) / (clipEnd - clipStart);
      const travel = delay.width + 8 - 1280 / z;
      const left = Math.max(0, 2 * at - .90);
      const t = (i - frame(start)) / (frame(shots[shot + 1][0]) - frame(start) - 1);
      cx += (left + (1 - left) * t * t * (3 - 2 * t) - .5) * travel * z;
    }
    const next = {badge: "pull", pull: "wide", drums: "digits"}[key];
    if (next) {
      const [u, v, end] = cameras[next];
      const duration = frame(shots[shot + 1][0]) - frame(start) - 1;
      const f = i - frame(start);
      const first = key === "drums" ? 4 : 0;
      const last = key === "pull" ? 16 : key === "drums" ? Math.round(.7 * duration) : duration;
      const t = Math.min(1, Math.max(0, (f - first) / (last - first)));
      scale *= (end / z) ** (t * t * (3 - 2 * t));
      const progress = (scale - z) / (end - z);
      cx += progress * (u * end - cx);
      cy += progress * (v * end - cy);
    }
    const tx = 640 - cx + (scale - 1) * plate.x;
    const ty = 360 - cy + (scale - 1) * plate.y;
    app.style.transform = `translate(${tx}px,${ty}px) scale(${scale})`;
  };

  const clips = [marks.c1_audio, marks.c2_raw, marks.c2_al, marks.c3_audio];
  const switches = [
    [0, "unaligned"], [marks.c1_audio[0] + c1_switch_s, "aligned"],
    [15.6, "unaligned"], [21.7, "aligned"], [28.6, "unaligned"],
    [marks.c3_audio[0] + c3_switch_s, "aligned"],
  ];
  const starts = new WeakMap();
  const advance = i => {
    for (const a of app.getAnimations({subtree: true})) {
      if (a.playState === "finished") continue;
      if (!starts.has(a)) {
        starts.set(a, i);
        a.pause();
      }
      a.currentTime = (i - starts.get(a)) * 1000 / fps;
      if (a.currentTime >= a.effect.getComputedTiming().endTime) a.finish();
    }
  };
  window.captureFrame = async i => {
    if (i && scenes.has(i)) {
      const loading = load(scenes.get(i));
      advance(i);
      await loading;
    }
    const [start, end] = clips.find(([, end]) => i < frame(end)) ?? clips.at(-1);
    const posSec = Math.max(0, Math.min(end, i / fps) - start);
    const playing = i >= frame(start === marks.c1_audio[0] ? 3.25 : start) && i < frame(end);
    const ab = switches.findLast(([t]) => i >= frame(t))[1];
    studio.setFrame({posSec, playing, ab, mono: i >= frame(28.95), dt: 1 / fps});
    advance(i);
    shoot(i);
  };
  return shots.map(([at], i) => frame((at + (shots[i+1]?.[0] ?? duration_s)) / 2));
}
