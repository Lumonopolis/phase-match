from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
from argparse import ArgumentParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "web" / "dist"
ASSETS_DIR = ROOT / "docs" / "assets"
CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
CHROMIUM_BIN = os.environ.get("PLAYWRIGHT_CHROMIUM_PATH")

sys.path.insert(0, str(ROOT / "python"))

from phase_match import (
    align_multimic,
    align_pair,
    align_stereo_azimuth,
    load_wav,
    resample_variable_delay,
    save_wav,
)

FPS = 30
SR = 48000
WIDTH = 1280
HEIGHT = 720

CLIP = {"x": 0, "y": 0, "width": WIDTH, "height": HEIGHT}


def _fade(x: np.ndarray, sr: int, ms: float = 18.0) -> np.ndarray:
    y = x.copy()
    nf = min(y.size // 4, int(round(ms * sr / 1000.0)))
    if nf > 2:
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(nf) / float(nf)))
        y[:nf] *= ramp
        y[-nf:] *= ramp[::-1]
    return y


def _norm_rms(x: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    r = math.sqrt(float(np.mean(x * x)) + 1e-18)
    y = x * (target_rms / r)
    pk = float(np.max(np.abs(y)))
    if pk > 0.92:
        y = y * (0.92 / pk)
    return y


def _trim_active(x: np.ndarray, sr: int, thr_ratio: float = 0.04) -> np.ndarray:
    hop = max(1, int(0.02 * sr))
    pk = float(np.max(np.abs(x))) + 1e-12
    for pos in range(0, max(1, x.size - hop), hop):
        if float(np.sqrt(np.mean(x[pos : pos + hop] ** 2))) > thr_ratio * pk:
            return x[max(0, pos - int(0.05 * sr)) :]
    return x


def _equal_blend(a: np.ndarray, b: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    ra = math.sqrt(float(np.mean(a * a)) + 1e-18)
    rb = math.sqrt(float(np.mean(b * b)) + 1e-18)
    s = 0.5 * (a / ra + b / rb) * target_rms
    pk = float(np.max(np.abs(s)))
    if pk > 0.94:
        s = s * (0.94 / pk)
    return s


def _equal_blend_multi(tracks: list[np.ndarray], target_rms: float = 0.14) -> np.ndarray:
    normed = [x / math.sqrt(float(np.mean(x * x)) + 1e-18) for x in tracks]
    s = (np.sum(normed, axis=0) / float(len(tracks))) * target_rms
    pk = float(np.max(np.abs(s)))
    if pk > 0.94:
        s = s * (0.94 / pk)
    return s


def _time_varying_allpass(x: np.ndarray, sr: int, f_start: float = 280.0, f_end: float = 1750.0, r: float = 0.85) -> np.ndarray:
    n = x.size
    y = np.zeros(n, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    ratio = f_end / f_start
    for i in range(n):
        frac = i / max(n - 1, 1)
        f0 = f_start * (ratio ** frac)
        w0 = 2.0 * math.pi * f0 / sr
        a1 = -2.0 * r * math.cos(w0)
        a2 = r * r
        xi = float(x[i])
        yi = a2 * xi + a1 * x1 + x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        y[i] = yi
    return y


def _crossfade_switch(raw_sig: np.ndarray, aligned_sig: np.ndarray, switch_idx: int, sr: int) -> np.ndarray:
    n = min(raw_sig.size, aligned_sig.size)
    out = np.empty(n, dtype=np.float64)
    xf = int(0.025 * sr)
    s0 = max(xf, min(n - xf, switch_idx))
    out[:s0] = raw_sig[:s0]
    w = 0.5 * (1.0 - np.cos(math.pi * np.arange(xf) / float(xf)))
    out[s0 : s0 + xf] = (1.0 - w) * raw_sig[s0 : s0 + xf] + w * aligned_sig[s0 : s0 + xf]
    out[s0 + xf :] = aligned_sig[s0 + xf : n]
    return out


def build_scenes_and_audio(tmp_dir: Path) -> tuple[np.ndarray, dict]:
    """Build clean CC-BY-4.0 / CC0-1.0 scene mixes and place them on the studio timeline."""
    sp_dir = CACHE_DIR / "speech"
    rir_dir = CACHE_DIR / "rirs"
    inst_dir = CACHE_DIR / "instruments"
    ami_test = CACHE_DIR / "ami" / "test"

    # --- Cut 1: Moving Boom + Lav + Head-Turn Phase Sweep (mid-sentence switch at 5.2 s) ---
    sp, _ = load_wav(sp_dir / "libritts_preset_3570.wav", target_sr=SR, mono=True)
    sp = _trim_active(sp, SR)
    while sp.size < int(11.5 * SR):
        sp = np.concatenate([sp, sp])
    dry1 = _norm_rms(sp[: int(11.5 * SR)].copy(), 0.14)
    ir, _ = load_wav(rir_dir / "openrir_office_mono.wav", target_sr=SR, mono=True)
    pk = int(np.argmax(np.abs(ir)))
    ir_tail = ir[pk + int(0.005 * SR) : pk + int(0.35 * SR)]
    n1 = dry1.size
    t1 = np.arange(n1, dtype=np.float64) / float(SR)
    true_tau_ms = 5.2 + 3.6 * np.sin(2.0 * math.pi * 0.22 * t1 - 0.7)
    rng1 = np.random.default_rng(20261)
    lav1_c1 = dry1 + rng1.standard_normal(n1) * 0.0015
    boom_dir = -resample_variable_delay(dry1, -true_tau_ms * SR / 1000.0)
    boom_dir = _time_varying_allpass(boom_dir, SR, f_start=260.0, f_end=1650.0, r=0.84)
    sos = butter(4, 120.0, btype="highpass", fs=SR, output="sos")
    boom_dir = sosfilt(sos, boom_dir)
    rev = fftconvolve(boom_dir, ir_tail, mode="full")[:n1]
    rev *= (math.sqrt(float(np.mean(boom_dir ** 2))) * 10.0 ** (-6.5 / 20.0)) / (
        math.sqrt(float(np.mean(rev ** 2))) + 1e-18
    )
    boom_c1 = boom_dir + rev + rng1.standard_normal(n1) * 0.0035
    res1 = align_pair(lav1_c1, boom_c1, sr=SR, mode="dynamic", spectral_phase=True, dynamic_phase=True)
    c1_sw = int(5.2 * SR)
    cut1 = _fade(_crossfade_switch(_equal_blend(lav1_c1, boom_c1), _equal_blend(lav1_c1, res1.aligned_target), c1_sw, SR), SR)
    save_wav(tmp_dir / "c1_lav.wav", lav1_c1, sample_rate=SR, bit_depth=16)
    save_wav(tmp_dir / "c1_boom.wav", boom_c1, sample_rate=SR, bit_depth=16)

    # --- Cut 2: 2-Actor Boom + 2 Lavs Crosstalk Scene ---
    sp2, _ = load_wav(ami_test / "test_04_ES2004c_MEE014_ihm.wav", target_sr=SR, mono=True)
    dur2 = 5.4
    n2 = int(dur2 * SR)
    off2 = min(int(21.40 * SR), max(0, sp.size - n2))
    a1_src = _norm_rms(sp[off2 : off2 + n2].copy(), 0.14)
    a2_src = _norm_rms(sp2[:n2].copy(), 0.14)
    t2 = np.arange(n2, dtype=np.float64) / float(SR)
    g1 = np.clip(1.0 - (t2 - 2.65) / 0.30, 0.0, 1.0)
    g2 = np.clip((t2 - 2.45) / 0.30, 0.0, 1.0)
    s1 = a1_src * g1
    s2 = a2_src * g2
    tau1 = 2.6 + 1.8 * np.sin(2.0 * math.pi * 0.25 * t2)
    tau2 = 8.4 - 2.2 * np.cos(2.0 * math.pi * 0.22 * t2)
    bleed = 10.0 ** (-9.5 / 20.0)
    bleed_sh = np.full(n2, -1.9 * SR / 1000.0, dtype=np.float64)
    rng2 = np.random.default_rng(20262)
    boom_c2 = (
        resample_variable_delay(s1, -tau1 * SR / 1000.0)
        + resample_variable_delay(s2, -tau2 * SR / 1000.0)
        + rng2.standard_normal(n2) * 0.0025
    )
    lav1_c2 = s1 + bleed * resample_variable_delay(s2, bleed_sh) + rng2.standard_normal(n2) * 0.0015
    lav2_c2 = -s2 + bleed * resample_variable_delay(s1, bleed_sh) + rng2.standard_normal(n2) * 0.0015
    res2 = align_multimic(boom_c2, [lav1_c2, lav2_c2], sr=SR, strategy="lavs_to_boom", dynamic_phase=True)
    cut2_raw = _fade(_equal_blend_multi([boom_c2, lav1_c2, lav2_c2], 0.15), SR)
    cut2_al = _fade(_equal_blend_multi([res2.aligned_boom, res2.aligned_lavs[0], res2.aligned_lavs[1]], 0.15), SR)
    save_wav(tmp_dir / "c2_boom.wav", boom_c2, sample_rate=SR, bit_depth=16)
    save_wav(tmp_dir / "c2_lav1.wav", lav1_c2, sample_rate=SR, bit_depth=16)
    save_wav(tmp_dir / "c2_lav2.wav", lav2_c2, sample_rate=SR, bit_depth=16)

    # --- Cut 3: Drifting 48 kHz Stereo Tape Drums Mono Check ---
    drums, _ = load_wav(inst_dir / "virtuosity_drums_oh_stereo.wav", target_sr=SR, mono=True)
    while drums.size < int(10.0 * SR):
        drums = np.concatenate([drums, drums])
    dry3 = _norm_rms(drums[: int(10.0 * SR)], 0.14)
    ortf, _ = load_wav(rir_dir / "openrir_office_stereo.wav", target_sr=SR, mono=False)
    pk3 = int(np.argmax(np.abs(ortf[:, 0])))
    ir_l = ortf[pk3 : pk3 + int(0.22 * SR), 0]
    ir_r = ortf[pk3 : pk3 + int(0.22 * SR), 1]
    rev_l = fftconvolve(dry3, ir_l, mode="full")[: dry3.size]
    rev_r = fftconvolve(dry3, ir_r, mode="full")[: dry3.size]
    sc3 = (0.14 * 10.0 ** (-8.5 / 20.0)) / (math.sqrt(float(np.mean(rev_l ** 2))) + 1e-18)
    master_l = dry3 + rev_l * sc3
    master_r = dry3 + rev_r * sc3
    t3 = np.arange(dry3.size, dtype=np.float64) / float(SR)
    tau_az = -0.55 + 1.05 * (t3 / (dry3.size / float(SR)))
    skewed_r = resample_variable_delay(master_r, -tau_az * SR / 1000.0)
    fixed3, _ = align_stereo_azimuth(np.stack([master_l, skewed_r], axis=1), sr=SR, max_delay_ms=3.0)
    c3_sw = int(4.6 * SR)
    cut3 = _fade(_crossfade_switch(_equal_blend(master_l, skewed_r, 0.15), _equal_blend(fixed3[:, 0], fixed3[:, 1], 0.15), c3_sw, SR), SR)
    save_wav(tmp_dir / "c3_tape.wav", np.stack([master_l, skewed_r], axis=1), sample_rate=SR, bit_depth=16)

    def gap(seconds: float):
        return np.zeros(round(seconds * SR))

    blocks = [
        ("intro", gap(2)),
        ("c1_lead", gap(1.3)),
        ("c1_audio", cut1),
        ("c2_lead", gap(1.3)),
        ("c2_raw", cut2_raw),
        ("c2_mid", gap(.9)),
        ("c2_al", cut2_al),
        ("c3_lead", gap(1.6)),
        ("c3_audio", cut3),
        ("tail", gap(1.5)),
    ]
    full = np.clip(np.concatenate([b for _, b in blocks]), -0.96, 0.96)
    marks: dict[str, tuple[float, float]] = {}
    cur = 0
    for name, seg in blocks:
        marks[name] = (cur / SR, (cur + seg.size) / SR)
        cur += seg.size

    return full, {
        "duration_s": cur / SR,
        "marks": marks,
        "c1_switch_s": c1_sw / SR,
        "c3_switch_s": c3_sw / SR,
    }


def capture(url: str, work: Path, meta: dict, output) -> list[int]:
    camera = Path(__file__).with_name("showcase_camera.js").read_text(encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=CHROMIUM_BIN, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": WIDTH, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfailed", lambda req: errors.append(f"{req.url}: {req.failure}"))
        wavs = {wav.name: wav for wav in work.glob("c*.wav")}
        page.route("**/scenes/*.wav", lambda route: route.fulfill(
            path=wavs[route.request.url.rsplit("/", 1)[-1]], content_type="audio/wav"
        ))
        page.clock.install(time=1700000000)
        page.clock.pause_at(1700000001)
        page.goto(url + "?headless=1")
        page.evaluate("document.fonts.ready")
        midpoints = page.evaluate(camera, dict(meta, fps=FPS))
        now = 0
        for index in range(round(meta["duration_s"] * FPS)):
            tick = round(1000 * index / FPS)
            if tick > now:
                page.clock.run_for(tick - now)
            now = tick
            page.evaluate("i => captureFrame(i)", index)
            if errors:
                raise RuntimeError(f"Capture failed at frame {index}: {errors}")
            if output or index in midpoints:
                png = page.screenshot(type="png", clip=CLIP)
                if index == midpoints[19] + 2:
                    (work / "phase-match-poster.png").write_bytes(png)
                if output:
                    output.write(png)
                else:
                    (work / f"{index}.png").write_bytes(png)
        browser.close()
    return midpoints


def review(work: Path, frames: list[int], dest: Path, video: Path | None):
    from PIL import Image, ImageDraw, ImageFont

    dest.mkdir(parents=True, exist_ok=True)
    if video:
        select = "+".join(f"eq(n,{i})" for i in frames)
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='{select}'",
            "-fps_mode", "passthrough", "-start_number", "0", str(work / "shot-%d.png"),
        ], check=True)
    font = ImageFont.load_default(size=16)
    for name, shots, cols, width in [
        ("shots", range(1, 30), 5, 390),
        ("meter", [5, 9, 15, 18, 23, 26], 2, 720),
        ("gonio", [6, 10], 2, 720),
    ]:
        height = round(width * HEIGHT / WIDTH)
        rows = math.ceil(len(shots) / cols)
        sheet = Image.new("RGB", (cols * (width + 4), rows * (height + 30)), "#171818")
        draw = ImageDraw.Draw(sheet)
        for j, n in enumerate(shots):
            index = frames[n - 1]
            path = work / (f"shot-{n - 1}.png" if video else f"{index}.png")
            x, y = (j % cols) * (width + 4), (j // cols) * (height + 30)
            with Image.open(path) as image:
                sheet.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y))
            label = f"Shot {n:02}    |    {index / FPS:05.2f} s    |    Frame {index}"
            draw.text((x + 4, y + height + 5), label, font=font, fill="#E8F0EC")
        sheet.save(dest / f"{name}.jpg", quality=95, subsampling=0)


def main() -> None:
    parser = ArgumentParser(description="Film the phase-match Studio using the benchmark mixes.")
    parser.add_argument("--review-dir", type=Path, help="Save timed shot sheets and meter comparisons (requires Pillow)")
    parser.add_argument("--preview", action="store_true", help="Review frames only, without encoding or replacing assets")
    args = parser.parse_args()
    if args.preview and not args.review_dir:
        parser.error("--preview requires --review-dir")
    assert (DIST_DIR / "index.html").exists(), f"Build phase-match web first: {DIST_DIR}"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    serve = partial(SimpleHTTPRequestHandler, directory=str(DIST_DIR))
    with tempfile.TemporaryDirectory(dir=ASSETS_DIR) as tmp, ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
        work = Path(tmp)
        audio, meta = build_scenes_and_audio(work)
        wav = work / "showcase.wav"
        poster = work / "phase-match-poster.png"
        video = work / "phase-match-showcase.mp4"
        save_wav(wav, audio, sample_rate=SR, bit_depth=24)
        url = f"http://127.0.0.1:{server.server_port}/"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            if args.preview:
                frames = capture(url, work, meta, None)
            else:
                with subprocess.Popen([
                    "ffmpeg", "-v", "error", "-f", "image2pipe", "-vcodec", "png", "-framerate", str(FPS),
                    "-i", "-", "-i", str(wav), "-c:v", "libx264", "-profile:v", "main", "-level:v", "4.0",
                    "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium", "-c:a", "aac", "-b:a", "224k",
                    "-ar", str(SR), "-ac", "1", "-movflags", "+faststart", str(video),
                ], stdin=subprocess.PIPE) as encoder:
                    frames = capture(url, work, meta, encoder.stdin)
                    encoder.stdin.close()
                    if encoder.wait(timeout=120):
                        raise RuntimeError(f"FFmpeg exited with status {encoder.returncode}")
        finally:
            server.shutdown()
        if args.review_dir:
            review(work, frames, args.review_dir, None if args.preview else video)
        if not args.preview:
            video.replace(ASSETS_DIR / video.name)
            poster.replace(ASSETS_DIR / poster.name)
    print(json.dumps(dict(meta, midpoint_frames=frames), indent=2))


if __name__ == "__main__":
    main()
