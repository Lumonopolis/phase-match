from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import struct
import sys
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from phase_match import load_wav, make_bext_chunk, parse_bext_time_reference, save_wav

DIST_DIR = ROOT / "web" / "dist"
ASSETS_DIR = ROOT / "docs" / "assets"
OUT_JSON = Path(__file__).resolve().parent / "frontend-review.json"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


def parse_wav_header(path: Path) -> dict:
    raw = path.read_bytes()
    assert len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE", f"Invalid WAV: {path}"
    pos = 12
    ch = sr = block_align = bits = 0
    data_size = -1
    bext_chunk: bytes | None = None
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack_from("<I", raw, pos + 4)[0]
        body = pos + 8
        chunk_end = min(len(raw), body + csize)
        if cid == b"fmt ":
            _, ch, sr, _, block_align, bits = struct.unpack_from("<HHIIHH", raw, body)
        elif cid == b"bext":
            bext_chunk = raw[body:chunk_end]
        elif cid == b"data":
            data_size = chunk_end - body
        pos = body + csize + (csize & 1)
    assert ch > 0 and sr > 0 and block_align > 0 and data_size >= 0, f"Malformed WAV chunks: {path}"
    dur_s = data_size / float(sr * block_align)
    return {
        "filename": path.name,
        "bytes": len(raw),
        "channels": ch,
        "sample_rate": sr,
        "bit_depth": bits,
        "duration_s": round(dur_s, 3),
        "bwf_time_reference": parse_bext_time_reference(bext_chunk),
    }


def make_trailing_bext_wav(src_wav: Path, dst_wav: Path, time_reference: int, desc: str) -> None:
    """Create a 24-bit WAV with the BWF bext chunk placed AFTER data (trailing bext torture case)."""
    audio, sr = load_wav(src_wav, mono=False)
    bext = make_bext_chunk(time_reference=time_reference, description=desc, originator="QA-Test")
    save_wav(dst_wav, audio, sample_rate=sr, bit_depth=24)
    raw = dst_wav.read_bytes()
    body = bytearray(raw[12:])
    pad = b"\x00" if (len(bext) & 1) else b""
    body += b"bext" + struct.pack("<I", len(bext)) + bext + pad
    dst_wav.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + bytes(body))


def start_server() -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(DIST_DIR))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port


def layout_probe(page: Page, mobile: bool) -> dict:
    probe = page.evaluate("""touch => {
      const origin = scrollY;
      const controls = document.querySelectorAll('button, [role=slider], [role=switch], [role=radio], #traj-canvas, .rotor');
      const clipped = [], misses = [], sizes = {};
      for (const el of controls) {
        if (!el.getClientRects().length) continue;
        const detent = ['preset','ab','mode'].find(a => el.dataset[a]);
        const name = el.id || (detent ? detent+'-'+el.dataset[detent] :
          el.matches('.rotor') ? el.closest('[role=radiogroup]').id+'-rotor' : el.getAttribute('aria-label'));
        const radio = el.matches('[role=radio]');
        const min = radio ? 44 : 40;
        el.scrollIntoView({block: 'center', behavior:'instant'});
        const {left, top, right, width, height} = el.getBoundingClientRect();
        if (left < 0 || right > innerWidth) clipped.push(name);
        sizes[name] = [width, height];
        const cx = left + width/2, cy = top + height/2;
        const d = min/2 - .5;
        const points = touch ? [[0,0], [d,0], [-d,0], [0,d], [0,-d]] : [[0,0]];
        if ((touch && Math.min(width,height) < min) ||
            !points.every(([x,y]) => el.contains(document.elementFromPoint(cx+x,cy+y)))) misses.push(name);
      }
      scrollTo({top: origin, behavior:'instant'});
      const area = [...document.querySelectorAll('canvas')].reduce((total, c) => {
        const rect = c.getBoundingClientRect();
        return total + rect.width * rect.height;
      }, 0);
      const words = document.body.innerText.trim().split(/\\s+/).length;
      return {scrollW: document.documentElement.scrollWidth, innerW: innerWidth,
        visibleWords: words, canvasAreaPct: Math.round(area * 1000 / (innerWidth * innerHeight)) / 10,
        overflowX: document.documentElement.scrollWidth > innerWidth, clipped, misses, sizes};
    }""", mobile)
    assert not probe["overflowX"] and not probe["clipped"] and not probe["misses"], probe
    return probe


def check_drums(page: Page) -> dict:
    probe = page.evaluate("""() => {
      const drums = [...document.querySelectorAll('.drum, .flag')];
      const clipped = [], overlap = [];
      for (const [i, el] of drums.entries()) {
        const a = el.getBoundingClientRect();
        if (a.width === 0 || a.left < 0 || a.right > innerWidth || el.scrollWidth > el.clientWidth + 1)
          clipped.push(el.id);
        for (const sibling of drums.slice(i + 1)) {
          const b = sibling.getBoundingClientRect();
          if (a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom)
            overlap.push([el.id,sibling.id]);
        }
      }
      return {clipped, overlap, values:Object.fromEntries(drums.map(el => [el.id, el.ariaLabel]))};
    }""")
    assert not probe["overlap"] and not probe["clipped"], probe
    return probe["values"]


def export(page: Page, selector: str, folder: Path, mobile: bool) -> dict:
    with page.expect_download() as event:
        trigger(page, selector, mobile)
    file = folder / Path(event.value.suggested_filename).name
    event.value.save_as(file)
    if file.suffix == ".json":
        data = json.loads(file.read_text())
        metadata = dict(filename=file.name, format=data["format"], points=len(data["points"]))
        assert metadata["format"] == "phase-match-trajectory-v1" and metadata["points"] == 322
    else:
        metadata = parse_wav_header(file)
        assert metadata["sample_rate"] == 48000 and metadata["bit_depth"] == 24, metadata
        assert metadata["channels"] == (2 if "stereo" in file.name else 1), metadata
    return dict(**metadata, sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def trigger(page: Page, selector: str, mobile: bool) -> None:
    control = page.locator(selector)
    if mobile:
        control.tap()
    else:
        control.click()


def drag(page: Page, selector: str, points: list[tuple[float, float]], mobile: bool) -> None:
    knob = page.locator(selector)
    knob.evaluate("el => el.scrollIntoView({block:'center'})")
    rect = knob.bounding_box()
    x, y = rect["x"] + rect["width"]/2, rect["y"] + rect["height"]/2
    moves = [dict(x=x+dx, y=y+dy) for dx, dy in points]
    if mobile:
        cdp = page.context.new_cdp_session(page)
        for i, point in enumerate(moves):
            event = "touchStart" if i == 0 else "touchMove"
            cdp.send("Input.dispatchTouchEvent", dict(type=event, touchPoints=[point]))
        cdp.send("Input.dispatchTouchEvent", dict(type="touchEnd", touchPoints=[]))
        cdp.detach()
    else:
        page.mouse.move(**moves[0])
        page.mouse.down()
        for point in moves[1:]:
            page.mouse.move(**point, steps=2)
        page.mouse.up()


def exercise(page: Page, url: str, directory: Path, mobile: bool) -> tuple[dict, dict, dict]:
    device = "mobile" if mobile else "desktop"
    errors, steps, shots, exports, presets = [], [], [], {}, {}
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    page.set_default_timeout(15000)
    get = page.locator

    def press(selector):
        trigger(page, selector, mobile)

    def step(action, *assertions):
        steps.append(dict(action=action, status="pass", assertions=list(assertions)))

    def snapshot(suffix="", full=False):
        file = ASSETS_DIR / f"studio-{device}{suffix}.png"
        page.screenshot(path=file, full_page=full)
        shots.append(str(file.relative_to(ROOT)))

    def state(**expected):
        if expected:
            page.wait_for_function("""expected => Object.entries(expected).every(
              ([key, value]) => window.__PHASE_MATCH_STATE__?.[key] === value)""", arg=expected)
        return page.evaluate("window.__PHASE_MATCH_STATE__")

    def preset(name):
        press(f"[data-preset={name}]")
        data = state(preset=name)
        assert get(f"[data-preset={name}]").get_attribute("aria-checked") == "true"
        page.wait_for_function("!document.getAnimations().some(a => a.playState === 'running')")
        presets[name] = data
        return data

    def load(key, file):
        with page.expect_file_chooser() as event:
            press(f"#load-{key}")
        assert event.value.element.get_attribute("id") == f"{key}-file"
        event.value.set_files(file)

    def download(prefix, kind, button):
        exports[f"{prefix}_{kind}"] = export(page, f"#dl-{button}", directory, mobile)

    page.goto(url, wait_until="networkidle")
    page.evaluate("document.fonts.ready")
    boom = presets["boom"] = state(preset="boom")
    assert boom["polarity"] == -1 and boom["gainAfter"] >= 2.4, boom
    assert boom["bwfTimeReference"] is None
    assert not (get("#r-tc").get_attribute("aria-label") or "").strip()
    def counter_widths():
        return page.locator(".drums .drum").evaluate_all("els => els.map(e => e.getBoundingClientRect().width)")

    def timecode_ink():
        return get("#r-tc").evaluate("el => getComputedStyle(el.parentElement).color")

    layout = layout_probe(page, mobile)
    widths = counter_widths()
    assert timecode_ink() == "rgb(93, 97, 93)"
    assert get(".drum span").first.evaluate("el => getComputedStyle(el).overflow") == "hidden"
    for switch in ("#mono-btn", "#dyn-phase-btn"):
        assert get(switch + " .lg").all_text_contents() == ["ON", "OFF"]
    drums = dict(boom=check_drums(page))
    assert drums["boom"]["r-pol"] == "-"
    assert get("#play-btn").get_attribute("aria-pressed") == "false"
    if mobile:
        snapshot("-first")
        snapshot(full=True)
    else:
        snapshot("-boom")
    step("Open Studio with Boom + Lav", "Inverted polarity", "Gain ≥2.4 dB", "No timecode",
         "Zero horizontal overflow", "All target centers reachable")

    readings = {}
    for ab in ("unaligned", "static", "aligned"):
        press(f"[data-ab={ab}]")
        state(ab=ab)
        assert get(f"[data-ab={ab}]").get_attribute("aria-checked") == "true"
        readings[ab] = float(get("#meter").get_attribute("data-median"))
    assert readings["aligned"] > readings["unaligned"], readings
    step("Select Unaligned, Static and Aligned", "All three MONITOR detents selected",
         "Stopped meter shows higher aligned correlation")

    drag(page, "#monitor .rotor", [(24,-15), (13,-24), (0,-28), (-13,-24), (-24,-15)], mobile)
    state(ab="unaligned")
    press("[data-ab=aligned]")
    step("Rotate MONITOR counterclockwise", "Snaps from Aligned to Unaligned")

    press("#traj-canvas")
    start = get("#r-time").get_attribute("aria-label")
    assert 1.9 < float(start.split(":")[-1]) < 3.1, start
    if not mobile:
        get("#traj-canvas").press("ArrowLeft")
        earlier = get("#r-time").get_attribute("aria-label")
        assert round(float(start.split(":")[-1]) - float(earlier.split(":")[-1]), 1) == 1
        get("#traj-canvas").press("ArrowRight")
        assert get("#r-time").get_attribute("aria-label") == start
        step("Seek DELAY using arrow keys", "Each arrow seeks one second")
    press("#play-btn")
    page.wait_for_function("t => document.querySelector('#r-time').ariaLabel !== t", arg=start)
    assert get("#play-btn").get_attribute("aria-pressed") == "true"
    get("#pause-ico").wait_for()
    if not mobile:
        snapshot("-playing")
    press("[data-ab=unaligned]")
    state(ab="unaligned")
    assert get("#play-btn").get_attribute("aria-pressed") == "true"
    press("#play-btn")
    assert get("#play-btn").get_attribute("aria-pressed") == "false"
    press("[data-ab=aligned]")
    step("Seek on DELAY, play, switch to Unaligned and pause",
         "Seek near midpoint", "Time advances", "Monitor switch preserves playback", "Play button resets")

    for enabled in (True, False):
        press("#mono-btn")
        state(mono=enabled)
        assert get("#mono-btn").get_attribute("aria-checked") == str(enabled).lower()
    step("Throw MONO twice", "Monitor sum toggles on and off")
    drag(page, "#s-blend", [(0, 0), (0, -14), (0, -28)], mobile)
    blend = int(get("#s-blend").get_attribute("aria-valuenow"))
    assert 50 < blend <= 100
    state(blend=blend/100)
    drag(page, "#s-phase", [(0, 0), (0, 70), (0, 150), (0, 190)], mobile)
    assert get("#s-phase").get_attribute("aria-valuenow") == "0"
    state(phaseStrength=0)
    step("Drag BLEND up and PHASE down", "Blend increased from 50%", "Phase reached zero")

    if not mobile:
        get("#s-blend").press("ArrowLeft")
        state(blend=(blend-1)/100)
        get("#s-blend").hover()
        page.mouse.wheel(0, -120)
        state(blend=blend/100)
        get("[data-ab=aligned]").press("ArrowLeft")
        state(ab="static")
        get("[data-ab=static]").press("ArrowRight")
        state(ab="aligned")
        step("Adjust BLEND with arrow and wheel, then step MONITOR with arrows",
             "BLEND moved one percent each way", "ALIGNED → STATIC → ALIGNED")

    press("#reset-btn")
    reset = state(phaseStrength=1, blend=0.5, dynamicPhase=True)
    assert reset["dynamicPhaseDriftDeg"] >= 5.0
    press("#dyn-phase-btn")
    off = state(dynamicPhase=False)
    assert off["dynamicPhaseDriftDeg"] == 0
    press("#dyn-phase-btn")
    state(dynamicPhase=True)
    step("Reset and toggle DYN PHASE off then on", "Blend and phase reset to 50 and 100%",
         "Dynamic drift ≥5° before toggle and zero with DYN PHASE off")

    mm = preset("multimic")
    assert mm["isMultiMic"] and mm["mixGainAfter"] >= 2.5 and mm["mode"] == "dynamic", mm
    assert get("[data-mode=azimuth]").is_disabled()
    assert get("[data-mode=dynamic]").get_attribute("aria-checked") == "true"
    assert "/" in get("#r-delay").get_attribute("aria-label")
    drums["multimic"] = check_drums(page)
    assert counter_widths() == widths
    assert "/" in drums["multimic"]["r-pol"]
    page.evaluate("scrollTo(0,0)")
    snapshot("-multimic", full=mobile)
    press("[data-mode=static]")
    state(mode="static")
    press("[data-mode=dynamic]")
    state(mode="dynamic")
    step("Select Multi-Mic, then Static and Dynamic", "Dynamic by default", "Azimuth unavailable",
         "Mode changes in both directions", "Aligned mix gain ≥2.5 dB")

    preset("boom")
    for kind, button in (("aligned_wav", "aligned"), ("sum_wav", "sum"), ("ir_wav", "ir"), ("delay_json", "json")):
        download("boom", kind, button)
    step("Export aligned, sum, phase IR and delay for Boom + Lav", "Three mono WAVs at 48 kHz and 24 bits",
         "Trajectory JSON contains 322 points")

    ami = preset("ami")
    assert get("#status").text_content() == "DYNAMIC MULTI-MIC PHASE ALIGNER"
    assert ami["gainAfter"] >= 1.8, ami
    step("Select AMI Dialogue", "Aligned gain ≥1.8 dB")

    az = preset("azimuth")
    assert az["gainAfter"] >= 2.4 and az["mode"] == "azimuth" and az["mono"], az
    assert get("[data-mode=azimuth]").get_attribute("aria-checked") == "true"
    assert get("#mono-btn").get_attribute("aria-checked") == "true"
    assert not get("#pause-ico").is_visible()
    drums["tape"] = check_drums(page)
    assert counter_widths() == widths and get("#r-phi span").count() == 3
    if not mobile:
        snapshot("-azimuth")
    download("azimuth", "stereo_wav", "aligned")
    assert exports["azimuth_stereo_wav"]["channels"] == 2
    step("Select Tape and export stereo", "Azimuth and mono selected", "HF gain ≥2.4 dB",
         "Three drift drums and stable readout widths", "Stopped transport", "Stereo export preserves both channels")

    preset("boom")
    load("tape", DIST_DIR / "presets/boom-ref.wav")
    page.wait_for_function("document.querySelector('#status').textContent === 'Tape requires two channels'")
    assert get("#status").is_visible()
    assert page.evaluate("""() => {
       const r = document.querySelector('#status').getBoundingClientRect();
       return r.top >= 0 && r.bottom <= innerHeight;
    }""")
    if mobile:
        snapshot("-error")
    assert state()["preset"] == "boom"
    step("Try to load mono audio as stereo tape", "Visible load error", "Previous source retained")
    with page.expect_file_chooser() as event:
        press("[data-preset=custom]")
    assert event.value.element.get_attribute("id") == "ref-file"
    event.value.set_files([])
    load("ref", DIST_DIR / "presets/boom-ref.wav")
    state(preset="custom")
    load("tgt", directory / "boom_bwf_trailing.wav")
    state(preset="custom", bwfTimeReference="172800000")
    assert get("[data-preset=custom]").get_attribute("aria-checked") == "true"
    assert get("#r-tc").get_attribute("aria-label") == "01:00:00"
    layout_probe(page, mobile)
    drums["user"] = check_drums(page)
    assert timecode_ink() == "rgb(30, 32, 31)"
    if mobile:
        page.evaluate("scrollTo(0,0)")
        page.wait_for_function("!document.getAnimations().some(a => a.playState === 'running')")
        snapshot("-tc")
    for key in ("aligned", "sum", "ir"):
        download("custom_bwf", key+"_wav", key)
        meta = exports[f"custom_bwf_{key}_wav"]
        assert meta["bwf_time_reference"] == (None if key == "ir" else 172_800_000), meta
    step("Load REF and a TARGET with trailing bext and export three WAVs",
         "User detent selected", "TC 01:00:00", "Aligned and sum keep BWF reference", "IR has no bext")

    load("tape", directory / "tape_bwf.wav")
    state(mode="azimuth", bwfTimeReference="259200000")
    assert get("#r-tc").get_attribute("aria-label") == "01:30:00"
    download("custom_bwf_tape", "stereo_wav", "aligned")
    tape = exports["custom_bwf_tape_stereo_wav"]
    assert tape["channels"] == 2 and tape["bwf_time_reference"] == 259_200_000, tape
    step("Load BWF tape and export stereo", "TC 01:30:00", "Two channels with original BWF reference")

    assert not errors, errors
    detail = dict(layout=layout, drums=drums, presets=presets, stopped_correlation=readings, screenshots=shots, errors=errors)
    flow = dict(name=f"{device} alignment and export", viewport=page.viewport_size, route="/index.html",
                input="touch" if mobile else "mouse and keyboard", status="pass", steps=steps)
    return detail, flow, exports


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    report = dict(schema_version=1, runner="playwright", target="local-static-dist", flows=[], errors=[])
    with tempfile.TemporaryDirectory() as td, sync_playwright() as p:
        folder = Path(td)
        make_trailing_bext_wav(DIST_DIR / "presets/boom-tgt.wav", folder / "boom_bwf_trailing.wav",
                               172_800_000, "Boom Trailing BWF")
        audio, sr = load_wav(DIST_DIR / "presets/azimuth-tape.wav", mono=False)
        save_wav(folder / "tape_bwf.wav", audio, sample_rate=sr, bit_depth=24,
                 bext_chunk=make_bext_chunk(time_reference=259_200_000, description="Tape BWF"))
        server, port = start_server()
        try:
            browser = p.chromium.launch(executable_path=os.environ.get("PLAYWRIGHT_CHROMIUM_PATH") or None)
            for name, width, height, scale in (("desktop", 1280, 900, 1), ("mobile", 390, 844, 3)):
                mobile = name == "mobile"
                page = browser.new_page(viewport=dict(width=width, height=height), is_mobile=mobile,
                                        has_touch=mobile, device_scale_factor=scale, accept_downloads=True)
                detail, flow, exports = exercise(page, f"http://127.0.0.1:{port}/index.html", folder, mobile)
                assert len(exports) == 9
                if mobile:
                    assert report["downloads"] == exports, exports
                else:
                    report["downloads"] = exports
                report[name] = dict(detail, device_scale_factor=scale)
                report["flows"].append(flow)
                page.close()
                print(name, len(flow["steps"]), "steps and nine downloads verified", flush=True)
            browser.close()
        finally:
            server.shutdown()
            server.server_close()
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
