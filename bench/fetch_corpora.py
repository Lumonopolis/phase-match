from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phase_match import load_wav, save_wav

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"

# Primary-verified permissive corpora (ZERO OpenAIR / NC / ND / SA / ARR files):
#   1. edinburghcstr/ami (CC-BY-4.0): real simultaneous IHM + SDM meeting recordings (16 kHz)
#   2. mythicinfinity/libritts_r (CC-BY-4.0, openslr.org/141): clean studio English speech (24 kHz -> 48 kHz)
#   3. Lumonopolis/openrir-ccby (CC-BY-4.0): native 48 kHz real measured room impulse responses
#   4. sfzinstruments/virtuosity_drums (CC0-1.0): native 48 kHz 4-mic simultaneous real acoustic drum kit
#   5. sgossner/VCSL (CC0-1.0): real studio-recorded acoustic instruments

LIBRITTS_SPEAKERS = {
    "libritts_dev_1673.wav": ("dev.clean", 639, 3, "1673"),
    "libritts_dev_251.wav": ("dev.clean", 3200, 4, "251"),
    "libritts_test_4446.wav": ("test.clean", 34, 4, "4446"),
    "libritts_test_8455.wav": ("test.clean", 2199, 4, "8455"),
    "libritts_preset_3570.wav": ("test.clean", 3195, 5, "3570"),
}

OPENRIR_ROWS = {
    "office_mono": ("val", 40, "darmstadt_helsinki__exc221mediumclassroomlinkki__0000"),
    "office_stereo_l": ("test", 211, "tu_ilmenau_srir__h3520__0000"),
    "office_stereo_r": ("test", 212, "tu_ilmenau_srir__h3520__0001"),
}

VD_BASE = "https://raw.githubusercontent.com/sfzinstruments/virtuosity_drums/master/Samples"
VD_HITS = {
    "kick1": ("kick", "kick_snon_vl2_rr1.flac"),
    "kick2": ("kick", "kick_snon_vl2_rr2.flac"),
    "snare1": ("snare", "snare_center_vl10.flac"),
    "snare2": ("snare", "snare_center_vl15.flac"),
    "hh_cl1": ("hh", "hh_closed_vl2_rr1.flac"),
    "hh_cl2": ("hh", "hh_closed_vl2_rr2.flac"),
    "hh_op": ("hh", "hh_open_vl2_rr1.flac"),
    "ride1": ("ride", "ride_ride_vl2_rr1.flac"),
    "ride2": ("ride", "ride_ride_vl2_rr2.flac"),
    "bell": ("ride", "ride_bell_vl2_rr1.flac"),
    "crash": ("crash", "crash_crash_vl2_rr1.flac"),
    "htom": ("htom", "htom_center_vl10.flac"),
}

VCSL_BASE = "https://raw.githubusercontent.com/sgossner/VCSL/master"
VCSL_INSTRUMENTS = {
    "vcsl_recorder.wav": {
        "notes": [
            "Aerophones/Edge-blown Aerophones/Baroque Alto Recorder/Sustain/AltRecorder_Sus_C4_rr1_Main.wav",
            "Aerophones/Edge-blown Aerophones/Baroque Alto Recorder/Sustain/AltRecorder_Sus_D4_rr1_Main.wav",
            "Aerophones/Edge-blown Aerophones/Baroque Alto Recorder/Sustain/AltRecorder_Sus_E4_rr1_Main.wav",
            "Aerophones/Edge-blown Aerophones/Baroque Alto Recorder/Sustain/AltRecorder_Sus_F#4_rr1_Main.wav",
            "Aerophones/Edge-blown Aerophones/Baroque Alto Recorder/Sustain/AltRecorder_Sus_C5_rr1_Main.wav",
            "Aerophones/Edge-blown Aerophones/Baroque Alto Recorder/Sustain/AltRecorder_Sus_D5_rr1_Main.wav",
        ],
        "pattern": [
            (0.0, 0, 0.9), (0.55, 1, 0.85), (1.10, 2, 0.95), (1.70, 4, 1.0),
            (2.40, 5, 0.9), (3.00, 4, 0.85), (3.55, 2, 0.9), (4.15, 3, 0.85),
            (4.75, 2, 0.9), (5.35, 1, 0.85), (5.95, 0, 0.95), (6.50, 4, 0.8),
        ],
        "dur_s": 7.5,
    },
    "vcsl_pipe_organ.wav": {
        "notes": [
            "Aerophones/Edge-blown Aerophones/Pipe Organ/Loud/Rode_Man3Open_A1.wav",
            "Aerophones/Edge-blown Aerophones/Pipe Organ/Loud/Rode_Man3Open_C2.wav",
            "Aerophones/Edge-blown Aerophones/Pipe Organ/Loud/Rode_Man3Open_A2.wav",
            "Aerophones/Edge-blown Aerophones/Pipe Organ/Loud/Rode_Man3Open_C3.wav",
            "Aerophones/Edge-blown Aerophones/Pipe Organ/Loud/Rode_Man3Open_A3.wav",
            "Aerophones/Edge-blown Aerophones/Pipe Organ/Loud/Rode_Man3Open_C4.wav",
        ],
        "pattern": [
            (0.0, 0, 0.7), (0.0, 2, 0.7), (0.0, 3, 0.7), (0.8, 4, 0.8),
            (1.6, 1, 0.7), (1.6, 3, 0.75), (1.6, 5, 0.8), (2.8, 4, 0.75),
            (3.4, 0, 0.7), (3.4, 2, 0.7), (3.4, 5, 0.8), (4.8, 1, 0.7),
            (4.8, 3, 0.75), (4.8, 4, 0.8), (6.0, 2, 0.75), (6.0, 5, 0.8),
        ],
        "dur_s": 7.5,
    },
    "vcsl_concert_harp.wav": {
        "notes": [
            "Chordophones/Composite Chordophones/Concert Harp/KSHarp_D2_f1.wav",
            "Chordophones/Composite Chordophones/Concert Harp/KSHarp_A2_f1.wav",
            "Chordophones/Composite Chordophones/Concert Harp/KSHarp_B3_f1.wav",
            "Chordophones/Composite Chordophones/Concert Harp/KSHarp_D4_f1.wav",
            "Chordophones/Composite Chordophones/Concert Harp/KSHarp_A4_f1.wav",
            "Chordophones/Composite Chordophones/Concert Harp/KSHarp_C5_f1.wav",
            "Chordophones/Composite Chordophones/Concert Harp/KSHarp_E5_f1.wav",
        ],
        "pattern": [
            (0.00 + 1.75 * bar + 0.22 * step, idx, 0.85 if step % 2 == 0 else 0.72)
            for bar in range(4)
            for step, idx in enumerate([0, 1, 3, 4, 5, 6, 4, 2])
        ],
        "dur_s": 7.5,
    },
    "vcsl_harpsichord.wav": {
        "notes": [
            "Chordophones/Zithers/Harpsichord, French/Sustains/Harpsi2_Normal_C2_rr1_Main.wav",
            "Chordophones/Zithers/Harpsichord, French/Sustains/Harpsi2_Normal_D2_rr1_Main.wav",
            "Chordophones/Zithers/Harpsichord, French/Sustains/Harpsi2_Normal_C3_rr1_Main.wav",
            "Chordophones/Zithers/Harpsichord, French/Sustains/Harpsi2_Normal_D3_rr1_Main.wav",
            "Chordophones/Zithers/Harpsichord, French/Sustains/Harpsi2_Normal_A#3_rr1_Main.wav",
            "Chordophones/Zithers/Harpsichord, French/Sustains/Harpsi2_Normal_C4_rr1_Main.wav",
            "Chordophones/Zithers/Harpsichord, French/Sustains/Harpsi2_Normal_C5_rr1_Main.wav",
        ],
        "pattern": [
            (0.00 + 1.60 * bar + 0.20 * step, idx, 0.9 if step % 4 == 0 else 0.72)
            for bar in range(4)
            for step, idx in enumerate([0, 2, 5, 4, 3, 5, 6, 4])
        ],
        "dur_s": 7.2,
    },
    "vcsl_marimba.wav": {
        "notes": [
            "Idiophones/Struck Idiophones/Marimba/Marimba_hit_Outrigger_C2_loud_01.wav",
            "Idiophones/Struck Idiophones/Marimba/Marimba_hit_Outrigger_G2_loud_01.wav",
            "Idiophones/Struck Idiophones/Marimba/Marimba_hit_Outrigger_B2_loud_01.wav",
            "Idiophones/Struck Idiophones/Marimba/Marimba_hit_Outrigger_F3_loud_01.wav",
            "Idiophones/Struck Idiophones/Marimba/Marimba_hit_Outrigger_C4_loud_01.wav",
            "Idiophones/Struck Idiophones/Marimba/Marimba_hit_Outrigger_G4_loud_01.wav",
            "Idiophones/Struck Idiophones/Marimba/Marimba_hit_Outrigger_B4_loud_01.wav",
        ],
        "pattern": [
            (0.00 + 1.50 * bar + 0.1875 * step, idx, 0.95 if step % 2 == 0 else 0.75)
            for bar in range(5)
            for step, idx in enumerate([0, 4, 1, 5, 2, 6, 3, 4])
        ],
        "dur_s": 7.5,
    },
}


def _urlopen_retry(url: str, timeout: int = 60, retries: int = 5) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "phase-match-bench/0.2"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            code = getattr(e, "code", None)
            if code in (429, 500, 502, 503, 504) or code is None:
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
            raise
    raise RuntimeError(f"Failed to fetch {url}")


def _decode_to_wav_array(raw_bytes: bytes, suffix: str, target_sr: int = 48000, mono: bool = True) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / f"in{suffix}"
        out_p = Path(td) / "out.wav"
        in_p.write_bytes(raw_bytes)
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_p), "-ar", str(target_sr)]
        if mono:
            cmd += ["-ac", "1"]
        cmd += ["-c:a", "pcm_s24le", str(out_p)]
        subprocess.run(cmd, check=True)
        arr, _ = load_wav(out_p, mono=mono)
        return arr


def _norm_rms(x: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    r = math.sqrt(float(np.mean(x * x)) + 1e-18)
    y = x * (target_rms / r)
    pk = float(np.max(np.abs(y)))
    if pk > 0.92:
        y = y * (0.92 / pk)
    return y


def _fetch_hf_ami_rows(config: str, hf_split: str, offsets: list[int], length: int = 100) -> list[dict]:
    rows: list[dict] = []
    for off in offsets:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=edinburghcstr/ami&config={config}&split={hf_split}&offset={off}&length={length}"
        )
        data = json.loads(_urlopen_retry(url, timeout=45).decode("utf-8"))
        for item in data.get("rows", []):
            rows.append(item["row"])
        time.sleep(0.15)
    return rows


def fetch_ami_pairs(split_name: str, hf_split: str, target_pairs: int = 18, min_dur_s: float = 4.0) -> list[dict]:
    """Fetch exact matched IHM (close headset) + SDM (distant array) pairs from edinburghcstr/ami (CC-BY-4.0)."""
    out_dir = CACHE_DIR / "ami" / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    index_p = out_dir / "pairs.json"
    if index_p.exists():
        existing = json.loads(index_p.read_text())
        if len(existing) >= target_pairs and all(
            (out_dir / p["ihm_wav"]).exists() and (out_dir / p["sdm_wav"]).exists() for p in existing
        ):
            return existing

    offsets = [0, 300, 800, 1500, 2400, 3500, 4800, 6200]
    ihm_rows = _fetch_hf_ami_rows("ihm", hf_split, offsets, length=100)
    sdm_rows = _fetch_hf_ami_rows("sdm", hf_split, offsets, length=100)

    def _key(r: dict) -> tuple[str, str, int, int]:
        return (
            str(r["meeting_id"]),
            str(r["speaker_id"]),
            int(round(float(r["begin_time"]) * 100)),
            int(round(float(r["end_time"]) * 100)),
        )

    sdm_map = {_key(r): r for r in sdm_rows}
    matched: list[tuple[float, dict, dict]] = []
    seen_keys: set[tuple[str, str, int, int]] = set()
    for r_ihm in ihm_rows:
        k = _key(r_ihm)
        if k in seen_keys or k not in sdm_map:
            continue
        dur = float(r_ihm["end_time"]) - float(r_ihm["begin_time"])
        if dur < min_dur_s or dur > 14.0:
            continue
        seen_keys.add(k)
        matched.append((dur, r_ihm, sdm_map[k]))

    matched.sort(key=lambda x: (-x[0], x[1]["meeting_id"], x[1]["speaker_id"]))
    chosen: list[dict] = []
    per_speaker: dict[str, int] = {}

    for dur, r_ihm, r_sdm in matched:
        spk = f"{r_ihm['meeting_id']}_{r_ihm['speaker_id']}"
        if per_speaker.get(spk, 0) >= 3:
            continue
        per_speaker[spk] = per_speaker.get(spk, 0) + 1
        idx = len(chosen) + 1
        base = f"{split_name}_{idx:02d}_{r_ihm['meeting_id']}_{r_ihm['speaker_id']}"
        ihm_file = f"{base}_ihm.wav"
        sdm_file = f"{base}_sdm.wav"
        ihm_p = out_dir / ihm_file
        sdm_p = out_dir / sdm_file
        if not ihm_p.exists():
            ihm_p.write_bytes(_urlopen_retry(r_ihm["audio"][0]["src"], timeout=45))
        if not sdm_p.exists():
            sdm_p.write_bytes(_urlopen_retry(r_sdm["audio"][0]["src"], timeout=45))
        chosen.append(
            {
                "id": base,
                "meeting_id": r_ihm["meeting_id"],
                "speaker_id": r_ihm["speaker_id"],
                "begin_time": round(float(r_ihm["begin_time"]), 3),
                "end_time": round(float(r_ihm["end_time"]), 3),
                "duration_s": round(dur, 3),
                "ihm_wav": ihm_file,
                "sdm_wav": sdm_file,
            }
        )
        print(f"Fetched AMI {split_name} pair {idx:02d}: {r_ihm['meeting_id']} {r_ihm['speaker_id']} ({dur:.2f}s)")
        if len(chosen) >= target_pairs:
            break

    index_p.write_text(json.dumps(chosen, indent=2))
    return chosen


def fetch_libritts_r_speech() -> list[str]:
    """Fetch studio-clean English speech from mythicinfinity/libritts_r (CC-BY-4.0, openslr.org/141)."""
    out_dir = CACHE_DIR / "speech"
    out_dir.mkdir(parents=True, exist_ok=True)
    sr_out = 48000
    gap = np.zeros(int(0.18 * sr_out), dtype=np.float64)
    done: list[str] = []

    for fname, (hf_split, offset, count, spk_id) in LIBRITTS_SPEAKERS.items():
        out_p = out_dir / fname
        if out_p.exists() and out_p.stat().st_size > 100_000:
            done.append(fname)
            continue
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=mythicinfinity/libritts_r&config=clean&split={hf_split}&offset={offset}&length={count + 4}"
        )
        data = json.loads(_urlopen_retry(url, timeout=45).decode("utf-8"))
        segs: list[np.ndarray] = []
        for item in data.get("rows", []):
            r = item["row"]
            if str(r["speaker_id"]) != spk_id:
                continue
            wav_bytes = _urlopen_retry(r["audio"][0]["src"], timeout=45)
            arr = _decode_to_wav_array(wav_bytes, ".wav", target_sr=sr_out, mono=True)
            # Trim leading/trailing silence cleanly
            nz = np.where(np.abs(arr) > 0.015 * float(np.max(np.abs(arr)) + 1e-12))[0]
            if nz.size > 0:
                s0 = max(0, int(nz[0]) - int(0.03 * sr_out))
                s1 = min(arr.size, int(nz[-1]) + int(0.06 * sr_out))
                arr = arr[s0:s1]
            segs.append(arr)
            if len(segs) >= count:
                break
        assert segs, f"No LibriTTS-R segments fetched for {fname}"
        pieces: list[np.ndarray] = []
        for idx, s in enumerate(segs):
            if idx > 0:
                pieces.append(gap)
            pieces.append(s)
        full = _norm_rms(np.concatenate(pieces), 0.14)
        save_wav(out_p, full, sample_rate=sr_out, bit_depth=24)
        print(f"Fetched LibriTTS-R {fname}: {full.size / sr_out:.2f}s (spk={spk_id}, CC-BY-4.0)")
        done.append(fname)
    return done


def fetch_openrir_ccby() -> list[str]:
    """Fetch 48 kHz real measured mono + stereo RIRs from Lumonopolis/openrir-ccby (CC-BY-4.0)."""
    out_dir = CACHE_DIR / "rirs"
    out_dir.mkdir(parents=True, exist_ok=True)
    mono_p = out_dir / "openrir_office_mono.wav"
    stereo_p = out_dir / "openrir_office_stereo.wav"
    if mono_p.exists() and stereo_p.exists():
        return [mono_p.name, stereo_p.name]

    def _fetch_row(split: str, idx: int, expected_id: str) -> np.ndarray:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=Lumonopolis/openrir-ccby&config=default&split={split}&offset={idx}&length=1"
        )
        data = json.loads(_urlopen_retry(url, timeout=45).decode("utf-8"))
        row = data["rows"][0]["row"]
        assert row["id"] == expected_id, f"Row mismatch: got {row['id']}, expected {expected_id}"
        assert row["license_spdx"] == "CC-BY-4.0", f"Unexpected license {row['license_spdx']}"
        raw = _urlopen_retry(row["audio"][0]["src"], timeout=45)
        return _decode_to_wav_array(raw, ".wav", target_sr=48000, mono=True)

    ir_mono = _fetch_row(*OPENRIR_ROWS["office_mono"])
    save_wav(mono_p, ir_mono, sample_rate=48000, bit_depth=24)
    ir_l = _fetch_row(*OPENRIR_ROWS["office_stereo_l"])
    ir_r = _fetch_row(*OPENRIR_ROWS["office_stereo_r"])
    n_st = min(ir_l.size, ir_r.size)
    save_wav(stereo_p, np.stack([ir_l[:n_st], ir_r[:n_st]], axis=1), sample_rate=48000, bit_depth=24)
    print(f"Fetched openrir-ccby RIRs (CC-BY-4.0, 48 kHz): {mono_p.name}, {stereo_p.name}")
    return [mono_p.name, stereo_p.name]


def fetch_virtuosity_drums_multimic() -> list[str]:
    """Fetch CC0-1.0 48 kHz Virtuosity Drums and assemble matched 4-mic acoustic drum groove stems."""
    out_dir = CACHE_DIR / "instruments"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_files = [
        "virtuosity_drums_oh_stereo.wav",
        "virtuosity_drums_room_stereo.wav",
        "virtuosity_drums_kickmic.wav",
        "virtuosity_drums_snaremic.wav",
    ]
    if all((out_dir / f).exists() for f in stem_files):
        return stem_files

    sr = 48000
    mics = [("oh", False), ("room", False), ("kickmic", True), ("snaremic", True)]
    samples: dict[str, dict[str, np.ndarray]] = {m: {} for m, _ in mics}
    for hit_name, (piece, suf) in VD_HITS.items():
        for mic, is_mono in mics:
            url = f"{VD_BASE}/{mic}/{piece}/{mic}_{suf}"
            raw = _urlopen_retry(url, timeout=60)
            arr = _decode_to_wav_array(raw, ".flac", target_sr=sr, mono=is_mono)
            if not is_mono and arr.ndim == 1:
                arr = np.stack([arr, arr], axis=1)
            samples[mic][hit_name] = arr
        print(f"Fetched Virtuosity Drums 4-mic hit: {hit_name} (CC0-1.0)")

    # Crisp 12.0 s 120 BPM acoustic groove (24 beats = 6 bars; rich kick/snare/hi-hat/ride/crash/tom transients)
    dur_s = 12.0
    n_tot = int(dur_s * sr)
    step_s = 0.125  # 16th note at 120 BPM
    events: list[tuple[float, str, float]] = []
    for bar in range(6):
        t0 = bar * 16 * step_s
        use_ride = bar >= 3
        for st in range(16):
            ts = t0 + st * step_s
            if st == 0 and bar in (0, 3):
                events.append((ts, "crash", 0.72))
            if st in (0, 6, 10):
                events.append((ts, "kick1" if st != 6 else "kick2", 1.0 if st == 0 else 0.85))
            if st in (4, 12):
                events.append((ts, "snare1" if st == 4 else "snare2", 1.0))
            if st == 15 and bar in (2, 5):
                events.append((ts, "htom", 0.85))
            if st % 2 == 0:
                if use_ride:
                    events.append((ts, "bell" if st in (4, 12) else ("ride1" if st % 4 == 0 else "ride2"), 0.82))
                else:
                    if st == 14 and bar in (1, 2):
                        events.append((ts, "hh_op", 0.78))
                    else:
                        events.append((ts, "hh_cl1" if st % 4 == 0 else "hh_cl2", 0.85 if st % 4 == 0 else 0.65))
            elif st in (7, 15) and bar % 2 == 1:
                events.append((ts, "snare1", 0.35))

    out_map = {
        "oh": "virtuosity_drums_oh_stereo.wav",
        "room": "virtuosity_drums_room_stereo.wav",
        "kickmic": "virtuosity_drums_kickmic.wav",
        "snaremic": "virtuosity_drums_snaremic.wav",
    }
    for mic, is_mono in mics:
        buf = np.zeros(n_tot, dtype=np.float64) if is_mono else np.zeros((n_tot, 2), dtype=np.float64)
        for ts, hit, gain in events:
            i0 = int(round(ts * sr))
            seg = samples[mic][hit]
            m_len = min(seg.shape[0], n_tot - i0)
            if m_len > 0:
                buf[i0 : i0 + m_len] += gain * seg[:m_len]
        buf = _norm_rms(buf, 0.14)
        save_wav(out_dir / out_map[mic], buf, sample_rate=sr, bit_depth=24)
        print(f"Assembled {out_map[mic]} ({dur_s:.1f}s @ 48 kHz, CC0-1.0)")
    return stem_files


def fetch_vcsl_instruments() -> list[str]:
    """Fetch CC0-1.0 VCSL real studio-recorded acoustic instrument notes and assemble Track C phrases."""
    out_dir = CACHE_DIR / "instruments"
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 48000
    done: list[str] = []

    for fname, cfg in VCSL_INSTRUMENTS.items():
        out_p = out_dir / fname
        if out_p.exists() and out_p.stat().st_size > 100_000:
            done.append(fname)
            continue
        notes: list[np.ndarray] = []
        for rel in cfg["notes"]:
            url = VCSL_BASE + "/" + urllib.parse.quote(rel)
            raw = _urlopen_retry(url, timeout=60)
            arr = _decode_to_wav_array(raw, ".wav", target_sr=sr, mono=True)
            # Trim dead leading silence >20ms so note attacks land accurately on musical grid
            nz = np.where(np.abs(arr) > 0.02 * float(np.max(np.abs(arr)) + 1e-12))[0]
            if nz.size > 0:
                arr = arr[max(0, int(nz[0]) - int(0.004 * sr)) :]
            arr = arr / (math.sqrt(float(np.mean(arr * arr)) + 1e-18)) * 0.15
            notes.append(arr)
        n_tot = int(round(cfg["dur_s"] * sr))
        buf = np.zeros(n_tot, dtype=np.float64)
        for ts, note_idx, gain in cfg["pattern"]:
            i0 = int(round(ts * sr))
            seg = notes[note_idx]
            # Cap single sustained note at 1.4 s with smooth cosine release
            max_len = min(seg.size, int(1.4 * sr), n_tot - i0)
            if max_len <= 64:
                continue
            chunk = seg[:max_len].copy()
            rel_n = min(max_len // 4, int(0.08 * sr))
            chunk[-rel_n:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(rel_n) / float(rel_n)))
            buf[i0 : i0 + max_len] += gain * chunk
        buf = _norm_rms(buf, 0.14)
        save_wav(out_p, buf, sample_rate=sr, bit_depth=24)
        print(f"Assembled VCSL {fname} ({cfg['dur_s']:.1f}s @ 48 kHz, CC0-1.0)")
        done.append(fname)
    return done


def main() -> None:
    dev_pairs = fetch_ami_pairs("dev", "validation", target_pairs=16, min_dur_s=4.0)
    test_pairs = fetch_ami_pairs("test", "test", target_pairs=20, min_dur_s=4.0)
    speech_files = fetch_libritts_r_speech()
    rir_files = fetch_openrir_ccby()
    drum_files = fetch_virtuosity_drums_multimic()
    vcsl_files = fetch_vcsl_instruments()

    manifest = {
        "provenance": {
            "ami": {"dataset": "edinburghcstr/ami", "license": "CC-BY-4.0"},
            "speech": {"dataset": "mythicinfinity/libritts_r", "source": "https://www.openslr.org/141/", "license": "CC-BY-4.0"},
            "rirs": {"dataset": "Lumonopolis/openrir-ccby", "license": "CC-BY-4.0"},
            "drums": {"dataset": "sfzinstruments/virtuosity_drums", "license": "CC0-1.0"},
            "instruments": {"dataset": "sgossner/VCSL", "license": "CC0-1.0"},
        },
        "ami_dev_count": len(dev_pairs),
        "ami_test_count": len(test_pairs),
        "ami_dev_meetings": sorted({p["meeting_id"] for p in dev_pairs}),
        "ami_test_meetings": sorted({p["meeting_id"] for p in test_pairs}),
        "speech": sorted(speech_files),
        "rirs": sorted(rir_files),
        "instruments": sorted(drum_files + vcsl_files),
    }
    (CACHE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Clean CC-BY-4.0 / CC0-1.0 corpus cache ready:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
