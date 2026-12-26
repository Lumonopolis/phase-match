from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"

# Real OpenAIR (CC-BY 4.0, University of York) 48 kHz dry speech/instruments + stereo ORTF room IR
OPENAIR_FILES = {
    "adult_female_speech.wav": "https://webfiles.york.ac.uk/OPENAIR/Anechoic/acoustics-and-psychoacoustics-book/mono/adult_female_speech.wav",
    "flute_music.wav": "https://webfiles.york.ac.uk/OPENAIR/Anechoic/acoustics-and-psychoacoustics-book/mono/flute_music.wav",
    "tuba_music.wav": "https://webfiles.york.ac.uk/OPENAIR/Anechoic/acoustics-and-psychoacoustics-book/mono/tuba_music.wav",
    "drums.wav": "https://webfiles.york.ac.uk/OPENAIR/Anechoic/synthesised-drums/mono/drums.wav",
    "singing.wav": "https://webfiles.york.ac.uk/OPENAIR/Anechoic/operatic-voice/mono/singing.wav",
    "trumpet.wav": "https://webfiles.york.ac.uk/OPENAIR/Anechoic/handel-trumpet/mono/tr-1788d-piece4-sl.wav",
    "viola.wav": "https://webfiles.york.ac.uk/OPENAIR/Anechoic/modern-viola/mono/modern-viola-c-major-detache.wav",
    "stairwell_ortf.wav": "https://webfiles.york.ac.uk/OPENAIR/IRs/stairway-university-york/stereo/stairwell_ortf.wav",
    "typing_omni.wav": "https://webfiles.york.ac.uk/OPENAIR/IRs/terrys-typing-room/mono/terrys_typing_omni.wav",
}


def _urlopen_retry(url: str, timeout: int = 60, retries: int = 5) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "phase-match-bench/0.1"})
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
    """Fetch exact matched IHM (close headset) + SDM (distant array) pairs from edinburghcstr/ami (CC-BY 4.0)."""
    out_dir = CACHE_DIR / "ami" / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    index_p = out_dir / "pairs.json"
    if index_p.exists():
        existing = json.loads(index_p.read_text())
        if len(existing) >= target_pairs and all((out_dir / p["ihm_wav"]).exists() and (out_dir / p["sdm_wav"]).exists() for p in existing):
            return existing

    # Sample across multiple meetings in the split (spread offsets across the split!)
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

    # Prefer diverse meetings and speakers, sorted by clean duration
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


def main() -> None:
    dev_pairs = fetch_ami_pairs("dev", "validation", target_pairs=16, min_dur_s=4.0)
    test_pairs = fetch_ami_pairs("test", "test", target_pairs=20, min_dur_s=4.0)

    oa_dir = CACHE_DIR / "openair"
    oa_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in OPENAIR_FILES.items():
        out_p = oa_dir / fname
        if not out_p.exists() or out_p.stat().st_size < 1000:
            out_p.write_bytes(_urlopen_retry(url, timeout=90))
            print(f"Fetched OpenAIR {fname} ({out_p.stat().st_size // 1024} kB)")

    manifest = {
        "ami_dev_count": len(dev_pairs),
        "ami_test_count": len(test_pairs),
        "ami_dev_meetings": sorted({p["meeting_id"] for p in dev_pairs}),
        "ami_test_meetings": sorted({p["meeting_id"] for p in test_pairs}),
        "openair": sorted(OPENAIR_FILES.keys()),
    }
    (CACHE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Corpus cache ready:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
