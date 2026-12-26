from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

BEXT_MIN_SIZE = 602
BEXT_TIME_REF_OFFSET = 338
_MAX_U64 = (1 << 64) - 1
_EXTENSIBLE_GUID_TAIL = b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


@dataclass
class WavMeta:
    sample_rate: int
    channels: int
    bit_depth: int
    bext_chunk: bytes | None = None
    time_reference: int | None = None


def parse_bext_time_reference(bext_chunk: bytes | None) -> int | None:
    """Extract 64-bit BWF TimeReference (samples since midnight) from EBU Tech 3285 bext payload."""
    if bext_chunk is None or len(bext_chunk) < BEXT_TIME_REF_OFFSET + 8:
        return None
    return int(struct.unpack_from("<Q", bext_chunk, BEXT_TIME_REF_OFFSET)[0])


def rescale_bext_chunk(bext_chunk: bytes | None, orig_sr: int, target_sr: int) -> bytes | None:
    """Preserve BWF bext metadata while rescaling 64-bit TimeReference with exact uint64 arithmetic."""
    if bext_chunk is None:
        return None
    if orig_sr == target_sr or orig_sr <= 0 or target_sr <= 0 or len(bext_chunk) < BEXT_TIME_REF_OFFSET + 8:
        return bytes(bext_chunk)
    buf = bytearray(bext_chunk)
    old_ref = int(struct.unpack_from("<Q", buf, BEXT_TIME_REF_OFFSET)[0])
    new_ref = (old_ref * int(target_sr) + (int(orig_sr) // 2)) // int(orig_sr)
    struct.pack_into("<Q", buf, BEXT_TIME_REF_OFFSET, min(_MAX_U64, max(0, new_ref)))
    return bytes(buf)


def make_bext_chunk(
    time_reference: int = 0,
    description: str = "",
    originator: str = "phase-match",
    origination_date: str = "",
    origination_time: str = "",
) -> bytes:
    """Build a valid EBU Tech 3285 v1 BWF bext chunk (602 bytes) with exact TimeReference."""
    buf = bytearray(BEXT_MIN_SIZE)
    desc_b = description.encode("ascii", errors="ignore")[:256]
    orig_b = originator.encode("ascii", errors="ignore")[:32]
    date_b = origination_date.encode("ascii", errors="ignore")[:10]
    time_b = origination_time.encode("ascii", errors="ignore")[:8]
    buf[0 : len(desc_b)] = desc_b
    buf[256 : 256 + len(orig_b)] = orig_b
    buf[320 : 320 + len(date_b)] = date_b
    buf[330 : 330 + len(time_b)] = time_b
    tr = min(_MAX_U64, max(0, int(time_reference)))
    struct.pack_into("<QH", buf, BEXT_TIME_REF_OFFSET, tr, 1)
    return bytes(buf)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be > 0, got orig_sr={orig_sr} target_sr={target_sr}")
    x = np.asarray(audio, dtype=np.float64)
    if orig_sr == target_sr or x.size == 0:
        return x.copy()
    g = math.gcd(int(orig_sr), int(target_sr))
    up, down = int(target_sr) // g, int(orig_sr) // g
    if x.ndim == 1:
        return resample_poly(x, up, down).astype(np.float64)
    cols = [resample_poly(x[:, c], up, down) for c in range(x.shape[1])]
    return np.stack(cols, axis=1).astype(np.float64)


def load_wav_with_meta(
    path: str | Path,
    target_sr: int | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, int, WavMeta]:
    """Load mono/multichannel PCM, IEEE float32/64, or WAVE_FORMAT_EXTENSIBLE WAV plus BWF bext metadata."""
    if target_sr is not None and int(target_sr) <= 0:
        raise ValueError(f"target_sr must be > 0, got {target_sr}")
    raw = Path(path).read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Invalid WAV file: {path}")

    fmt_code = 0
    n_channels = 0
    sr = 0
    bits = 0
    has_fmt = False
    data_chunk = b""
    bext_chunk: bytes | None = None
    pos = 12
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack_from("<I", raw, pos + 4)[0]
        body = pos + 8
        chunk_end = min(len(raw), body + csize)
        if cid == b"fmt ":
            if csize < 16 or body + 16 > len(raw):
                raise ValueError(f"Truncated WAV fmt chunk: {path}")
            fmt_code, n_channels, sr = struct.unpack_from("<HHI", raw, body)
            bits = struct.unpack_from("<H", raw, body + 14)[0]
            if fmt_code == 0xFFFE:
                if csize >= 40 and body + 40 <= len(raw) and raw[body + 28 : body + 40] == _EXTENSIBLE_GUID_TAIL and raw[body + 26 : body + 28] == b"\x00\x00":
                    fmt_code = struct.unpack_from("<H", raw, body + 24)[0]
            has_fmt = True
        elif cid == b"bext":
            bext_chunk = raw[body:chunk_end] or None
        elif cid == b"data":
            data_chunk = raw[body:chunk_end]
        pos = body + csize + (csize & 1)

    if not has_fmt or not data_chunk or n_channels <= 0 or sr <= 0:
        raise ValueError(f"Invalid or missing WAV data/fmt chunk: {path}")
    if fmt_code not in (1, 3):
        raise ValueError(f"Unsupported WAV format fmt={fmt_code} bits={bits}: {path}")
    if bits <= 0:
        raise ValueError(f"Invalid WAV bit depth bits={bits}: {path}")

    if fmt_code == 3 and bits == 32:
        arr = np.frombuffer(data_chunk[: (len(data_chunk) // 4) * 4], dtype="<f4").astype(np.float64)
    elif fmt_code == 3 and bits == 64:
        arr = np.frombuffer(data_chunk[: (len(data_chunk) // 8) * 8], dtype="<f8").copy()
    elif fmt_code == 1 and bits == 8:
        arr = (np.frombuffer(data_chunk, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif fmt_code == 1 and bits == 16:
        arr = np.frombuffer(data_chunk[: (len(data_chunk) // 2) * 2], dtype="<i2").astype(np.float64) / 32768.0
    elif fmt_code == 1 and bits == 24:
        n_samp = len(data_chunk) // 3
        b = np.frombuffer(data_chunk[: n_samp * 3], dtype=np.uint8).reshape(n_samp, 3)
        signed = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float64) / 8388608.0
    elif fmt_code == 1 and bits == 32:
        arr = np.frombuffer(data_chunk[: (len(data_chunk) // 4) * 4], dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV format fmt={fmt_code} bits={bits}: {path}")

    if n_channels > 1:
        n_frames = arr.size // n_channels
        arr = arr[: n_frames * n_channels].reshape(n_frames, n_channels)
        if mono:
            arr = arr.mean(axis=1)
    elif not mono:
        arr = arr[:, None]

    orig_sr = int(sr)
    if target_sr is not None and int(target_sr) != orig_sr:
        arr = resample_audio(arr, orig_sr, int(target_sr))
        bext_chunk = rescale_bext_chunk(bext_chunk, orig_sr, int(target_sr))
        sr = int(target_sr)

    out_channels = arr.shape[1] if arr.ndim == 2 else 1
    meta = WavMeta(
        sample_rate=int(sr),
        channels=out_channels,
        bit_depth=int(bits),
        bext_chunk=bext_chunk,
        time_reference=parse_bext_time_reference(bext_chunk),
    )
    return arr, int(sr), meta


def load_wav(path: str | Path, target_sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Load mono/stereo PCM (8/16/24/32-bit int), IEEE float32/64, or WAVE_FORMAT_EXTENSIBLE WAV."""
    arr, sr, _ = load_wav_with_meta(path, target_sr=target_sr, mono=mono)
    return arr, sr


def _wav_chunk(cid: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if (len(payload) & 1) else b""
    return cid + struct.pack("<I", len(payload)) + payload + pad


def save_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 48000,
    bit_depth: int = 24,
    bext_chunk: bytes | None = None,
) -> Path:
    """Write mono or multi-channel PCM WAV (16-bit or 24-bit) with optional BWF bext chunk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        n_channels = 1
        flat = x
    elif x.ndim == 2:
        if x.shape[1] <= 0:
            raise ValueError(f"Audio must have at least 1 channel, got shape {x.shape}")
        n_channels = x.shape[1]
        flat = x.reshape(-1)
    else:
        raise ValueError("Audio must be 1D or 2D (samples, channels)")

    sr = int(round(sample_rate))
    if sr <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")

    clipped = np.clip(flat, -0.999999, 0.999999)
    if bit_depth == 16:
        raw_pcm = np.round(clipped * 32767.0).astype("<i2").tobytes()
        bps = 2
    elif bit_depth == 24:
        ints = np.round(clipped * 8388607.0).astype(np.int32)
        ints = np.where(ints < 0, ints + 0x1000000, ints)
        b = np.empty((ints.size, 3), dtype=np.uint8)
        b[:, 0] = ints & 0xFF
        b[:, 1] = (ints >> 8) & 0xFF
        b[:, 2] = (ints >> 16) & 0xFF
        raw_pcm = b.tobytes()
        bps = 3
    else:
        raise ValueError(f"Unsupported bit_depth={bit_depth}")

    block_align = n_channels * bps
    fmt_payload = struct.pack("<HHIIHH", 1, n_channels, sr, sr * block_align, block_align, bit_depth)

    body = bytearray()
    if bext_chunk is not None and len(bext_chunk) > 0:
        body += _wav_chunk(b"bext", bytes(bext_chunk))
    body += _wav_chunk(b"fmt ", fmt_payload)
    body += _wav_chunk(b"data", raw_pcm)

    riff = b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + bytes(body)
    out_path.write_bytes(riff)
    return out_path
