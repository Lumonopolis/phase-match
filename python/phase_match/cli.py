from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np

from .core import align_multimic, align_pair, align_stereo_azimuth
from .io import _EXTENSIBLE_GUID_TAIL, load_wav_with_meta, parse_bext_time_reference, save_wav

_SUPPORTED_WAV_FORMATS = {(1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64)}


def _write_trajectory(path: Path, times_s: np.ndarray, delay_ms: np.ndarray, conf: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "delay_ms", "confidence"])
            for t, d, c in zip(times_s, delay_ms, conf):
                w.writerow([f"{t:.4f}", f"{d:.4f}", f"{c:.4f}"])
    else:
        payload = {
            "format": "phase-match-trajectory-v1",
            "points": [
                {"time_s": round(float(t), 4), "delay_ms": round(float(d), 4), "confidence": round(float(c), 4)}
                for t, d, c in zip(times_s, delay_ms, conf)
            ],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate_wav_header(path: Path, expect_channels: int | None = None) -> tuple[int, int]:
    """Validate WAV RIFF/fmt/data integrity, supported PCM/float format, channel count, and >= 0.25 s duration."""
    raw = path.read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Invalid WAV file: {path}")
    fmt_code = 0
    n_ch = 0
    sr = 0
    bits = 0
    has_fmt = False
    data_bytes = 0
    pos = 12
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack_from("<I", raw, pos + 4)[0]
        body = pos + 8
        chunk_end = min(len(raw), body + csize)
        if cid == b"fmt ":
            if csize < 16 or body + 16 > len(raw):
                raise ValueError(f"Truncated WAV fmt chunk: {path}")
            fmt_code, n_ch, sr = struct.unpack_from("<HHI", raw, body)
            bits = struct.unpack_from("<H", raw, body + 14)[0]
            if fmt_code == 0xFFFE:
                if (
                    csize >= 40
                    and body + 40 <= len(raw)
                    and raw[body + 26 : body + 28] == b"\x00\x00"
                    and raw[body + 28 : body + 40] == _EXTENSIBLE_GUID_TAIL
                ):
                    fmt_code = struct.unpack_from("<H", raw, body + 24)[0]
            has_fmt = True
        elif cid == b"data":
            data_bytes = chunk_end - body
        pos = body + csize + (csize & 1)

    if not has_fmt or data_bytes <= 0 or n_ch <= 0 or sr <= 0:
        raise ValueError(f"Invalid or missing WAV data/fmt chunk: {path}")
    if (fmt_code, bits) not in _SUPPORTED_WAV_FORMATS:
        raise ValueError(f"Unsupported WAV format fmt={fmt_code} bits={bits}: {path}")
    if expect_channels is not None and n_ch != expect_channels:
        raise ValueError(f"Expected {expect_channels}-channel WAV, got {n_ch}ch: {path.name}")
    bps = bits // 8
    n_frames = data_bytes // (bps * n_ch)
    if n_frames < int(0.25 * sr):
        raise ValueError(f"Audio clip must be at least 0.25 s ({path.name})")
    return n_ch, sr


def _collect_wavs_by_stem(directory: Path, label: str) -> tuple[list[Path], dict[str, Path]]:
    if not directory.is_dir():
        raise SystemExit(f"{label} directory not found: {directory}")
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
    if not files:
        raise SystemExit(f"No .wav files found in {directory}")
    by_stem: dict[str, Path] = {}
    for p in files:
        key = p.stem.lower()
        if key in by_stem:
            raise SystemExit(f"Duplicate {label.lower()} stem '{p.stem}' in {directory}")
        by_stem[key] = p
    return files, by_stem


def _select_bext(primary: bytes | None, fallback: bytes | None = None) -> bytes | None:
    if primary is not None and len(primary) > 0:
        return primary
    if fallback is not None and len(fallback) > 0:
        return fallback
    return None


def _check_output_collisions(planned_outputs: list[Path], input_paths: list[Path]) -> None:
    inputs_resolved = {p.resolve() for p in input_paths}
    seen_outputs: set[Path] = set()
    for out_p in planned_outputs:
        res_p = out_p.resolve()
        if res_p in inputs_resolved:
            raise ValueError(f"Refusing to overwrite input file in place: {out_p}")
        if res_p in seen_outputs:
            raise ValueError(f"Duplicate output path collision: {out_p}")
        seen_outputs.add(res_p)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phase-match", description="Dynamic multi-mic & stereo azimuth phase aligner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_al = sub.add_parser("align", help="Align target mic (e.g. boom) onto reference mic (e.g. lav).")
    p_al.add_argument("ref_wav", type=Path)
    p_al.add_argument("target_wav", type=Path)
    p_al.add_argument("-o", "--output", type=Path, required=True, help="Aligned target WAV output (BWF bext preserved).")
    p_al.add_argument("--sum", type=Path, help="Optional coherent sum WAV output (BWF bext preserved).")
    p_al.add_argument("--allpass-ir", type=Path, help="Optional allpass spectral phase FIR WAV output.")
    p_al.add_argument("--trajectory", type=Path, help="Optional delay trajectory (.json or .csv).")
    p_al.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    p_al.add_argument("--max-delay-ms", type=float, default=25.0)
    p_al.add_argument("--no-spectral-phase", action="store_true")
    p_al.add_argument("--static-phase", action="store_true", help="Use frozen global allpass FIR instead of time-varying dynamic spectral phase.")
    p_al.add_argument("--sr", type=int, default=None)
    p_al.add_argument("--bit-depth", type=int, choices=[16, 24], default=24)

    p_az = sub.add_parser("azimuth", help="Fix drifting stereo tape head azimuth (aligns R onto L).")
    p_az.add_argument("stereo_wav", type=Path)
    p_az.add_argument("-o", "--output", type=Path, required=True, help="Corrected stereo WAV output (BWF bext preserved).")
    p_az.add_argument("--sum", type=Path, help="Optional phase-locked mono sum WAV output (BWF bext preserved).")
    p_az.add_argument("--allpass-ir", type=Path, help="Optional allpass spectral phase FIR WAV output.")
    p_az.add_argument("--trajectory", type=Path, help="Optional azimuth skew trajectory (.json or .csv).")
    p_az.add_argument("--max-delay-ms", type=float, default=3.0)
    p_az.add_argument("--no-spectral-phase", action="store_true")
    p_az.add_argument("--sr", type=int, default=None)
    p_az.add_argument("--bit-depth", type=int, choices=[16, 24], default=24)

    p_ba = sub.add_parser(
        "batch",
        help="Batch-align paired ref/target folders, 2-ch Boom+Lav folders, or stereo tape azimuth folders.",
    )
    p_ba.add_argument("input_dir", type=Path, help="Reference folder (pair) or input 2-ch WAV folder (boom-lav/azimuth).")
    p_ba.add_argument("target_dir", type=Path, nargs="?", default=None, help="Target folder for --workflow pair.")
    p_ba.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for aligned WAVs and report.")
    p_ba.add_argument(
        "--workflow",
        choices=["pair", "boom-lav", "azimuth"],
        default="pair",
        help="Batch workflow: paired ref/target folders, 2-ch Boom+Lav folder, or stereo tape azimuth folder.",
    )
    p_ba.add_argument(
        "--ref-channel",
        type=int,
        choices=[0, 1],
        default=None,
        help="Reference channel index (0 or 1) for --workflow boom-lav (default: 0).",
    )
    p_ba.add_argument("--sum", action="store_true", help="Also write <stem>_sum.wav coherent mono sums.")
    p_ba.add_argument("--allpass-ir", action="store_true", help="Also write <stem>_phase_ir.wav allpass FIRs.")
    p_ba.add_argument("--trajectory", choices=["json", "csv"], default=None, help="Also write <stem>_delay.{json,csv}.")
    p_ba.add_argument("--mode", choices=["dynamic", "static"], default=None)
    p_ba.add_argument("--max-delay-ms", type=float, default=None)
    p_ba.add_argument("--no-spectral-phase", action="store_true")
    p_ba.add_argument("--static-phase", action="store_true", help="Use frozen global allpass FIR instead of time-varying dynamic spectral phase.")
    p_ba.add_argument("--sr", type=int, default=None)
    p_ba.add_argument("--bit-depth", type=int, choices=[16, 24], default=24)
    p_ba.add_argument("--report", type=Path, default=None, help="JSON report path (default: <out_dir>/batch_report.json).")

    p_mm = sub.add_parser(
        "multimic",
        help="Crosstalk-immune alignment for 1 Boom + N Actor Lavaliers (lavs-to-boom or boom-to-lavs).",
    )
    p_mm.add_argument("boom_wav", type=Path, help="Shared overhead boom WAV.")
    p_mm.add_argument("lav_wavs", type=Path, nargs="+", help="One or more actor lavalier WAVs.")
    p_mm.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for aligned stems (BWF preserved).")
    p_mm.add_argument("--strategy", choices=["lavs-to-boom", "boom-to-lavs"], default="lavs-to-boom")
    p_mm.add_argument("--sum", action="store_true", help="Also write multimic_mix.wav phase-locked mix.")
    p_mm.add_argument("--max-delay-ms", type=float, default=25.0)
    p_mm.add_argument("--no-spectral-phase", action="store_true")
    p_mm.add_argument("--static-phase", action="store_true")
    p_mm.add_argument("--sr", type=int, default=None)
    p_mm.add_argument("--bit-depth", type=int, choices=[16, 24], default=24)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.sr is not None and args.sr <= 0:
            raise ValueError(f"--sr must be > 0, got {args.sr}")
        if args.max_delay_ms is not None and args.max_delay_ms <= 0:
            raise ValueError(f"--max-delay-ms must be > 0, got {args.max_delay_ms}")

        if args.cmd == "align":
            ref, sr, ref_meta = load_wav_with_meta(args.ref_wav, target_sr=args.sr, mono=True)
            tgt, _, tgt_meta = load_wav_with_meta(args.target_wav, target_sr=sr, mono=True)
            bext = _select_bext(tgt_meta.bext_chunk, ref_meta.bext_chunk)
            bwf_tr = parse_bext_time_reference(bext)
            res = align_pair(
                ref,
                tgt,
                sr=sr,
                mode=args.mode,
                max_delay_ms=args.max_delay_ms,
                spectral_phase=not args.no_spectral_phase,
                dynamic_phase=not args.static_phase,
            )
            save_wav(args.output, res.aligned_target, sample_rate=sr, bit_depth=args.bit_depth, bext_chunk=bext)
            if args.sum:
                save_wav(args.sum, res.aligned_sum, sample_rate=sr, bit_depth=args.bit_depth, bext_chunk=bext)
            if args.allpass_ir:
                save_wav(args.allpass_ir, res.allpass_fir, sample_rate=sr, bit_depth=args.bit_depth)
            if args.trajectory:
                _write_trajectory(args.trajectory, res.delay_times_s, res.delay_ms, res.confidence)
            print(
                json.dumps(
                    {
                        "mode": res.mode,
                        "sample_rate": sr,
                        "bwf_time_reference": bwf_tr,
                        "polarity": res.polarity,
                        "mean_delay_ms": round(res.mean_delay_ms, 3),
                        "delay_range_ms": round(res.delay_range_ms, 3),
                        "metrics_before": res.metrics_before,
                        "metrics_after": res.metrics_after,
                        "solve_time_ms": round(res.solve_time_ms, 1),
                    },
                    indent=2,
                )
            )
            return 0

        if args.cmd == "azimuth":
            stereo, sr, st_meta = load_wav_with_meta(args.stereo_wav, target_sr=args.sr, mono=False)
            if stereo.shape[1] != 2:
                raise ValueError(f"azimuth requires 2-channel stereo WAV, got shape {stereo.shape}")
            bext = _select_bext(st_meta.bext_chunk)
            fixed, res = align_stereo_azimuth(
                stereo, sr=sr, max_delay_ms=args.max_delay_ms, spectral_phase=not args.no_spectral_phase
            )
            save_wav(args.output, fixed, sample_rate=sr, bit_depth=args.bit_depth, bext_chunk=bext)
            if args.sum:
                save_wav(args.sum, res.aligned_sum, sample_rate=sr, bit_depth=args.bit_depth, bext_chunk=bext)
            if args.allpass_ir:
                save_wav(args.allpass_ir, res.allpass_fir, sample_rate=sr, bit_depth=args.bit_depth)
            if args.trajectory:
                _write_trajectory(args.trajectory, res.delay_times_s, res.delay_ms, res.confidence)
            print(
                json.dumps(
                    {
                        "mode": "azimuth",
                        "sample_rate": sr,
                        "bwf_time_reference": parse_bext_time_reference(bext),
                        "polarity": res.polarity,
                        "mean_delay_ms": round(res.mean_delay_ms, 4),
                        "delay_range_ms": round(res.delay_range_ms, 4),
                        "metrics_before": res.metrics_before,
                        "metrics_after": res.metrics_after,
                        "solve_time_ms": round(res.solve_time_ms, 1),
                    },
                    indent=2,
                )
            )
            return 0

        if args.cmd == "batch":
            if args.workflow == "azimuth" and args.mode is not None:
                raise ValueError("--mode is not applicable to --workflow azimuth")
            if args.workflow != "boom-lav" and args.ref_channel is not None:
                raise ValueError("--ref-channel is only applicable to --workflow boom-lav")

            mode = args.mode or "dynamic"
            ref_ch = 0 if args.ref_channel is None else args.ref_channel
            rows: list[dict] = []
            spectral = not args.no_spectral_phase
            report_p = args.report or (args.out_dir / "batch_report.json")

            if args.workflow == "pair":
                if args.target_dir is None:
                    raise ValueError("--workflow pair requires both input_dir (ref) and target_dir.")
                ref_files, ref_by_stem = _collect_wavs_by_stem(args.input_dir, "Reference")
                tgt_files, _ = _collect_wavs_by_stem(args.target_dir, "Target")
                missing = [tp.name for tp in tgt_files if tp.stem.lower() not in ref_by_stem]
                if missing:
                    raise SystemExit(
                        f"Missing matching reference WAV(s) in {args.input_dir}: {', '.join(missing[:5])}"
                    )
                planned_outs: list[Path] = [report_p]
                for tp in tgt_files:
                    rp = ref_by_stem[tp.stem.lower()]
                    _validate_wav_header(rp)
                    _validate_wav_header(tp)
                    stem = tp.stem
                    planned_outs.append(args.out_dir / f"{stem}_aligned.wav")
                    if args.sum:
                        planned_outs.append(args.out_dir / f"{stem}_sum.wav")
                    if args.allpass_ir:
                        planned_outs.append(args.out_dir / f"{stem}_phase_ir.wav")
                    if args.trajectory:
                        planned_outs.append(args.out_dir / f"{stem}_delay.{args.trajectory}")
                _check_output_collisions(planned_outs, ref_files + tgt_files)

                max_d = 25.0 if args.max_delay_ms is None else args.max_delay_ms
                args.out_dir.mkdir(parents=True, exist_ok=True)
                for tp in tgt_files:
                    rp = ref_by_stem[tp.stem.lower()]
                    stem = tp.stem
                    ref, sr, ref_meta = load_wav_with_meta(rp, target_sr=args.sr, mono=True)
                    tgt, _, tgt_meta = load_wav_with_meta(tp, target_sr=sr, mono=True)
                    bext = _select_bext(tgt_meta.bext_chunk, ref_meta.bext_chunk)
                    bwf_tr = parse_bext_time_reference(bext)
                    res = align_pair(
                        ref,
                        tgt,
                        sr=sr,
                        mode=mode,
                        max_delay_ms=max_d,
                        spectral_phase=spectral,
                        dynamic_phase=not args.static_phase,
                    )
                    out_p = args.out_dir / f"{stem}_aligned.wav"
                    save_wav(out_p, res.aligned_target, sample_rate=sr, bit_depth=args.bit_depth, bext_chunk=bext)
                    if args.sum:
                        save_wav(
                            args.out_dir / f"{stem}_sum.wav",
                            res.aligned_sum,
                            sample_rate=sr,
                            bit_depth=args.bit_depth,
                            bext_chunk=bext,
                        )
                    if args.allpass_ir:
                        save_wav(args.out_dir / f"{stem}_phase_ir.wav", res.allpass_fir, sample_rate=sr, bit_depth=args.bit_depth)
                    if args.trajectory:
                        _write_trajectory(
                            args.out_dir / f"{stem}_delay.{args.trajectory}",
                            res.delay_times_s,
                            res.delay_ms,
                            res.confidence,
                        )
                    rows.append(
                        {
                            "ref": rp.name,
                            "target": tp.name,
                            "out": str(out_p),
                            "workflow": "pair",
                            "mode": res.mode,
                            "sample_rate": sr,
                            "bwf_time_reference": bwf_tr,
                            "polarity": res.polarity,
                            "mean_delay_ms": round(res.mean_delay_ms, 3),
                            "delay_range_ms": round(res.delay_range_ms, 3),
                            "sum_gain_before_db": res.metrics_before["band_sum_gain_db"],
                            "sum_gain_after_db": res.metrics_after["band_sum_gain_db"],
                            "comb_notch_before_db": res.metrics_before["comb_notch_db"],
                            "comb_notch_after_db": res.metrics_after["comb_notch_db"],
                            "solve_ms": round(res.solve_time_ms, 1),
                        }
                    )
            else:
                if args.target_dir is not None:
                    raise ValueError(f"target_dir is only used with --workflow pair (got {args.target_dir}).")
                in_files, _ = _collect_wavs_by_stem(args.input_dir, "Input")
                suffix = "_aligned.wav" if args.workflow == "boom-lav" else "_restored.wav"
                planned_outs = [report_p]
                for ip in in_files:
                    _validate_wav_header(ip, expect_channels=2)
                    stem = ip.stem
                    planned_outs.append(args.out_dir / f"{stem}{suffix}")
                    if args.sum:
                        planned_outs.append(args.out_dir / f"{stem}_sum.wav")
                    if args.allpass_ir:
                        planned_outs.append(args.out_dir / f"{stem}_phase_ir.wav")
                    if args.trajectory:
                        planned_outs.append(args.out_dir / f"{stem}_delay.{args.trajectory}")
                _check_output_collisions(planned_outs, in_files)

                args.out_dir.mkdir(parents=True, exist_ok=True)
                if args.workflow == "boom-lav":
                    max_d = 25.0 if args.max_delay_ms is None else args.max_delay_ms
                    tgt_ch = 1 - ref_ch
                    for ip in in_files:
                        stem = ip.stem
                        st, sr, st_meta = load_wav_with_meta(ip, target_sr=args.sr, mono=False)
                        bext = _select_bext(st_meta.bext_chunk)
                        ref = st[:, ref_ch]
                        tgt = st[:, tgt_ch]
                        res = align_pair(
                            ref,
                            tgt,
                            sr=sr,
                            mode=mode,
                            max_delay_ms=max_d,
                            spectral_phase=spectral,
                            dynamic_phase=not args.static_phase,
                        )
                        n = res.aligned_target.size
                        cols: list[np.ndarray] = [np.empty(0), np.empty(0)]
                        cols[ref_ch] = ref[:n]
                        cols[tgt_ch] = res.aligned_target
                        out_stereo = np.stack(cols, axis=1)
                        out_p = args.out_dir / f"{stem}_aligned.wav"
                        save_wav(
                            out_p,
                            out_stereo,
                            sample_rate=sr,
                            bit_depth=args.bit_depth,
                            bext_chunk=bext,
                        )
                        if args.sum:
                            save_wav(
                                args.out_dir / f"{stem}_sum.wav",
                                res.aligned_sum,
                                sample_rate=sr,
                                bit_depth=args.bit_depth,
                                bext_chunk=bext,
                            )
                        if args.allpass_ir:
                            save_wav(
                                args.out_dir / f"{stem}_phase_ir.wav",
                                res.allpass_fir,
                                sample_rate=sr,
                                bit_depth=args.bit_depth,
                            )
                        if args.trajectory:
                            _write_trajectory(
                                args.out_dir / f"{stem}_delay.{args.trajectory}",
                                res.delay_times_s,
                                res.delay_ms,
                                res.confidence,
                            )
                        rows.append(
                            {
                                "input": ip.name,
                                "out": str(out_p),
                                "workflow": "boom-lav",
                                "ref_channel": ref_ch,
                                "mode": res.mode,
                                "sample_rate": sr,
                                "bwf_time_reference": parse_bext_time_reference(bext),
                                "polarity": res.polarity,
                                "mean_delay_ms": round(res.mean_delay_ms, 3),
                                "delay_range_ms": round(res.delay_range_ms, 3),
                                "sum_gain_before_db": res.metrics_before["band_sum_gain_db"],
                                "sum_gain_after_db": res.metrics_after["band_sum_gain_db"],
                                "comb_notch_before_db": res.metrics_before["comb_notch_db"],
                                "comb_notch_after_db": res.metrics_after["comb_notch_db"],
                                "solve_ms": round(res.solve_time_ms, 1),
                            }
                        )
                else:
                    max_d = 3.0 if args.max_delay_ms is None else args.max_delay_ms
                    for ip in in_files:
                        stem = ip.stem
                        st, sr, st_meta = load_wav_with_meta(ip, target_sr=args.sr, mono=False)
                        bext = _select_bext(st_meta.bext_chunk)
                        fixed, res = align_stereo_azimuth(
                            st, sr=sr, max_delay_ms=max_d, spectral_phase=spectral
                        )
                        out_p = args.out_dir / f"{stem}_restored.wav"
                        save_wav(
                            out_p,
                            fixed,
                            sample_rate=sr,
                            bit_depth=args.bit_depth,
                            bext_chunk=bext,
                        )
                        if args.sum:
                            save_wav(
                                args.out_dir / f"{stem}_sum.wav",
                                res.aligned_sum,
                                sample_rate=sr,
                                bit_depth=args.bit_depth,
                                bext_chunk=bext,
                            )
                        if args.allpass_ir:
                            save_wav(
                                args.out_dir / f"{stem}_phase_ir.wav",
                                res.allpass_fir,
                                sample_rate=sr,
                                bit_depth=args.bit_depth,
                            )
                        if args.trajectory:
                            _write_trajectory(
                                args.out_dir / f"{stem}_delay.{args.trajectory}",
                                res.delay_times_s,
                                res.delay_ms,
                                res.confidence,
                            )
                        rows.append(
                            {
                                "input": ip.name,
                                "out": str(out_p),
                                "workflow": "azimuth",
                                "mode": "azimuth",
                                "sample_rate": sr,
                                "bwf_time_reference": parse_bext_time_reference(bext),
                                "polarity": res.polarity,
                                "mean_delay_ms": round(res.mean_delay_ms, 4),
                                "delay_range_ms": round(res.delay_range_ms, 4),
                                "hf_gain_before_db": res.metrics_before["hf_sum_gain_db"],
                                "hf_gain_after_db": res.metrics_after["hf_sum_gain_db"],
                                "comb_notch_before_db": res.metrics_before["comb_notch_db"],
                                "comb_notch_after_db": res.metrics_after["comb_notch_db"],
                                "solve_ms": round(res.solve_time_ms, 1),
                            }
                        )

            report_p.parent.mkdir(parents=True, exist_ok=True)
            report_p.write_text(
                json.dumps({"workflow": args.workflow, "count": len(rows), "files": rows}, indent=2),
                encoding="utf-8",
            )
            print(f"Batch ({args.workflow}) aligned {len(rows)} files -> {args.out_dir} (report: {report_p})")
            return 0

        if args.cmd == "multimic":
            if args.sr is not None and args.sr <= 0:
                raise ValueError(f"--sr must be positive, got {args.sr}")
            if args.max_delay_ms <= 0:
                raise ValueError(f"--max-delay-ms must be positive, got {args.max_delay_ms}")
            _validate_wav_header(args.boom_wav)
            for lp in args.lav_wavs:
                _validate_wav_header(lp)
            planned_mm = [args.out_dir / f"{args.boom_wav.stem}_aligned.wav", args.out_dir / "multimic_report.json"]
            for lp in args.lav_wavs:
                planned_mm.append(args.out_dir / f"{lp.stem}_aligned.wav")
            if args.sum:
                planned_mm.append(args.out_dir / "multimic_mix.wav")
            _check_output_collisions(planned_mm, [args.boom_wav, *args.lav_wavs])
            boom, sr, boom_meta = load_wav_with_meta(args.boom_wav, target_sr=args.sr, mono=True)
            lavs = []
            lav_metas = []
            for lp in args.lav_wavs:
                lx, _, lm = load_wav_with_meta(lp, target_sr=sr, mono=True)
                lavs.append(lx)
                lav_metas.append(lm)

            strat = "lavs_to_boom" if args.strategy == "lavs-to-boom" else "boom_to_lavs"
            args.out_dir.mkdir(parents=True, exist_ok=True)
            res = align_multimic(
                boom,
                lavs,
                sr=sr,
                strategy=strat,
                max_delay_ms=args.max_delay_ms,
                spectral_phase=not args.no_spectral_phase,
                dynamic_phase=not args.static_phase,
            )
            boom_out = args.out_dir / f"{args.boom_wav.stem}_aligned.wav"
            save_wav(boom_out, res.aligned_boom, sample_rate=sr, bit_depth=args.bit_depth, bext_chunk=boom_meta.bext_chunk)
            lav_outs = []
            for idx, (lp, al, lm) in enumerate(zip(args.lav_wavs, res.aligned_lavs, lav_metas)):
                lo = args.out_dir / f"{lp.stem}_aligned.wav"
                bext = _select_bext(lm.bext_chunk, boom_meta.bext_chunk)
                save_wav(lo, al, sample_rate=sr, bit_depth=args.bit_depth, bext_chunk=bext)
                lav_outs.append(
                    {
                        "lav": lp.name,
                        "out": str(lo),
                        "polarity": res.lav_results[idx].polarity,
                        "mean_delay_ms": round(res.lav_results[idx].mean_delay_ms, 3),
                        "crosstalk_rejected_pct": res.crosstalk_rejected_pct[idx],
                    }
                )
            if args.sum:
                save_wav(
                    args.out_dir / "multimic_mix.wav",
                    res.aligned_mix,
                    sample_rate=sr,
                    bit_depth=args.bit_depth,
                    bext_chunk=boom_meta.bext_chunk,
                )
            summary = {
                "strategy": strat,
                "sample_rate": sr,
                "boom": str(boom_out),
                "lavs": lav_outs,
                "mix_gain_before_db": res.mix_gain_before_db,
                "mix_gain_after_db": res.mix_gain_after_db,
                "solve_time_ms": round(res.solve_time_ms, 1),
            }
            (args.out_dir / "multimic_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary, indent=2))
            return 0
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    return 1


if __name__ == "__main__":
    sys.exit(main())
