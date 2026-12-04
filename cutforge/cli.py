"""Command-line interface for CutForge Video Studio."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .cards import FontNotFoundError
from .media import FFmpegError, VerificationError
from .narration import TTSError
from .pipeline import (
    BuildError,
    build_project,
    check_project,
    extract_frames,
    format_plan_table,
    insert_segment,
    plan_project,
)


def _add_common_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tts-cmd",
        default=None,
        help="Override TTS command template (placeholders: {voice}, {speed}, {out}, optional {text}).",
    )
    parser.add_argument(
        "--gap",
        type=float,
        default=None,
        help="Override silence gap between segments in seconds (default: project gap_seconds or 0.6).",
    )
    parser.add_argument(
        "--crossfade",
        action="store_true",
        default=None,
        help="Enable 0.25s crossfade transitions at segment joins (default: off / hard cuts).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cutforge",
        description="CutForge — deterministic, restart-safe CLI video assembly studio.",
    )
    parser.add_argument("--version", action="version", version=f"cutforge {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # build
    p_build = sub.add_parser("build", help="Probe, render cached segments, assemble master, web encode, and captions.")
    p_build.add_argument("project", type=Path, help="Path to episode project JSON file.")
    p_build.add_argument(
        "--only",
        default=None,
        help="Comma-separated list of segment IDs to render into cache (skips final assembly).",
    )
    p_build.add_argument(
        "--skip-web",
        action="store_true",
        help="Skip the size-capped web encode step.",
    )
    _add_common_overrides(p_build)

    # probe
    p_probe = sub.add_parser("probe", help="Print probed segment durations and total runtime without rendering video.")
    p_probe.add_argument("project", type=Path, help="Path to episode project JSON file.")
    _add_common_overrides(p_probe)

    # check
    p_check = sub.add_parser("check", help="Validate schema, card windows, file existence, themes, and fonts.")
    p_check.add_argument("project", type=Path, help="Path to episode project JSON file.")
    _add_common_overrides(p_check)

    # frames
    p_frames = sub.add_parser("frames", help="Extract verification PNG frames at segment starts and card midpoints.")
    p_frames.add_argument("project", type=Path, help="Path to episode project JSON file.")
    p_frames.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for extracted PNGs.")
    _add_common_overrides(p_frames)

    # insert
    p_insert = sub.add_parser("insert", help="Splice a segment JSON into a project file after an existing segment.")
    p_insert.add_argument("project", type=Path, help="Path to episode project JSON file.")
    p_insert.add_argument("--after", required=True, dest="after_id", help="Segment ID to insert after.")
    p_insert.add_argument("--segment", required=True, type=Path, help="Path to new segment JSON file.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            result = check_project(
                args.project,
                tts_cmd_override=args.tts_cmd,
                gap_override=args.gap,
                crossfade_override=True if args.crossfade else None,
            )
            for issue in result.issues:
                stream = sys.stderr if issue.level == "error" else sys.stdout
                print(issue.format(), file=stream)

            if result.ok:
                print(
                    f"CHECK OK: {args.project} "
                    f"({len(result.project.segments) if result.project else 0} segment(s), "
                    f"{len(result.warnings)} warning(s))."
                )
                return 0
            print(
                f"CHECK FAILED: {len(result.errors)} error(s), {len(result.warnings)} warning(s).",
                file=sys.stderr,
            )
            return 1

        if args.command == "probe":
            plan = plan_project(
                args.project,
                tts_cmd_override=args.tts_cmd,
                gap_override=args.gap,
                crossfade_override=True if args.crossfade else None,
                strict_check=True,
            )
            for w in plan.warnings:
                print(w, file=sys.stderr)
            print(format_plan_table(plan))
            return 0

        if args.command == "build":
            only_ids: list[str] | None = None
            if args.only:
                only_ids = [tok.strip() for tok in args.only.split(",") if tok.strip()]
            build_project(
                args.project,
                only_segment_ids=only_ids,
                skip_web=args.skip_web,
                tts_cmd_override=args.tts_cmd,
                gap_override=args.gap,
                crossfade_override=True if args.crossfade else None,
            )
            return 0

        if args.command == "frames":
            plan = plan_project(
                args.project,
                tts_cmd_override=args.tts_cmd,
                gap_override=args.gap,
                crossfade_override=True if args.crossfade else None,
                strict_check=True,
            )
            extracted = extract_frames(plan, out_dir=args.out_dir)
            print(f"Extracted {len(extracted)} verification frame(s):")
            for fp in extracted:
                print(f"  - {fp}")
            return 0

        if args.command == "insert":
            updated = insert_segment(
                args.project,
                after_id=args.after_id,
                segment_path=args.segment,
            )
            print(f"Inserted segment from {args.segment} after '{args.after_id}' into {updated}.")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2

    except (BuildError, FFmpegError, VerificationError, TTSError, FontNotFoundError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
