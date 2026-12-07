"""Command-line interface for CutForge Video Studio (v2.2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .bank import (
    BankError,
    add_character,
    check_bank,
    export_registry,
    format_character_detail,
    get_character,
    import_registry,
    list_characters,
    resolve_bank_db_path,
    retire_character,
    set_character_voice,
    validate_registry_json,
)
from .capture import (
    CaptureError,
    DEFAULT_CAPTURE_FPS,
    DEFAULT_CAPTURE_HEIGHT,
    DEFAULT_CAPTURE_WIDTH,
    discover_devices,
    format_device_inventory,
    record_capture,
)
from .capture_ui import serve_capture_ui
from .cards import FontNotFoundError
from .gen.compile import compile_draft
from .gen.models import GenerationError, VALID_PROVIDERS, redact_secrets
from .gen.workflow import approve_draft, generate_draft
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


def _add_bank_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        dest="db_path",
        help="Path to SQLite bank database (default: CUTFORGE_BANK_DB or bank/bank.db).",
    )


def _build_bank_subparser(sub: Any) -> None:
    p_bank = sub.add_parser(
        "bank",
        help="Manage the SQLite Voice & Avatar Bank and Character Registry.",
    )
    bank_sub = p_bank.add_subparsers(dest="bank_command", required=True)

    # bank add-character
    p_add_char = bank_sub.add_parser(
        "add-character",
        help="Validate and register a new character in bank/bank.db (from JSON file or flags).",
    )
    p_add_char.add_argument("--from", type=Path, default=None, dest="from_file", help="Single character pair JSON file.")
    p_add_char.add_argument("--id", dest="char_id", default=None, help="Character slug id.")
    p_add_char.add_argument("--name", default=None, help="Unique display name.")
    p_add_char.add_argument("--gender", choices=("male", "female"), default=None, help="Character gender.")
    p_add_char.add_argument("--avatar-kind", default=None, help="Avatar kind (masked_host, presenter, none, ...).")
    p_add_char.add_argument("--lanes", default=None, help="Comma-separated lanes (training,reel,short,behind-the-mask).")
    p_add_char.add_argument("--voice", dest="voice_id", default=None, help="Primary TTS voice id (optional while casting).")
    p_add_char.add_argument("--voice-name", default=None, help="Human voice label or casting note.")
    p_add_char.add_argument("--voice-gender", choices=("male", "female"), default=None, help="Declared gender of voice.")
    p_add_char.add_argument("--accent", default=None, help="Free-text accent description.")
    p_add_char.add_argument("--accent-tag", default=None, help="Normalized BCP-47 accent tag (e.g. en-gb-slight).")
    p_add_char.add_argument("--asset", action="append", default=[], help="Repeatable angle=path asset mapping.")
    p_add_char.add_argument("--rule", action="append", default=[], help="Repeatable avatar rule.")
    p_add_char.add_argument("--fallback", action="append", default=[], help="Repeatable fallback voice id in chain order.")
    p_add_char.add_argument("--canon", action="store_true", default=False, help="Explicitly mark as show canon (required for behind-the-mask).")
    p_add_char.add_argument("--tts-cmd", default=None, help="TTS command template for voice reachability probe.")
    _add_bank_common(p_add_char)

    # bank add (v2.1 compatibility alias -> add-character --from)
    p_add_alias = bank_sub.add_parser(
        "add",
        help="Compatibility alias for `bank add-character --from <pair.json>`.",
    )
    p_add_alias.add_argument("pair_file", type=Path, help="Single character pair JSON file.")
    p_add_alias.add_argument("--canon", action="store_true", default=None, help="Explicitly mark as show canon.")
    p_add_alias.add_argument("--tts-cmd", default=None, help="TTS command template for voice reachability probe.")
    _add_bank_common(p_add_alias)

    # bank set-voice
    p_set_voice = bank_sub.add_parser(
        "set-voice",
        help="Validate and assign or replace a character's primary voice.",
    )
    p_set_voice.add_argument("char_id", help="Character id.")
    p_set_voice.add_argument("--voice", required=True, dest="voice_id", help="Concrete primary TTS voice id.")
    p_set_voice.add_argument("--voice-gender", required=True, choices=("male", "female"), help="Declared voice gender.")
    p_set_voice.add_argument("--voice-name", default=None, help="Optional human voice label.")
    p_set_voice.add_argument("--tts-cmd", default=None, help="TTS command template for voice reachability probe.")
    _add_bank_common(p_set_voice)

    # bank list
    p_list = bank_sub.add_parser("list", help="List registered characters from bank/bank.db.")
    p_list.add_argument("--all", action="store_true", dest="include_retired", help="Include retired characters.")
    _add_bank_common(p_list)

    # bank show
    p_show = bank_sub.add_parser("show", help="Show full character record including fallback approval states.")
    p_show.add_argument("char_id", help="Character id.")
    p_show.add_argument("--retired-ok", action="store_true", help="Explicitly acknowledge displaying a retired record.")
    _add_bank_common(p_show)

    # bank retire
    p_retire = bank_sub.add_parser("retire", help="Retire a character (kept in DB for audit, never selectable).")
    p_retire.add_argument("char_id", help="Character id to retire.")
    _add_bank_common(p_retire)

    # bank check
    p_bcheck = bank_sub.add_parser(
        "check",
        help="Probe assets, verify TTS voice/fallback chains, and extract verification frames.",
    )
    p_bcheck.add_argument("--id", dest="char_id", default=None, help="Check only a single character id.")
    p_bcheck.add_argument("--file", type=Path, default=None, dest="json_file", help="Validate a JSON registry or pair file directly.")
    p_bcheck.add_argument("--lane", default=None, help="Optional lane scope for fallback verification.")
    p_bcheck.add_argument("--tts-cmd", default=None, help="TTS command template for voice reachability probes.")
    p_bcheck.add_argument("--check-frames-dir", type=Path, default=None, help="Override verification frames output directory.")
    p_bcheck.add_argument("--all", action="store_true", dest="include_retired", help="Include retired records.")
    _add_bank_common(p_bcheck)

    # bank export
    p_export = bank_sub.add_parser("export", help="Export bank/bank.db to JSON registry format (seed-file shape).")
    p_export.add_argument("--out", type=Path, default=Path("bank/bank.json"), dest="out_path", help="Destination JSON path.")
    _add_bank_common(p_export)

    # bank import
    p_import = bank_sub.add_parser("import", help="Import a JSON registry (e.g. bank/bank.example.json) into bank/bank.db.")
    p_import.add_argument("registry", type=Path, help="Path to JSON registry file.")
    p_import.add_argument("--update", action="store_true", help="Replace existing records per pair.")
    p_import.add_argument("--tts-cmd", default=None, help="Optional TTS command template for advisory voice warnings.")
    _add_bank_common(p_import)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cutforge",
        description="CutForge — deterministic, restart-safe CLI video assembly, generative studio & character registry.",
    )
    parser.add_argument("--version", action="version", version=f"cutforge {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # --- v2.3 Webcam Capture ---
    p_cap = sub.add_parser(
        "capture",
        help="Record webcam video + microphone audio to MP4 (or list capture devices).",
    )
    p_cap.add_argument(
        "--list-devices",
        action="store_true",
        help="List detected cameras and microphones and exit.",
    )
    p_cap.add_argument(
        "--project",
        type=Path,
        default=None,
        dest="project_path",
        help="Record directly into <project_dir>/clips/take-NNN.mp4 and print its relative path.",
    )
    p_cap.add_argument(
        "--out",
        type=Path,
        default=None,
        dest="out_path",
        help="Explicit output MP4 path (ignored when --project is set).",
    )
    p_cap.add_argument("--camera", default=None, help="Camera number (from --list-devices) or name (default: first).")
    p_cap.add_argument("--mic", default=None, help="Microphone number (from --list-devices) or name (default: first).")
    p_cap.add_argument(
        "--resolution",
        default=f"{DEFAULT_CAPTURE_WIDTH}x{DEFAULT_CAPTURE_HEIGHT}",
        help=f"Target capture resolution WxH (default: {DEFAULT_CAPTURE_WIDTH}x{DEFAULT_CAPTURE_HEIGHT}).",
    )
    p_cap.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_CAPTURE_FPS,
        help=f"Target capture frame rate (default: {DEFAULT_CAPTURE_FPS}).",
    )
    p_cap.add_argument(
        "--countdown",
        type=int,
        default=0,
        help="Optional countdown in seconds before recording starts (default: 0).",
    )
    p_cap.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Record for a fixed duration in seconds (omit to stop interactively via Enter/Ctrl-C).",
    )
    p_cap.add_argument(
        "--test-source",
        action="store_true",
        help="Use synthetic ffmpeg test pattern + tone instead of physical camera/mic.",
    )
    p_cap.add_argument(
        "--ui",
        action="store_true",
        help="Launch the local browser Capture Studio UI (alias for `cutforge ui`).",
    )
    p_cap.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local port for --ui (default: 8765; bound to 127.0.0.1).",
    )

    # --- v2.3.1 Local Capture Studio Web UI ---
    p_ui = sub.add_parser(
        "ui",
        help="Launch the local browser Capture Studio UI (127.0.0.1 only) with live viewfinder and Record button.",
    )
    p_ui.add_argument(
        "--project",
        type=Path,
        default=None,
        dest="project_path",
        help="Optional CutForge project.json to open immediately in the Capture screen.",
    )
    p_ui.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local port on 127.0.0.1 (default: 8765).",
    )

    # --- v2.1 / v2.2 Voice & Avatar Bank / Character Registry ---
    _build_bank_subparser(sub)

    # --- v2 Generative Studio commands ---
    p_gen = sub.add_parser(
        "generate",
        help="Generate a validated script-plan draft folder from a generation request JSON.",
    )
    p_gen.add_argument("request", type=Path, help="Path to generation request JSON file.")
    p_gen.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default=None,
        help="LLM provider override (default: request provider or 'gemini').",
    )
    p_gen.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory for the draft folder (default: <request>.draft/).",
    )
    p_gen.add_argument("--tts-cmd", default=None, help="TTS command template for bank voice verification.")
    _add_bank_common(p_gen)

    p_approve = sub.add_parser(
        "approve",
        help="Approve a generated draft folder so it can be compiled (required human gate).",
    )
    p_approve.add_argument("draft", type=Path, help="Path to draft folder created by `generate`.")
    p_approve.add_argument(
        "--by",
        default=None,
        dest="approved_by",
        help="Optional approver name recorded in status.json (default: current OS user).",
    )

    p_compile = sub.add_parser(
        "compile",
        help="Compile an approved draft folder into a standard CutForge project.json.",
    )
    p_compile.add_argument("draft", type=Path, help="Path to approved draft folder.")
    p_compile.add_argument(
        "--out",
        type=Path,
        default=None,
        dest="out_dir",
        help="Optional output directory for compiled project.json and generated assets (default: <draft>/compiled/).",
    )
    p_compile.add_argument(
        "--tts-cmd",
        default=None,
        help="TTS command template used when probing narration (required for training chapters.txt & bank verification).",
    )
    _add_bank_common(p_compile)

    # --- v1 / v1.1 Assembly commands (unchanged) ---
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

    p_probe = sub.add_parser("probe", help="Print probed segment durations and total runtime without rendering video.")
    p_probe.add_argument("project", type=Path, help="Path to episode project JSON file.")
    _add_common_overrides(p_probe)

    p_check = sub.add_parser("check", help="Validate schema, card windows, file existence, themes, and fonts.")
    p_check.add_argument("project", type=Path, help="Path to episode project JSON file.")
    _add_common_overrides(p_check)

    p_frames = sub.add_parser("frames", help="Extract verification PNG frames at segment starts and card midpoints.")
    p_frames.add_argument("project", type=Path, help="Path to episode project JSON file.")
    p_frames.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for extracted PNGs.")
    _add_common_overrides(p_frames)

    p_insert = sub.add_parser("insert", help="Splice a segment JSON into a project file after an existing segment.")
    p_insert.add_argument("project", type=Path, help="Path to episode project JSON file.")
    p_insert.add_argument("--after", required=True, dest="after_id", help="Segment ID to insert after.")
    p_insert.add_argument("--segment", required=True, type=Path, help="Path to new segment JSON file.")

    return parser


def _pair_dict_from_flags(args: argparse.Namespace) -> dict[str, Any]:
    assets: dict[str, str] = {}
    for item in args.asset:
        if "=" not in item:
            raise BankError(f"Invalid --asset value {item!r}; expected angle=path.")
        angle, pth = item.split("=", 1)
        assets[angle.strip()] = pth.strip()

    lanes = [tok.strip() for tok in (args.lanes or "").split(",") if tok.strip()]
    fallbacks = [
        {"voice": fb.strip(), "scope": "all-lanes", "approved_by": None, "approved_on": None}
        for fb in args.fallback
        if fb.strip()
    ]
    return {
        "id": args.char_id,
        "name": args.name,
        "gender": args.gender,
        "lanes": lanes,
        "canon": bool(args.canon),
        "voice": {
            "primary": args.voice_id,
            "primary_name": args.voice_name,
            "gender": args.voice_gender,
            "accent": args.accent,
            "accent_tag": args.accent_tag,
            "fallbacks": fallbacks,
        },
        "avatar": {
            "kind": args.avatar_kind,
            "assets": assets,
            "rules": list(args.rule),
        },
    }


def _handle_bank_command(args: argparse.Namespace) -> int:
    cmd = args.bank_command

    if cmd == "add-character":
        if args.from_file is not None:
            resolved = args.from_file.resolve()
            if not resolved.is_file():
                raise BankError(f"Character file not found: {resolved}")
            try:
                raw_pair = json.loads(resolved.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise BankError(f"Invalid JSON in {resolved}: {exc}") from exc
            canon_override = True if args.canon else None
            extra_roots = (resolved.parent,)
        else:
            raw_pair = _pair_dict_from_flags(args)
            canon_override = bool(args.canon)
            extra_roots = (Path.cwd(),)

        rec, notices = add_character(
            raw_pair,
            db_path=args.db_path,
            extra_asset_roots=extra_roots,
            tts_cmd=args.tts_cmd,
            canon_flag=canon_override,
        )
        print(f"REGISTERED CHARACTER: {rec.id} ({rec.name})")
        for n in notices:
            print(f"  [NOTE] {n}")
        return 0

    if cmd == "add":
        resolved = args.pair_file.resolve()
        if not resolved.is_file():
            raise BankError(f"Pair file not found: {resolved}")
        try:
            raw_pair = json.loads(resolved.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BankError(f"Invalid JSON in {resolved}: {exc}") from exc
        rec, notices = add_character(
            raw_pair,
            db_path=args.db_path,
            extra_asset_roots=(resolved.parent,),
            tts_cmd=args.tts_cmd,
            canon_flag=args.canon,
        )
        print(f"REGISTERED CHARACTER: {rec.id} ({rec.name})")
        for n in notices:
            print(f"  [NOTE] {n}")
        return 0

    if cmd == "set-voice":
        rec = set_character_voice(
            args.char_id,
            voice_id=args.voice_id,
            voice_gender=args.voice_gender,
            voice_name=args.voice_name,
            db_path=args.db_path,
            tts_cmd=args.tts_cmd,
        )
        print(f"VOICE UPDATED: {rec.id} -> {rec.voice_id} ({rec.voice_gender})")
        return 0

    if cmd == "list":
        entries = list_characters(db_path=args.db_path, include_retired=args.include_retired)
        if not entries:
            print("No characters registered in bank.")
            return 0
        print(f"{'ID':<32} {'Name':<34} {'Canon':<6} {'Status':<8} {'Readiness':<12} Lanes")
        print("-" * 112)
        for rec, readiness in entries:
            canon_str = "CANON" if rec.canon else "-"
            lanes_str = ",".join(rec.lanes)
            print(
                f"{rec.id:<32} {rec.name[:33]:<34} {canon_str:<6} {rec.status:<8} {readiness:<12} {lanes_str}"
            )
        return 0

    if cmd == "show":
        rec = get_character(args.char_id, db_path=args.db_path)
        print(format_character_detail(rec))
        return 0

    if cmd == "retire":
        rec = retire_character(args.char_id, db_path=args.db_path)
        print(f"RETIRED CHARACTER: {rec.id} ({rec.name}) — kept in DB for audit, no longer selectable.")
        return 0

    if cmd == "export":
        payload = export_registry(args.out_path, db_path=args.db_path)
        print(f"EXPORTED {len(payload['pairs'])} character(s) to {args.out_path.resolve()}.")
        return 0

    if cmd == "import":
        rep = import_registry(
            args.registry,
            db_path=args.db_path,
            update=args.update,
            tts_cmd=args.tts_cmd,
        )
        for w in rep.warnings:
            print(f"[WARN] {w}", file=sys.stderr)
        for e in rep.skipped_errors:
            print(f"[ERROR] {e}", file=sys.stderr)
        print(
            f"IMPORT COMPLETE: {len(rep.imported_ids)} imported, {len(rep.updated_ids)} updated, "
            f"{len(rep.skipped_errors)} rejected, {len(rep.warnings)} warning(s)."
        )
        return 0 if (rep.imported_ids or rep.updated_ids or not rep.skipped_errors) else 1

    if cmd == "check":
        if args.json_file is not None:
            errs, warns = validate_registry_json(args.json_file, require_assets=True)
            for w in warns:
                print(f"[WARN] {w}")
            for e in errs:
                print(f"[ERROR] {e}", file=sys.stderr)
            if errs:
                print(f"BANK FILE CHECK FAILED: {len(errs)} error(s).", file=sys.stderr)
                return 1
            print(f"BANK FILE CHECK OK: {args.json_file} ({len(warns)} warning(s)).")
            return 0

        outcomes = check_bank(
            db_path=args.db_path,
            character_id=args.char_id,
            check_frames_dir=args.check_frames_dir,
            tts_cmd=args.tts_cmd,
            lane=args.lane,
            include_retired=args.include_retired,
        )
        any_errors = False
        for oc in outcomes:
            print(f"[{oc.readiness.upper()}] {oc.character_id} ({oc.name}) | voice={oc.active_voice or 'none'}")
            if oc.fallback_used is not None:
                fb = oc.fallback_used
                print(
                    f"  [FALLBACK ACTIVE] {fb.voice_id} (approved by {fb.approved_by} on {fb.approved_on}, scope={fb.scope})"
                )
            for fp in oc.extracted_frames:
                print(f"  [FRAME] {fp}")
            for w in oc.warnings:
                print(f"  [WARN] {w}")
            for e in oc.errors:
                any_errors = True
                print(f"  [ERROR] {e}", file=sys.stderr)
        return 1 if any_errors else 0

    raise BankError(f"Unknown bank command: {cmd}")


def _parse_resolution(res_str: str) -> tuple[int, int]:
    parts = res_str.lower().split("x")
    if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
        raise CaptureError(f"Invalid --resolution {res_str!r}; expected WxH (e.g. 1920x1080).")
    w, h = int(parts[0].strip()), int(parts[1].strip())
    if w <= 0 or h <= 0:
        raise CaptureError(f"Invalid --resolution {res_str!r}; width and height must be positive.")
    return w, h


def _handle_capture_command(args: argparse.Namespace) -> int:
    if args.ui:
        serve_capture_ui(project_path=args.project_path, port=args.port)
        return 0

    if args.list_devices:
        inv = discover_devices()
        print(format_device_inventory(inv), end="")
        return 0

    w, h = _parse_resolution(args.resolution)
    record_capture(
        output_path=args.out_path,
        project_path=args.project_path,
        camera_selector=args.camera,
        mic_selector=args.mic,
        width=w,
        height=h,
        fps=args.fps,
        duration=args.duration,
        countdown=args.countdown,
        test_source=args.test_source,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "ui":
            serve_capture_ui(project_path=args.project_path, port=args.port)
            return 0

        if args.command == "capture":
            return _handle_capture_command(args)

        if args.command == "bank":
            return _handle_bank_command(args)

        if args.command == "generate":
            draft_dir = generate_draft(
                args.request,
                provider_override=args.provider,
                out_dir=args.out_dir,
                db_path=args.db_path,
                tts_cmd_override=args.tts_cmd,
            )
            print(f"DRAFT CREATED: {draft_dir}")
            print(f"  Review {draft_dir / 'script.md'} and {draft_dir / 'asset-plan.md'},")
            print(f"  then run `cutforge approve {draft_dir}` before compiling.")
            return 0

        if args.command == "approve":
            status = approve_draft(args.draft, approved_by=args.approved_by)
            print(
                f"DRAFT APPROVED: {args.draft.resolve()} "
                f"(by {status['approved_by']} at {status['approved_at']})."
            )
            return 0

        if args.command == "compile":
            res = compile_draft(
                args.draft,
                out_dir=args.out_dir,
                tts_cmd_override=args.tts_cmd,
                db_path=args.db_path,
            )
            print(f"COMPILED PROJECT: {res.project_path} ({res.segment_count} segment(s))")
            if res.chapters_txt_path:
                print(f"  Chapters: {res.chapters_txt_path}")
            if res.missing_assets:
                print(f"  Missing assets flagged ({len(res.missing_assets)}):")
                for item in res.missing_assets:
                    print(f"    - {item}")
            return 0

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

    except (
        CaptureError,
        BankError,
        GenerationError,
        BuildError,
        FFmpegError,
        VerificationError,
        TTSError,
        FontNotFoundError,
        FileNotFoundError,
    ) as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1
