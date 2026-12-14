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
    ModelLockError,
    add_character,
    check_bank,
    designate_character_model,
    ensure_frozen_bank_initialized,
    export_registry,
    format_bank_integrity_table,
    format_character_detail,
    get_character,
    import_registry,
    list_characters,
    list_designations,
    resolve_bank_db_path,
    retire_character,
    set_character_mouth_box,
    set_character_performance_profile,
    set_character_voice,
    validate_registry_json,
)
from .bank_clip import (
    bank_from_video_clip,
    bank_voice_from_audio,
    export_bank_backup,
    import_bank_backup,
)
from .project_ops import (
    ProjectOpsError,
    discover_workspace_projects,
    inspect_project_for_delete,
    list_trashed_projects,
    permanent_delete_trashed_project,
    restore_trashed_project,
    trash_project,
)
from .provider_config import (
    ProviderConfigError,
    format_config_check,
    remove_provider_key,
    set_provider_base_url,
    set_provider_config,
    set_provider_key,
    test_provider_connection,
)
from .local_ai import (
    LocalAIConfigError,
    VALID_LOCAL_BACKENDS,
    VALID_ROUTING_MODES,
    format_local_ai_check,
    format_local_model_check,
    run_local_model_check,
    set_routing_mode,
    update_local_backend_config,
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
from .live_edit import check_library_videos, format_videos_check
from .tailscale_access import TailscaleConfigError
from .cards import FontNotFoundError
from .gen.compile import compile_draft
from .gen.models import DEFAULT_PROVIDER, GenerationError, VALID_PROVIDERS, VALID_VISUAL_GEN_MODES, redact_secrets
from .gen.movie import (
    cast_movie_character,
    compile_movie,
    is_movie_draft,
    plan_movie,
)
from .gen.workflow import approve_draft, generate_draft
from .media import FFmpegError, VerificationError
from .narration import TTSError
from .schema import safe_filename
from .speaking import PaintedCavityError
from .tts_local import LocalTTSError, synthesize_wav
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

    # bank set-mouth-box
    p_set_mb = bank_sub.add_parser(
        "set-mouth-box",
        help="Set relative mouth box (x,y,w,h in [0,1]) for speaking-shot animation and verification.",
    )
    p_set_mb.add_argument("char_id", help="Character id.")
    p_set_mb.add_argument("mouth_box", help="Relative mouth box 'x,y,w,h' (e.g. 0.40,0.58,0.20,0.10).")
    _add_bank_common(p_set_mb)

    # bank set-performance-profile (v2.16 WS2)
    p_set_pp = bank_sub.add_parser(
        "set-performance-profile",
        help="Set the presenter performance profile (full | printed-mask | covered-mouth; 'none' clears).",
    )
    p_set_pp.add_argument("char_id", help="Character id.")
    p_set_pp.add_argument("profile", help="Profile name, or 'none' to clear.")
    _add_bank_common(p_set_pp)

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

    # bank add-from-clip (v2.9)
    p_clip = bank_sub.add_parser(
        "add-from-clip",
        help="Bank a character/voice pair from ONE video clip (extracts face plate, mouth box & trimmed voice reference).",
    )
    p_clip.add_argument("clip", type=Path, help="Path to character video clip.")
    p_clip.add_argument("--name", required=True, help="Display name for the banked character.")
    p_clip.add_argument("--gender", default="male", choices=("male", "female"), help="Character gender (default: male).")
    p_clip.add_argument("--id", dest="char_id", default=None, help="Optional explicit character slug ID.")
    p_clip.add_argument("--mouth-box", default=None, help="Optional relative mouth box 'x,y,w,h' (auto-suggested if omitted).")
    p_clip.add_argument("--lanes", default="short,training", help="Comma-separated lanes (default: short,training).")
    p_clip.add_argument("--notes", default=None, help="Optional character notes.")
    _add_bank_common(p_clip)

    # bank add-voice-from-audio (v2.9)
    p_vaudio = bank_sub.add_parser(
        "add-voice-from-audio",
        help="Bank a voice-only reference pair from an audio file (INCOMPLETE — face/avatar missing).",
    )
    p_vaudio.add_argument("audio", type=Path, help="Path to speech audio file.")
    p_vaudio.add_argument("--name", required=True, help="Display name for the voice pair.")
    p_vaudio.add_argument("--gender", default="male", choices=("male", "female"), help="Voice gender (default: male).")
    p_vaudio.add_argument("--id", dest="char_id", default=None, help="Optional explicit character slug ID.")
    p_vaudio.add_argument("--lanes", default="short,training", help="Comma-separated lanes (default: short,training).")
    p_vaudio.add_argument("--notes", default=None, help="Optional notes.")
    _add_bank_common(p_vaudio)

    # bank backup-export / backup-import (v2.9)
    p_bexp = bank_sub.add_parser(
        "backup-export",
        help="Export portable bank registry backup bundle (registry JSON + asset manifest & hashes + local assets).",
    )
    p_bexp.add_argument("--out", type=Path, required=True, dest="out_path", help="Destination .zip or .json backup path.")
    _add_bank_common(p_bexp)

    p_bimp = bank_sub.add_parser(
        "backup-import",
        help="Import a bank backup bundle ADDS-ONLY (existing pair IDs are never overwritten).",
    )
    p_bimp.add_argument("bundle", type=Path, help="Path to bank backup .zip or .json bundle.")
    _add_bank_common(p_bimp)

    # bank designate / designations (v2.13 designated-model lock)
    p_des = bank_sub.add_parser(
        "designate",
        help="Lock a character name to ONE canonical active bank pair (recorded with date & reason).",
    )
    p_des.add_argument("character_name", help="Canonical character name (e.g. 'Cyborg Mark').")
    p_des.add_argument("pair_id", help="Active bank pair ID to designate as THE model for this character.")
    p_des.add_argument("--reason", required=True, help="Explicit reason for this model designation (required).")
    p_des.add_argument("--date", default=None, dest="designated_on", help="Designation date YYYY-MM-DD (default: today UTC).")
    p_des.add_argument("--by", default="owner", dest="designated_by", help="Who made the ruling (default: owner).")
    _add_bank_common(p_des)

    p_des_list = bank_sub.add_parser(
        "designations",
        help="List all designated-model locks in bank/bank.db.",
    )
    _add_bank_common(p_des_list)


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
    p_cap.add_argument(
        "--tailscale",
        action="store_true",
        help="Also listen on this host's Tailscale IPv4 address (100.64.0.0/10) for this session (never 0.0.0.0).",
    )

    # --- v2.3.1 Local Capture Studio Web UI ---
    p_ui = sub.add_parser(
        "ui",
        help="Launch the local browser Capture Studio UI (127.0.0.1 by default; opt-in --tailscale for 100.64.0.0/10).",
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
    p_ui.add_argument(
        "--tailscale",
        action="store_true",
        help="Enable opt-in Tailscale tailnet listener (100.64.0.0/10 only, token-gated; never 0.0.0.0) for this session.",
    )

    # --- v2.1 / v2.2 Voice & Avatar Bank / Character Registry ---
    _build_bank_subparser(sub)

    # --- v2.9 Provider API Keys & Config ---
    p_cfg = sub.add_parser(
        "config",
        help="Manage local provider API keys (Gemini, Claude, ChatGPT/OpenAI, Muse) outside project folders.",
    )
    cfg_sub = p_cfg.add_subparsers(dest="config_command", required=True)

    p_setk = cfg_sub.add_parser("set-key", help="Store an API key (and optional Muse/cloud fields) in local CutForge Settings.")
    p_setk.add_argument("provider", help="Provider: gemini, claude, openai (chatgpt), muse, amd-cloud, google-cloud.")
    p_setk.add_argument("--key", default=None, help="API key value (or omit / pass --key-stdin to read from stdin).")
    p_setk.add_argument("--key-stdin", action="store_true", help="Read API key from stdin.")
    p_setk.add_argument("--base-url", default=None, help="Optional custom Base URL (Muse or AMD Cloud).")

    p_setcloud = cfg_sub.add_parser(
        "set-cloud",
        help="Configure AMD Cloud (Base URL, Model, optional API Key) or Google Cloud Vertex AI (Project ID, Location, Model, API Key).",
    )
    p_setcloud.add_argument("provider", choices=("amd-cloud", "google-cloud"), help="Cloud provider: amd-cloud or google-cloud.")
    p_setcloud.add_argument("--url", default=None, dest="base_url", help="Base URL for AMD Cloud OpenAI-compatible endpoint.")
    p_setcloud.add_argument("--project", default=None, dest="project_id", help="Google Cloud Project ID (Vertex AI).")
    p_setcloud.add_argument("--location", default=None, help="Google Cloud Location (e.g. us-central1, global).")
    p_setcloud.add_argument("--model", default=None, help="Model name (free text).")
    p_setcloud.add_argument("--key", default=None, help="API key (optional for AMD Cloud, required for Google Cloud).")
    p_setcloud.add_argument("--key-stdin", action="store_true", help="Read API key from stdin.")
    p_setcloud.add_argument("--clear-key", action="store_true", help="Clear stored optional API key (AMD Cloud).")

    p_testk = cfg_sub.add_parser("test-key", help="Run one minimal real API request to verify provider connectivity.")
    p_testk.add_argument("provider", help="Provider: gemini, claude, openai (chatgpt), muse, amd-cloud, google-cloud.")

    p_remk = cfg_sub.add_parser("remove-key", help="Remove stored Settings API key/config for a provider.")
    p_remk.add_argument("provider", help="Provider: gemini, claude, openai (chatgpt), muse, amd-cloud, google-cloud.")

    cfg_sub.add_parser("check", help="Report CONFIGURED / NOT CONFIGURED status and effective source (never prints keys).")
    cfg_sub.add_parser(
        "local-check",
        help="Probe local zero-API-key AI runtimes (Ollama, LM Studio, ComfyUI) and print hybrid routing status.",
    )
    p_setloc = cfg_sub.add_parser(
        "set-local",
        help="Configure local zero-API-key AI backend URL/model/checkpoint/workflow (Ollama, LM Studio, ComfyUI).",
    )
    p_setloc.add_argument("backend", choices=VALID_LOCAL_BACKENDS, help="Local backend: ollama, lmstudio, or comfyui.")
    p_setloc.add_argument("--url", default=None, dest="base_url", help="Base URL (e.g. http://127.0.0.1:11434).")
    p_setloc.add_argument("--model", default=None, help="Model name (Ollama / LM Studio).")
    p_setloc.add_argument("--checkpoint", default=None, help="Default checkpoint filename (ComfyUI).")
    p_setloc.add_argument("--image-workflow", default=None, dest="image_workflow", help="Path to custom ComfyUI image API workflow JSON.")
    p_setloc.add_argument("--video-workflow", default=None, dest="video_workflow", help="Path to custom ComfyUI video API workflow JSON.")

    p_setrt = cfg_sub.add_parser(
        "set-routing",
        help="Set hybrid AI routing preference: local_first (default), local_only, or cloud_only.",
    )
    p_setrt.add_argument("mode", choices=VALID_ROUTING_MODES, help="Hybrid routing mode.")

    # --- v2.9 Project Management (Delete / Trash / Restore / Purge) ---
    p_proj = sub.add_parser(
        "project",
        help="Manage workspace projects safely (list, soft-delete to trash, restore, permanent delete).",
    )
    proj_sub = p_proj.add_subparsers(dest="project_command", required=True)

    p_plist = proj_sub.add_parser("list", help="List active and trashed projects in the workspace.")
    p_plist.add_argument("--workspace", type=Path, default=Path.cwd(), help="Workspace directory (default: current directory).")

    p_pdel = proj_sub.add_parser(
        "delete",
        help="Move a project into workspace _trash/ (requires --confirm and --confirm-name matching project name).",
    )
    p_pdel.add_argument("project_name", help="Project name, title, or relative path.")
    p_pdel.add_argument("--workspace", type=Path, default=Path.cwd(), help="Workspace directory.")
    p_pdel.add_argument("--confirm", action="store_true", help="Explicit confirmation flag (step 1 of 2).")
    p_pdel.add_argument("--confirm-name", default=None, help="Exact project name/title to confirm deletion (step 2 of 2).")

    p_prest = proj_sub.add_parser("restore", help="Restore a trashed project from workspace _trash/ intact.")
    p_prest.add_argument("trash_id", help="Trash entry ID from `cutforge project list`.")
    p_prest.add_argument("--workspace", type=Path, default=Path.cwd(), help="Workspace directory.")

    p_ppurge = proj_sub.add_parser(
        "purge",
        help="Permanently delete an ALREADY-TRASHED project (requires --confirm and --confirm-name).",
    )
    p_ppurge.add_argument("trash_id", help="Trash entry ID from `cutforge project list`.")
    p_ppurge.add_argument("--workspace", type=Path, default=Path.cwd(), help="Workspace directory.")
    p_ppurge.add_argument("--confirm", action="store_true", help="Explicit permanent-delete confirmation flag.")
    p_ppurge.add_argument("--confirm-name", default=None, help="Exact project name/title to confirm permanent delete.")

    # --- v2.14.3 Library Video Diagnostics ---
    p_videos = sub.add_parser(
        "videos",
        help="Inspect videos in your CutForge library and verify finished playable files.",
    )
    videos_sub = p_videos.add_subparsers(dest="videos_command", required=True)
    p_vchk = videos_sub.add_parser(
        "check",
        help="List every video in the library with status, playable verdict, and path found (or 'none').",
    )
    p_vchk.add_argument("--workspace", type=Path, default=Path.cwd(), help="Library/workspace directory (default: current directory).")

    # --- v2.8 Prompt-to-Movie (Generative Studio: full film from a single prompt) ---
    p_movie = sub.add_parser(
        "movie",
        help="Prompt-to-Movie pipeline: plan, cast, approve, and compile a full film from a single prompt.",
    )
    movie_sub = p_movie.add_subparsers(dest="movie_command", required=True)

    p_mplan = movie_sub.add_parser(
        "plan",
        help="Stage 1+2: Generate a validated Movie Plan (with generation_estimate & bank casting proposals).",
    )
    p_mplan.add_argument("premise", help="Natural-language movie premise.")
    p_mplan.add_argument("--title", default=None, help="Optional movie title.")
    p_mplan.add_argument(
        "--tier",
        default="trailer",
        help="Length tier: trailer (<=1m), short (<=5m), short_film (<=15m), episode (<=25m). Longer works are planned act-by-act.",
    )
    p_mplan.add_argument("--tone", default="cinematic sci-fi thriller", help="Tone or genre.")
    p_mplan.add_argument("--aspect", default="16:9", help="Aspect ratio (16:9, 9:16, 1:1, or WxH).")
    p_mplan.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default=DEFAULT_PROVIDER,
        help=f"LLM provider (default: {DEFAULT_PROVIDER}).",
    )
    p_mplan.add_argument("--model", default=None, help="Optional LLM model override.")
    p_mplan.add_argument("--out-dir", type=Path, default=None, help="Optional draft folder destination.")
    _add_bank_common(p_mplan)

    p_mcast = movie_sub.add_parser(
        "cast",
        help="Stage 2: Assign a Voice & Avatar Bank pair to a Movie Plan character (or approve as voice-only).",
    )
    p_mcast.add_argument("draft", type=Path, help="Path to movie draft folder.")
    p_mcast.add_argument("character_id", help="Character ID from movie-plan.json.")
    p_mcast.add_argument("--pair", default=None, dest="pair_id", help="Bank pair ID from bank/bank.db.")
    p_mcast.add_argument(
        "--voice-only",
        action="store_true",
        help="Approve character as off-screen voice-only (still requires a banked voice via --pair).",
    )
    _add_bank_common(p_mcast)

    p_mapprove = movie_sub.add_parser(
        "approve",
        help="Approve a Movie Plan draft folder (mandatory human gate before compile).",
    )
    p_mapprove.add_argument("draft", type=Path, help="Path to movie draft folder.")
    p_mapprove.add_argument("--by", default=None, dest="approved_by", help="Approver name.")

    p_mcompile = movie_sub.add_parser(
        "compile",
        help="Stage 3-5: Compile an approved, cast Movie Plan into a standard CutForge project.json.",
    )
    p_mcompile.add_argument("draft", type=Path, help="Path to approved movie draft folder.")
    p_mcompile.add_argument("--out", type=Path, default=None, dest="out_dir", help="Optional compiled project output folder.")
    p_mcompile.add_argument("--tts-cmd", default=None, help="Optional TTS command template to embed in project.json.")
    p_mcompile.add_argument("--fps", type=int, default=30, help="Target project FPS (default: 30).")
    p_mcompile.add_argument(
        "--motion-backend",
        choices=("procedural", "comfyui", "gemini"),
        default="procedural",
        help="Motion visual generator backend (default: procedural offline; optional: comfyui local AI, gemini).",
    )
    p_mcompile.add_argument(
        "--fail-motion-shot",
        action="append",
        default=[],
        help="Simulate motion generation failure on a specific shot ID (repeatable; triggers disclosed still fallback).",
    )
    _add_bank_common(p_mcompile)

    # --- v2 Generative Studio commands ---
    p_gen = sub.add_parser(
        "generate",
        help="Generate a validated script-plan draft folder from a request JSON or direct --prompt (15-30m baseline, 2+ hr capable).",
    )
    p_gen.add_argument("request", type=Path, nargs="?", default=None, help="Path to generation request JSON file (optional if --prompt is used).")
    p_gen.add_argument(
        "--prompt",
        default=None,
        help="Direct user prompt for a long-form video (<= 30 min); creates a request JSON automatically.",
    )
    p_gen.add_argument(
        "--title",
        default=None,
        help="Video title when generating directly from --prompt.",
    )
    p_gen.add_argument(
        "--minutes",
        type=float,
        default=None,
        help="Target video length in minutes (15-30 min baseline; supports multi-hour videos such as 60 or 120 min).",
    )
    p_gen.add_argument(
        "--webcam",
        action="append",
        default=[],
        help="Workstation webcam recording MP4 to weave into the generated video as presenter clips (repeatable).",
    )
    p_gen.add_argument(
        "--visual-gen",
        choices=VALID_VISUAL_GEN_MODES,
        default=None,
        help="Visual generator for non-webcam scenes: 'local' slides/cards (default) or opt-in 'gemini' plates.",
    )
    p_gen.add_argument(
        "--voice",
        default=None,
        help="Narration voice name when generating directly from --prompt.",
    )
    p_gen.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default=None,
        help=f"LLM provider override (default: request provider or {DEFAULT_PROVIDER!r}).",
    )
    p_gen.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory for the draft folder (default: <request>.draft/).",
    )
    p_gen.add_argument("--tts-cmd", default=None, help="TTS command template for bank voice verification.")
    _add_bank_common(p_gen)

    # --- v2.14.1 Local Ollama model check ---
    p_model = sub.add_parser(
        "model",
        help="Discover and verify your local Ollama model (Qwen auto-selection + smoke test).",
    )
    model_sub = p_model.add_subparsers(dest="model_command", required=True)
    p_mchk = model_sub.add_parser(
        "check",
        help="Ping Ollama /api/tags, list installed models, verify the selected model, and run a generation smoke test.",
    )
    p_mchk.add_argument("--url", default=None, help="Optional Ollama server URL override (default: http://localhost:11434).")
    p_mchk.add_argument("--model", default=None, help="Optional local model tag override (default: CUTFORGE_LOCAL_MODEL or highest Qwen).")
    p_mchk.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON result instead of plain text.")

    # --- v2.5 Local OS TTS helper ---
    p_tts = sub.add_parser(
        "tts-speak",
        help="Synthesize narration text from stdin (or --text) to a WAV file using built-in Windows SAPI TTS.",
    )
    p_tts.add_argument("--voice", default="default", help="Voice name substring (default: system default voice).")
    p_tts.add_argument("--speed", type=int, default=100, help="Speech speed percentage (default: 100).")
    p_tts.add_argument("--output", type=Path, required=True, help="Output WAV file path.")
    p_tts.add_argument("--text", default=None, help="Optional text string (reads stdin when omitted).")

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
        "--resume",
        action="store_true",
        help="Resume a staged build (v2.16 WS5): with a fingerprint-matching manifest, gate-verified segments keep their verification instead of re-running gates.",
    )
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
    _add_bank_common(p_build)

    p_probe = sub.add_parser("probe", help="Print probed segment durations and total runtime without rendering video.")
    p_probe.add_argument("project", type=Path, help="Path to episode project JSON file.")
    _add_common_overrides(p_probe)
    _add_bank_common(p_probe)

    p_check = sub.add_parser("check", help="Validate schema, card windows, file existence, themes, fonts, and speaking shots.")
    p_check.add_argument("project", type=Path, nargs="?", default=None, help="Path to episode project JSON file (not needed with --golden).")
    p_check.add_argument(
        "--golden",
        action="store_true",
        help="Run the v2.16 golden regression corpus (five real failure cases) instead of a project check; exit nonzero on any failure.",
    )
    _add_common_overrides(p_check)
    _add_bank_common(p_check)

    p_frames = sub.add_parser("frames", help="Extract verification PNG frames at segment starts and card midpoints.")
    p_frames.add_argument("project", type=Path, help="Path to episode project JSON file.")
    p_frames.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for extracted PNGs.")
    _add_common_overrides(p_frames)
    _add_bank_common(p_frames)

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

    if cmd == "set-mouth-box":
        rec = set_character_mouth_box(
            args.char_id,
            args.mouth_box,
            db_path=args.db_path,
        )
        mb = rec.mouth_box
        mb_str = ",".join(f"{v:g}" for v in mb) if mb else "(none)"
        print(f"MOUTH BOX UPDATED: {rec.id} ({rec.name}) -> {mb_str}")
        return 0

    if cmd == "set-performance-profile":
        raw_profile = str(args.profile).strip()
        rec = set_character_performance_profile(
            args.char_id,
            None if raw_profile.lower() in ("none", "null", "clear", "") else raw_profile,
            db_path=args.db_path,
        )
        print(
            f"PERFORMANCE PROFILE UPDATED: {rec.id} ({rec.name}) -> {rec.performance_profile or '(none)'}"
        )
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
        print(format_bank_integrity_table(outcomes))
        print("")
        any_errors = False
        for oc in outcomes:
            comp_str = oc.completeness
            if oc.missing_pieces:
                comp_str += f" (missing: {', '.join(oc.missing_pieces)})"
            print(
                f"[{oc.readiness.upper()}] [{comp_str}] {oc.character_id} ({oc.name}) | voice={oc.active_voice or 'none'}"
            )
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

    if cmd == "add-from-clip":
        lanes = [tok.strip() for tok in (args.lanes or "").split(",") if tok.strip()]
        res = bank_from_video_clip(
            args.clip,
            name=args.name,
            gender=args.gender,
            char_id=args.char_id,
            lanes=lanes,
            mouth_box=args.mouth_box,
            role_notes=args.notes,
            db_path=args.db_path,
        )
        rec = res["character"]
        comp = res["completeness"]
        print(f"BANKED FROM CLIP: {rec.id} ({rec.name}) [{comp['status']}]")
        print(f"  Plate: {res['plate_path']} | mouth_box={res['mouth_box']}")
        if res["voice_missing"]:
            print("  Voice: MISSING (INCOMPLETE — source clip had no usable speech audio)")
        else:
            print(
                f"  Voice ref: {res['voice_ref_path']} "
                f"({res['voice_ref_duration']:.2f}s, {res['voice_ref_loudness_lufs']:.1f} LUFS)"
            )
        return 0

    if cmd == "add-voice-from-audio":
        lanes = [tok.strip() for tok in (args.lanes or "").split(",") if tok.strip()]
        res = bank_voice_from_audio(
            args.audio,
            name=args.name,
            gender=args.gender,
            char_id=args.char_id,
            lanes=lanes,
            role_notes=args.notes,
            db_path=args.db_path,
        )
        rec = res["character"]
        comp = res["completeness"]
        print(f"BANKED VOICE FROM AUDIO: {rec.id} ({rec.name}) [{comp['status']}]")
        print(
            f"  Voice ref: {res['voice_ref_path']} "
            f"({res['voice_ref_duration']:.2f}s, {res['voice_ref_loudness_lufs']:.1f} LUFS) | missing: {', '.join(comp['missing'])}"
        )
        return 0

    if cmd == "backup-export":
        res = export_bank_backup(args.out_path, db_path=args.db_path)
        print(
            f"EXPORTED BANK BACKUP: {res['backup_path']} "
            f"({res['pair_count']} pair(s), {res['asset_count']} asset(s), {res['size_bytes']:,} bytes)"
        )
        return 0

    if cmd == "backup-import":
        res = import_bank_backup(args.bundle, db_path=args.db_path)
        print(
            f"IMPORTED BANK BACKUP (adds-only): added={res['added_count']}, "
            f"skipped={res['skipped_count']}, restored_assets={res['restored_assets']}"
        )
        for e in res.get("errors") or []:
            print(f"  [WARN] {e}", file=sys.stderr)
        return 0

    if cmd == "designate":
        des = designate_character_model(
            args.character_name,
            args.pair_id,
            reason=args.reason,
            designated_on=args.designated_on,
            designated_by=args.designated_by,
            db_path=args.db_path,
        )
        print(
            f"DESIGNATED CANONICAL MODEL: {des.character_name} -> {des.pair_id} "
            f"(on {des.designated_on} by {des.designated_by}: {des.reason})"
        )
        return 0

    if cmd == "designations":
        des_list = list_designations(db_path=args.db_path)
        if not des_list:
            print("No designated-model locks recorded in bank.")
            return 0
        print(f"{'Character':<24} {'Designated Pair':<30} {'Date':<12} {'By':<12} Reason")
        print("-" * 108)
        for d in des_list:
            print(f"{d.character_name:<24} {d.pair_id:<30} {d.designated_on:<12} {d.designated_by:<12} {d.reason}")
        return 0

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
        serve_capture_ui(
            project_path=args.project_path,
            port=args.port,
            tailscale=bool(getattr(args, "tailscale", False)),
        )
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
    ensure_frozen_bank_initialized()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "ui":
            serve_capture_ui(
                project_path=args.project_path,
                port=args.port,
                tailscale=bool(getattr(args, "tailscale", False)),
            )
            return 0

        if args.command == "capture":
            return _handle_capture_command(args)

        if args.command == "bank":
            return _handle_bank_command(args)

        if args.command == "tts-speak":
            spoken = args.text if args.text is not None else sys.stdin.read()
            out_wav = synthesize_wav(spoken, args.output, voice=args.voice, speed=args.speed)
            print(f"TTS OK: {out_wav}")
            return 0

        if args.command == "generate":
            req_file = args.request
            if req_file is None:
                if not args.prompt or not args.prompt.strip():
                    parser.error("`generate` requires either a request JSON path or --prompt.")
                title_str = (args.title or args.prompt.strip()[:56]).strip()
                target_mins = args.minutes if args.minutes is not None else 15.0
                out_base = (args.out_dir.parent if args.out_dir else Path.cwd()).resolve()
                out_base.mkdir(parents=True, exist_ok=True)
                req_file = out_base / f"{safe_filename(title_str)}.request.json"
                req_payload: dict[str, Any] = {
                    "template": "longform",
                    "title": title_str,
                    "prompt": args.prompt.strip(),
                    "provider": args.provider or DEFAULT_PROVIDER,
                    "target_minutes": target_mins,
                    "visual_gen": args.visual_gen or "local",
                    "voice": {"name": args.voice or "default", "speed": 100},
                }
                if args.webcam:
                    req_payload["webcam_clips"] = [str(Path(w).resolve()) if Path(w).exists() else w for w in args.webcam]
                if args.tts_cmd:
                    req_payload["tts_cmd"] = args.tts_cmd
                req_file.write_text(json.dumps(req_payload, indent=2) + "\n", encoding="utf-8")
            elif args.minutes is not None or args.webcam or args.visual_gen is not None:
                # Apply CLI overrides onto a copy when overriding an existing request JSON
                raw_req = json.loads(req_file.read_text(encoding="utf-8"))
                if args.minutes is not None:
                    raw_req["target_minutes"] = args.minutes
                if args.webcam:
                    existing_wc = list(raw_req.get("webcam_clips") or [])
                    for w in args.webcam:
                        if w not in existing_wc:
                            existing_wc.append(w)
                    raw_req["webcam_clips"] = existing_wc
                if args.visual_gen is not None:
                    raw_req["visual_gen"] = args.visual_gen
                override_req = req_file.with_name(f"{req_file.stem}.cli_override.json")
                override_req.write_text(json.dumps(raw_req, indent=2) + "\n", encoding="utf-8")
                req_file = override_req

            draft_dir = generate_draft(
                req_file,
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

        if args.command == "model":
            if args.model_command == "check":
                res = run_local_model_check(
                    base_url=args.url,
                    configured_model=args.model,
                )
                if args.as_json:
                    print(json.dumps(res, indent=2))
                else:
                    print(format_local_model_check(res))
                return 0 if res["ok"] else 1
            parser.error(f"Unknown model subcommand: {args.model_command}")
            return 2

        if args.command == "config":
            cc = args.config_command
            if cc == "check":
                print(format_config_check())
                return 0
            if cc == "set-key":
                key_val = args.key
                if args.key_stdin or key_val is None:
                    if key_val is None and not args.key_stdin and args.base_url:
                        st = set_provider_base_url(args.provider, args.base_url)
                        print(f"UPDATED BASE URL: {st['label']} -> {st['base_url']}")
                        return 0
                    key_val = sys.stdin.read().strip()
                st = set_provider_key(args.provider, key_val, base_url=args.base_url)
                print(
                    f"SAVED KEY: {st['label']} ({st['masked_key']}) | effective source: {st['source']}"
                )
                return 0
            if cc == "set-cloud":
                key_val = args.key
                if args.key_stdin:
                    key_val = sys.stdin.read().strip()
                st = set_provider_config(
                    args.provider,
                    api_key=key_val,
                    base_url=args.base_url,
                    model=args.model,
                    project_id=args.project_id,
                    location=args.location,
                    clear_api_key=bool(args.clear_key),
                )
                print(f"SAVED CLOUD PROVIDER: {st['label']} [{st['status']}] ({st['source']})")
                return 0
            if cc == "remove-key":
                st = remove_provider_key(args.provider)
                print(f"REMOVED STORED KEY: {st['label']} | effective status: {st['status']} ({st['source']})")
                return 0
            if cc == "test-key":
                tr = test_provider_connection(args.provider)
                tag = "PASS" if tr.ok else "FAIL"
                print(f"[{tag}] {tr.label} ({tr.source}): {tr.message}")
                return 0 if tr.ok else 1
            if cc == "local-check":
                print(format_local_ai_check())
                return 0
            if cc == "set-local":
                cfg = update_local_backend_config(
                    args.backend,
                    base_url=args.base_url,
                    model=args.model,
                    checkpoint=args.checkpoint,
                    image_workflow=args.image_workflow,
                    video_workflow=args.video_workflow,
                )
                sec = cfg[args.backend]
                print(f"SAVED LOCAL AI ({args.backend}): {json.dumps(sec)}")
                return 0
            if cc == "set-routing":
                cfg = set_routing_mode(args.mode)
                print(f"SAVED AI ROUTING MODE: {cfg['routing_mode']}")
                return 0
            parser.error(f"Unknown config subcommand: {cc}")
            return 2

        if args.command == "videos":
            if args.videos_command == "check":
                ws = args.workspace.resolve()
                rows = check_library_videos(ws)
                print(format_videos_check(rows, workspace_dir=ws))
                return 0
            parser.error(f"Unknown videos subcommand: {args.videos_command}")
            return 2

        if args.command == "project":
            pc = args.project_command
            ws = args.workspace.resolve()
            if pc == "list":
                active = discover_workspace_projects(ws)
                trashed = list_trashed_projects(ws)
                print(f"Active projects ({len(active)}):")
                for pr in active:
                    print(f"  - {pr['name']} ({pr['title']}) -> {pr['rel']}")
                print(f"Trashed projects ({len(trashed)}):")
                for tr in trashed:
                    print(f"  - {tr['trash_id']} | {tr['name']} (trashed {tr['trashed_at_utc']})")
                return 0
            if pc == "delete":
                info = inspect_project_for_delete(ws, args.project_name)
                if info["cross_references"]:
                    print(f"WARNING: {len(info['cross_references'])} other project(s) reference assets in '{info['name']}':")
                    for ref in info["cross_references"]:
                        print(f"  - {ref['referencing_project']} ({ref['referencing_path']}) -> {ref['referenced_asset']}")
                meta = trash_project(
                    ws,
                    args.project_name,
                    confirm=bool(args.confirm),
                    confirm_name=args.confirm_name,
                )
                print(
                    f"MOVED TO TRASH: {meta['name']} -> _trash/{meta['trash_id']} "
                    f"({meta['file_count']} file(s), {meta['total_bytes']:,} bytes)"
                )
                return 0
            if pc == "restore":
                res = restore_trashed_project(ws, args.trash_id)
                print(f"RESTORED PROJECT: {res['name']} -> {res['project_path']}")
                return 0
            if pc == "purge":
                res = permanent_delete_trashed_project(
                    ws,
                    args.trash_id,
                    confirm=bool(args.confirm),
                    confirm_name=args.confirm_name,
                )
                print(f"PERMANENTLY DELETED: {res['name']} (trash_id={res['trash_id']})")
                return 0
            parser.error(f"Unknown project subcommand: {pc}")
            return 2

        if args.command == "movie":
            if args.movie_command == "plan":
                draft_dir = plan_movie(
                    args.premise,
                    title=args.title,
                    tier=args.tier,
                    tone=args.tone,
                    aspect=args.aspect,
                    provider=args.provider,
                    model=args.model,
                    out_dir=args.out_dir,
                    db_path=args.db_path,
                )
                print(f"MOVIE PLAN GENERATED (state=draft): {draft_dir}")
                print(f"  Review: {draft_dir / 'movie-plan.md'}")
                print(f"  Approve: cutforge approve {draft_dir}")
                return 0
            if args.movie_command == "cast":
                updated_char = cast_movie_character(
                    args.draft,
                    args.character_id,
                    pair_id=args.pair_id,
                    voice_only=args.voice_only,
                    db_path=args.db_path,
                )
                print(
                    f"CAST UPDATED: {updated_char['id']} -> status={updated_char['casting_status']} "
                    f"pair={updated_char.get('bank_pair_id')} voice={updated_char.get('voice_id')}"
                )
                return 0
            if args.movie_command == "approve":
                status = approve_draft(args.draft, approved_by=args.approved_by)
                print(
                    f"DRAFT APPROVED: {args.draft.resolve()} "
                    f"(by {status['approved_by']} at {status['approved_at']})."
                )
                return 0
            if args.movie_command == "compile":
                mres = compile_movie(
                    args.draft,
                    out_dir=args.out_dir,
                    tts_cmd=args.tts_cmd,
                    db_path=args.db_path,
                    fps=args.fps,
                    motion_backend=args.motion_backend,
                    fail_motion_shots=args.fail_motion_shot,
                )
                print(
                    f"COMPILED MOVIE PROJECT: {mres.project_path} "
                    f"({mres.segment_count} segment(s), {len(mres.still_fallbacks)} disclosed still fallback(s))"
                )
                return 0
            parser.error(f"Unknown movie subcommand: {args.movie_command}")
            return 2

        if args.command == "compile":
            if is_movie_draft(args.draft):
                mres = compile_movie(
                    args.draft,
                    out_dir=args.out_dir,
                    tts_cmd=args.tts_cmd,
                    db_path=args.db_path,
                )
                print(
                    f"COMPILED MOVIE PROJECT: {mres.project_path} "
                    f"({mres.segment_count} segment(s), {len(mres.still_fallbacks)} disclosed still fallback(s))"
                )
                return 0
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
            if getattr(args, "golden", False):
                from .golden import run_golden_corpus

                golden_report = run_golden_corpus()
                for case in golden_report["cases"]:
                    status = "PASS" if case["passed"] else "FAIL"
                    print(f"[GOLDEN {status}] {case['case']}: {case['details']}")
                if golden_report["passed"]:
                    print("GOLDEN OK: all five regression cases pass.")
                    return 0
                print("GOLDEN FAILED: a golden regression case failed — this build is not shippable.", file=sys.stderr)
                return 1
            if args.project is None:
                print("check requires a project path (or --golden).", file=sys.stderr)
                return 2
            result = check_project(
                args.project,
                tts_cmd_override=args.tts_cmd,
                gap_override=args.gap,
                crossfade_override=True if args.crossfade else None,
                db_path=args.db_path,
            )
            for issue in result.issues:
                stream = sys.stderr if issue.level == "error" else sys.stdout
                print(issue.format(), file=stream)

            if result.evidence_paths:
                print(f"Evidence crops ({len(result.evidence_paths)}):")
                for ep in result.evidence_paths:
                    print(f"  - {ep}")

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
                db_path=args.db_path,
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
                db_path=args.db_path,
                resume=getattr(args, "resume", False),
            )
            return 0

        if args.command == "frames":
            plan = plan_project(
                args.project,
                tts_cmd_override=args.tts_cmd,
                gap_override=args.gap,
                crossfade_override=True if args.crossfade else None,
                strict_check=True,
                db_path=args.db_path,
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
        ModelLockError,
        PaintedCavityError,
        ProjectOpsError,
        ProviderConfigError,
        LocalAIConfigError,
        TailscaleConfigError,
        GenerationError,
        BuildError,
        FFmpegError,
        VerificationError,
        TTSError,
        LocalTTSError,
        FontNotFoundError,
        FileNotFoundError,
    ) as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1
