"""Local browser-based Capture Studio UI and REST API over CutForge's capture engine (v2.3.1).

Strictly local (`127.0.0.1` only), Python stdlib `http.server` only, zero external dependencies.
Uses browser `getUserMedia` + Web Audio API as the live viewfinder and microphone meter, while
delegating all recording, graceful finalization, and take management to `cutforge/capture.py`.
"""

from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .bank import BankError, BankValidationError
from .bank_ui import BankUIController
from .project_ops import (
    ProjectDeleteRefusalError,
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
    get_provider_keys_path,
    list_provider_statuses,
    remove_provider_key,
    set_provider_base_url,
    set_provider_config,
    set_provider_key,
    test_provider_connection,
)
from .local_ai import (
    LocalAIConfigError,
    probe_all_local_ai,
    probe_comfyui,
    probe_lmstudio,
    probe_ollama,
    set_routing_mode,
    update_local_backend_config,
)
from .capture import (
    CaptureError,
    CaptureResult,
    CaptureSession,
    DEFAULT_CAPTURE_FPS,
    DEFAULT_CAPTURE_HEIGHT,
    DEFAULT_CAPTURE_WIDTH,
    DeviceInventory,
    TakeRegistry,
    discover_devices,
    finalize_capture_session,
    start_capture_session,
)
from .gen.models import ApprovalError, GenerationError
from .media import atomic_tmp_path
from .preview_export import (
    PreviewAccessError,
    PreviewError,
    PreviewNotFoundError,
    RangeNotSatisfiableError,
    STREAM_CHUNK_BYTES,
    discover_project_outputs,
    guess_media_content_type,
    parse_byte_range,
    resolve_export_download_path,
    resolve_project_media_path,
)
from .schema import load_project
from .studio_gen_api import StudioGenController
from .tailscale_access import (
    SESSION_COOKIE_NAME,
    TAILSCALE_AUTH_HTML,
    TailscaleAccessManager,
    TailscaleConfigError,
    assert_bind_host_allowed,
    detect_tailscale_ipv4,
    parse_cookie_header,
)
from .ui_utils import SHARED_UI_UTILS_JS, SHARED_UI_UTILS_URL
from .youtube_upload import (
    YouTubeAuthExpiredError,
    YouTubeConfirmationError,
    YouTubeError,
    YouTubeNotConnectedError,
    YouTubeUploadManager,
)


RESOLUTION_PRESETS: tuple[dict[str, Any], ...] = (
    {"label": "1920x1080 @ 30fps (1080p30 — default)", "width": 1920, "height": 1080, "fps": 30},
    {"label": "1280x720 @ 30fps (720p30)", "width": 1280, "height": 720, "fps": 30},
    {"label": "1280x720 @ 60fps (720p60)", "width": 1280, "height": 720, "fps": 60},
    {"label": "640x360 @ 30fps (360p30)", "width": 640, "height": 360, "fps": 30},
)

NO_PROJECT_MESSAGE = "No project is currently open. Select a CutForge project.json file before recording."


def _parse_resolution_str(res_str: str | None, default_w: int = DEFAULT_CAPTURE_WIDTH, default_h: int = DEFAULT_CAPTURE_HEIGHT) -> tuple[int, int]:
    if not res_str:
        return default_w, default_h
    parts = str(res_str).lower().split("x")
    if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
        raise CaptureError(f"Invalid resolution {res_str!r}; expected WxH (e.g. 1920x1080).")
    w, h = int(parts[0].strip()), int(parts[1].strip())
    if w <= 0 or h <= 0:
        raise CaptureError("Resolution width and height must be positive integers.")
    return w, h


class CaptureUIController:
    """Stateful backend controller bridging the Capture UI HTTP routes to `cutforge/capture.py`."""

    def __init__(
        self,
        *,
        project_path: Path | None = None,
        workspace_dir: Path | None = None,
        discover_devices_fn: Callable[[], DeviceInventory] = discover_devices,
        start_session_fn: Callable[..., CaptureSession] = start_capture_session,
        finalize_session_fn: Callable[..., CaptureResult] = finalize_capture_session,
        youtube_manager: YouTubeUploadManager | None = None,
        bank_db_path: Path | None = None,
        bank_seed_path: Path | None = None,
        bank_tts_cmd: str | None = None,
        bank_auto_seed: bool = True,
        tailscale_manager: TailscaleAccessManager | None = None,
        tailscale_session_enable: bool = False,
        tailscale_port: int = 8765,
    ) -> None:
        self._lock = threading.RLock()
        self.workspace_dir = (workspace_dir or Path.cwd()).resolve()
        self._discover_devices = discover_devices_fn
        self._start_session = start_session_fn
        self._finalize_session = finalize_session_fn

        self.current_project: Path | None = None
        self.project_title: str | None = None
        self.active_session: Any | None = None
        self.last_error: str | None = None
        self.studio_gen = StudioGenController(self.workspace_dir)
        self.youtube = youtube_manager or YouTubeUploadManager()
        self.tailscale = tailscale_manager or TailscaleAccessManager(
            workspace_dir=self.workspace_dir,
            session_override_enable=tailscale_session_enable,
            port=tailscale_port,
        )
        self.bank = BankUIController(
            db_path=bank_db_path,
            seed_path=bank_seed_path,
            workspace_dir=self.workspace_dir,
            tts_cmd=bank_tts_cmd,
            start_session_fn=self._start_session,
            finalize_session_fn=self._finalize_session,
            auto_seed=bank_auto_seed,
        )

        if project_path is not None:
            self.open_project(project_path)

    # --- Project lifecycle ---

    def list_workspace_projects(self) -> list[dict[str, str]]:
        """Discover candidate CutForge project JSON files in workspace_dir (excluding _trash)."""
        return [
            {
                "name": p["name"],
                "path": p["path"],
                "rel": p["rel"],
                "title": p["title"],
            }
            for p in discover_workspace_projects(self.workspace_dir)
        ]

    def list_trashed_projects(self) -> list[dict[str, Any]]:
        return list_trashed_projects(self.workspace_dir)

    def inspect_delete_project(self, project_ref: str) -> dict[str, Any]:
        return inspect_project_for_delete(
            self.workspace_dir,
            project_ref,
            active_build_checker=self.studio_gen.has_active_build_for_project,
        )

    def trash_project(
        self,
        project_ref: str,
        *,
        confirm: bool = False,
        confirm_name: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            meta = trash_project(
                self.workspace_dir,
                project_ref,
                confirm=confirm,
                confirm_name=confirm_name,
                active_build_checker=self.studio_gen.has_active_build_for_project,
            )
            if self.current_project is not None:
                try:
                    if self.current_project.resolve() == Path(meta["original_project_path"]).resolve():
                        self.current_project = None
                        self.project_title = None
                except OSError:
                    pass
            return {
                "trashed": meta,
                "projects": self.list_workspace_projects(),
                "trashed_projects": self.list_trashed_projects(),
            }

    def restore_project(self, trash_id: str) -> dict[str, Any]:
        with self._lock:
            res = restore_trashed_project(self.workspace_dir, trash_id)
            return {
                "restored": res,
                "projects": self.list_workspace_projects(),
                "trashed_projects": self.list_trashed_projects(),
            }

    def permanent_delete_project(
        self,
        trash_id: str,
        *,
        confirm: bool = False,
        confirm_name: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            res = permanent_delete_trashed_project(
                self.workspace_dir,
                trash_id,
                confirm=confirm,
                confirm_name=confirm_name,
            )
            return {
                "deleted": res,
                "projects": self.list_workspace_projects(),
                "trashed_projects": self.list_trashed_projects(),
            }

    def open_project(self, project_path: Path | str | None) -> dict[str, Any]:
        with self._lock:
            # Never leave an active recording running across a project switch/close
            if self.active_session is not None:
                self.exit_view()

            if project_path is None or (isinstance(project_path, str) and not project_path.strip()):
                self.current_project = None
                self.project_title = None
                self.last_error = None
                return self.get_state()

            p = Path(project_path)
            if not p.is_absolute():
                p = (self.workspace_dir / p).resolve()
            else:
                p = p.resolve()

            if not p.is_file():
                raise CaptureError(f"Project file not found: {p}")
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise CaptureError(f"Invalid JSON in project file {p}: {exc}") from exc
            if not isinstance(raw, dict) or not isinstance(raw.get("title"), str) or not isinstance(raw.get("segments"), list):
                raise CaptureError(f"File {p.name} is not a CutForge project JSON (requires 'title' and 'segments').")

            self.current_project = p
            self.project_title = raw["title"]
            self.last_error = None
            return self.get_state()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            has_proj = self.current_project is not None
            is_rec = self.active_session is not None
            takes = TakeRegistry(self.current_project).list_takes() if self.current_project is not None else []
            active_info = None
            if self.active_session is not None:
                active_info = {
                    "take_id": getattr(self.active_session, "take_id", None),
                    "relative_path": getattr(self.active_session, "relative_path", None),
                    "camera": getattr(self.active_session, "cam_label", None),
                    "microphone": getattr(self.active_session, "mic_label", None),
                    "elapsed_seconds": round(float(getattr(self.active_session, "elapsed_seconds", 0.0)), 2),
                }
            return {
                "version": __version__,
                "project_open": has_proj,
                "project_path": str(self.current_project) if self.current_project else None,
                "project_title": self.project_title,
                "record_enabled": has_proj and not is_rec,
                "no_project_message": None if has_proj else NO_PROJECT_MESSAGE,
                "recording": is_rec,
                "active_take": active_info,
                "countdown_default": 3,
                "last_error": self.last_error,
                "takes": takes,
            }

    # --- Devices (delegates directly to engine discover_devices) ---

    def get_devices(self) -> dict[str, Any]:
        inv = self._discover_devices()
        return {
            "platform": inv.platform,
            "backend": inv.backend,
            "cameras": [
                {"index": c.index, "name": c.name, "backend_id": c.backend_id}
                for c in inv.cameras
            ],
            "microphones": [
                {"index": m.index, "name": m.name, "backend_id": m.backend_id}
                for m in inv.microphones
            ],
            "resolutions": list(RESOLUTION_PRESETS),
        }

    # --- Recording actions (single engine path) ---

    def start_recording(
        self,
        *,
        camera: str | int | None = None,
        mic: str | int | None = None,
        resolution: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int = DEFAULT_CAPTURE_FPS,
        test_source: bool = False,
        retake_of: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.current_project is None:
                self.last_error = NO_PROJECT_MESSAGE
                raise CaptureError(NO_PROJECT_MESSAGE)
            if self.active_session is not None:
                raise CaptureError("A recording is already in progress. Stop the current take first.")

            if width is not None and height is not None:
                w, h = int(width), int(height)
            else:
                w, h = _parse_resolution_str(resolution)

            if retake_of:
                # Mark old take superseded (never delete the file!) before starting the new take
                TakeRegistry(self.current_project).supersede_take(retake_of)

            try:
                session = self._start_session(
                    project_path=self.current_project,
                    camera_selector=camera,
                    mic_selector=mic,
                    width=w,
                    height=h,
                    fps=int(fps),
                    test_source=bool(test_source),
                    retake_of=retake_of,
                )
            except Exception as exc:
                self.last_error = str(exc)
                raise

            self.active_session = session
            self.last_error = None
            return {
                "ok": True,
                "recording": True,
                "take_id": getattr(session, "take_id", None),
                "relative_path": getattr(session, "relative_path", None),
                "state": self.get_state(),
            }

    def stop_recording(self, *, interrupted: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.active_session is None:
                raise CaptureError("No active recording to stop.")
            session = self.active_session
            self.active_session = None
            try:
                result = self._finalize_session(session, interrupted=interrupted)
            except Exception as exc:
                self.last_error = str(exc)
                raise
            self.last_error = None
            return {
                "ok": True,
                "recording": False,
                "take_id": result.output_path.stem,
                "relative_path": result.relative_path,
                "provenance": result.provenance.to_dict(),
                "state": self.get_state(),
            }

    def exit_view(self) -> dict[str, Any]:
        """Mid-take exit hook: if a recording is active (project or bank character), finalize it cleanly."""
        with self._lock:
            bank_finalized = False
            if self.bank.active_session is not None:
                try:
                    self.bank.stop_character_recording(interrupted=True)
                    bank_finalized = True
                except Exception:
                    pass
            if self.active_session is None:
                return {"ok": True, "finalized": bank_finalized}
            res = self.stop_recording(interrupted=True)
            return {"ok": True, "finalized": True, **res}

    # --- Take Registry actions ---

    def _require_registry(self) -> TakeRegistry:
        if self.current_project is None:
            raise CaptureError(NO_PROJECT_MESSAGE)
        return TakeRegistry(self.current_project)

    def list_takes(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.current_project is None:
                return []
            return TakeRegistry(self.current_project).list_takes()

    def keep_take(self, take_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._require_registry().keep_take(take_id)
            return {"ok": True, "take": entry, "takes": self.list_takes()}

    def retake(
        self,
        take_id: str,
        *,
        camera: str | int | None = None,
        mic: str | int | None = None,
        resolution: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int = DEFAULT_CAPTURE_FPS,
        test_source: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            return self.start_recording(
                camera=camera,
                mic=mic,
                resolution=resolution,
                width=width,
                height=height,
                fps=fps,
                test_source=test_source,
                retake_of=take_id,
            )

    def delete_take(self, take_id: str, *, confirmed: bool = False) -> dict[str, Any]:
        with self._lock:
            deleted = self._require_registry().delete_take(take_id, confirmed=confirmed)
            return {"ok": True, "deleted": deleted, "takes": self.list_takes()}

    def get_thumbnail_path(self, take_id: str) -> Path | None:
        with self._lock:
            if self.current_project is None:
                return None
            thumb = self.current_project.parent / "clips" / ".thumbs" / f"{take_id}.png"
            return thumb if thumb.is_file() else None

    def add_take_as_segment(
        self,
        take_id: str,
        *,
        segment_id: str | None = None,
        theme: str = "bluegreen",
        caption_text: str | None = None,
    ) -> dict[str, Any]:
        """Append a kept take directly into the open project.json as a presenter-take segment."""
        with self._lock:
            if self.current_project is None:
                raise CaptureError(NO_PROJECT_MESSAGE)
            reg = TakeRegistry(self.current_project)
            takes = {t["id"]: t for t in reg.list_takes()}
            if take_id not in takes:
                raise CaptureError(f"Take '{take_id}' not found.")
            take = takes[take_id]

            proj_data = json.loads(self.current_project.read_text(encoding="utf-8"))
            segments: list[dict[str, Any]] = proj_data.setdefault("segments", [])
            existing_ids = {s.get("id") for s in segments if isinstance(s, dict)}
            seg_id = (segment_id or take_id).strip()
            suffix = 2
            while seg_id in existing_ids:
                seg_id = f"{take_id}_{suffix}"
                suffix += 1

            rel = take["relative_path"]
            new_seg: dict[str, Any] = {
                "id": seg_id,
                "narration_audio": rel,
                "visual": {"source": rel, "mode": "stretch"},
                "theme": theme,
                "cards": [],
            }
            if caption_text and caption_text.strip():
                new_seg["caption_text"] = caption_text.strip()
            segments.append(new_seg)

            tmp = atomic_tmp_path(self.current_project)
            tmp.write_text(json.dumps(proj_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.current_project)
            return {"ok": True, "segment": new_seg, "project_path": str(self.current_project)}


# ---------------------------------------------------------------------------
# Local-only HTTP Server (127.0.0.1) + self-contained Capture Studio HTML UI
# ---------------------------------------------------------------------------


CAPTURE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CutForge Capture Studio</title>
<style>
  :root {
    --bg: #0c1018;
    --panel: #141a24;
    --panel-alt: #1b2330;
    --border: #283347;
    --text: #eef3fa;
    --muted: #93a3ba;
    --accent: #37e0c8;
    --danger: #ff5a4e;
    --warn: #ffb020;
    --ok: #7dd87d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 24px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand { font-weight: 700; font-size: 18px; letter-spacing: 0.3px; }
  .brand span { color: var(--accent); }
  .project-bar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  select, input[type="text"], input[type="number"] {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 13px;
  }
  button {
    cursor: pointer;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text);
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
  }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .banner {
    margin: 16px 24px 0;
    padding: 12px 16px;
    border-radius: 8px;
    font-size: 13px;
    border: 1px solid var(--border);
    background: var(--panel);
  }
  .banner.warn { border-color: var(--warn); background: rgba(255, 176, 32, 0.12); color: #ffd98e; }
  .banner.err { border-color: var(--danger); background: rgba(255, 90, 78, 0.14); color: #ffb3ad; }
  .banner.info { border-color: rgba(55, 224, 200, 0.45); color: #b7f5ec; }
  .hidden { display: none !important; }
  main {
    display: grid;
    grid-template-columns: minmax(340px, 1.35fr) minmax(300px, 1fr);
    gap: 20px;
    padding: 20px 24px 32px;
  }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
  }
  .card h2 { margin: 0 0 14px; font-size: 15px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); }
  .controls-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 14px;
  }
  .field label { display: block; font-size: 11px; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
  .field select, .field input { width: 100%; }
  .stage {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #06090e;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .stage video { width: 100%; height: 100%; object-fit: contain; background: #000; }
  .stage-placeholder { color: var(--muted); text-align: center; padding: 20px; font-size: 14px; }
  .rec-hud {
    position: absolute;
    top: 12px;
    left: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
    background: rgba(12, 16, 24, 0.85);
    border: 1px solid var(--danger);
    padding: 6px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 13px;
  }
  .rec-dot {
    width: 10px; height: 10px; border-radius: 50%; background: var(--danger);
    animation: pulse 1s infinite;
  }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.25; } }
  .countdown-overlay {
    position: absolute;
    inset: 0;
    background: rgba(6, 9, 14, 0.72);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 92px;
    font-weight: 800;
    color: var(--accent);
  }
  .meter-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 10px;
    font-size: 12px;
    color: var(--muted);
  }
  .meter-track {
    flex: 1;
    height: 10px;
    background: #090d14;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .meter-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, var(--accent), var(--ok), var(--warn), var(--danger));
    transition: width 60ms linear;
  }
  .record-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    margin-top: 16px;
    flex-wrap: wrap;
  }
  #recordBtn {
    flex: 1;
    min-width: 220px;
    padding: 16px 24px;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 0.6px;
    border-radius: 999px;
    border: 2px solid var(--danger);
    background: var(--danger);
    color: #fff;
  }
  #recordBtn.recording {
    background: #2b1215;
    color: #ff9c95;
    border-color: var(--danger);
  }
  .toggle-inline { display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--muted); }
  .take-list { display: flex; flex-direction: column; gap: 12px; }
  .take-item {
    display: grid;
    grid-template-columns: 112px 1fr;
    gap: 12px;
    padding: 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
  }
  .take-item.superseded { opacity: 0.65; border-style: dashed; }
  .take-thumb {
    width: 112px;
    height: 64px;
    object-fit: cover;
    border-radius: 5px;
    background: #070a10;
    border: 1px solid var(--border);
  }
  .take-meta { font-size: 12px; color: var(--muted); margin: 3px 0 8px; }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    margin-left: 6px;
  }
  .badge.kept { background: rgba(125, 216, 125, 0.18); color: var(--ok); }
  .badge.superseded { background: rgba(255, 176, 32, 0.18); color: var(--warn); }
  .take-actions { display: flex; gap: 6px; flex-wrap: wrap; }
  .take-actions button { padding: 5px 10px; font-size: 12px; }
  .take-actions button.danger { border-color: rgba(255, 90, 78, 0.5); color: #ff9d96; }
  .nav-tabs { display: flex; gap: 8px; }
  .nav-tab { padding: 7px 14px; border-radius: 999px; font-size: 13px; border: 1px solid var(--border); background: var(--panel-alt); color: var(--muted); }
  .nav-tab.active { border-color: var(--accent); color: var(--accent); background: rgba(55, 224, 200, 0.10); }
  .studio-grid { display: grid; grid-template-columns: minmax(340px, 1.1fr) minmax(320px, 1fr); gap: 20px; padding: 20px 24px 32px; }
  @media (max-width: 960px) { .studio-grid { grid-template-columns: 1fr; } }
  .studio-field { margin-bottom: 12px; }
  .studio-field label { display: block; font-size: 11px; text-transform: uppercase; color: var(--muted); margin-bottom: 5px; }
  .studio-field input[type="text"], .studio-field textarea, .studio-field select { width: 100%; background: var(--panel-alt); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; font-size: 13px; font-family: inherit; }
  .studio-field textarea { min-height: 110px; resize: vertical; }
  .preset-row { display: flex; gap: 8px; margin-top: 6px; flex-wrap: wrap; }
  .preset-row button { padding: 4px 10px; font-size: 12px; }
  .studio-actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 14px; }
  .studio-actions button.primary { background: var(--accent); color: #081217; border-color: var(--accent); }
  .studio-actions button.approve { background: var(--ok); color: #08170b; border-color: var(--ok); }
  .script-preview { background: #090d14; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-family: Consolas, monospace; font-size: 12px; white-space: pre-wrap; max-height: 460px; overflow: auto; color: #d4e2ee; }
  .preview-header-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }
  .export-wrap { position: relative; display: inline-block; }
  .export-btn { background: var(--accent); color: #081217; border-color: var(--accent); font-weight: 700; padding: 8px 16px; }
  .export-menu { position: absolute; right: 0; top: calc(100% + 6px); min-width: 240px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; box-shadow: 0 12px 30px rgba(0, 0, 0, 0.55); z-index: 40; padding: 6px; display: flex; flex-direction: column; gap: 4px; }
  .export-menu button { text-align: left; width: 100%; background: transparent; border: 1px solid transparent; padding: 9px 12px; font-weight: 600; }
  .export-menu button:hover:not(:disabled) { background: var(--panel-alt); border-color: var(--accent); }
  .output-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; background: var(--panel-alt); margin-bottom: 8px; }
  .output-row .meta { font-size: 12px; color: var(--muted); }
  .player-stage { width: 100%; background: #06090e; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; min-height: 260px; display: flex; align-items: center; justify-content: center; flex-direction: column; }
  .player-stage video { width: 100%; max-height: 480px; background: #000; display: block; }
  .yt-modal-backdrop { position: fixed; inset: 0; background: rgba(5, 8, 14, 0.78); display: flex; align-items: center; justify-content: center; z-index: 80; padding: 20px; }
  .yt-modal { width: 100%; max-width: 580px; max-height: 90vh; overflow-y: auto; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 20px; box-shadow: 0 20px 50px rgba(0, 0, 0, 0.65); }
  .yt-modal-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
  .yt-modal-head h3 { margin: 0; font-size: 16px; }
  .progress-track { width: 100%; height: 12px; background: #090d14; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; margin: 10px 0; }
  .progress-fill { height: 100%; width: 0%; background: var(--accent); transition: width 150ms ease; }
  .confirm-box { background: rgba(255, 176, 32, 0.10); border: 1px solid var(--warn); border-radius: 8px; padding: 14px; margin: 12px 0; font-size: 13px; }
  .bank-wrap { padding: 20px 24px 36px; }
  .bank-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; margin-top: 14px; }
  .bank-card { border: 1px solid var(--border); background: var(--panel-alt); border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .bank-card-top { display: grid; grid-template-columns: 78px 1fr; gap: 12px; align-items: start; }
  .bank-avatar-box { width: 78px; height: 78px; border-radius: 8px; border: 1px solid var(--border); background: #090d14; overflow: hidden; display: flex; align-items: center; justify-content: center; font-size: 11px; color: var(--warn); text-align: center; padding: 4px; }
  .bank-avatar-box img, .bank-avatar-box video { width: 100%; height: 100%; object-fit: cover; display: block; }
  .badge.complete { background: rgba(125, 216, 125, 0.18); color: var(--ok); }
  .badge.incomplete { background: rgba(255, 176, 32, 0.20); color: var(--warn); }
  .badge.canon { background: rgba(55, 224, 200, 0.18); color: var(--accent); }
  .bank-modal { max-width: 720px; }
  .bank-webcam-box { border: 1px solid var(--border); border-radius: 8px; padding: 12px; background: #0d121a; margin-top: 8px; }
  .bank-stage { position: relative; width: 100%; aspect-ratio: 16 / 9; background: #06090e; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; display: flex; align-items: center; justify-content: center; margin-bottom: 10px; }
  .bank-stage video { width: 100%; height: 100%; object-fit: contain; background: #000; }
  .lane-checks { display: flex; gap: 12px; flex-wrap: wrap; padding: 6px 0; }
  .bank-preview-strip { display: flex; align-items: center; gap: 12px; margin-top: 8px; padding: 8px; border: 1px solid var(--border); border-radius: 8px; background: #090d14; }
  .bank-preview-strip img, .bank-preview-strip video { width: 88px; height: 54px; object-fit: cover; border-radius: 5px; border: 1px solid var(--border); }
</style>
</head>
<body>
<header>
  <div class="brand">CutForge <span>Capture Studio</span></div>
  <div class="nav-tabs">
    <button id="tabCaptureBtn" class="nav-tab active" type="button">Capture</button>
    <button id="tabStudioBtn" class="nav-tab" type="button">Prompt Studio</button>
    <button id="tabPreviewBtn" class="nav-tab" type="button">Preview &amp; Export</button>
    <button id="tabBankBtn" class="nav-tab" type="button">Bank</button>
    <button id="tabSettingsBtn" class="nav-tab" type="button">Settings</button>
  </div>
  <div class="project-bar">
    <select id="projectSelect" title="Select project"></select>
    <input id="projectPathInput" type="text" placeholder="Path to project.json" size="30">
    <button id="openProjectBtn" type="button">Open Project</button>
    <button id="manageProjectsBtn" type="button">Manage / Delete</button>
    <button id="refreshDevicesBtn" type="button">Refresh Devices</button>
  </div>
</header>

<div id="permissionNotice" class="banner info">
  Your browser will ask for camera and microphone permission to show a live viewfinder and audio level meter. All footage stays 100% local on your machine and never leaves it.
</div>
<div id="noProjectBanner" class="banner warn hidden"></div>
<div id="errorBanner" class="banner err hidden"></div>

<main id="captureView">
  <section class="card">
    <h2>Camera &amp; Live Viewfinder</h2>
    <div class="controls-grid">
      <div class="field">
        <label for="cameraSelect">Camera</label>
        <select id="cameraSelect"></select>
      </div>
      <div class="field">
        <label for="micSelect">Microphone</label>
        <select id="micSelect"></select>
      </div>
      <div class="field">
        <label for="resolutionSelect">Resolution &amp; FPS</label>
        <select id="resolutionSelect"></select>
      </div>
      <div class="field">
        <label for="countdownSelect">Countdown</label>
        <select id="countdownSelect">
          <option value="3" selected>3 seconds (default)</option>
          <option value="5">5 seconds</option>
          <option value="0">Off (immediate)</option>
        </select>
      </div>
    </div>

    <div class="stage">
      <video id="previewVideo" autoplay muted playsinline class="hidden"></video>
      <div id="previewPlaceholder" class="stage-placeholder">
        Click <strong>Enable Live Preview</strong> to open your browser viewfinder &amp; mic meter.
      </div>
      <div id="recHud" class="rec-hud hidden">
        <span class="rec-dot"></span>
        <span>REC LIVE</span>
        <span id="recTimer">00:00</span>
      </div>
      <div id="countdownOverlay" class="countdown-overlay hidden">3</div>
    </div>

    <div class="meter-row">
      <span>Mic Level</span>
      <div class="meter-track"><div id="micMeterFill" class="meter-fill"></div></div>
      <button id="previewBtn" type="button">Enable Live Preview</button>
    </div>

    <div class="record-bar">
      <button id="recordBtn" type="button" disabled>RECORD</button>
      <label class="toggle-inline">
        <input id="testSourceCheck" type="checkbox">
        Synthetic test source (no webcam)
      </label>
    </div>
  </section>

  <section class="card">
    <h2>Project Takes</h2>
    <div id="takesEmpty" class="stage-placeholder">No takes recorded for this project yet.</div>
    <div id="takeList" class="take-list"></div>
  </section>
</main>

<section id="studioView" class="studio-grid hidden">
  <div class="card">
    <h2>Prompt-to-Video Studio</h2>
    <div class="studio-field">
      <label for="studioTitle">Video Title</label>
      <input id="studioTitle" type="text" placeholder="e.g. Workstation Security Briefing">
    </div>
    <div class="studio-field">
      <label for="studioPrompt">Prompt / Topic Brief</label>
      <textarea id="studioPrompt" placeholder="Describe what the video should cover, key sections, audience, and takeaways..."></textarea>
    </div>
    <div class="controls-grid">
      <div class="field">
        <label for="studioMinutes">Target Length (minutes — baseline 15–30m, 2+ hrs supported): <strong id="studioMinutesLabel">15</strong> min</label>
        <input id="studioMinutes" type="number" min="1" step="1" value="15">
        <div class="preset-row">
          <button type="button" data-mins="15">15 min (Webcam)</button>
          <button type="button" data-mins="30">30 min (Baseline)</button>
          <button type="button" data-mins="60">60 min (1 hr)</button>
          <button type="button" data-mins="120">120 min (2 hrs)</button>
        </div>
      </div>
      <div class="field">
        <label for="studioWebcam">Webcam Recording (Optional Presenter Clips)</label>
        <select id="studioWebcam">
          <option value="">None (prompt visuals only)</option>
        </select>
      </div>
      <div class="field">
        <label for="studioProvider">Script Provider <span id="studioProviderBadge" class="badge"></span></label>
        <select id="studioProvider">
          <option value="ollama">Ollama (Local &mdash; Free, No API Key)</option>
          <option value="lmstudio">LM Studio (Local &mdash; Free, No API Key)</option>
          <option value="amd-cloud">AMD Cloud (Your AMD Developer Cloud instance)</option>
          <option value="google-cloud">Google Cloud (Vertex AI)</option>
          <option value="gemini">Gemini (AI Studio Key)</option>
          <option value="claude">Claude (Anthropic Cloud)</option>
          <option value="openai">ChatGPT (OpenAI Cloud)</option>
          <option value="muse">Muse (Cloud API)</option>
          <option value="mock">Mock (explicit offline only &mdash; stamped MOCK)</option>
        </select>
        <div id="studioTruthHeader" class="take-meta" style="margin:6px 0 0;"></div>
      </div>
      <div class="field">
        <label for="studioVisualGen">Non-Webcam Visuals</label>
        <select id="studioVisualGen">
          <option value="local" selected>Local Slides &amp; Cards (offline)</option>
          <option value="comfyui">ComfyUI Local AI (Images &amp; Video &mdash; Free)</option>
          <option value="gemini">Gemini Visual Plates (Cloud API)</option>
        </select>
      </div>
    </div>
    <div class="studio-field">
      <label for="studioVoice">Narration Voice (AI/TTS over full video)</label>
      <select id="studioVoice">
        <option value="default">Default Workstation Voice</option>
      </select>
    </div>
    <div class="studio-actions">
      <button id="studioGenBtn" class="primary" type="button">1. Generate Draft</button>
      <button id="studioApproveBtn" class="approve" type="button" disabled>2. Approve Draft</button>
      <button id="studioBuildBtn" type="button" disabled>3. Compile &amp; Build Video</button>
    </div>
    <div id="studioStatus" class="banner info hidden" style="margin:14px 0 0;"></div>
  </div>
  <div class="card">
    <h2>Draft Script &amp; Build Output</h2>
    <div id="studioMeta" class="take-meta">Generate a draft to preview chapters, word count, and narration before approving.</div>
    <div id="studioPreview" class="script-preview">(No draft generated yet.)</div>
  </div>
</section>

<section id="previewView" class="studio-grid hidden">
  <div class="card">
    <div class="preview-header-row">
      <h2 style="margin:0;">In-App Video Preview</h2>
      <div class="export-wrap">
        <button id="exportDropdownBtn" class="export-btn" type="button" disabled title="Open a CutForge project and run a build to enable Export.">Export &#9662;</button>
        <div id="exportDropdownMenu" class="export-menu hidden" role="menu">
          <button id="exportDownloadWebBtn" type="button" role="menuitem">Download &mdash; Web encode</button>
          <button id="exportDownloadMasterBtn" type="button" role="menuitem">Download &mdash; Master</button>
          <button id="exportUploadYouTubeBtn" type="button" role="menuitem">Upload to YouTube&hellip;</button>
        </div>
      </div>
    </div>
    <div id="previewNowPlaying" class="take-meta">Select any build output or rendered segment to preview.</div>
    <div class="player-stage">
      <video id="previewPlayer" controls preload="metadata" class="hidden"></video>
      <div id="previewPlayerEmpty" class="stage-placeholder">
        Click <strong>Preview</strong> on a completed output or rendered segment to watch it here.
      </div>
      <div id="previewPlayerError" class="banner err hidden" style="margin:12px;"></div>
    </div>
  </div>

  <div class="card">
    <div class="preview-header-row">
      <h2 style="margin:0;">Build Outputs &amp; Segments</h2>
      <button id="refreshOutputsBtn" type="button">Refresh</button>
    </div>
    <div id="previewOutputsList"></div>
    <h2 style="margin-top:18px;">Rendered Segments</h2>
    <div id="previewSegmentsList"></div>
  </div>
</section>

<section id="bankView" class="bank-wrap hidden">
  <div class="card">
    <div class="preview-header-row">
      <div>
        <h2 style="margin:0;">Voice &amp; Avatar Bank (Character Registry)</h2>
        <div id="bankSummaryLine" class="take-meta" style="margin:4px 0 0;">Loading registry...</div>
      </div>
      <div class="studio-actions" style="margin:0;flex-wrap:wrap;">
        <button id="bankRunCheckBtn" type="button">Run Bank Check</button>
        <button id="bankRefreshBtn" type="button">Refresh</button>
        <button id="bankExportBackupBtn" type="button">Export Bank</button>
        <button id="bankImportBackupBtn" type="button">Import Bank</button>
        <input id="bankImportBackupFile" type="file" accept=".zip,.json" class="hidden">
        <button id="bankFromAudioBtn" type="button">Bank Voice from Audio</button>
        <button id="bankFromClipBtn" type="button">Bank from Video Clip</button>
        <button id="addCharacterBtn" class="primary" type="button">+ Add Avatar/Character</button>
      </div>
    </div>
    <div id="bankStatusBanner" class="banner info hidden" style="margin:10px 0 0;"></div>
    <div id="bankGrid" class="bank-grid"></div>
  </div>
</section>

<section id="settingsView" class="bank-wrap hidden">
  <div id="localAiSettingsCard" class="card">
    <div class="preview-header-row">
      <div>
        <h2 style="margin:0;">Settings &rarr; Local AI (Zero API Keys &mdash; Hybrid Local-First)</h2>
        <div class="take-meta" style="margin:4px 0 0;">
          Run scripts via <strong>Ollama</strong> or <strong>LM Studio</strong> and generate images/video via <strong>ComfyUI</strong> locally at zero API cost, or combine with Cloud API keys below. CutForge never silently falls back to mock.
        </div>
      </div>
      <button id="localAiRefreshBtn" type="button">Refresh Local AI</button>
    </div>
    <div class="controls-grid" style="margin-top:10px;">
      <div class="field">
        <label for="localAiRoutingSelect">AI Routing Preference</label>
        <select id="localAiRoutingSelect">
          <option value="local_first">Hybrid: Local-First, Cloud Optional (Recommended)</option>
          <option value="local_only">Local Only (Ollama / LM Studio / ComfyUI)</option>
          <option value="cloud_only">Cloud APIs Only (Gemini / Claude / OpenAI / Muse)</option>
        </select>
      </div>
    </div>
    <div id="localAiStatusBanner" class="banner info hidden" style="margin:10px 0 0;"></div>
    <div id="localAiGrid" class="bank-grid"></div>
  </div>

  <div class="card" style="margin-top:18px;">
    <div class="preview-header-row">
      <div>
        <h2 style="margin:0;">Settings &rarr; API Keys (Optional Cloud Providers)</h2>
        <div id="settingsStoreNote" class="take-meta" style="margin:4px 0 0;">
          Keys are stored strictly outside project folders and outside the repo tree. Environment variables override Settings keys. Keys never appear in project.json, build reports, or logs.
        </div>
      </div>
      <button id="settingsRefreshBtn" type="button">Refresh Status</button>
    </div>
    <div id="settingsStatusBanner" class="banner info hidden" style="margin:10px 0 0;"></div>
    <div id="settingsKeysGrid" class="bank-grid"></div>
  </div>

  <div id="tailscaleSettingsCard" class="card" style="margin-top:18px;">
    <div class="preview-header-row">
      <div>
        <h2 style="margin:0;">Settings &rarr; Tailscale Access</h2>
        <div class="take-meta" style="margin:4px 0 0;">
          Opt-in private remote access over your Tailscale network (OFF by default; never binds 0.0.0.0 or LAN). Transport is protected by Tailscale WireGuard encryption plus a per-install remote-access token.
        </div>
      </div>
      <button id="tsRefreshBtn" type="button">Refresh</button>
    </div>
    <div id="tsLocalOnlyNotice" class="banner warn hidden" style="margin:10px 0 0;">
      Remote-access settings can only be viewed or changed from localhost (127.0.0.1).
    </div>
    <div id="tsControlsWrap">
      <div style="margin-top:12px;">
        <label class="toggle-inline">
          <input id="tsEnableCheck" type="checkbox">
          <strong>Allow access from my Tailscale network</strong>
        </label>
      </div>
      <div id="tsStatusBanner" class="banner info" style="margin:10px 0 0;">Loading Tailscale status...</div>
      <div id="tsUrlRow" class="bank-preview-strip hidden" style="margin-top:10px;justify-content:space-between;">
        <div>Remote Studio URL: <code id="tsLiveUrl"></code></div>
        <button id="tsCopyUrlBtn" type="button">Copy URL</button>
      </div>
      <div id="tsTokenOnceBox" class="confirm-box hidden" style="margin-top:10px;">
        <div><strong>Remote-Access Token (shown once — save or share now)</strong></div>
        <div style="margin:8px 0;word-break:break-all;"><code id="tsOneTimeToken"></code></div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button id="tsCopyTokenBtn" class="primary" type="button">Copy Token</button>
          <span class="take-meta">Stored hashed at rest — CutForge cannot display this token again after you leave this screen.</span>
        </div>
      </div>
      <div class="studio-actions" style="margin-top:12px;">
        <button id="tsRegenBtn" type="button">Regenerate Token</button>
        <button id="tsRevokeBtn" class="danger" type="button">Revoke Access</button>
      </div>
    </div>
  </div>
</section>

<!-- Manage / Delete / Trash Projects Modal -->
<div id="projectsModalBackdrop" class="yt-modal-backdrop hidden">
  <div class="yt-modal bank-modal" role="dialog" aria-modal="true" aria-labelledby="projectsModalTitle">
    <div class="yt-modal-head">
      <h3 id="projectsModalTitle">Manage Projects &amp; Trash</h3>
      <button id="projectsCloseModalBtn" type="button">Close</button>
    </div>
    <div id="projectsModalStatus" class="banner info hidden" style="margin:0 0 10px;"></div>
    <div id="projectDeleteConfirmPane" class="confirm-box hidden">
      <div id="projDelSummary"></div>
      <div id="projDelRefsWarn" class="banner warn hidden" style="margin:8px 0;"></div>
      <div class="studio-field" style="margin:10px 0 6px;">
        <label for="projDelConfirmInput">Type the exact project name to confirm:</label>
        <input id="projDelConfirmInput" type="text" placeholder="Exact project name">
      </div>
      <div class="studio-actions" style="margin:6px 0 0;">
        <button id="projDelCancelBtn" type="button">Cancel</button>
        <button id="projDelCommitBtn" class="danger" type="button" disabled>Confirm</button>
      </div>
    </div>
    <h4 style="margin:10px 0 6px;">Active Projects</h4>
    <div id="projectsActiveList"></div>
    <h4 style="margin:16px 0 6px;">Trash (Soft-Deleted Projects)</h4>
    <div id="projectsTrashList"></div>
  </div>
</div>

<!-- Bank from Video Clip Modal -->
<div id="bankClipModalBackdrop" class="yt-modal-backdrop hidden">
  <div class="yt-modal bank-modal" role="dialog" aria-modal="true" aria-labelledby="bankClipModalTitle">
    <div class="yt-modal-head">
      <h3 id="bankClipModalTitle">Bank from Video Clip</h3>
      <button id="bankClipCloseBtn" type="button">Close</button>
    </div>
    <div class="banner info" style="margin:0 0 12px;">
      Bank from clip &mdash; we'll pull the face and voice reference from your clip. CutForge extracts reference assets (plate, mouth box, trimmed speech sample) and does not train or fine-tune any model.
    </div>
    <div id="bankClipError" class="banner err hidden" style="margin:0 0 10px;"></div>
    <div class="controls-grid">
      <div class="studio-field" style="margin:0;">
        <label for="clipPathInput">Local Video Clip Path</label>
        <input id="clipPathInput" type="text" placeholder="C:\path\to\character_clip.mp4">
      </div>
      <div class="studio-field" style="margin:0;display:flex;align-items:flex-end;">
        <button id="clipAnalyzeBtn" class="primary" type="button">1. Extract Face Candidates</button>
      </div>
    </div>
    <div id="clipCandidatesWrap" class="hidden" style="margin-top:12px;">
      <div class="take-meta">Pick the clearest frontal face frame, then drag on the image below to confirm the mouth box:</div>
      <div id="clipCandidatesStrip" class="bank-preview-strip" style="flex-wrap:wrap;"></div>
      <div style="margin-top:10px;position:relative;display:inline-block;max-width:100%;">
        <canvas id="clipMouthCanvas" width="480" height="270" style="max-width:100%;border:1px solid var(--border);border-radius:6px;cursor:crosshair;background:#06090e;"></canvas>
      </div>
      <div class="controls-grid" style="margin-top:10px;">
        <div class="studio-field" style="margin:0;">
          <label for="clipCharNameInput">Character Name (required)</label>
          <input id="clipCharNameInput" type="text" placeholder="e.g. Field Correspondent">
        </div>
        <div class="studio-field" style="margin:0;">
          <label for="clipCharGenderSelect">Gender</label>
          <select id="clipCharGenderSelect"><option value="female">Female</option><option value="male">Male</option></select>
        </div>
      </div>
      <div class="studio-field" style="margin-top:8px;">
        <label for="clipMouthBoxInput">Confirmed Mouth Box (x,y,w,h)</label>
        <input id="clipMouthBoxInput" type="text" placeholder="0.38,0.56,0.24,0.14">
      </div>
      <div class="studio-actions">
        <button id="clipCommitBtn" class="approve" type="button">2. Bank Character &amp; Voice Reference</button>
      </div>
    </div>
  </div>
</div>

<!-- Bank Voice from Audio Modal -->
<div id="bankAudioModalBackdrop" class="yt-modal-backdrop hidden">
  <div class="yt-modal" role="dialog" aria-modal="true" aria-labelledby="bankAudioModalTitle">
    <div class="yt-modal-head">
      <h3 id="bankAudioModalTitle">Bank Voice from Audio</h3>
      <button id="bankAudioCloseBtn" type="button">Close</button>
    </div>
    <div class="banner info" style="margin:0 0 12px;">
      Extracts a trimmed voice reference sample (duration &amp; loudness measured) and saves an INCOMPLETE voice-only pair until a face plate is added.
    </div>
    <div id="bankAudioError" class="banner err hidden" style="margin:0 0 10px;"></div>
    <div class="studio-field">
      <label for="audioPathInput">Local Audio File Path (.wav, .mp3, .m4a)</label>
      <input id="audioPathInput" type="text" placeholder="C:\path\to\voice_sample.wav">
    </div>
    <div class="controls-grid">
      <div class="studio-field" style="margin:0;">
        <label for="audioCharNameInput">Character Name (required)</label>
        <input id="audioCharNameInput" type="text" placeholder="e.g. Radio Narrator">
      </div>
      <div class="studio-field" style="margin:0;">
        <label for="audioCharGenderSelect">Gender</label>
        <select id="audioCharGenderSelect"><option value="male">Male</option><option value="female">Female</option></select>
      </div>
    </div>
    <div class="studio-actions">
      <button id="audioCommitBtn" class="approve" type="button">Bank Voice Reference</button>
    </div>
  </div>
</div>

<div id="bankCharModalBackdrop" class="yt-modal-backdrop hidden">
  <div class="yt-modal bank-modal" role="dialog" aria-modal="true" aria-labelledby="bankCharModalTitle">
    <div class="yt-modal-head">
      <h3 id="bankCharModalTitle">Add Avatar/Character</h3>
      <button id="bankCloseModalBtn" type="button">Close</button>
    </div>

    <div id="bankModalError" class="banner err hidden" style="margin:0 0 12px;"></div>

    <div class="controls-grid">
      <div class="studio-field" style="margin:0;">
        <label for="bcNameInput">Character Name (required)</label>
        <input id="bcNameInput" type="text" placeholder="e.g. Russian Presenter — Strong Accent">
      </div>
      <div class="studio-field" style="margin:0;">
        <label for="bcGenderSelect">Gender</label>
        <select id="bcGenderSelect">
          <option value="female">Female</option>
          <option value="male">Male</option>
        </select>
      </div>
    </div>

    <div class="studio-field" style="margin-top:10px;">
      <label for="bcRoleNotesInput">Role / Lane Notes &amp; Signature Traits (e.g. accent rules)</label>
      <textarea id="bcRoleNotesInput" style="min-height:70px;" placeholder="Where this character is used, wardrobe anchors, signature traits (e.g. accent that must never drift)..."></textarea>
    </div>

    <div class="controls-grid">
      <div class="studio-field" style="margin:0;">
        <label>Lanes</label>
        <div class="lane-checks">
          <label class="toggle-inline"><input type="checkbox" class="bc-lane" value="training" checked> training</label>
          <label class="toggle-inline"><input type="checkbox" class="bc-lane" value="reel" checked> reel</label>
          <label class="toggle-inline"><input type="checkbox" class="bc-lane" value="short"> short</label>
          <label class="toggle-inline"><input type="checkbox" class="bc-lane" value="behind-the-mask"> behind-the-mask</label>
        </div>
        <label class="toggle-inline" style="margin-top:4px;">
          <input id="bcCanonCheck" type="checkbox"> Show canon (required for behind-the-mask)
        </label>
      </div>
      <div class="studio-field" style="margin:0;">
        <label for="bcAccentInput">Accent (optional)</label>
        <input id="bcAccentInput" type="text" placeholder="e.g. American English, Russian (strong)">
      </div>
    </div>

    <div class="controls-grid" style="margin-top:10px;">
      <div class="studio-field" style="margin:0;">
        <label for="bcMouthBoxInput">Mouth Box (relative x,y,w,h for speaking shots)</label>
        <input id="bcMouthBoxInput" type="text" placeholder="e.g. 0.40,0.58,0.20,0.10">
      </div>
      <div class="studio-field" style="margin:0;display:flex;align-items:flex-end;">
        <label class="toggle-inline" style="margin-bottom:8px;">
          <input id="bcMaskFrozenCheck" type="checkbox"> Mask frozen (printed mask — exempt from speaking mouth motion)
        </label>
      </div>
    </div>

    <hr style="border:0;border-top:1px solid var(--border);margin:14px 0;">

    <div class="studio-field">
      <label for="bcVoiceModeSelect">Voice (locked pair rule — never guessed)</label>
      <select id="bcVoiceModeSelect">
        <option value="to_confirm">Leave as TO CONFIRM (saves INCOMPLETE)</option>
        <option value="catalog">Pick from known voice catalog</option>
        <option value="manual">Enter voice ID manually (stored UNVERIFIED until checked/confirmed)</option>
      </select>
    </div>

    <div id="bcVoiceCatalogRow" class="studio-field hidden">
      <label for="bcVoiceCatalogSelect">Known Voice Catalog</label>
      <select id="bcVoiceCatalogSelect"></select>
    </div>

    <div id="bcVoiceManualRow" class="studio-field hidden">
      <label for="bcVoiceManualInput">Manual Voice ID (saved as UNVERIFIED — cannot mark COMPLETE until verified)</label>
      <input id="bcVoiceManualInput" type="text" placeholder="e.g. avocado_v2:custom_voice_id">
    </div>

    <hr style="border:0;border-top:1px solid var(--border);margin:14px 0;">

    <div class="studio-field">
      <label for="bcAvatarModeSelect">Avatar Source</label>
      <select id="bcAvatarModeSelect">
        <option value="to_cast">Leave as TO CAST (saves INCOMPLETE)</option>
        <option value="webcam">Record from webcam (built-in Capture engine)</option>
        <option value="upload">Upload an image from disk</option>
      </select>
    </div>

    <div id="bcAvatarUploadRow" class="studio-field hidden">
      <label for="bcAvatarFileInput">Choose Avatar Image (PNG / JPG / WebP)</label>
      <input id="bcAvatarFileInput" type="file" accept="image/*">
    </div>

    <div id="bcAvatarWebcamRow" class="bank-webcam-box hidden">
      <div class="banner info" style="margin:0 0 10px;font-size:12px;">
        Your browser will ask for camera and microphone permission for live preview. All recorded footage stays 100% local in your character bank assets — no project needs to be open.
      </div>
      <div class="bank-stage">
        <video id="bcWebcamLive" autoplay muted playsinline class="hidden"></video>
        <div id="bcWebcamPlaceholder" class="stage-placeholder">Click <strong>Enable Viewfinder</strong> to preview camera &amp; mic before recording.</div>
        <div id="bcRecHud" class="rec-hud hidden"><span class="rec-dot"></span><span>REC LIVE</span><span id="bcRecTimer">00:00</span></div>
        <div id="bcCountdownOverlay" class="countdown-overlay hidden">3</div>
      </div>
      <div class="meter-row" style="margin-bottom:10px;">
        <span>Mic Level</span>
        <div class="meter-track"><div id="bcMicMeterFill" class="meter-fill"></div></div>
        <button id="bcPreviewBtn" type="button">Enable Viewfinder</button>
      </div>
      <div class="studio-actions" style="margin:0 0 10px;align-items:center;">
        <button id="bcRecordBtn" class="primary" type="button">RECORD</button>
        <button id="bcRetakeBtn" type="button" class="hidden">Retake</button>
        <label class="toggle-inline"><input id="bcTestSourceCheck" type="checkbox"> Synthetic test source</label>
      </div>

      <div id="bcTakeScrubBox" class="hidden" style="margin-top:10px;border-top:1px solid var(--border);padding-top:10px;">
        <div class="take-meta" id="bcTakeScrubMeta">Scrub the take and pick a frame or use the take itself:</div>
        <video id="bcTakePlayer" controls preload="metadata" style="width:100%;max-height:240px;background:#000;border-radius:6px;display:block;margin-bottom:8px;"></video>
        <div class="studio-actions" style="margin:0;">
          <button id="bcGrabFrameBtn" class="approve" type="button">Use Current Frame as Avatar</button>
          <button id="bcUseTakeBtn" type="button">Use Take Video as Avatar</button>
        </div>
      </div>
    </div>

    <div id="bcSelectedAvatarBox" class="bank-preview-strip hidden">
      <img id="bcSelectedAvatarImg" alt="Selected avatar" class="hidden">
      <video id="bcSelectedAvatarVid" muted loop playsinline class="hidden"></video>
      <div class="take-meta" id="bcSelectedAvatarLabel" style="margin:0;"></div>
    </div>

    <div class="studio-actions" style="justify-content:flex-end;margin-top:16px;">
      <button id="bcCancelBtn" type="button">Cancel</button>
      <button id="bcSaveBtn" class="approve" type="button">Save Character Pair</button>
    </div>
  </div>
</div>

<div id="ytModalBackdrop" class="yt-modal-backdrop hidden">
  <div class="yt-modal" role="dialog" aria-modal="true" aria-labelledby="ytModalTitle">
    <div class="yt-modal-head">
      <h3 id="ytModalTitle">Upload to YouTube</h3>
      <button id="ytCloseModalBtn" type="button">Close</button>
    </div>

    <div id="ytErrorBox" class="banner err hidden" style="margin:0 0 12px;"></div>

    <!-- State A: Not Connected -->
    <div id="ytConnectPane" class="hidden">
      <div class="banner info" style="margin:0 0 12px;">
        Connect your own YouTube channel using your Google Cloud OAuth client credentials.
        OAuth tokens are stored strictly locally in your user app-data folder — never in your project folder or build reports.
      </div>
      <div class="studio-field">
        <label for="ytClientId">Google Cloud OAuth Client ID</label>
        <input id="ytClientId" type="text" placeholder="xxxx.apps.googleusercontent.com">
      </div>
      <div class="studio-field">
        <label for="ytClientSecret">Google Cloud OAuth Client Secret</label>
        <input id="ytClientSecret" type="text" placeholder="GOCSPX-...">
      </div>
      <div class="studio-actions">
        <button id="ytSaveClientBtn" type="button">Save OAuth Client</button>
        <button id="ytConnectBtn" class="primary" type="button">Connect YouTube</button>
      </div>
    </div>

    <!-- State B: Connected Pre-Upload Form -->
    <div id="ytFormPane" class="hidden">
      <div class="preview-header-row" style="margin-bottom:10px;">
        <div class="take-meta" style="margin:0;">Connected channel: <strong id="ytChannelName"></strong></div>
        <button id="ytDisconnectBtn" type="button">Disconnect</button>
      </div>
      <div id="ytFileNote" class="banner info" style="margin:0 0 12px;"></div>
      <div class="studio-field">
        <label for="ytTitleInput">Title</label>
        <input id="ytTitleInput" type="text">
      </div>
      <div class="studio-field">
        <label for="ytDescInput">Description</label>
        <textarea id="ytDescInput"></textarea>
      </div>
      <div class="studio-field">
        <label for="ytTagsInput">Tags (comma-separated)</label>
        <input id="ytTagsInput" type="text" placeholder="cutforge, video, briefing">
      </div>
      <div class="controls-grid">
        <div class="field">
          <label for="ytPlaylistSelect">Playlist (optional)</label>
          <select id="ytPlaylistSelect"><option value="">(None)</option></select>
        </div>
        <div class="field">
          <label for="ytVisibilitySelect">Visibility (defaults to Unlisted)</label>
          <select id="ytVisibilitySelect">
            <option value="unlisted" selected>Unlisted (default)</option>
            <option value="private">Private</option>
            <option value="public">Public</option>
          </select>
        </div>
      </div>
      <div id="ytCaptionsRow" class="studio-field hidden">
        <label class="toggle-inline">
          <input id="ytAttachCaptions" type="checkbox" checked>
          Attach English captions track (<span id="ytSrtName"></span>)
        </label>
      </div>
      <div class="studio-actions">
        <button id="ytReviewBtn" class="primary" type="button">Upload</button>
      </div>
    </div>

    <!-- State C: Confirmation Gate -->
    <div id="ytConfirmPane" class="hidden">
      <div class="confirm-box">
        <div><strong>Confirm YouTube Upload</strong></div>
        <div style="margin-top:8px;">Title: <strong id="ytConfTitle"></strong></div>
        <div>Channel: <strong id="ytConfChannel"></strong></div>
        <div>Visibility: <strong id="ytConfVisibility"></strong></div>
        <div>File: <strong id="ytConfFile"></strong></div>
        <div>Captions: <strong id="ytConfCaptions"></strong></div>
      </div>
      <div class="studio-actions">
        <button id="ytConfirmBackBtn" type="button">Back</button>
        <button id="ytConfirmGoBtn" class="approve" type="button">Confirm &amp; Upload</button>
      </div>
    </div>

    <!-- State D: Resumable Progress & Result -->
    <div id="ytProgressPane" class="hidden">
      <div id="ytProgressLabel" class="take-meta">Uploading...</div>
      <div class="progress-track"><div id="ytProgressFill" class="progress-fill"></div></div>
      <div id="ytSuccessBox" class="banner info hidden" style="margin:12px 0 0;"></div>
      <div class="studio-actions">
        <button id="ytCancelUploadBtn" class="danger" type="button">Cancel Upload</button>
        <button id="ytReconnectBtn" class="primary hidden" type="button">Reconnect YouTube</button>
      </div>
    </div>
  </div>
</div>

<script src="/static/ui-utils.js"></script>
<script>
const state = {
  app: null,
  devices: null,
  previewStream: null,
  audioCtx: null,
  meterRaf: null,
  timerInterval: null,
  recStartedMs: 0,
  countingDown: false,
};

function showError(msg) {
  const el = document.getElementById("errorBanner");
  if (!msg) { el.classList.add("hidden"); el.textContent = ""; return; }
  el.textContent = msg;
  el.classList.remove("hidden");
}

async function api(path, opts = {}) {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await resp.json().catch(() => ({ error: "Invalid server response" }));
  if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

function formatTimer(sec) {
  const s = Math.max(0, Math.floor(sec));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function stopLocalPreview() {
  if (state.meterRaf) { cancelAnimationFrame(state.meterRaf); state.meterRaf = null; }
  if (state.audioCtx) { state.audioCtx.close().catch(() => {}); state.audioCtx = null; }
  if (state.previewStream) {
    state.previewStream.getTracks().forEach(t => t.stop());
    state.previewStream = null;
  }
  document.getElementById("previewVideo").srcObject = null;
  document.getElementById("previewVideo").classList.add("hidden");
  document.getElementById("previewPlaceholder").classList.remove("hidden");
  document.getElementById("micMeterFill").style.width = "0%";
}

async function startLocalPreview() {
  showError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("This browser does not expose getUserMedia live preview. You can still record via the Capture engine.");
    return;
  }
  stopLocalPreview();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    state.previewStream = stream;
    const video = document.getElementById("previewVideo");
    video.srcObject = stream;
    video.classList.remove("hidden");
    document.getElementById("previewPlaceholder").classList.add("hidden");
    document.getElementById("permissionNotice").classList.add("hidden");

    // Web Audio API mic level meter
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC && stream.getAudioTracks().length > 0) {
      state.audioCtx = new AC();
      const src = state.audioCtx.createMediaStreamSource(stream);
      const analyser = state.audioCtx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const buf = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        if (!state.audioCtx) return;
        analyser.getByteTimeDomainData(buf);
        let peak = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = Math.abs(buf[i] - 128) / 128;
          if (v > peak) peak = v;
        }
        document.getElementById("micMeterFill").style.width = `${Math.min(100, Math.round(peak * 180))}%`;
        state.meterRaf = requestAnimationFrame(tick);
      };
      tick();
    }
  } catch (err) {
    showError(`Camera/microphone permission denied or unavailable: ${err.message || err}. Allow browser access or enable "Synthetic test source".`);
  }
}

function renderState() {
  const s = state.app;
  if (!s) return;
  const noProj = document.getElementById("noProjectBanner");
  const recBtn = document.getElementById("recordBtn");
  const recHud = document.getElementById("recHud");

  if (!s.project_open) {
    noProj.textContent = s.no_project_message || "No project open.";
    noProj.classList.remove("hidden");
  } else {
    noProj.classList.add("hidden");
    document.getElementById("projectPathInput").value = s.project_path || "";
  }

  if (s.last_error) showError(s.last_error);

  if (s.recording) {
    recBtn.disabled = false;
    recBtn.textContent = "STOP RECORDING";
    recBtn.classList.add("recording");
    recHud.classList.remove("hidden");
    if (!state.timerInterval) {
      state.recStartedMs = Date.now() - ((s.active_take?.elapsed_seconds || 0) * 1000);
      state.timerInterval = setInterval(() => {
        document.getElementById("recTimer").textContent = formatTimer((Date.now() - state.recStartedMs) / 1000);
      }, 200);
    }
  } else {
    recBtn.classList.remove("recording");
    recBtn.textContent = "RECORD";
    recBtn.disabled = !s.project_open || state.countingDown;
    recHud.classList.add("hidden");
    if (state.timerInterval) { clearInterval(state.timerInterval); state.timerInterval = null; }
  }

  renderTakes(s.takes || []);
}

function renderTakes(takes) {
  const list = document.getElementById("takeList");
  const empty = document.getElementById("takesEmpty");
  list.innerHTML = "";
  if (!takes.length) {
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.add("hidden");
  for (const t of takes) {
    const item = document.createElement("div");
    item.className = `take-item ${t.state === "superseded" ? "superseded" : ""}`;
    const resStr = t.width && t.height ? `${t.width}x${t.height}` : "n/a";
    const durStr = typeof t.duration === "number" ? `${t.duration.toFixed(1)}s` : "n/a";
    const supNote = t.superseded_by ? ` (replaced by ${t.superseded_by})` : "";
    item.innerHTML = `
      <img class="take-thumb" src="/api/takes/${encodeURIComponent(t.id)}/thumb?v=${encodeURIComponent(t.captured_at_utc || "")}" alt="${t.id}">
      <div>
        <div><strong>${t.id}</strong><span class="badge ${t.state}">${t.state}${supNote}</span></div>
        <div class="take-meta">${t.relative_path} &bull; ${durStr} &bull; ${resStr}</div>
        <div class="take-actions">
          <button type="button" data-act="keep" data-id="${t.id}">Keep</button>
          <button type="button" data-act="retake" data-id="${t.id}">Retake</button>
          <button type="button" data-act="addseg" data-id="${t.id}">Add to Project</button>
          <button type="button" data-act="tostudio" data-id="${t.id}" data-path="${t.relative_path}">Use in Prompt Studio</button>
          <button type="button" class="danger" data-act="delete" data-id="${t.id}">Delete</button>
        </div>
      </div>
    `;
    list.appendChild(item);
  }
}

async function runCountdown(seconds) {
  if (seconds <= 0) return;
  state.countingDown = true;
  renderState();
  const ov = document.getElementById("countdownOverlay");
  ov.classList.remove("hidden");
  for (let n = seconds; n >= 1; n--) {
    ov.textContent = String(n);
    await new Promise(r => setTimeout(r, 1000));
  }
  ov.classList.add("hidden");
  state.countingDown = false;
}

function currentCapturePayload() {
  const resOpt = document.getElementById("resolutionSelect").selectedOptions[0];
  return {
    camera: document.getElementById("cameraSelect").value || null,
    mic: document.getElementById("micSelect").value || null,
    width: resOpt ? Number(resOpt.dataset.w) : 1920,
    height: resOpt ? Number(resOpt.dataset.h) : 1080,
    fps: resOpt ? Number(resOpt.dataset.fps) : 30,
    test_source: document.getElementById("testSourceCheck").checked,
  };
}

async function beginRecord(retakeOf = null) {
  showError("");
  const payload = currentCapturePayload();
  const cd = Number(document.getElementById("countdownSelect").value || 0);
  await runCountdown(cd);
  // Release browser webcam hold right before ffmpeg claims physical DirectShow/V4L2 device
  const hadPreview = Boolean(state.previewStream);
  if (!payload.test_source && hadPreview) stopLocalPreview();
  try {
    const endpoint = retakeOf ? `/api/takes/${encodeURIComponent(retakeOf)}/retake` : "/api/capture/start";
    const res = await api(endpoint, { method: "POST", body: JSON.stringify(payload) });
    state.app = res.state;
    renderState();
  } catch (err) {
    showError(err.message);
    state.app = await api("/api/state");
    renderState();
  }
}

async function endRecord() {
  showError("");
  try {
    const res = await api("/api/capture/stop", { method: "POST", body: "{}" });
    state.app = res.state;
    renderState();
  } catch (err) {
    showError(err.message);
    state.app = await api("/api/state");
    renderState();
  }
}

async function loadDevices() {
  const devs = await api("/api/devices");
  state.devices = devs;
  const camSel = document.getElementById("cameraSelect");
  const micSel = document.getElementById("micSelect");
  const resSel = document.getElementById("resolutionSelect");

  camSel.innerHTML = devs.cameras.length
    ? devs.cameras.map(c => `<option value="${c.index}">${c.index}. ${c.name}</option>`).join("")
    : `<option value="">(No camera detected)</option>`;
  micSel.innerHTML = devs.microphones.length
    ? devs.microphones.map(m => `<option value="${m.index}">${m.index}. ${m.name}</option>`).join("")
    : `<option value="">(No microphone detected)</option>`;
  resSel.innerHTML = devs.resolutions
    .map(r => `<option data-w="${r.width}" data-h="${r.height}" data-fps="${r.fps}">${r.label}</option>`)
    .join("");
}

async function loadProjects() {
  const data = await api("/api/projects");
  const sel = document.getElementById("projectSelect");
  sel.innerHTML = `<option value="">-- Choose project --</option>` +
    data.projects.map(p => `<option value="${p.path}">${p.title} (${p.rel})</option>`).join("");
}

async function init() {
  await Promise.all([loadProjects(), loadDevices(), loadStudioConfig()]);
  state.app = await api("/api/state");
  renderState();
  syncStudioWebcams();
}

const studioState = { draftDir: null, approved: false, config: null };

function switchTab(name) {
  const cap = document.getElementById("captureView");
  const stu = document.getElementById("studioView");
  const prv = document.getElementById("previewView");
  const bnk = document.getElementById("bankView");
  const setv = document.getElementById("settingsView");
  document.getElementById("tabCaptureBtn").classList.toggle("active", name === "capture");
  document.getElementById("tabStudioBtn").classList.toggle("active", name === "studio");
  document.getElementById("tabPreviewBtn").classList.toggle("active", name === "preview");
  document.getElementById("tabBankBtn").classList.toggle("active", name === "bank");
  document.getElementById("tabSettingsBtn").classList.toggle("active", name === "settings");
  cap.classList.toggle("hidden", name !== "capture");
  stu.classList.toggle("hidden", name !== "studio");
  prv.classList.toggle("hidden", name !== "preview");
  bnk.classList.toggle("hidden", name !== "bank");
  setv.classList.toggle("hidden", name !== "settings");
  if (name === "studio") { syncStudioWebcams(); loadStudioConfig(); }
  if (name === "preview") loadPreviewOutputs();
  if (name === "bank") loadBankView();
  if (name === "settings") { loadLocalAiSettings(); loadSettingsKeys(); loadTailscaleSettings(); }
}

function setStudioStatus(msg, isErr) {
  const el = document.getElementById("studioStatus");
  if (!msg) { el.classList.add("hidden"); return; }
  el.textContent = msg;
  el.className = "banner " + (isErr ? "err" : "info");
}

function syncStudioWebcams() {
  const sel = document.getElementById("studioWebcam");
  if (!sel) return;
  const prev = sel.value;
  const takes = (state.app && state.app.takes) ? state.app.takes.filter(t => t.state === "kept") : [];
  const projDir = (state.app && state.app.project_path) ? state.app.project_path.replace(/[\\/][^\\/]+$/, "") : "";
  sel.innerHTML = '<option value="">None (prompt visuals only)</option>' + takes.map(t => {
    const full = projDir ? (projDir + "/" + t.relative_path) : t.relative_path;
    return `<option value="${full}">${t.id} (${(t.duration || 0).toFixed(1)}s) — ${t.relative_path}</option>`;
  }).join("");
  if (prev) sel.value = prev;
}

function updateStudioProviderBadge() {
  const sel = document.getElementById("studioProvider");
  const badge = document.getElementById("studioProviderBadge");
  const truth = document.getElementById("studioTruthHeader");
  if (!sel || !badge) return;
  const val = sel.value;
  if (val === "mock") {
    badge.textContent = "EXPLICIT MOCK";
    badge.className = "badge incomplete";
    if (truth) truth.textContent = "Generating with: Mock · cutforge-mock-v2 — explicit offline mock";
    return;
  }
  if (val === "ollama" || val === "lmstudio") {
    const loc = studioState.config && studioState.config.local_ai && studioState.config.local_ai.backends && studioState.config.local_ai.backends[val];
    const lbl = val === "ollama" ? "Ollama" : "LM Studio";
    if (loc && loc.ready) {
      const m = loc.selected_model || "auto";
      badge.textContent = `LOCAL READY (${m})`;
      badge.className = "badge complete";
      if (truth) truth.textContent = `Generating with: ${lbl} · ${m} — local`;
    } else if (loc && loc.reachable) {
      badge.textContent = "LOCAL RUNNING — pull/load a model";
      badge.className = "badge incomplete";
      if (truth) truth.textContent = `${lbl} is running locally, but no model is loaded.`;
    } else {
      badge.textContent = "LOCAL OFFLINE — start in Settings -> Local AI";
      badge.className = "badge incomplete";
      if (truth) truth.textContent = `${lbl} is offline. Start it locally or pick another provider.`;
    }
    return;
  }
  const list = (studioState.config && studioState.config.provider_statuses) || [];
  const found = list.find(x => x.provider === val);
  if (found && found.configured) {
    badge.textContent = `CONFIGURED (${found.source})`;
    badge.className = "badge complete";
    if (truth) {
      if (val === "amd-cloud") {
        truth.textContent = `Generating with: AMD Cloud · ${found.model || "(unset)"} — your AMD Developer Cloud instance`;
      } else if (val === "google-cloud") {
        truth.textContent = `Generating with: Google Cloud · ${found.model || "(unset)"} — Vertex AI, project ${found.project_id || "(unset)"}`;
      } else {
        truth.textContent = `Generating with: ${found.label}`;
      }
    }
  } else {
    const miss = (found && found.missing_fields && found.missing_fields.length)
      ? `missing ${found.missing_fields.join(", ")}`
      : "set key in Settings";
    badge.textContent = `NOT CONFIGURED — ${miss}`;
    badge.className = "badge incomplete";
    if (truth) truth.textContent = `${(found && found.label) || val} is not configured (${miss}) — configure in Settings -> API Keys.`;
  }
}

async function loadStudioConfig() {
  try {
    const cfg = await api("/api/studio/config");
    studioState.config = cfg;
    const pSel = document.getElementById("studioProvider");
    if (pSel && !pSel.dataset.userPicked) {
      pSel.value = cfg.default_provider || "gemini";
    }
    const vgSel = document.getElementById("studioVisualGen");
    if (vgSel && !vgSel.dataset.userPicked && cfg.default_visual_gen) {
      vgSel.value = cfg.default_visual_gen;
    }
    updateStudioProviderBadge();
    const vSel = document.getElementById("studioVoice");
    vSel.innerHTML = '<option value="default">Default Workstation Voice</option>' +
      (cfg.local_voices || []).map(v => `<option value="${v}">${v}</option>`).join("");
  } catch (_) {}
}

document.getElementById("tabCaptureBtn").addEventListener("click", () => switchTab("capture"));
document.getElementById("tabStudioBtn").addEventListener("click", () => switchTab("studio"));
document.getElementById("tabPreviewBtn").addEventListener("click", () => switchTab("preview"));
document.getElementById("tabBankBtn").addEventListener("click", () => switchTab("bank"));
document.getElementById("tabSettingsBtn").addEventListener("click", () => switchTab("settings"));
document.getElementById("studioProvider").addEventListener("change", () => {
  document.getElementById("studioProvider").dataset.userPicked = "1";
  updateStudioProviderBadge();
});
document.getElementById("studioVisualGen").addEventListener("change", () => {
  document.getElementById("studioVisualGen").dataset.userPicked = "1";
});
document.getElementById("studioMinutes").addEventListener("input", (e) => {
  document.getElementById("studioMinutesLabel").textContent = e.target.value;
});
document.querySelectorAll(".preset-row button[data-mins]").forEach(b => {
  b.addEventListener("click", () => {
    document.getElementById("studioMinutes").value = b.dataset.mins;
    document.getElementById("studioMinutesLabel").textContent = b.dataset.mins;
  });
});

document.getElementById("studioGenBtn").addEventListener("click", async () => {
  setStudioStatus("Generating draft script...", false);
  studioState.draftDir = null;
  studioState.approved = false;
  document.getElementById("studioApproveBtn").disabled = true;
  document.getElementById("studioBuildBtn").disabled = true;
  try {
    const wc = document.getElementById("studioWebcam").value;
    const res = await api("/api/studio/generate", {
      method: "POST",
      body: JSON.stringify({
        title: document.getElementById("studioTitle").value.trim(),
        prompt: document.getElementById("studioPrompt").value.trim(),
        target_minutes: Number(document.getElementById("studioMinutes").value),
        provider: document.getElementById("studioProvider").value,
        visual_gen: document.getElementById("studioVisualGen").value,
        webcam_clips: wc ? [wc] : [],
        voice_name: document.getElementById("studioVoice").value,
      }),
    });
    studioState.draftDir = res.draft_dir;
    const provTag = res.is_mock ? ` [MOCK: ${res.provider}/${res.model}]` : ` [${res.provider}/${res.model}]`;
    document.getElementById("studioMeta").textContent =
      `${res.chapter_count} chapter(s), ${res.segment_count} segment(s) (${res.webcam_segment_count} webcam beat(s)), ` +
      `${res.total_words} words (~${res.estimated_minutes} min)${provTag} — awaiting approval.`;
    document.getElementById("studioPreview").textContent = res.script_md;
    document.getElementById("studioApproveBtn").disabled = false;
    setStudioStatus(`Draft created at ${res.draft_dir}. Review script, then click Approve Draft.`, false);
  } catch (err) {
    setStudioStatus(err.message, true);
  }
});

document.getElementById("studioApproveBtn").addEventListener("click", async () => {
  if (!studioState.draftDir) return;
  try {
    await api("/api/studio/approve", { method: "POST", body: JSON.stringify({ draft_dir: studioState.draftDir }) });
    studioState.approved = true;
    document.getElementById("studioBuildBtn").disabled = false;
    setStudioStatus("Draft approved! Click Compile & Build Video to render.", false);
  } catch (err) {
    setStudioStatus(err.message, true);
  }
});

document.getElementById("studioBuildBtn").addEventListener("click", async () => {
  if (!studioState.draftDir || !studioState.approved) return;
  setStudioStatus("Compiling and building video (narration + segments + master MP4)...", false);
  try {
    const job = await api("/api/studio/build", { method: "POST", body: JSON.stringify({ draft_dir: studioState.draftDir }) });
    const poll = setInterval(async () => {
      try {
        const st = await api(`/api/studio/jobs/${encodeURIComponent(job.job_id)}`);
        if (st.state === "done") {
          clearInterval(poll);
          setStudioStatus(`Build complete! Master: ${st.master_path} (${st.master_duration_seconds}s) | Chapters: ${st.chapters_txt_path || "n/a"}`, false);
        } else if (st.state === "error") {
          clearInterval(poll);
          setStudioStatus(`Build failed: ${st.error}`, true);
        } else {
          setStudioStatus(`Build in progress (${st.phase})...`, false);
        }
      } catch (e) {
        clearInterval(poll);
        setStudioStatus(e.message, true);
      }
    }, 1500);
  } catch (err) {
    setStudioStatus(err.message, true);
  }
});

document.getElementById("previewBtn").addEventListener("click", startLocalPreview);
document.getElementById("refreshDevicesBtn").addEventListener("click", loadDevices);
document.getElementById("openProjectBtn").addEventListener("click", async () => {
  showError("");
  const chosen = document.getElementById("projectPathInput").value.trim() || document.getElementById("projectSelect").value;
  try {
    state.app = await api("/api/project", { method: "POST", body: JSON.stringify({ path: chosen || null }) });
    renderState();
  } catch (err) {
    showError(err.message);
  }
});
document.getElementById("projectSelect").addEventListener("change", (e) => {
  if (e.target.value) document.getElementById("projectPathInput").value = e.target.value;
});
document.getElementById("recordBtn").addEventListener("click", () => {
  if (state.app && state.app.recording) endRecord();
  else beginRecord(null);
});
document.getElementById("takeList").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-act]");
  if (!btn) return;
  const act = btn.dataset.act;
  const tid = btn.dataset.id;
  showError("");
  try {
    if (act === "keep") {
      await api(`/api/takes/${encodeURIComponent(tid)}/keep`, { method: "POST", body: "{}" });
      state.app = await api("/api/state");
      renderState();
    } else if (act === "retake") {
      await beginRecord(tid);
    } else if (act === "delete") {
      if (!window.confirm(`Permanently delete ${tid} and its video file?`)) return;
      await api(`/api/takes/${encodeURIComponent(tid)}/delete`, { method: "POST", body: JSON.stringify({ confirmed: true }) });
      state.app = await api("/api/state");
      renderState();
    } else if (act === "addseg") {
      const res = await api(`/api/takes/${encodeURIComponent(tid)}/add-segment`, { method: "POST", body: "{}" });
      showError("");
      alert(`Added segment '${res.segment.id}' (${res.segment.visual.source}) to project.`);
    } else if (act === "tostudio") {
      switchTab("studio");
      const sel = document.getElementById("studioWebcam");
      const projDir = (state.app && state.app.project_path) ? state.app.project_path.replace(/[\\/][^\\/]+$/, "") : "";
      const rel = btn.dataset.path;
      const targetVal = projDir && !rel.includes(":") ? (projDir + "/" + rel) : rel;
      sel.value = targetVal;
      document.getElementById("studioMinutes").value = "15";
      document.getElementById("studioMinutesLabel").textContent = "15";
    }
  } catch (err) {
    showError(err.message);
  }
});

// --- Preview Player, Export Dropdown & YouTube Upload (v2.5) ---
const previewState = { data: null, confirmToken: null, activeJobId: null, pollTimer: null };

// fmtBytes is loaded from shared /static/ui-utils.js

function playInPreview(previewUrl, label) {
  const video = document.getElementById("previewPlayer");
  const empty = document.getElementById("previewPlayerEmpty");
  const errBox = document.getElementById("previewPlayerError");
  const nowEl = document.getElementById("previewNowPlaying");
  errBox.classList.add("hidden");
  empty.classList.add("hidden");
  nowEl.textContent = `Playing: ${label}`;
  video.classList.remove("hidden");
  video.onerror = () => {
    video.classList.add("hidden");
    errBox.textContent = `File not found or unreadable: ${label}`;
    errBox.classList.remove("hidden");
  };
  video.src = previewUrl;
  video.load();
}

async function loadPreviewOutputs() {
  const outList = document.getElementById("previewOutputsList");
  const segList = document.getElementById("previewSegmentsList");
  const expBtn = document.getElementById("exportDropdownBtn");
  const dlWeb = document.getElementById("exportDownloadWebBtn");
  const dlMaster = document.getElementById("exportDownloadMasterBtn");
  const upYt = document.getElementById("exportUploadYouTubeBtn");

  try {
    const data = await api("/api/preview/outputs");
    previewState.data = data;

    expBtn.disabled = !data.export_enabled;
    expBtn.title = data.export_enabled ? "Download or upload build outputs" : (data.export_disabled_reason || "No build outputs available.");
    dlWeb.disabled = !(data.outputs.web && data.outputs.web.exists);
    dlMaster.disabled = !(data.outputs.master && data.outputs.master.exists);
    upYt.disabled = !data.export_enabled;

    if (!data.project_open) {
      outList.innerHTML = '<div class="stage-placeholder">Open a CutForge project in the top bar to inspect outputs.</div>';
      segList.innerHTML = "";
      return;
    }

    const rows = [];
    for (const item of [data.outputs.web, data.outputs.master]) {
      if (!item) continue;
      if (item.exists) {
        rows.push(`<div class="output-row"><div><strong>${item.label}</strong><div class="meta">${item.filename} &bull; ${fmtBytes(item.size_bytes)}</div></div><button type="button" data-preview-url="${item.preview_url}" data-preview-label="${item.filename}">Preview</button></div>`);
      } else {
        rows.push(`<div class="output-row"><div><strong>${item.label}</strong><div class="meta">${item.filename} (not built yet)</div></div><button type="button" disabled>Preview</button></div>`);
      }
    }
    if (data.outputs.srt && data.outputs.srt.exists) {
      rows.push(`<div class="output-row"><div><strong>${data.outputs.srt.label}</strong><div class="meta">${data.outputs.srt.filename} &bull; ${fmtBytes(data.outputs.srt.size_bytes)}</div></div><span class="badge kept">Ready</span></div>`);
    }
    outList.innerHTML = rows.join("");

    if (!data.segments || data.segments.length === 0) {
      segList.innerHTML = '<div class="stage-placeholder">No rendered segment cache files found yet.</div>';
    } else {
      segList.innerHTML = data.segments.map(s =>
        `<div class="output-row"><div><strong>${s.label}</strong><div class="meta">${s.filename} &bull; ${fmtBytes(s.size_bytes)}</div></div><button type="button" data-preview-url="${s.preview_url}" data-preview-label="${s.filename}">Preview</button></div>`
      ).join("");
    }
  } catch (err) {
    outList.innerHTML = `<div class="banner err">${err.message}</div>`;
  }
}

document.getElementById("refreshOutputsBtn").addEventListener("click", loadPreviewOutputs);
document.getElementById("previewView").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-preview-url]");
  if (btn) playInPreview(btn.dataset.previewUrl, btn.dataset.previewLabel);
});

const exportMenu = document.getElementById("exportDropdownMenu");
document.getElementById("exportDropdownBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  exportMenu.classList.toggle("hidden");
});
document.addEventListener("click", () => exportMenu.classList.add("hidden"));

document.getElementById("exportDownloadWebBtn").addEventListener("click", () => {
  exportMenu.classList.add("hidden");
  window.location.href = "/api/export/download?kind=web";
});
document.getElementById("exportDownloadMasterBtn").addEventListener("click", () => {
  exportMenu.classList.add("hidden");
  window.location.href = "/api/export/download?kind=master";
});

function showYtPane(which) {
  for (const id of ["ytConnectPane", "ytFormPane", "ytConfirmPane", "ytProgressPane"]) {
    document.getElementById(id).classList.toggle("hidden", id !== which);
  }
}
function setYtError(msg) {
  const el = document.getElementById("ytErrorBox");
  if (!msg) { el.classList.add("hidden"); el.textContent = ""; return; }
  el.textContent = msg;
  el.classList.remove("hidden");
}

async function openYouTubeModal() {
  setYtError("");
  previewState.confirmToken = null;
  document.getElementById("ytModalBackdrop").classList.remove("hidden");
  try {
    const res = await api("/api/youtube/form");
    if (!res.connected) {
      showYtPane("ytConnectPane");
      return;
    }
    if (res.state !== "ready" || !res.form) {
      showYtPane("ytConnectPane");
      setYtError(res.error || "No build output available to upload.");
      return;
    }
    const f = res.form;
    document.getElementById("ytChannelName").textContent = res.channel_title || "Connected Channel";
    document.getElementById("ytFileNote").textContent = `${f.file_note} (${f.upload_filename}, ${fmtBytes(f.upload_size_bytes)})`;
    document.getElementById("ytTitleInput").value = f.title || "";
    document.getElementById("ytDescInput").value = f.description || "";
    document.getElementById("ytTagsInput").value = (f.tags || []).join(", ");
    // Visibility ALWAYS resets to Unlisted on every upload (never remembered)
    document.getElementById("ytVisibilitySelect").value = "unlisted";
    const plSel = document.getElementById("ytPlaylistSelect");
    plSel.innerHTML = '<option value="">(None)</option>' +
      (res.playlists || []).map(p => `<option value="${p.id}">${p.title}</option>`).join("");
    const capRow = document.getElementById("ytCaptionsRow");
    if (f.has_srt) {
      capRow.classList.remove("hidden");
      document.getElementById("ytAttachCaptions").checked = true;
      document.getElementById("ytSrtName").textContent = f.srt_filename || "";
    } else {
      capRow.classList.add("hidden");
      document.getElementById("ytAttachCaptions").checked = false;
    }
    showYtPane("ytFormPane");
  } catch (err) {
    showYtPane("ytConnectPane");
    setYtError(err.message);
  }
}

document.getElementById("exportUploadYouTubeBtn").addEventListener("click", () => {
  exportMenu.classList.add("hidden");
  openYouTubeModal();
});
document.getElementById("ytCloseModalBtn").addEventListener("click", () => {
  if (previewState.pollTimer) { clearInterval(previewState.pollTimer); previewState.pollTimer = null; }
  document.getElementById("ytModalBackdrop").classList.add("hidden");
});

document.getElementById("ytSaveClientBtn").addEventListener("click", async () => {
  setYtError("");
  try {
    await api("/api/youtube/oauth/client", {
      method: "POST",
      body: JSON.stringify({
        client_id: document.getElementById("ytClientId").value.trim(),
        client_secret: document.getElementById("ytClientSecret").value.trim(),
      }),
    });
    document.getElementById("ytClientSecret").value = "";
    setYtError("");
    alert("Google Cloud OAuth client saved locally. Click Connect YouTube to sign in.");
  } catch (err) {
    setYtError(err.message);
  }
});

async function launchYouTubeOAuth() {
  setYtError("");
  try {
    const res = await api("/api/youtube/oauth/start", { method: "POST", body: "{}" });
    window.open(res.auth_url, "cutforge_yt_oauth", "width=600,height=720");
  } catch (err) {
    setYtError(err.message);
  }
}
document.getElementById("ytConnectBtn").addEventListener("click", launchYouTubeOAuth);
document.getElementById("ytReconnectBtn").addEventListener("click", launchYouTubeOAuth);
window.addEventListener("message", (ev) => {
  if (ev.data && ev.data.type === "cutforge-youtube-connected") {
    openYouTubeModal();
  }
});

document.getElementById("ytDisconnectBtn").addEventListener("click", async () => {
  await api("/api/youtube/disconnect", { method: "POST", body: "{}" });
  openYouTubeModal();
});

document.getElementById("ytReviewBtn").addEventListener("click", async () => {
  setYtError("");
  try {
    const res = await api("/api/youtube/prepare", {
      method: "POST",
      body: JSON.stringify({
        title: document.getElementById("ytTitleInput").value.trim(),
        description: document.getElementById("ytDescInput").value,
        tags: document.getElementById("ytTagsInput").value,
        playlist_id: document.getElementById("ytPlaylistSelect").value,
        visibility: document.getElementById("ytVisibilitySelect").value,
        attach_captions: document.getElementById("ytAttachCaptions").checked,
      }),
    });
    if (!res.connected) { showYtPane("ytConnectPane"); return; }
    const c = res.confirmation;
    previewState.confirmToken = c.confirmation_token;
    document.getElementById("ytConfTitle").textContent = c.title;
    document.getElementById("ytConfChannel").textContent = c.channel_title;
    document.getElementById("ytConfVisibility").textContent = c.visibility.toUpperCase();
    document.getElementById("ytConfFile").textContent = `${c.filename} (${c.upload_file_kind})`;
    document.getElementById("ytConfCaptions").textContent = c.attach_captions ? `Yes (${c.srt_filename})` : "No";
    showYtPane("ytConfirmPane");
  } catch (err) {
    setYtError(err.message);
  }
});

document.getElementById("ytConfirmBackBtn").addEventListener("click", () => showYtPane("ytFormPane"));

document.getElementById("ytConfirmGoBtn").addEventListener("click", async () => {
  if (!previewState.confirmToken) return;
  setYtError("");
  document.getElementById("ytSuccessBox").classList.add("hidden");
  document.getElementById("ytReconnectBtn").classList.add("hidden");
  document.getElementById("ytCancelUploadBtn").disabled = false;
  document.getElementById("ytProgressFill").style.width = "0%";
  document.getElementById("ytProgressLabel").textContent = "Starting resumable upload...";
  showYtPane("ytProgressPane");
  try {
    const job = await api("/api/youtube/upload", {
      method: "POST",
      body: JSON.stringify({ confirmed: true, confirmation_token: previewState.confirmToken }),
    });
    previewState.confirmToken = null;
    previewState.activeJobId = job.job_id;
    previewState.pollTimer = setInterval(async () => {
      try {
        const st = await api(`/api/youtube/jobs/${encodeURIComponent(job.job_id)}`);
        document.getElementById("ytProgressFill").style.width = `${st.percent || 0}%`;
        document.getElementById("ytProgressLabel").textContent =
          `${st.phase} — ${st.percent || 0}% (${fmtBytes(st.bytes_sent)} / ${fmtBytes(st.total_bytes)})`;
        if (st.state === "done") {
          clearInterval(previewState.pollTimer);
          previewState.pollTimer = null;
          document.getElementById("ytCancelUploadBtn").disabled = true;
          const box = document.getElementById("ytSuccessBox");
          box.innerHTML = `Uploaded (${st.visibility.toUpperCase()}): <a href="${st.watch_url}" target="_blank" rel="noopener" style="color:var(--accent);">${st.watch_url}</a>` +
            (st.captions_attached ? " &bull; English SRT attached" : "");
          box.classList.remove("hidden");
        } else if (st.state === "error" || st.state === "cancelled") {
          clearInterval(previewState.pollTimer);
          previewState.pollTimer = null;
          document.getElementById("ytCancelUploadBtn").disabled = true;
          setYtError(st.error || "Upload did not complete.");
          if (st.error_code === "auth_expired") {
            document.getElementById("ytReconnectBtn").classList.remove("hidden");
          }
        }
      } catch (e) {
        clearInterval(previewState.pollTimer);
        previewState.pollTimer = null;
        setYtError(e.message);
      }
    }, 600);
  } catch (err) {
    setYtError(err.message);
  }
});

document.getElementById("ytCancelUploadBtn").addEventListener("click", async () => {
  if (!previewState.activeJobId) return;
  try {
    await api(`/api/youtube/jobs/${encodeURIComponent(previewState.activeJobId)}/cancel`, { method: "POST", body: "{}" });
  } catch (err) {
    setYtError(err.message);
  }
});

// --- Voice & Avatar Bank + Add Avatar/Character (v2.6) ---

const bankState = {
  data: null,
  editingId: null,
  draftTargetId: null,
  selectedAvatarRel: null,
  selectedAvatarMode: "to_cast",
  selectedAvatarUrl: null,
  selectedAvatarIsVideo: false,
  lastTakeId: null,
  recording: false,
  recStartedMs: 0,
  timerInterval: null,
  previewStream: null,
  audioCtx: null,
  meterRaf: null,
};

function setBankBanner(msg, isErr) {
  const el = document.getElementById("bankStatusBanner");
  if (!msg) { el.classList.add("hidden"); return; }
  el.textContent = msg;
  el.className = "banner " + (isErr ? "err" : "info");
}

function setBankModalError(msg) {
  const el = document.getElementById("bankModalError");
  if (!msg) { el.classList.add("hidden"); el.textContent = ""; return; }
  el.textContent = msg;
  el.classList.remove("hidden");
}

async function loadBankView() {
  try {
    bankState.data = await api("/api/bank");
    renderBankView();
  } catch (err) {
    setBankBanner(err.message, true);
  }
}

function renderBankView() {
  const d = bankState.data;
  if (!d) return;
  document.getElementById("bankSummaryLine").textContent =
    `${d.pair_count} banked pair(s) — ${d.complete_count} COMPLETE, ${d.incomplete_count} INCOMPLETE`;

  const grid = document.getElementById("bankGrid");
  grid.innerHTML = "";
  for (const p of (d.pairs || [])) {
    const card = document.createElement("div");
    card.className = "bank-card";
    const statusBadge = p.complete
      ? '<span class="badge complete">COMPLETE</span>'
      : '<span class="badge incomplete">INCOMPLETE</span>';
    const canonBadge = p.canon ? '<span class="badge canon">CANON</span>' : "";
    let avatarHtml = `<span>${p.avatar_kind === "none" ? "NARRATION ONLY" : "TO CAST"}</span>`;
    if (p.avatar_url) {
      avatarHtml = p.avatar_is_video
        ? `<video src="${p.avatar_url}" muted playsinline></video>`
        : `<img src="${p.avatar_url}" alt="${p.name}">`;
    }
    const voiceLabel = p.voice_id
      ? `${p.voice_id}${p.voice_verified ? "" : " [UNVERIFIED]"}`
      : "TO CONFIRM";
    const missingLine = (!p.complete && p.missing_pieces && p.missing_pieces.length)
      ? `<div class="take-meta" style="color:var(--warn);">Missing: ${p.missing_pieces.join(", ")}</div>`
      : "";
    const notesLine = p.role_notes
      ? `<div class="take-meta" style="color:#c9d6e4;">${p.role_notes}</div>`
      : "";
    const verifyBtns = (p.voice_id && !p.voice_verified)
      ? `<button type="button" data-bank-act="verify-tts" data-id="${p.id}">Test Voice</button>
         <button type="button" data-bank-act="confirm-voice" data-id="${p.id}">Confirm Voice</button>`
      : "";
    card.innerHTML = `
      <div class="bank-card-top">
        <div class="bank-avatar-box">${avatarHtml}</div>
        <div>
          <div><strong>${p.name}</strong>${statusBadge}${canonBadge}</div>
          <div class="take-meta">${p.id} &bull; ${p.gender} &bull; lanes: ${(p.lanes || []).join(", ")}</div>
          <div class="take-meta">Voice: <strong>${voiceLabel}</strong></div>
          ${missingLine}
          ${notesLine}
        </div>
      </div>
      <div class="take-actions">
        <button type="button" data-bank-act="edit" data-id="${p.id}">Edit</button>
        ${verifyBtns}
        <button type="button" class="danger" data-bank-act="delete" data-id="${p.id}">Delete</button>
      </div>
    `;
    grid.appendChild(card);
  }
}

function stopBankWebcamPreview() {
  if (bankState.meterRaf) { cancelAnimationFrame(bankState.meterRaf); bankState.meterRaf = null; }
  if (bankState.audioCtx) { try { bankState.audioCtx.close(); } catch (_) {} bankState.audioCtx = null; }
  if (bankState.previewStream) {
    for (const tr of bankState.previewStream.getTracks()) tr.stop();
    bankState.previewStream = null;
  }
  const vid = document.getElementById("bcWebcamLive");
  vid.srcObject = null;
  vid.classList.add("hidden");
  document.getElementById("bcWebcamPlaceholder").classList.remove("hidden");
  document.getElementById("bcMicMeterFill").style.width = "0%";
}

async function startBankWebcamPreview() {
  setBankModalError("");
  stopBankWebcamPreview();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setBankModalError("Live browser preview is unavailable; recording still uses CutForge's capture engine.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    bankState.previewStream = stream;
    const vid = document.getElementById("bcWebcamLive");
    vid.srcObject = stream;
    vid.classList.remove("hidden");
    document.getElementById("bcWebcamPlaceholder").classList.add("hidden");
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx && stream.getAudioTracks().length > 0) {
      bankState.audioCtx = new AudioCtx();
      const src = bankState.audioCtx.createMediaStreamSource(stream);
      const analyser = bankState.audioCtx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const buf = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        analyser.getByteTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; sum += v * v; }
        const pct = Math.min(100, Math.round(Math.sqrt(sum / buf.length) * 280));
        document.getElementById("bcMicMeterFill").style.width = pct + "%";
        bankState.meterRaf = requestAnimationFrame(tick);
      };
      tick();
    }
  } catch (err) {
    setBankModalError("Camera/mic preview permission declined or unavailable: " + err.message);
  }
}

function updateSelectedAvatarPreview() {
  const box = document.getElementById("bcSelectedAvatarBox");
  const img = document.getElementById("bcSelectedAvatarImg");
  const vid = document.getElementById("bcSelectedAvatarVid");
  const lbl = document.getElementById("bcSelectedAvatarLabel");
  if (!bankState.selectedAvatarRel) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  lbl.textContent = `Selected avatar (${bankState.selectedAvatarMode}): ${bankState.selectedAvatarRel}`;
  if (bankState.selectedAvatarUrl) {
    if (bankState.selectedAvatarIsVideo) {
      img.classList.add("hidden");
      vid.src = bankState.selectedAvatarUrl;
      vid.classList.remove("hidden");
    } else {
      vid.classList.add("hidden");
      img.src = bankState.selectedAvatarUrl + "&t=" + Date.now();
      img.classList.remove("hidden");
    }
  }
}

function syncBankModalFields() {
  const vm = document.getElementById("bcVoiceModeSelect").value;
  document.getElementById("bcVoiceCatalogRow").classList.toggle("hidden", vm !== "catalog");
  document.getElementById("bcVoiceManualRow").classList.toggle("hidden", vm !== "manual");
  const am = document.getElementById("bcAvatarModeSelect").value;
  document.getElementById("bcAvatarUploadRow").classList.toggle("hidden", am !== "upload");
  document.getElementById("bcAvatarWebcamRow").classList.toggle("hidden", am !== "webcam");
  if (am === "to_cast") {
    bankState.selectedAvatarMode = "to_cast";
    bankState.selectedAvatarRel = null;
    updateSelectedAvatarPreview();
  }
}

function openBankCharModal(pair) {
  setBankModalError("");
  stopBankWebcamPreview();
  bankState.editingId = pair ? pair.id : null;
  bankState.draftTargetId = pair ? pair.id : ("_draft_" + Math.random().toString(16).slice(2, 10));
  bankState.lastTakeId = null;
  bankState.recording = false;
  document.getElementById("bcTakeScrubBox").classList.add("hidden");
  document.getElementById("bcRetakeBtn").classList.add("hidden");
  document.getElementById("bankCharModalTitle").textContent = pair ? `Edit Character — ${pair.name}` : "Add Avatar/Character";

  // Populate catalog select
  const catSel = document.getElementById("bcVoiceCatalogSelect");
  const cat = (bankState.data && bankState.data.voice_catalog) || [];
  catSel.innerHTML = cat.map(v => `<option value="${v.voice_id}">${v.voice_name} (${v.voice_id}, ${v.gender || "any"})</option>`).join("");

  document.getElementById("bcNameInput").value = pair ? pair.name : "";
  document.getElementById("bcGenderSelect").value = pair ? pair.gender : "female";
  document.getElementById("bcRoleNotesInput").value = pair ? (pair.role_notes || (pair.rules || []).join("\n")) : "";
  document.getElementById("bcAccentInput").value = pair ? (pair.accent_text || "") : "";
  document.getElementById("bcCanonCheck").checked = Boolean(pair && pair.canon);
  const mb = pair && pair.mouth_box;
  document.getElementById("bcMouthBoxInput").value = mb ? `${mb.x},${mb.y},${mb.w},${mb.h}` : "";
  document.getElementById("bcMaskFrozenCheck").checked = Boolean(pair && pair.mask_frozen);

  const pairLanes = new Set((pair && pair.lanes) ? pair.lanes : ["training", "reel"]);
  document.querySelectorAll(".bc-lane").forEach(cb => { cb.checked = pairLanes.has(cb.value); });

  if (pair && pair.voice_id) {
    const inCatalog = cat.some(v => v.voice_id === pair.voice_id);
    if (pair.voice_verified && inCatalog) {
      document.getElementById("bcVoiceModeSelect").value = "catalog";
      catSel.value = pair.voice_id;
    } else {
      document.getElementById("bcVoiceModeSelect").value = "manual";
      document.getElementById("bcVoiceManualInput").value = pair.voice_id;
    }
  } else {
    document.getElementById("bcVoiceModeSelect").value = "to_confirm";
    document.getElementById("bcVoiceManualInput").value = "";
  }

  if (pair && pair.avatar_kind === "none") {
    bankState.selectedAvatarRel = null;
    bankState.selectedAvatarMode = "none";
    bankState.selectedAvatarUrl = null;
    bankState.selectedAvatarIsVideo = false;
    document.getElementById("bcAvatarModeSelect").value = "to_cast";
  } else if (pair && pair.avatar_url) {
    const frontRel = (pair.assets && pair.assets.front) || null;
    bankState.selectedAvatarRel = frontRel;
    bankState.selectedAvatarMode = "keep";
    bankState.selectedAvatarUrl = pair.avatar_url;
    bankState.selectedAvatarIsVideo = Boolean(pair.avatar_is_video);
    document.getElementById("bcAvatarModeSelect").value = "upload";
  } else {
    bankState.selectedAvatarRel = null;
    bankState.selectedAvatarMode = "to_cast";
    bankState.selectedAvatarUrl = null;
    bankState.selectedAvatarIsVideo = false;
    document.getElementById("bcAvatarModeSelect").value = "to_cast";
  }
  syncBankModalFields();
  updateSelectedAvatarPreview();
  document.getElementById("bankCharModalBackdrop").classList.remove("hidden");
}

function closeBankCharModal() {
  stopBankWebcamPreview();
  if (bankState.recording) {
    api("/api/bank/capture/stop", { method: "POST", body: "{}" }).catch(() => {});
    bankState.recording = false;
  }
  document.getElementById("bankCharModalBackdrop").classList.add("hidden");
}

document.getElementById("addCharacterBtn").addEventListener("click", () => openBankCharModal(null));
document.getElementById("bankCloseModalBtn").addEventListener("click", closeBankCharModal);
document.getElementById("bcCancelBtn").addEventListener("click", closeBankCharModal);
document.getElementById("bankRefreshBtn").addEventListener("click", loadBankView);
document.getElementById("bcVoiceModeSelect").addEventListener("change", syncBankModalFields);
document.getElementById("bcAvatarModeSelect").addEventListener("change", syncBankModalFields);
document.getElementById("bcPreviewBtn").addEventListener("click", startBankWebcamPreview);

document.getElementById("bcAvatarFileInput").addEventListener("change", (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    setBankModalError("");
    try {
      const res = await api("/api/bank/avatar/upload", {
        method: "POST",
        body: JSON.stringify({
          target_id: bankState.draftTargetId,
          filename: file.name,
          data_b64: reader.result,
        }),
      });
      bankState.draftTargetId = res.target_id;
      bankState.selectedAvatarRel = res.relative_path;
      bankState.selectedAvatarMode = "upload";
      bankState.selectedAvatarUrl = res.asset_url;
      bankState.selectedAvatarIsVideo = false;
      updateSelectedAvatarPreview();
    } catch (err) {
      setBankModalError(err.message);
    }
  };
  reader.readAsDataURL(file);
});

async function startBankRecord(retakeOf) {
  setBankModalError("");
  const cdSec = parseInt(document.getElementById("countdownSelect").value || "3", 10);
  const ov = document.getElementById("bcCountdownOverlay");
  if (cdSec > 0) {
    ov.classList.remove("hidden");
    for (let i = cdSec; i >= 1; i--) {
      ov.textContent = String(i);
      await new Promise(r => setTimeout(r, 1000));
    }
    ov.classList.add("hidden");
  }
  stopBankWebcamPreview();
  const resIdx = parseInt(document.getElementById("resolutionSelect").value || "0", 10);
  const preset = (state.devices && state.devices.resolutions && state.devices.resolutions[resIdx]) || { width: 1280, height: 720, fps: 30 };
  try {
    const res = await api("/api/bank/capture/start", {
      method: "POST",
      body: JSON.stringify({
        target_id: bankState.draftTargetId,
        camera: document.getElementById("cameraSelect").value || null,
        mic: document.getElementById("micSelect").value || null,
        width: preset.width,
        height: preset.height,
        fps: preset.fps,
        test_source: document.getElementById("testSourceCheck").checked || document.getElementById("bcTestSourceCheck").checked,
        retake_of: retakeOf || null,
      }),
    });
    bankState.draftTargetId = res.target_id;
    bankState.recording = true;
    bankState.recStartedMs = Date.now();
    document.getElementById("bcRecordBtn").textContent = "STOP RECORDING";
    document.getElementById("bcRecHud").classList.remove("hidden");
    bankState.timerInterval = setInterval(() => {
      document.getElementById("bcRecTimer").textContent = fmtClock((Date.now() - bankState.recStartedMs) / 1000);
    }, 250);
  } catch (err) {
    setBankModalError(err.message);
  }
}

async function stopBankRecord() {
  setBankModalError("");
  if (bankState.timerInterval) { clearInterval(bankState.timerInterval); bankState.timerInterval = null; }
  document.getElementById("bcRecHud").classList.add("hidden");
  document.getElementById("bcRecordBtn").textContent = "RECORD";
  try {
    const res = await api("/api/bank/capture/stop", { method: "POST", body: "{}" });
    bankState.recording = false;
    if (res.finalized && res.take_id) {
      bankState.lastTakeId = res.take_id;
      document.getElementById("bcRetakeBtn").classList.remove("hidden");
      const scrubBox = document.getElementById("bcTakeScrubBox");
      scrubBox.classList.remove("hidden");
      document.getElementById("bcTakeScrubMeta").textContent =
        `Recorded ${res.take_id} (${(res.duration || 0).toFixed(1)}s, ${res.width}x${res.height}) — scrub to pick a frame or use the take itself:`;
      const vid = document.getElementById("bcTakePlayer");
      vid.src = res.video_url + "&t=" + Date.now();
      vid.load();
    }
  } catch (err) {
    bankState.recording = false;
    setBankModalError(err.message);
  }
}

document.getElementById("bcRecordBtn").addEventListener("click", () => {
  if (bankState.recording) stopBankRecord();
  else startBankRecord(null);
});
document.getElementById("bcRetakeBtn").addEventListener("click", () => {
  if (!bankState.recording && bankState.lastTakeId) startBankRecord(bankState.lastTakeId);
});

document.getElementById("bcGrabFrameBtn").addEventListener("click", async () => {
  if (!bankState.lastTakeId) return;
  setBankModalError("");
  const vid = document.getElementById("bcTakePlayer");
  const ts = Number.isFinite(vid.currentTime) ? vid.currentTime : 0;
  try {
    const res = await api("/api/bank/capture/grab-frame", {
      method: "POST",
      body: JSON.stringify({
        target_id: bankState.draftTargetId,
        take_id: bankState.lastTakeId,
        timestamp_seconds: ts,
      }),
    });
    bankState.selectedAvatarRel = res.relative_path;
    bankState.selectedAvatarMode = "webcam_frame";
    bankState.selectedAvatarUrl = res.asset_url;
    bankState.selectedAvatarIsVideo = false;
    updateSelectedAvatarPreview();
  } catch (err) {
    setBankModalError(err.message);
  }
});

document.getElementById("bcUseTakeBtn").addEventListener("click", async () => {
  if (!bankState.lastTakeId) return;
  setBankModalError("");
  try {
    const res = await api("/api/bank/capture/use-take", {
      method: "POST",
      body: JSON.stringify({
        target_id: bankState.draftTargetId,
        take_id: bankState.lastTakeId,
      }),
    });
    bankState.selectedAvatarRel = res.relative_path;
    bankState.selectedAvatarMode = "webcam_take";
    bankState.selectedAvatarUrl = res.asset_url;
    bankState.selectedAvatarIsVideo = true;
    updateSelectedAvatarPreview();
  } catch (err) {
    setBankModalError(err.message);
  }
});

document.getElementById("bcSaveBtn").addEventListener("click", async () => {
  setBankModalError("");
  const lanes = Array.from(document.querySelectorAll(".bc-lane:checked")).map(cb => cb.value);
  const vm = document.getElementById("bcVoiceModeSelect").value;
  let voiceId = null;
  if (vm === "catalog") voiceId = document.getElementById("bcVoiceCatalogSelect").value;
  else if (vm === "manual") voiceId = document.getElementById("bcVoiceManualInput").value.trim();

  const amUi = document.getElementById("bcAvatarModeSelect").value;
  let avatarMode = "to_cast";
  if (amUi === "to_cast" && bankState.selectedAvatarMode === "none") {
    avatarMode = "none";
  } else if (amUi !== "to_cast") {
    avatarMode = bankState.selectedAvatarRel ? bankState.selectedAvatarMode : "to_cast";
  }

  try {
    const res = await api("/api/bank/characters", {
      method: "POST",
      body: JSON.stringify({
        id: bankState.editingId,
        draft_target_id: bankState.draftTargetId,
        name: document.getElementById("bcNameInput").value.trim(),
        gender: document.getElementById("bcGenderSelect").value,
        lanes,
        canon: document.getElementById("bcCanonCheck").checked,
        role_notes: document.getElementById("bcRoleNotesInput").value.trim(),
        accent: document.getElementById("bcAccentInput").value.trim(),
        mouth_box: document.getElementById("bcMouthBoxInput").value.trim() || null,
        clear_mouth_box: Boolean(bankState.editingId && !document.getElementById("bcMouthBoxInput").value.trim()),
        mask_frozen: document.getElementById("bcMaskFrozenCheck").checked,
        voice_mode: vm,
        voice_id: voiceId,
        avatar_mode: avatarMode,
        avatar_asset_path: bankState.selectedAvatarRel,
      }),
    });
    bankState.data = res.bank;
    renderBankView();
    closeBankCharModal();
    const c = res.completeness;
    setBankBanner(
      `Saved '${res.pair.name}' (${c.status}` + (c.missing && c.missing.length ? ` — missing: ${c.missing.join(", ")}` : "") + ").",
      false
    );
  } catch (err) {
    setBankModalError(err.message);
  }
});

document.getElementById("bankRunCheckBtn").addEventListener("click", async () => {
  setBankBanner("Running bank check...", false);
  try {
    const res = await api("/api/bank/check", { method: "POST", body: "{}" });
    bankState.data = res.bank;
    renderBankView();
    const inc = (res.outcomes || []).filter(o => o.completeness !== "COMPLETE").length;
    setBankBanner(`Bank check finished: ${(res.outcomes || []).length} pair(s) checked (${inc} incomplete).`, false);
  } catch (err) {
    setBankBanner(err.message, true);
  }
});

document.getElementById("bankGrid").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-bank-act]");
  if (!btn) return;
  const act = btn.dataset.bankAct;
  const cid = btn.dataset.id;
  setBankBanner("", false);
  try {
    if (act === "edit") {
      const pair = ((bankState.data && bankState.data.pairs) || []).find(p => p.id === cid);
      if (pair) openBankCharModal(pair);
    } else if (act === "verify-tts") {
      const res = await api(`/api/bank/characters/${encodeURIComponent(cid)}/verify-voice`, {
        method: "POST",
        body: JSON.stringify({ method: "test_tts" }),
      });
      bankState.data = res.bank;
      renderBankView();
      setBankBanner(`Voice verified via test synthesis for '${cid}' (${res.completeness.status}).`, false);
    } else if (act === "confirm-voice") {
      if (!window.confirm(`Confirm voice ID for '${cid}' as verified?`)) return;
      const res = await api(`/api/bank/characters/${encodeURIComponent(cid)}/verify-voice`, {
        method: "POST",
        body: JSON.stringify({ method: "explicit_confirm" }),
      });
      bankState.data = res.bank;
      renderBankView();
      setBankBanner(`Voice confirmed for '${cid}' (${res.completeness.status}).`, false);
    } else if (act === "delete") {
      if (!window.confirm(`Permanently delete character '${cid}' from the bank? (Refused if referenced by any project.)`)) return;
      const res = await api(`/api/bank/characters/${encodeURIComponent(cid)}/delete`, {
        method: "POST",
        body: JSON.stringify({ confirmed: true }),
      });
      bankState.data = res.bank;
      renderBankView();
      setBankBanner(`Deleted character '${cid}'.`, false);
    }
  } catch (err) {
    setBankBanner(err.message, true);
  }
});

// Mid-take exit rule: leaving the Capture view finalizes any active recording cleanly
window.addEventListener("pagehide", () => {
  if (((state.app && state.app.recording) || bankState.recording) && navigator.sendBeacon) {
    navigator.sendBeacon("/api/capture/exit", "{}");
  }
});

// --- v2.9 Settings -> API Keys, Project Delete/Trash, Bank from Clip & Backup ---
// escapeHtml, fmtClock, and fmtBytes are loaded from shared /static/ui-utils.js

async function loadSettingsKeys() {
  const grid = document.getElementById("settingsKeysGrid");
  const banner = document.getElementById("settingsStatusBanner");
  try {
    const data = await api("/api/settings/keys");
    grid.innerHTML = (data.providers || []).map(p => {
      const badgeCls = p.configured ? "complete" : "incomplete";
      const baseLabel = p.provider === "amd-cloud" ? "Base URL (OpenAI-compatible endpoint, required)" : "Base URL (optional)";
      const basePh = p.provider === "amd-cloud" ? "http://<amd-instance-host>:8000" : "https://api.muse.ai";
      const baseField = p.supports_base_url ? `
        <div class="studio-field" style="margin:6px 0 0;">
          <label>${baseLabel}</label>
          <input type="text" class="key-baseurl-input" data-prov="${p.provider}" value="${escapeHtml(p.stored_base_url || p.base_url || '')}" placeholder="${basePh}">
        </div>` : "";
      const gcpFields = p.supports_project_location ? `
        <div class="studio-field" style="margin:6px 0 0;">
          <label>Project ID (required)</label>
          <input type="text" class="key-project-input" data-prov="${p.provider}" value="${escapeHtml(p.stored_project_id || p.project_id || '')}" placeholder="e.g. my-gcp-project-id">
        </div>
        <div class="studio-field" style="margin:6px 0 0;">
          <label>Location (required)</label>
          <input type="text" class="key-location-input" data-prov="${p.provider}" value="${escapeHtml(p.stored_location || p.location || '')}" placeholder="e.g. us-central1 or global">
        </div>` : "";
      const modelPh = p.provider === "amd-cloud" ? "e.g. qwen3:32b or meta-llama/Llama-3.3-70B" : "e.g. gemini-2.5-flash";
      const modelField = p.supports_model ? `
        <div class="studio-field" style="margin:6px 0 0;">
          <label>Model (free text, required)</label>
          <input type="text" class="key-model-input" data-prov="${p.provider}" value="${escapeHtml(p.stored_model || p.model || '')}" placeholder="${modelPh}">
        </div>` : "";
      const keyLabel = p.api_key_optional
        ? "API Key (optional &mdash; only if server is key-protected; masked &le; 4 chars)"
        : "API Key (masked &le; 4 chars after save)";
      const testLine = p.last_test_message ? `<div class="take-meta" style="margin-top:4px;">Last test: ${escapeHtml(p.last_test_message)}</div>` : "";
      const canRemove = Boolean(p.has_stored_key || p.has_stored_config);
      return `<div class="bank-card">
        <div class="preview-header-row">
          <strong>${escapeHtml(p.label)}</strong>
          <span class="badge ${badgeCls}">${escapeHtml(p.status)}</span>
        </div>
        <div class="take-meta">Source: <strong>${escapeHtml(p.source)}</strong>${p.masked_key ? ` &middot; Key: <code>${escapeHtml(p.masked_key)}</code>` : ""}</div>
        ${baseField}
        ${gcpFields}
        ${modelField}
        <div class="studio-field" style="margin:6px 0 0;">
          <label>${keyLabel}</label>
          <input type="password" class="key-secret-input" data-prov="${p.provider}" placeholder="${p.api_key_optional ? 'Optional API key...' : 'Enter new API key...'}">
        </div>
        ${testLine}
        <div class="studio-actions" style="margin:6px 0 0;">
          <button type="button" class="primary key-save-btn" data-prov="${p.provider}">Save</button>
          <button type="button" class="key-test-btn" data-prov="${p.provider}">Test Connection</button>
          <button type="button" class="danger key-remove-btn" data-prov="${p.provider}" ${canRemove ? "" : "disabled"}>Remove</button>
        </div>
      </div>`;
    }).join("");

    grid.querySelectorAll(".key-save-btn").forEach(btn => {
      btn.addEventListener("click", async () => {
        const prov = btn.dataset.prov;
        const inp = grid.querySelector(`.key-secret-input[data-prov="${prov}"]`);
        const baseInp = grid.querySelector(`.key-baseurl-input[data-prov="${prov}"]`);
        const modelInp = grid.querySelector(`.key-model-input[data-prov="${prov}"]`);
        const projInp = grid.querySelector(`.key-project-input[data-prov="${prov}"]`);
        const locInp = grid.querySelector(`.key-location-input[data-prov="${prov}"]`);
        try {
          await api("/api/settings/keys/save", {
            method: "POST",
            body: JSON.stringify({
              provider: prov,
              api_key: inp ? inp.value : "",
              base_url: baseInp ? baseInp.value : undefined,
              model: modelInp ? modelInp.value : undefined,
              project_id: projInp ? projInp.value : undefined,
              location: locInp ? locInp.value : undefined,
            }),
          });
          banner.className = "banner info";
          banner.textContent = `Saved settings for ${prov}.`;
          await loadSettingsKeys();
          await loadStudioConfig();
        } catch (err) {
          banner.className = "banner err";
          banner.textContent = err.message;
        }
      });
    });

    grid.querySelectorAll(".key-remove-btn").forEach(btn => {
      btn.addEventListener("click", async () => {
        const prov = btn.dataset.prov;
        try {
          await api("/api/settings/keys/remove", { method: "POST", body: JSON.stringify({ provider: prov }) });
          banner.className = "banner info";
          banner.textContent = `Removed stored key for ${prov}.`;
          await loadSettingsKeys();
          await loadStudioConfig();
        } catch (err) {
          banner.className = "banner err";
          banner.textContent = err.message;
        }
      });
    });

    grid.querySelectorAll(".key-test-btn").forEach(btn => {
      btn.addEventListener("click", async () => {
        const prov = btn.dataset.prov;
        banner.className = "banner info";
        banner.textContent = `Testing ${prov} connection...`;
        try {
          const res = await api("/api/settings/keys/test", { method: "POST", body: JSON.stringify({ provider: prov }) });
          banner.className = res.ok ? "banner info" : "banner err";
          banner.textContent = res.message;
          await loadSettingsKeys();
          await loadStudioConfig();
        } catch (err) {
          banner.className = "banner err";
          banner.textContent = err.message;
        }
      });
    });
  } catch (err) {
    banner.className = "banner err";
    banner.textContent = err.message;
  }
}

document.getElementById("settingsRefreshBtn").addEventListener("click", loadSettingsKeys);

// --- v2.11 Settings -> Local AI (Ollama, LM Studio, ComfyUI — Zero API Keys) ---

function renderLocalAiCard(info) {
  const grid = document.getElementById("localAiGrid");
  const rtSel = document.getElementById("localAiRoutingSelect");
  if (rtSel && info.routing_mode) rtSel.value = info.routing_mode;
  const backends = (info && info.backends) || {};
  const order = ["ollama", "lmstudio", "comfyui"];

  grid.innerHTML = order.map(key => {
    const b = backends[key];
    if (!b) return "";
    const badgeCls = b.ready ? "complete" : "incomplete";
    if (key === "comfyui") {
      const ckOpts = (b.checkpoints || []).map(c => `<option value="${escapeHtml(c)}"></option>`).join("");
      const gpuLine = b.gpu_summary ? `<div class="take-meta">GPU: <strong>${escapeHtml(b.gpu_summary)}</strong></div>` : "";
      return `<div class="bank-card">
        <div class="preview-header-row">
          <strong>${escapeHtml(b.label)}</strong>
          <span class="badge ${badgeCls}">${escapeHtml(b.status)}</span>
        </div>
        <div class="take-meta">${escapeHtml(b.message)}</div>
        ${gpuLine}
        <div class="studio-field" style="margin:6px 0 0;">
          <label>ComfyUI URL (${escapeHtml(b.url_source || "from Settings")})</label>
          <input type="text" class="loc-url-input" data-backend="comfyui" value="${escapeHtml(b.base_url || '')}" placeholder="http://127.0.0.1:8188">
        </div>
        <div class="studio-field" style="margin:6px 0 0;">
          <label>Checkpoint (auto-detected or enter filename)</label>
          <input type="text" list="comfyCkptList" class="loc-ckpt-input" data-backend="comfyui" value="${escapeHtml(b.configured_checkpoint || b.selected_checkpoint || '')}" placeholder="e.g. sd_xl_base_1.0.safetensors">
          <datalist id="comfyCkptList">${ckOpts}</datalist>
        </div>
        <div class="studio-field" style="margin:6px 0 0;">
          <label>Custom Image Workflow JSON (optional)</label>
          <input type="text" class="loc-imgwf-input" data-backend="comfyui" value="${escapeHtml(b.image_workflow || '')}" placeholder="Optional path to ComfyUI API workflow JSON">
        </div>
        <div class="studio-field" style="margin:6px 0 0;">
          <label>Video Workflow JSON (optional — Wan / AnimateDiff / LTX / SVD)</label>
          <input type="text" class="loc-vidwf-input" data-backend="comfyui" value="${escapeHtml(b.video_workflow || '')}" placeholder="Optional path to ComfyUI video API workflow JSON">
        </div>
        <div class="studio-actions" style="margin:6px 0 0;">
          <button type="button" class="primary loc-save-btn" data-backend="comfyui">Save</button>
          <button type="button" class="loc-test-btn" data-backend="comfyui">Test &amp; Refresh</button>
        </div>
      </div>`;
    }
    const listId = `locModels_${key}`;
    const mOpts = (b.models || []).map(m => `<option value="${escapeHtml(m)}"></option>`).join("");
    const placeholder = key === "ollama" ? "e.g. qwen2.5:7b (leave blank for auto)" : "Loaded model ID (leave blank for auto)";
    return `<div class="bank-card">
      <div class="preview-header-row">
        <strong>${escapeHtml(b.label)}</strong>
        <span class="badge ${badgeCls}">${escapeHtml(b.status)}</span>
      </div>
      <div class="take-meta">${escapeHtml(b.message)}</div>
      <div class="studio-field" style="margin:6px 0 0;">
        <label>Server URL (${escapeHtml(b.url_source || "from Settings")})</label>
        <input type="text" class="loc-url-input" data-backend="${key}" value="${escapeHtml(b.base_url || '')}">
      </div>
      <div class="studio-field" style="margin:6px 0 0;">
        <label>Model (${(b.models || []).length} detected)</label>
        <input type="text" list="${listId}" class="loc-model-input" data-backend="${key}" value="${escapeHtml(b.configured_model || b.selected_model || '')}" placeholder="${placeholder}">
        <datalist id="${listId}">${mOpts}</datalist>
      </div>
      <div class="studio-actions" style="margin:6px 0 0;">
        <button type="button" class="primary loc-save-btn" data-backend="${key}">Save</button>
        <button type="button" class="loc-test-btn" data-backend="${key}">Test &amp; Refresh</button>
      </div>
    </div>`;
  }).join("");

  const banner = document.getElementById("localAiStatusBanner");
  grid.querySelectorAll(".loc-save-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const bk = btn.dataset.backend;
      const urlInp = grid.querySelector(`.loc-url-input[data-backend="${bk}"]`);
      const body = { backend: bk, base_url: urlInp ? urlInp.value.trim() : "" };
      if (bk === "comfyui") {
        const ck = grid.querySelector('.loc-ckpt-input[data-backend="comfyui"]');
        const iw = grid.querySelector('.loc-imgwf-input[data-backend="comfyui"]');
        const vw = grid.querySelector('.loc-vidwf-input[data-backend="comfyui"]');
        body.checkpoint = ck ? ck.value.trim() : "";
        body.image_workflow = iw ? iw.value.trim() : "";
        body.video_workflow = vw ? vw.value.trim() : "";
      } else {
        const mi = grid.querySelector(`.loc-model-input[data-backend="${bk}"]`);
        body.model = mi ? mi.value.trim() : "";
      }
      try {
        const updated = await api("/api/settings/local-ai/save", { method: "POST", body: JSON.stringify(body) });
        banner.className = "banner info";
        banner.textContent = `Saved Local AI settings for ${bk}.`;
        renderLocalAiCard(updated);
        await loadStudioConfig();
      } catch (err) {
        banner.className = "banner err";
        banner.textContent = err.message;
      }
    });
  });

  grid.querySelectorAll(".loc-test-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const bk = btn.dataset.backend;
      const urlInp = grid.querySelector(`.loc-url-input[data-backend="${bk}"]`);
      banner.className = "banner info";
      banner.textContent = `Probing ${bk}...`;
      try {
        const res = await api("/api/settings/local-ai/test", {
          method: "POST",
          body: JSON.stringify({ backend: bk, base_url: urlInp ? urlInp.value.trim() : undefined }),
        });
        banner.className = res.ready ? "banner info" : "banner warn";
        banner.textContent = res.message;
        await loadLocalAiSettings();
        await loadStudioConfig();
      } catch (err) {
        banner.className = "banner err";
        banner.textContent = err.message;
      }
    });
  });
}

async function loadLocalAiSettings() {
  const banner = document.getElementById("localAiStatusBanner");
  try {
    const info = await api("/api/settings/local-ai");
    renderLocalAiCard(info);
  } catch (err) {
    banner.className = "banner err";
    banner.textContent = err.message;
  }
}

document.getElementById("localAiRefreshBtn").addEventListener("click", loadLocalAiSettings);
document.getElementById("localAiRoutingSelect").addEventListener("change", async (e) => {
  const banner = document.getElementById("localAiStatusBanner");
  try {
    const info = await api("/api/settings/local-ai/routing", {
      method: "POST",
      body: JSON.stringify({ routing_mode: e.target.value }),
    });
    banner.className = "banner info";
    banner.textContent = `Saved AI routing preference: ${info.routing_mode}.`;
    renderLocalAiCard(info);
    await loadStudioConfig();
  } catch (err) {
    banner.className = "banner err";
    banner.textContent = err.message;
  }
});

// --- v2.10 Settings -> Tailscale Remote Access (localhost-only management) ---

function renderTailscaleStatus(st) {
  const banner = document.getElementById("tsStatusBanner");
  const chk = document.getElementById("tsEnableCheck");
  const urlRow = document.getElementById("tsUrlRow");
  const urlCode = document.getElementById("tsLiveUrl");
  const tokBox = document.getElementById("tsTokenOnceBox");
  const tokCode = document.getElementById("tsOneTimeToken");

  chk.checked = Boolean(st.enabled);
  banner.textContent = st.message || "";
  banner.className = "banner " + (st.state === "live" ? "info" : (st.state === "no_tailscale_ip" || st.state === "bind_error" ? "warn" : "info"));

  if (st.live && st.url) {
    urlCode.textContent = st.url;
    urlRow.classList.remove("hidden");
  } else {
    urlRow.classList.add("hidden");
  }
  if (st.one_time_token) {
    tokCode.textContent = st.one_time_token;
    tokBox.classList.remove("hidden");
  }
}

async function loadTailscaleSettings() {
  const localNotice = document.getElementById("tsLocalOnlyNotice");
  const wrap = document.getElementById("tsControlsWrap");
  try {
    const resp = await fetch("/api/settings/tailscale");
    if (resp.status === 403) {
      localNotice.classList.remove("hidden");
      wrap.classList.add("hidden");
      return;
    }
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    localNotice.classList.add("hidden");
    wrap.classList.remove("hidden");
    renderTailscaleStatus(data);
  } catch (err) {
    const banner = document.getElementById("tsStatusBanner");
    banner.className = "banner err";
    banner.textContent = err.message;
  }
}

document.getElementById("tsRefreshBtn").addEventListener("click", loadTailscaleSettings);
document.getElementById("tsEnableCheck").addEventListener("change", async (e) => {
  const want = Boolean(e.target.checked);
  try {
    const st = await api("/api/settings/tailscale/toggle", { method: "POST", body: JSON.stringify({ enabled: want }) });
    if (!want) document.getElementById("tsTokenOnceBox").classList.add("hidden");
    renderTailscaleStatus(st);
  } catch (err) {
    e.target.checked = !want;
    const banner = document.getElementById("tsStatusBanner");
    banner.className = "banner err";
    banner.textContent = err.message;
  }
});
document.getElementById("tsRegenBtn").addEventListener("click", async () => {
  try {
    const st = await api("/api/settings/tailscale/regenerate", { method: "POST", body: "{}" });
    renderTailscaleStatus(st);
  } catch (err) {
    const banner = document.getElementById("tsStatusBanner");
    banner.className = "banner err";
    banner.textContent = err.message;
  }
});
document.getElementById("tsRevokeBtn").addEventListener("click", async () => {
  try {
    const st = await api("/api/settings/tailscale/revoke", { method: "POST", body: "{}" });
    document.getElementById("tsTokenOnceBox").classList.add("hidden");
    renderTailscaleStatus(st);
  } catch (err) {
    const banner = document.getElementById("tsStatusBanner");
    banner.className = "banner err";
    banner.textContent = err.message;
  }
});
document.getElementById("tsCopyUrlBtn").addEventListener("click", () => {
  const txt = document.getElementById("tsLiveUrl").textContent;
  if (txt && navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
});
document.getElementById("tsCopyTokenBtn").addEventListener("click", () => {
  const txt = document.getElementById("tsOneTimeToken").textContent;
  if (txt && navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
});

// Project Delete / Trash / Restore Modal
let pendingDeleteAction = null;

async function refreshProjectsModal() {
  const statusEl = document.getElementById("projectsModalStatus");
  const activeEl = document.getElementById("projectsActiveList");
  const trashEl = document.getElementById("projectsTrashList");
  const data = await api("/api/projects");
  const active = data.projects || [];
  const trashed = data.trashed || [];

  activeEl.innerHTML = active.length ? active.map(p => `
    <div class="output-row">
      <div><strong>${escapeHtml(p.name || p.title)}</strong><div class="meta">${escapeHtml(p.title)} &middot; ${escapeHtml(p.rel)}</div></div>
      <div style="display:flex;gap:6px;">
        <button type="button" class="danger proj-del-btn" data-ref="${escapeHtml(p.rel)}">Delete</button>
      </div>
    </div>`).join("") : '<div class="take-meta">No active projects in workspace.</div>';

  trashEl.innerHTML = trashed.length ? trashed.map(t => `
    <div class="output-row">
      <div><strong>${escapeHtml(t.name)}</strong><div class="meta">Trashed ${escapeHtml(t.trashed_at_utc)} &middot; ${(t.total_bytes || 0).toLocaleString()} bytes</div></div>
      <div style="display:flex;gap:6px;">
        <button type="button" class="primary proj-restore-btn" data-id="${escapeHtml(t.trash_id)}">Restore</button>
        <button type="button" class="danger proj-purge-btn" data-id="${escapeHtml(t.trash_id)}" data-name="${escapeHtml(t.name)}">Permanent Delete</button>
      </div>
    </div>`).join("") : '<div class="take-meta">Trash is empty.</div>';

  activeEl.querySelectorAll(".proj-del-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      try {
        const info = await api("/api/projects/inspect-delete", { method: "POST", body: JSON.stringify({ project: btn.dataset.ref }) });
        pendingDeleteAction = { mode: "trash", ref: btn.dataset.ref, expected: info.name, title: info.title };
        document.getElementById("projDelSummary").innerHTML =
          `<strong>Move "${escapeHtml(info.name)}" to Trash?</strong><br>` +
          `Will move ${info.file_count} file(s), ${(info.total_bytes / 1024).toFixed(1)} KB` +
          (info.cache_exists ? ` (includes segment cache ${(info.cache_bytes / 1024).toFixed(1)} KB)` : "") +
          (info.renders.length ? ` and ${info.renders.length} render(s)` : "") + ".";
        const refWarn = document.getElementById("projDelRefsWarn");
        if (info.cross_references && info.cross_references.length) {
          refWarn.textContent = "Warning: referenced by " + info.cross_references.map(r => r.referencing_project).join(", ");
          refWarn.classList.remove("hidden");
        } else {
          refWarn.classList.add("hidden");
        }
        const inp = document.getElementById("projDelConfirmInput");
        inp.value = "";
        document.getElementById("projDelCommitBtn").textContent = "Move to Trash";
        document.getElementById("projDelCommitBtn").disabled = true;
        document.getElementById("projectDeleteConfirmPane").classList.remove("hidden");
      } catch (err) {
        statusEl.className = "banner err";
        statusEl.textContent = err.message;
      }
    });
  });

  trashEl.querySelectorAll(".proj-restore-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      try {
        await api("/api/projects/restore", { method: "POST", body: JSON.stringify({ trash_id: btn.dataset.id }) });
        statusEl.className = "banner info";
        statusEl.textContent = "Project restored intact.";
        await refreshProjectsModal();
        await init();
      } catch (err) {
        statusEl.className = "banner err";
        statusEl.textContent = err.message;
      }
    });
  });

  trashEl.querySelectorAll(".proj-purge-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      pendingDeleteAction = { mode: "purge", trash_id: btn.dataset.id, expected: btn.dataset.name, title: btn.dataset.name };
      document.getElementById("projDelSummary").innerHTML =
        `<strong>Permanently delete trashed project "${escapeHtml(btn.dataset.name)}"?</strong> This cannot be undone.`;
      document.getElementById("projDelRefsWarn").classList.add("hidden");
      document.getElementById("projDelConfirmInput").value = "";
      document.getElementById("projDelCommitBtn").textContent = "Permanently Delete";
      document.getElementById("projDelCommitBtn").disabled = true;
      document.getElementById("projectDeleteConfirmPane").classList.remove("hidden");
    });
  });
}

document.getElementById("manageProjectsBtn").addEventListener("click", async () => {
  document.getElementById("projectDeleteConfirmPane").classList.add("hidden");
  document.getElementById("projectsModalStatus").classList.add("hidden");
  document.getElementById("projectsModalBackdrop").classList.remove("hidden");
  await refreshProjectsModal();
});
document.getElementById("projectsCloseModalBtn").addEventListener("click", () => {
  document.getElementById("projectsModalBackdrop").classList.add("hidden");
});
document.getElementById("projDelCancelBtn").addEventListener("click", () => {
  pendingDeleteAction = null;
  document.getElementById("projectDeleteConfirmPane").classList.add("hidden");
});
document.getElementById("projDelConfirmInput").addEventListener("input", (e) => {
  if (!pendingDeleteAction) return;
  const v = e.target.value.trim();
  const ok = (v === pendingDeleteAction.expected || v === pendingDeleteAction.title);
  document.getElementById("projDelCommitBtn").disabled = !ok;
});
document.getElementById("projDelCommitBtn").addEventListener("click", async () => {
  if (!pendingDeleteAction) return;
  const statusEl = document.getElementById("projectsModalStatus");
  const typed = document.getElementById("projDelConfirmInput").value.trim();
  try {
    if (pendingDeleteAction.mode === "trash") {
      await api("/api/projects/trash", {
        method: "POST",
        body: JSON.stringify({ project: pendingDeleteAction.ref, confirm: true, confirm_name: typed }),
      });
      statusEl.className = "banner info";
      statusEl.textContent = `Moved "${pendingDeleteAction.expected}" to Trash.`;
    } else {
      await api("/api/projects/permanent-delete", {
        method: "POST",
        body: JSON.stringify({ trash_id: pendingDeleteAction.trash_id, confirm: true, confirm_name: typed }),
      });
      statusEl.className = "banner info";
      statusEl.textContent = `Permanently deleted "${pendingDeleteAction.expected}".`;
    }
    pendingDeleteAction = null;
    document.getElementById("projectDeleteConfirmPane").classList.add("hidden");
    await refreshProjectsModal();
    await init();
  } catch (err) {
    statusEl.className = "banner err";
    statusEl.textContent = err.message;
  }
});

// Bank from Clip & Audio + Backup Export/Import
const clipState = { clipPath: null, pickedRel: null, img: null, box: [0.38, 0.56, 0.24, 0.14], dragging: false, sx: 0, sy: 0 };

function redrawClipCanvas() {
  const cv = document.getElementById("clipMouthCanvas");
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (clipState.img) ctx.drawImage(clipState.img, 0, 0, cv.width, cv.height);
  const [x, y, w, h] = clipState.box;
  ctx.strokeStyle = "#37e0c8";
  ctx.lineWidth = 2;
  ctx.strokeRect(x * cv.width, y * cv.height, w * cv.width, h * cv.height);
  document.getElementById("clipMouthBoxInput").value = clipState.box.map(v => v.toFixed(4)).join(",");
}

const clipCanvasEl = document.getElementById("clipMouthCanvas");
clipCanvasEl.addEventListener("mousedown", (e) => {
  const r = clipCanvasEl.getBoundingClientRect();
  clipState.dragging = true;
  clipState.sx = (e.clientX - r.left) / r.width;
  clipState.sy = (e.clientY - r.top) / r.height;
});
clipCanvasEl.addEventListener("mousemove", (e) => {
  if (!clipState.dragging) return;
  const r = clipCanvasEl.getBoundingClientRect();
  const cx = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  const cy = Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));
  const x0 = Math.min(clipState.sx, cx);
  const y0 = Math.min(clipState.sy, cy);
  const w = Math.max(0.04, Math.abs(cx - clipState.sx));
  const h = Math.max(0.04, Math.abs(cy - clipState.sy));
  clipState.box = [x0, y0, Math.min(1 - x0, w), Math.min(1 - y0, h)];
  redrawClipCanvas();
});
window.addEventListener("mouseup", () => { clipState.dragging = false; });

document.getElementById("bankFromClipBtn").addEventListener("click", () => {
  document.getElementById("bankClipError").classList.add("hidden");
  document.getElementById("clipCandidatesWrap").classList.add("hidden");
  document.getElementById("bankClipModalBackdrop").classList.remove("hidden");
});
document.getElementById("bankClipCloseBtn").addEventListener("click", () => {
  document.getElementById("bankClipModalBackdrop").classList.add("hidden");
});
document.getElementById("clipAnalyzeBtn").addEventListener("click", async () => {
  const errEl = document.getElementById("bankClipError");
  errEl.classList.add("hidden");
  try {
    const res = await api("/api/bank/clip/candidates", {
      method: "POST",
      body: JSON.stringify({ clip_path: document.getElementById("clipPathInput").value.trim() }),
    });
    clipState.clipPath = res.clip_path;
    const strip = document.getElementById("clipCandidatesStrip");
    strip.innerHTML = res.candidates.map((c, idx) => `
      <div style="cursor:pointer;text-align:center;" class="clip-cand-item" data-idx="${idx}">
        <img src="${c.preview_url}" alt="Candidate ${idx + 1}">
        <div class="take-meta">#${idx + 1} (${c.timestamp_seconds.toFixed(1)}s)</div>
      </div>`).join("");
    function selectCand(idx) {
      const c = res.candidates[idx];
      clipState.pickedRel = c.rel_under_assets;
      clipState.box = c.suggested_mouth_box;
      const im = new Image();
      im.onload = () => { clipState.img = im; redrawClipCanvas(); };
      im.src = c.preview_url;
    }
    strip.querySelectorAll(".clip-cand-item").forEach(el => {
      el.addEventListener("click", () => selectCand(Number(el.dataset.idx)));
    });
    selectCand(0);
    document.getElementById("clipCandidatesWrap").classList.remove("hidden");
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
});
document.getElementById("clipCommitBtn").addEventListener("click", async () => {
  const errEl = document.getElementById("bankClipError");
  errEl.classList.add("hidden");
  try {
    const res = await api("/api/bank/clip/commit", {
      method: "POST",
      body: JSON.stringify({
        clip_path: clipState.clipPath,
        name: document.getElementById("clipCharNameInput").value.trim(),
        gender: document.getElementById("clipCharGenderSelect").value,
        picked_rel_under_assets: clipState.pickedRel,
        mouth_box: document.getElementById("clipMouthBoxInput").value.trim(),
      }),
    });
    document.getElementById("bankClipModalBackdrop").classList.add("hidden");
    const sb = document.getElementById("bankStatusBanner");
    sb.className = "banner info";
    sb.textContent = `Banked "${res.character.name}" from clip (${res.completeness.status}).`;
    await loadBankView();
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
});

document.getElementById("bankFromAudioBtn").addEventListener("click", () => {
  document.getElementById("bankAudioError").classList.add("hidden");
  document.getElementById("bankAudioModalBackdrop").classList.remove("hidden");
});
document.getElementById("bankAudioCloseBtn").addEventListener("click", () => {
  document.getElementById("bankAudioModalBackdrop").classList.add("hidden");
});
document.getElementById("audioCommitBtn").addEventListener("click", async () => {
  const errEl = document.getElementById("bankAudioError");
  errEl.classList.add("hidden");
  try {
    const res = await api("/api/bank/audio/commit", {
      method: "POST",
      body: JSON.stringify({
        audio_path: document.getElementById("audioPathInput").value.trim(),
        name: document.getElementById("audioCharNameInput").value.trim(),
        gender: document.getElementById("audioCharGenderSelect").value,
      }),
    });
    document.getElementById("bankAudioModalBackdrop").classList.add("hidden");
    const sb = document.getElementById("bankStatusBanner");
    sb.className = "banner info";
    sb.textContent = `Banked voice reference "${res.character.name}" (${res.completeness.status}).`;
    await loadBankView();
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
});

document.getElementById("bankExportBackupBtn").addEventListener("click", () => {
  window.location.href = "/api/bank/backup/export";
});
document.getElementById("bankImportBackupBtn").addEventListener("click", () => {
  document.getElementById("bankImportBackupFile").click();
});
document.getElementById("bankImportBackupFile").addEventListener("change", async (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  const sb = document.getElementById("bankStatusBanner");
  try {
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    const res = await api("/api/bank/backup/import", {
      method: "POST",
      body: JSON.stringify({ filename: file.name, data_base64: btoa(bin) }),
    });
    sb.className = "banner info";
    sb.textContent = `Imported bank backup (adds-only): added ${res.added_count}, skipped ${res.skipped_count}, restored ${res.restored_assets} asset(s).`;
    await loadBankView();
  } catch (err) {
    sb.className = "banner err";
    sb.textContent = err.message;
  } finally {
    e.target.value = "";
  }
});

init().catch(err => showError(err.message));
</script>
</body>
</html>
"""


def create_capture_ui_server(
    controller: CaptureUIController,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    is_tailnet_listener: bool = False,
    enforce_bind_policy: bool = True,
) -> http.server.ThreadingHTTPServer:
    """Create a local (or tailnet-scoped) ThreadingHTTPServer bound strictly to allowed interfaces."""
    if enforce_bind_policy:
        assert_bind_host_allowed(host, allow_tailnet=is_tailnet_listener)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def _is_tailnet_request(self) -> bool:
            return bool(getattr(self.server, "is_tailnet_listener", False))

        def _client_ip(self) -> str:
            try:
                return str(self.client_address[0])
            except Exception:
                return "unknown"

        def _enforce_tailnet_auth(self, path: str, *, is_browser_root: bool = False) -> bool:
            """Return True if authorized; otherwise write 401/403 or Token Entry HTML and return False."""
            if not self._is_tailnet_request():
                return True

            if path in ("/api/tailscale/auth", SHARED_UI_UTILS_URL):
                return True

            cookies = parse_cookie_header(self.headers.get("Cookie"))
            sid = cookies.get(SESSION_COOKIE_NAME)
            if not controller.tailscale.is_valid_session(sid):
                if is_browser_root:
                    self._send_html(200, TAILSCALE_AUTH_HTML)
                else:
                    self._send_json(
                        401,
                        {"error": "Authentication required for Tailscale remote access. Enter your remote-access token."},
                    )
                return False

            # Remote sessions may NEVER view or modify Tailscale remote-access settings
            if path.startswith("/api/settings/tailscale"):
                self._send_json(
                    403,
                    {"error": "Tailscale remote-access settings can only be viewed or changed from localhost (127.0.0.1)."},
                )
                return False
            return True
        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            if not body.strip():
                return {}
            data = json.loads(body)
            return data if isinstance(data, dict) else {}

        def _send_html(self, status: int, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _stream_media_file(self, file_path: Path, *, attachment: bool = False, head_only: bool = False) -> None:
            file_size = file_path.stat().st_size
            ctype = guess_media_content_type(file_path)
            range_hdr = None if attachment else self.headers.get("Range")

            if range_hdr:
                try:
                    br = parse_byte_range(range_hdr, file_size)
                except RangeNotSatisfiableError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", br.content_range_header)
                self.send_header("Content-Length", str(br.length))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if head_only:
                    return
                remaining = br.length
                with file_path.open("rb") as fh:
                    fh.seek(br.start)
                    while remaining > 0:
                        chunk = fh.read(min(STREAM_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                return

            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(file_size))
            if attachment:
                safe_name = file_path.name.replace('"', "_")
                self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if head_only:
                return
            with file_path.open("rb") as fh:
                while True:
                    chunk = fh.read(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def do_HEAD(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if not self._enforce_tailnet_auth(parsed.path):
                return
            if parsed.path == "/api/preview/file":
                qs = urllib.parse.parse_qs(parsed.query)
                rel = (qs.get("path") or [""])[0]
                if controller.current_project is None:
                    self._send_json(400, {"error": NO_PROJECT_MESSAGE})
                    return
                try:
                    fp = resolve_project_media_path(controller.current_project, rel)
                    self._stream_media_file(fp, attachment=False, head_only=True)
                except PreviewAccessError as exc:
                    self._send_json(403, {"error": str(exc)})
                except PreviewNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                return
            if parsed.path == "/api/bank/asset":
                qs = urllib.parse.parse_qs(parsed.query)
                rel = (qs.get("path") or [""])[0]
                try:
                    fp = controller.bank.resolve_asset_file(rel)
                    self._stream_media_file(fp, attachment=False, head_only=True)
                except PreviewAccessError as exc:
                    self._send_json(403, {"error": str(exc)})
                except PreviewNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            is_root = path in ("/", "/capture", "/index.html")
            if not self._enforce_tailnet_auth(path, is_browser_root=is_root):
                return

            if path == "/api/settings/tailscale":
                if self._is_tailnet_request():
                    self._send_json(
                        403,
                        {"error": "Tailscale remote-access settings can only be viewed from localhost (127.0.0.1)."},
                    )
                    return
                self._send_json(200, controller.tailscale.get_status())
                return

            if path == SHARED_UI_UTILS_URL:
                js_bytes = SHARED_UI_UTILS_JS.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(js_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(js_bytes)
                return

            if path in ("/", "/capture", "/index.html"):
                html_bytes = CAPTURE_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/state":
                self._send_json(200, controller.get_state())
                return

            if path == "/api/devices":
                self._send_json(200, controller.get_devices())
                return

            if path == "/api/projects":
                self._send_json(
                    200,
                    {
                        "projects": controller.list_workspace_projects(),
                        "trashed": controller.list_trashed_projects(),
                    },
                )
                return

            if path == "/api/settings/keys":
                self._send_json(
                    200,
                    {
                        "providers": list_provider_statuses(),
                        "store_path": str(get_provider_keys_path()),
                    },
                )
                return

            if path == "/api/settings/local-ai":
                self._send_json(200, probe_all_local_ai())
                return

            if path == "/api/takes":
                self._send_json(200, {"takes": controller.list_takes()})
                return

            if path == "/api/studio/config":
                self._send_json(200, controller.studio_gen.get_config())
                return

            if path == "/api/bank":
                inc_ret = (qs.get("include_retired") or ["0"])[0].lower() in ("1", "true", "yes")
                self._send_json(200, controller.bank.get_bank_view(include_retired=inc_ret))
                return

            if path == "/api/bank/export":
                self._send_json(200, controller.bank.export_bank())
                return

            if path == "/api/bank/backup/export":
                fname, raw_zip = controller.bank.export_backup_bundle_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(raw_zip)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw_zip)
                return

            if path == "/api/bank/takes":
                target = (qs.get("target") or [""])[0]
                try:
                    self._send_json(200, {"takes": controller.bank.list_character_takes(target)})
                except (BankError, CaptureError) as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/bank/asset":
                rel = (qs.get("path") or [""])[0]
                try:
                    fp = controller.bank.resolve_asset_file(rel)
                    self._stream_media_file(fp, attachment=False)
                except PreviewAccessError as exc:
                    self._send_json(403, {"error": str(exc)})
                except PreviewNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                return

            if path == "/api/preview/outputs":
                self._send_json(200, discover_project_outputs(controller.current_project))
                return

            if path == "/api/preview/file":
                rel = (qs.get("path") or [""])[0]
                if controller.current_project is None:
                    self._send_json(400, {"error": NO_PROJECT_MESSAGE})
                    return
                try:
                    fp = resolve_project_media_path(controller.current_project, rel)
                    self._stream_media_file(fp, attachment=False)
                except PreviewAccessError as exc:
                    self._send_json(403, {"error": str(exc)})
                except PreviewNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                return

            if path == "/api/export/download":
                kind = (qs.get("kind") or ["web"])[0]
                if controller.current_project is None:
                    self._send_json(400, {"error": NO_PROJECT_MESSAGE})
                    return
                try:
                    fp = resolve_export_download_path(controller.current_project, kind)
                    self._stream_media_file(fp, attachment=True)
                except PreviewAccessError as exc:
                    self._send_json(400, {"error": str(exc)})
                except PreviewNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                return

            if path == "/api/youtube/status":
                self._send_json(200, controller.youtube.get_status())
                return

            if path == "/api/youtube/form":
                try:
                    self._send_json(200, controller.youtube.get_upload_form(controller.current_project))
                except YouTubeAuthExpiredError as exc:
                    self._send_json(401, {"error": str(exc), "error_code": "auth_expired"})
                except YouTubeError as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/youtube/oauth/callback":
                code = (qs.get("code") or [""])[0]
                state_tok = (qs.get("state") or [""])[0]
                err = (qs.get("error") or [""])[0]
                if err:
                    self._send_html(400, f"<html><body><h3>YouTube connection cancelled ({err}).</h3><p>You may close this window.</p></body></html>")
                    return
                try:
                    st = controller.youtube.handle_oauth_callback(code=code, state=state_tok)
                    ch = st.get("channel_title") or "YouTube Channel"
                    self._send_html(
                        200,
                        f"<html><body style='font-family:sans-serif;background:#0e1218;color:#e9eef5;padding:24px;'>"
                        f"<h2>Connected to {ch}</h2><p>You can close this tab and return to CutForge.</p>"
                        f"<script>if (window.opener) window.opener.postMessage({{type:'cutforge-youtube-connected'}}, '*'); setTimeout(()=>window.close(), 1200);</script>"
                        f"</body></html>",
                    )
                except YouTubeError as exc:
                    self._send_html(400, f"<html><body><h3>Connection failed</h3><p>{exc}</p></body></html>")
                return

            if path.startswith("/api/youtube/jobs/"):
                job_id = urllib.parse.unquote(path.split("/api/youtube/jobs/", 1)[1].strip("/"))
                job = controller.youtube.get_job(job_id)
                if job is None:
                    self._send_json(404, {"error": f"Unknown YouTube upload job: {job_id}"})
                else:
                    self._send_json(200, job)
                return

            if path.startswith("/api/studio/jobs/"):
                job_id = urllib.parse.unquote(path.split("/api/studio/jobs/", 1)[1].strip("/"))
                job = controller.studio_gen.get_job(job_id)
                if job is None:
                    self._send_json(404, {"error": f"Unknown job id: {job_id}"})
                else:
                    self._send_json(200, job)
                return

            if path.startswith("/api/takes/") and path.endswith("/thumb"):
                parts = path.strip("/").split("/")
                if len(parts) == 4:
                    take_id = urllib.parse.unquote(parts[2])
                    thumb = controller.get_thumbnail_path(take_id)
                    if thumb and thumb.is_file():
                        png = thumb.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(png)))
                        self.end_headers()
                        self.wfile.write(png)
                        return
                self._send_json(404, {"error": "Thumbnail not found"})
                return

            self._send_json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if not self._enforce_tailnet_auth(path):
                return
            try:
                body = self._read_json()
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            try:
                if path == "/api/tailscale/auth":
                    token_in = str(body.get("token") or "")
                    sid = controller.tailscale.authenticate_remote(token_in, source_ip=self._client_ip())
                    if not sid:
                        self._send_json(401, {"error": "Invalid remote-access token."})
                        return
                    payload = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header(
                        "Set-Cookie",
                        f"{SESSION_COOKIE_NAME}={sid}; HttpOnly; SameSite=Lax; Path=/",
                    )
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if path == "/api/settings/tailscale/toggle":
                    if self._is_tailnet_request():
                        self._send_json(403, {"error": "Tailscale settings are localhost-only."})
                        return
                    self._send_json(200, controller.tailscale.set_enabled(bool(body.get("enabled", False))))
                    return

                if path == "/api/settings/tailscale/regenerate":
                    if self._is_tailnet_request():
                        self._send_json(403, {"error": "Tailscale settings are localhost-only."})
                        return
                    self._send_json(200, controller.tailscale.regenerate_token())
                    return

                if path == "/api/settings/tailscale/revoke":
                    if self._is_tailnet_request():
                        self._send_json(403, {"error": "Tailscale settings are localhost-only."})
                        return
                    self._send_json(200, controller.tailscale.revoke())
                    return

                if path == "/api/project":
                    st = controller.open_project(body.get("path"))
                    self._send_json(200, st)
                    return

                if path == "/api/capture/start":
                    res = controller.start_recording(
                        camera=body.get("camera"),
                        mic=body.get("mic"),
                        resolution=body.get("resolution"),
                        width=body.get("width"),
                        height=body.get("height"),
                        fps=int(body.get("fps") or DEFAULT_CAPTURE_FPS),
                        test_source=bool(body.get("test_source", False)),
                        retake_of=body.get("retake_of"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/capture/stop":
                    res = controller.stop_recording(interrupted=False)
                    self._send_json(200, res)
                    return

                if path == "/api/capture/exit":
                    res = controller.exit_view()
                    self._send_json(200, res)
                    return

                if path == "/api/bank/characters":
                    res = controller.bank.save_character(body)
                    self._send_json(200, res)
                    return

                if path == "/api/bank/avatar/upload":
                    res = controller.bank.upload_avatar_image(
                        target_id=body.get("target_id"),
                        filename=str(body.get("filename") or "avatar.png"),
                        data_b64=str(body.get("data_b64") or ""),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/bank/capture/start":
                    res = controller.bank.start_character_recording(
                        target_id=body.get("target_id"),
                        camera=body.get("camera"),
                        mic=body.get("mic"),
                        resolution=body.get("resolution"),
                        width=body.get("width"),
                        height=body.get("height"),
                        fps=int(body.get("fps") or DEFAULT_CAPTURE_FPS),
                        test_source=bool(body.get("test_source", False)),
                        retake_of=body.get("retake_of"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/bank/capture/stop":
                    res = controller.bank.stop_character_recording(
                        interrupted=bool(body.get("interrupted", False)),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/bank/capture/grab-frame":
                    res = controller.bank.grab_character_avatar_frame(
                        target_id=str(body.get("target_id") or ""),
                        take_id=str(body.get("take_id") or ""),
                        timestamp_seconds=float(body.get("timestamp_seconds") or 0.0),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/bank/capture/use-take":
                    res = controller.bank.use_character_take_as_avatar(
                        target_id=str(body.get("target_id") or ""),
                        take_id=str(body.get("take_id") or ""),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/bank/check":
                    res = controller.bank.run_bank_check(
                        char_id=body.get("id"),
                        tts_cmd=body.get("tts_cmd"),
                    )
                    self._send_json(200, res)
                    return

                parts_bank = path.strip("/").split("/")
                if len(parts_bank) == 5 and parts_bank[:3] == ["api", "bank", "characters"]:
                    cid = urllib.parse.unquote(parts_bank[3])
                    act = parts_bank[4]
                    if act == "verify-voice":
                        res = controller.bank.verify_voice(
                            cid,
                            method=str(body.get("method") or "test_tts"),
                            tts_cmd=body.get("tts_cmd"),
                        )
                        self._send_json(200, res)
                        return
                    if act == "delete":
                        extra_roots = [controller.current_project.parent] if controller.current_project else []
                        res = controller.bank.delete_character(
                            cid,
                            confirmed=bool(body.get("confirmed", False)),
                            extra_search_roots=extra_roots,
                        )
                        self._send_json(200, res)
                        return
                    if act == "retire":
                        self._send_json(200, controller.bank.retire_character(cid))
                        return

                if path == "/api/studio/generate":
                    raw_mins = body.get("target_minutes")
                    res = controller.studio_gen.generate_from_prompt(
                        title=str(body.get("title") or ""),
                        prompt=str(body.get("prompt") or ""),
                        target_minutes=15.0 if raw_mins is None else raw_mins,
                        provider=str(body.get("provider") or "gemini"),
                        visual_gen=str(body.get("visual_gen") or "local"),
                        webcam_clips=body.get("webcam_clips") or [],
                        voice_name=str(body.get("voice_name") or "default"),
                        voice_speed=int(body.get("voice_speed") or 100),
                        tts_cmd=body.get("tts_cmd"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/studio/approve":
                    res = controller.studio_gen.approve(
                        str(body.get("draft_dir") or ""),
                        approved_by=str(body.get("approved_by") or "studio-user"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/studio/build":
                    res = controller.studio_gen.start_build(
                        str(body.get("draft_dir") or ""),
                        tts_cmd=body.get("tts_cmd"),
                        skip_web=bool(body.get("skip_web", False)),
                        sync=bool(body.get("sync", False)),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/youtube/oauth/client":
                    res = controller.youtube.save_oauth_client(
                        str(body.get("client_id") or ""),
                        str(body.get("client_secret") or ""),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/youtube/oauth/start":
                    host_hdr = self.headers.get("Host") or f"127.0.0.1:{self.server.server_address[1]}"
                    redirect_uri = f"http://{host_hdr}/api/youtube/oauth/callback"
                    res = controller.youtube.start_oauth_flow(redirect_uri)
                    self._send_json(200, res)
                    return

                if path == "/api/youtube/disconnect":
                    self._send_json(200, controller.youtube.disconnect())
                    return

                if path == "/api/youtube/prepare":
                    res = controller.youtube.prepare_confirmation(
                        project_path=controller.current_project,
                        title=str(body.get("title") or ""),
                        description=str(body.get("description") or ""),
                        tags=body.get("tags"),
                        playlist_id=body.get("playlist_id"),
                        visibility=body.get("visibility"),
                        attach_captions=body.get("attach_captions"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/youtube/upload":
                    res = controller.youtube.execute_upload(
                        confirmed=bool(body.get("confirmed", False)),
                        confirmation_token=body.get("confirmation_token"),
                        sync=bool(body.get("sync", False)),
                    )
                    self._send_json(200, res)
                    return

                if path.startswith("/api/youtube/jobs/") and path.endswith("/cancel"):
                    parts_yt = path.strip("/").split("/")
                    if len(parts_yt) == 5:
                        job_id = urllib.parse.unquote(parts_yt[3])
                        self._send_json(200, controller.youtube.cancel_upload(job_id))
                        return

                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "takes":
                    take_id = urllib.parse.unquote(parts[2])
                    action = parts[3]
                    if action == "keep":
                        self._send_json(200, controller.keep_take(take_id))
                        return
                    if action == "retake":
                        res = controller.retake(
                            take_id,
                            camera=body.get("camera"),
                            mic=body.get("mic"),
                            resolution=body.get("resolution"),
                            width=body.get("width"),
                            height=body.get("height"),
                            fps=int(body.get("fps") or DEFAULT_CAPTURE_FPS),
                            test_source=bool(body.get("test_source", False)),
                        )
                        self._send_json(200, res)
                        return
                    if action == "delete":
                        res = controller.delete_take(take_id, confirmed=bool(body.get("confirmed", False)))
                        self._send_json(200, res)
                        return
                    if action == "add-segment":
                        res = controller.add_take_as_segment(
                            take_id,
                            segment_id=body.get("segment_id"),
                            theme=str(body.get("theme") or "bluegreen"),
                            caption_text=body.get("caption_text"),
                        )
                        self._send_json(200, res)
                        return

                if path == "/api/projects/inspect-delete":
                    self._send_json(200, controller.inspect_delete_project(str(body.get("project") or "")))
                    return

                if path == "/api/projects/trash":
                    res = controller.trash_project(
                        str(body.get("project") or ""),
                        confirm=bool(body.get("confirm", False)),
                        confirm_name=body.get("confirm_name"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/projects/restore":
                    res = controller.restore_project(str(body.get("trash_id") or ""))
                    self._send_json(200, res)
                    return

                if path == "/api/projects/permanent-delete":
                    res = controller.permanent_delete_project(
                        str(body.get("trash_id") or ""),
                        confirm=bool(body.get("confirm", False)),
                        confirm_name=body.get("confirm_name"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/settings/keys/save":
                    prov = str(body.get("provider") or "")
                    raw_key = str(body.get("api_key") or "").strip()
                    base_url = body.get("base_url")
                    model = body.get("model")
                    project_id = body.get("project_id")
                    location = body.get("location")
                    clear_key = bool(body.get("clear_api_key", False))
                    if prov.strip().lower() in ("amd-cloud", "amd", "amd_cloud", "google-cloud", "gcp", "vertex", "google_cloud"):
                        st = set_provider_config(
                            prov,
                            api_key=raw_key or None,
                            base_url=str(base_url) if base_url is not None else None,
                            model=str(model) if model is not None else None,
                            project_id=str(project_id) if project_id is not None else None,
                            location=str(location) if location is not None else None,
                            clear_api_key=clear_key,
                        )
                    elif raw_key:
                        st = set_provider_key(prov, raw_key, base_url=base_url)
                    elif base_url is not None:
                        st = set_provider_base_url(prov, str(base_url))
                    else:
                        raise ProviderConfigError("API key is required.")
                    self._send_json(200, {"provider": st, "providers": list_provider_statuses()})
                    return

                if path == "/api/settings/keys/remove":
                    st = remove_provider_key(str(body.get("provider") or ""))
                    self._send_json(200, {"provider": st, "providers": list_provider_statuses()})
                    return

                if path == "/api/settings/keys/test":
                    tr = test_provider_connection(
                        str(body.get("provider") or ""),
                        api_key=body.get("api_key"),
                        base_url=body.get("base_url"),
                        model=body.get("model"),
                        project_id=body.get("project_id"),
                        location=body.get("location"),
                    )
                    self._send_json(
                        200,
                        {
                            "provider": tr.provider,
                            "label": tr.label,
                            "ok": tr.ok,
                            "status_code": tr.status_code,
                            "message": tr.message,
                            "source": tr.source,
                            "tested_at_utc": tr.tested_at_utc,
                            "models": list(tr.models),
                        },
                    )
                    return

                if path == "/api/settings/local-ai/routing":
                    set_routing_mode(str(body.get("routing_mode") or ""))
                    self._send_json(200, probe_all_local_ai())
                    return

                if path == "/api/settings/local-ai/save":
                    update_local_backend_config(
                        str(body.get("backend") or ""),
                        base_url=body.get("base_url"),
                        model=body.get("model"),
                        checkpoint=body.get("checkpoint"),
                        image_workflow=body.get("image_workflow"),
                        video_workflow=body.get("video_workflow"),
                    )
                    self._send_json(200, probe_all_local_ai())
                    return

                if path == "/api/settings/local-ai/test":
                    bk = str(body.get("backend") or "").strip().lower()
                    url_ovr = body.get("base_url")
                    if bk == "ollama":
                        self._send_json(200, probe_ollama(base_url=url_ovr))
                    elif bk in ("lmstudio", "lm-studio"):
                        self._send_json(200, probe_lmstudio(base_url=url_ovr))
                    elif bk == "comfyui":
                        self._send_json(200, probe_comfyui(base_url=url_ovr))
                    else:
                        raise LocalAIConfigError(f"Unknown local AI backend: {bk!r}")
                    return

                if path == "/api/bank/clip/candidates":
                    self._send_json(
                        200,
                        controller.bank.analyze_clip_for_bank(str(body.get("clip_path") or "")),
                    )
                    return

                if path == "/api/bank/clip/commit":
                    res = controller.bank.commit_bank_from_clip(
                        clip_path=str(body.get("clip_path") or ""),
                        name=str(body.get("name") or ""),
                        gender=str(body.get("gender") or "male"),
                        char_id=body.get("id"),
                        lanes=body.get("lanes") or ("short", "training"),
                        picked_rel_under_assets=body.get("picked_rel_under_assets"),
                        mouth_box=body.get("mouth_box"),
                        role_notes=body.get("role_notes"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/bank/audio/commit":
                    res = controller.bank.commit_bank_voice_from_audio(
                        audio_path=str(body.get("audio_path") or ""),
                        name=str(body.get("name") or ""),
                        gender=str(body.get("gender") or "male"),
                        char_id=body.get("id"),
                        lanes=body.get("lanes") or ("short", "training"),
                        role_notes=body.get("role_notes"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/bank/backup/import":
                    import base64 as _b64

                    raw_b64 = str(body.get("data_base64") or "")
                    fname = str(body.get("filename") or "backup.zip")
                    raw_bytes = _b64.b64decode(raw_b64)
                    res = controller.bank.import_backup_bundle_bytes(fname, raw_bytes)
                    self._send_json(200, res)
                    return

                self._send_json(404, {"error": f"Not found: {path}"})
            except (
                BankError,
                BankValidationError,
                ProjectOpsError,
                ProjectDeleteRefusalError,
                ProviderConfigError,
                LocalAIConfigError,
                CaptureError,
                ApprovalError,
                GenerationError,
                PreviewError,
                YouTubeConfirmationError,
                YouTubeNotConnectedError,
                YouTubeError,
            ) as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    class _LocalHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = sys.platform != "win32"

    srv = _LocalHTTPServer((host, port), _Handler)
    srv.is_tailnet_listener = bool(is_tailnet_listener)  # type: ignore[attr-defined]
    return srv


class StudioServerCluster:
    """Manages CutForge Studio's localhost listener and opt-in Tailscale IPv4 listener.

    NEVER binds 0.0.0.0 or any LAN interface — strictly 127.0.0.1 and (when enabled and
    present) the host's 100.64.0.0/10 Tailscale address on the same port.
    """

    def __init__(
        self,
        controller: CaptureUIController,
        *,
        port: int = 8765,
        max_port_tries: int = 10,
        server_factory: Callable[..., Any] = create_capture_ui_server,
    ) -> None:
        self._lock = threading.RLock()
        self.controller = controller
        self._server_factory = server_factory
        self.tailnet_server: Any | None = None
        self._tailnet_thread: threading.Thread | None = None

        local_srv: Any | None = None
        last_err: OSError | None = None
        tries = 1 if port == 0 else max(1, max_port_tries)
        for offset in range(tries):
            candidate_port = 0 if port == 0 else (port + offset)
            try:
                local_srv = self._server_factory(
                    controller,
                    host="127.0.0.1",
                    port=candidate_port,
                    is_tailnet_listener=False,
                )
                break
            except OSError as exc:
                last_err = exc
        if local_srv is None:
            assert last_err is not None
            raise last_err

        self.local_server = local_srv
        self.port = int(local_srv.server_address[1])
        self.controller.tailscale.port = self.port
        self.controller.tailscale.set_on_state_change(self.sync_tailnet_listener)
        self.sync_tailnet_listener()

    def _stop_tailnet_listener_locked(self) -> None:
        srv = self.tailnet_server
        self.tailnet_server = None
        self._tailnet_thread = None
        self.controller.tailscale.tailnet_bound_ip = None
        self.controller.tailscale.tailnet_bound_port = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass

    def sync_tailnet_listener(self) -> dict[str, Any]:
        """Start or stop the Tailscale 100.x listener to match the current opt-in setting."""
        with self._lock:
            ts = self.controller.tailscale
            ts.tailnet_bind_error = None
            if not ts.is_enabled():
                self._stop_tailnet_listener_locked()
                return ts.get_status()

            ts_ip = ts.detect_tailnet_ip()
            if not ts_ip:
                self._stop_tailnet_listener_locked()
                return ts.get_status()

            if self.tailnet_server is not None and ts.tailnet_bound_ip == ts_ip and ts.tailnet_bound_port == self.port:
                return ts.get_status()

            self._stop_tailnet_listener_locked()
            assert_bind_host_allowed(ts_ip, allow_tailnet=True)
            try:
                ts_srv = self._server_factory(
                    self.controller,
                    host=ts_ip,
                    port=self.port,
                    is_tailnet_listener=True,
                )
            except OSError as exc:
                ts.tailnet_bind_error = str(exc)
                return ts.get_status()

            self.tailnet_server = ts_srv
            ts.tailnet_bound_ip = ts_ip
            ts.tailnet_bound_port = int(getattr(ts_srv, "server_address", (ts_ip, self.port))[1])
            t = threading.Thread(
                target=ts_srv.serve_forever,
                name=f"cutforge-tailnet-{ts_ip}:{self.port}",
                daemon=True,
            )
            t.start()
            self._tailnet_thread = t
            return ts.get_status()

    def close(self) -> None:
        with self._lock:
            self._stop_tailnet_listener_locked()
            try:
                self.local_server.shutdown()
            except Exception:
                pass
            try:
                self.local_server.server_close()
            except Exception:
                pass


def serve_capture_ui(
    *,
    project_path: Path | None = None,
    port: int = 8765,
    workspace_dir: Path | None = None,
    open_browser: bool = True,
    max_port_tries: int = 10,
    tailscale: bool = False,
) -> None:
    """Launch CutForge Capture Studio UI on 127.0.0.1 (+ opt-in Tailscale 100.x listener)."""
    controller = CaptureUIController(
        project_path=project_path,
        workspace_dir=workspace_dir,
        tailscale_session_enable=tailscale,
        tailscale_port=port,
    )
    cluster = StudioServerCluster(controller, port=port, max_port_tries=max_port_tries)
    actual_port = cluster.port
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"CutForge Capture Studio UI running locally at {url}", flush=True)

    ts_status = controller.tailscale.get_status()
    if ts_status["enabled"]:
        if ts_status["live"] and ts_status["url"]:
            print(f"  Tailscale remote access: {ts_status['url']} (token required)", flush=True)
        else:
            print(f"  Tailscale remote access: {ts_status['message']}", flush=True)
        boot_tok = controller.tailscale.consume_cli_bootstrap_token()
        if boot_tok:
            print(f"  One-time remote-access token (shown once): {boot_tok}", flush=True)

    if controller.current_project:
        print(f"  Open project: {controller.current_project}", flush=True)
    else:
        print("  No project open yet — choose a project in the top bar before recording.", flush=True)
    print("  Press Ctrl-C to stop the UI server.", flush=True)

    browser_timer: threading.Timer | None = None
    if open_browser and os.environ.get("CUTFORGE_NO_BROWSER") != "1":
        browser_timer = threading.Timer(0.35, lambda: webbrowser.open(url))
        browser_timer.daemon = True
        browser_timer.start()

    try:
        cluster.local_server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if browser_timer is not None:
            browser_timer.cancel()
        controller.exit_view()
        cluster.close()
