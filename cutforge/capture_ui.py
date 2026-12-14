"""Local browser-based Capture Studio UI and REST API over CutForge's capture engine (v2.3.1).

Strictly local (`127.0.0.1` only), Python stdlib `http.server` only, zero external dependencies.
Uses browser `getUserMedia` + Web Audio API as the live viewfinder and microphone meter, while
delegating all recording, graceful finalization, and take management to `cutforge/capture.py`.
"""

from __future__ import annotations

import http.server
import io
import json
import math
import os
import struct
import sys
import threading
import urllib.parse
import wave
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
    resolve_project_entry,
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
    run_local_model_check,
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
from .live_edit import (
    LiveEditError,
    append_take_as_scene,
    extract_first_frame_thumbnail,
    friendly_error_message,
    list_home_video_cards,
    list_video_scenes,
    reset_segment_edit,
    resolve_video_play_file,
    split_segment_at_playhead,
    undo_last_edit,
    update_segment_edit,
    update_video_style,
)
from .media import atomic_tmp_path
from .pipeline import BuildError, build_project
from .simple_studio_ui import SIMPLE_STUDIO_HTML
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
        self._video_build_state: dict[str, Any] = {
            "running": False,
            "message": "",
            "step": 0,
            "total": 1,
            "done": False,
            "error": None,
        }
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
            live_edit_scene: dict[str, Any] | None = None
            if self.current_project is not None and not interrupted:
                try:
                    live_edit_scene = append_take_as_scene(self.current_project, result.relative_path)
                except Exception:
                    live_edit_scene = None
            return {
                "ok": True,
                "recording": False,
                "take_id": result.output_path.stem,
                "relative_path": result.relative_path,
                "project_path": str(self.current_project) if self.current_project else None,
                "live_edit_scene": live_edit_scene,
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

    # --- Simple Studio & Live Edit actions (v2.14) ---

    def list_home_videos(self) -> dict[str, Any]:
        return {
            "videos": list_home_video_cards(self.workspace_dir),
            "trashed": self.list_trashed_projects(),
        }

    def resolve_home_video_play_file(self, project_path_str: str) -> Path:
        return resolve_video_play_file(self.workspace_dir, project_path_str)

    def delete_home_video(self, project_ref: str, *, confirm: bool = False) -> dict[str, Any]:
        """Soft-delete a home screen video into workspace Recently Deleted (`_trash/`)."""
        if not confirm:
            raise ProjectDeleteRefusalError("Please confirm deleting this video.")
        entry = resolve_project_entry(self.workspace_dir, project_ref)
        res = self.trash_project(entry["path"], confirm=True, confirm_name=entry["name"])
        return {
            "ok": True,
            "trashed": res["trashed"],
            "videos": list_home_video_cards(self.workspace_dir),
            "trashed_videos": self.list_trashed_projects(),
        }

    def restore_home_video(self, trash_id: str) -> dict[str, Any]:
        """Restore a video from Recently Deleted back to its exact original place."""
        res = self.restore_project(trash_id)
        return {
            "ok": True,
            "restored": res["restored"],
            "videos": list_home_video_cards(self.workspace_dir),
            "trashed_videos": self.list_trashed_projects(),
        }

    def delete_home_video_forever(self, trash_id: str, *, confirm: bool = False) -> dict[str, Any]:
        """Permanently delete an already-trashed video from Recently Deleted."""
        if not confirm:
            raise ProjectDeleteRefusalError("Please confirm deleting this video forever.")
        trashed_list = self.list_trashed_projects()
        target = next((item for item in trashed_list if item.get("trash_id") == trash_id), None)
        if target is None:
            raise ProjectDeleteRefusalError("That deleted video was not found in Recently Deleted.")
        res = self.permanent_delete_project(
            trash_id,
            confirm=True,
            confirm_name=str(target.get("name") or target.get("title") or ""),
        )
        return {
            "ok": True,
            "deleted": res["deleted"],
            "videos": list_home_video_cards(self.workspace_dir),
            "trashed_videos": self.list_trashed_projects(),
        }

    def get_video_thumbnail(self, project_path_str: str) -> Path:
        raw_p = Path(project_path_str).resolve()
        if not raw_p.is_file():
            raise LiveEditError("That video file couldn't be opened — try a different one.")
        thumb_dir = raw_p.parent / ".cutforge_thumbs"
        out_png = thumb_dir / f"{raw_p.stem}.thumb.png"
        return extract_first_frame_thumbnail(raw_p, out_png)

    def get_video_scenes(self, project_path_str: str | None = None) -> dict[str, Any]:
        target = Path(project_path_str).resolve() if project_path_str else self.current_project
        if target is None:
            raise LiveEditError("Pick a video first.")
        return list_video_scenes(target)

    def set_video_style(self, style: str, project_path_str: str | None = None) -> dict[str, Any]:
        target = Path(project_path_str).resolve() if project_path_str else self.current_project
        if target is None:
            raise LiveEditError("Pick a video first.")
        return update_video_style(target, style)

    def update_live_edit(
        self,
        *,
        segment_id: str,
        trim_in: float | None = None,
        trim_out: float | None = None,
        speed: float | None = None,
        volume: float | None = None,
        project_path_str: str | None = None,
    ) -> dict[str, Any]:
        target = Path(project_path_str).resolve() if project_path_str else self.current_project
        if target is None:
            raise LiveEditError("Pick a video first.")
        return update_segment_edit(
            target,
            segment_id,
            trim_in=trim_in,
            trim_out=trim_out,
            speed=speed,
            volume=volume,
        )

    def split_live_edit(
        self,
        *,
        segment_id: str,
        playhead: float,
        source_duration: float | None = None,
        project_path_str: str | None = None,
    ) -> dict[str, Any]:
        target = Path(project_path_str).resolve() if project_path_str else self.current_project
        if target is None:
            raise LiveEditError("Pick a video first.")
        return split_segment_at_playhead(
            target,
            segment_id,
            playhead,
            source_duration=source_duration,
        )

    def reset_live_edit(
        self,
        *,
        segment_id: str,
        project_path_str: str | None = None,
    ) -> dict[str, Any]:
        target = Path(project_path_str).resolve() if project_path_str else self.current_project
        if target is None:
            raise LiveEditError("Pick a video first.")
        return reset_segment_edit(target, segment_id)

    def undo_live_edit(self, project_path_str: str | None = None) -> dict[str, Any]:
        target = Path(project_path_str).resolve() if project_path_str else self.current_project
        if target is None:
            raise LiveEditError("Pick a video first.")
        return undo_last_edit(target)

    def start_video_build(self, project_path_str: str | None = None) -> dict[str, Any]:
        target = Path(project_path_str).resolve() if project_path_str else self.current_project
        if target is None:
            raise LiveEditError("Pick a video first.")
        with self._lock:
            if self._video_build_state.get("running"):
                raise LiveEditError("This video is still being made — wait a moment until it finishes.")
            self._video_build_state = {
                "running": True,
                "message": "Adding voices…",
                "step": 0,
                "total": 3,
                "done": False,
                "error": None,
            }

        def _progress(msg: str, cur: int, tot: int) -> None:
            with self._lock:
                self._video_build_state.update({"message": msg, "step": cur, "total": max(1, tot)})

        def _worker() -> None:
            try:
                build_project(target, progress_callback=_progress)
                with self._lock:
                    self._video_build_state.update(
                        {"running": False, "done": True, "message": "Your video is ready!", "error": None}
                    )
            except Exception as exc:
                with self._lock:
                    self._video_build_state.update(
                        {
                            "running": False,
                            "done": False,
                            "message": "Stopped",
                            "error": friendly_error_message(str(exc)),
                        }
                    )

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return self.get_video_build_status()

    def get_video_build_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._video_build_state)

    def generate_voice_preview_wav(self, name: str) -> bytes:
        """Generate a short deterministic local audio preview chime for a voice card."""
        sr = 16000
        dur = 0.85
        n = int(sr * dur)
        base_hz = 220.0 + float(sum(ord(c) for c in (name or "Voice")) % 160)
        buf = io.BytesIO()
        frames = bytearray()
        for i in range(n):
            t = i / float(sr)
            env = math.sin(math.pi * min(1.0, t / dur))
            freq = base_hz * (1.0 if t < 0.4 else 1.25)
            val = int(9500.0 * env * (0.7 * math.sin(2.0 * math.pi * freq * t) + 0.3 * math.sin(2.0 * math.pi * freq * 1.5 * t)))
            frames.extend(struct.pack("<h", max(-32767, min(32767, val))))
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(bytes(frames))
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Local-only HTTP Server (127.0.0.1) + self-contained Capture Studio HTML UI
# ---------------------------------------------------------------------------


CAPTURE_HTML = SIMPLE_STUDIO_HTML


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
            if parsed.path == "/api/videos/play":
                qs = urllib.parse.parse_qs(parsed.query)
                p_arg = (qs.get("path") or [""])[0]
                try:
                    fp = controller.resolve_home_video_play_file(p_arg)
                    self._stream_media_file(fp, attachment=False, head_only=True)
                except PreviewAccessError as exc:
                    self._send_json(403, {"error": str(exc), "friendly_error": friendly_error_message(str(exc))})
                except PreviewNotFoundError as exc:
                    self._send_json(404, {"error": str(exc), "friendly_error": friendly_error_message(str(exc))})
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

            is_root = path in ("/", "/capture", "/index.html", "/editor")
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

            if path in ("/", "/capture", "/index.html", "/editor"):
                html_bytes = CAPTURE_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/videos":
                self._send_json(200, controller.list_home_videos())
                return

            if path == "/api/videos/thumb":
                p_arg = (qs.get("path") or [""])[0]
                try:
                    thumb_fp = controller.get_video_thumbnail(p_arg)
                    self._stream_media_file(thumb_fp, attachment=False)
                except (LiveEditError, OSError) as exc:
                    self._send_json(404, {"error": str(exc), "friendly_error": friendly_error_message(str(exc))})
                return

            if path == "/api/videos/play":
                p_arg = (qs.get("path") or [""])[0]
                try:
                    play_fp = controller.resolve_home_video_play_file(p_arg)
                    self._stream_media_file(play_fp, attachment=False)
                except PreviewAccessError as exc:
                    self._send_json(403, {"error": str(exc), "friendly_error": friendly_error_message(str(exc))})
                except PreviewNotFoundError as exc:
                    self._send_json(404, {"error": str(exc), "friendly_error": friendly_error_message(str(exc))})
                return

            if path == "/api/videos/scenes":
                p_arg = (qs.get("path") or [None])[0]
                try:
                    self._send_json(200, controller.get_video_scenes(p_arg))
                except LiveEditError as exc:
                    self._send_json(400, {"error": str(exc), "friendly_error": friendly_error_message(str(exc))})
                return

            if path == "/api/videos/build-status":
                self._send_json(200, controller.get_video_build_status())
                return

            if path == "/api/voices/preview":
                v_name = (qs.get("name") or ["Sample"])[0]
                wav_bytes = controller.generate_voice_preview_wav(v_name)
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(wav_bytes)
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

            if path == "/api/model/check":
                url_ovr = (qs.get("url") or [None])[0]
                mod_ovr = (qs.get("model") or [None])[0]
                self._send_json(
                    200,
                    run_local_model_check(base_url=url_ovr, configured_model=mod_ovr),
                )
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
                    st = controller.open_project(body.get("path") or body.get("project_path"))
                    self._send_json(200, st)
                    return

                if path == "/api/editor/update":
                    res = controller.update_live_edit(
                        segment_id=str(body.get("segment_id") or ""),
                        trim_in=body.get("trim_in"),
                        trim_out=body.get("trim_out"),
                        speed=body.get("speed"),
                        volume=body.get("volume"),
                        project_path_str=body.get("project_path"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/editor/split":
                    res = controller.split_live_edit(
                        segment_id=str(body.get("segment_id") or ""),
                        playhead=float(body.get("playhead")),
                        source_duration=body.get("source_duration"),
                        project_path_str=body.get("project_path"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/editor/reset":
                    res = controller.reset_live_edit(
                        segment_id=str(body.get("segment_id") or ""),
                        project_path_str=body.get("project_path"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/editor/undo":
                    res = controller.undo_live_edit(project_path_str=body.get("project_path"))
                    self._send_json(200, res)
                    return

                if path == "/api/videos/build":
                    res = controller.start_video_build(project_path_str=body.get("project_path"))
                    self._send_json(200, res)
                    return

                if path == "/api/videos/style":
                    res = controller.set_video_style(
                        str(body.get("style") or ""),
                        project_path_str=body.get("project_path"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/videos/delete":
                    res = controller.delete_home_video(
                        str(body.get("path") or body.get("project") or ""),
                        confirm=bool(body.get("confirm", False)),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/videos/restore":
                    res = controller.restore_home_video(str(body.get("trash_id") or ""))
                    self._send_json(200, res)
                    return

                if path == "/api/videos/delete-forever":
                    res = controller.delete_home_video_forever(
                        str(body.get("trash_id") or ""),
                        confirm=bool(body.get("confirm", False)),
                    )
                    self._send_json(200, res)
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
                        style=str(body.get("style") or "realistic"),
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
                        str(body.get("backend") or "ollama"),
                        base_url=body.get("base_url"),
                        model=body.get("model"),
                        local_model=body.get("local_model"),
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
                LiveEditError,
                BuildError,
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
                self._send_json(400, {"error": str(exc), "friendly_error": friendly_error_message(str(exc))})
            except Exception as exc:
                self._send_json(500, {"error": str(exc), "friendly_error": friendly_error_message(str(exc))})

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
