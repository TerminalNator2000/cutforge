"""Local browser-based Capture Studio UI and REST API over CutForge's capture engine (v2.3.1).

Strictly local (`127.0.0.1` only), Python stdlib `http.server` only, zero external dependencies.
Uses browser `getUserMedia` + Web Audio API as the live viewfinder and microphone meter, while
delegating all recording, graceful finalization, and take management to `cutforge/capture.py`.
"""

from __future__ import annotations

import http.server
import json
import os
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from . import __version__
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
from .media import atomic_tmp_path
from .schema import load_project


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

        if project_path is not None:
            self.open_project(project_path)

    # --- Project lifecycle ---

    def list_workspace_projects(self) -> list[dict[str, str]]:
        """Discover candidate CutForge project JSON files in workspace_dir."""
        found: list[dict[str, str]] = []
        skip = {"takes.json", "request.json", "script-plan.json", "status.json", "generation-report.json", "compile-report.json"}
        for candidate in sorted(self.workspace_dir.rglob("*.json")):
            if candidate.name in skip or candidate.name.endswith((".capture.json", ".report.json", ".timings.json", ".schema.json", ".request.json")):
                continue
            if any(part.endswith(".cache") or part in (".git", "__pycache__", "node_modules") for part in candidate.parts):
                continue
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(raw, dict) and isinstance(raw.get("title"), str) and isinstance(raw.get("segments"), list):
                found.append(
                    {
                        "path": str(candidate.resolve()),
                        "rel": candidate.relative_to(self.workspace_dir).as_posix(),
                        "title": raw["title"],
                    }
                )
        return found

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
        """Mid-take exit hook: if a recording is active, finalize it cleanly via the shared engine."""
        with self._lock:
            if self.active_session is None:
                return {"ok": True, "finalized": False}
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
</style>
</head>
<body>
<header>
  <div class="brand">CutForge <span>Capture Studio</span></div>
  <div class="project-bar">
    <select id="projectSelect" title="Select project"></select>
    <input id="projectPathInput" type="text" placeholder="Path to project.json" size="34">
    <button id="openProjectBtn" type="button">Open Project</button>
    <button id="refreshDevicesBtn" type="button">Refresh Devices</button>
  </div>
</header>

<div id="permissionNotice" class="banner info">
  Your browser will ask for camera and microphone permission to show a live viewfinder and audio level meter. All footage stays 100% local on your machine and never leaves it.
</div>
<div id="noProjectBanner" class="banner warn hidden"></div>
<div id="errorBanner" class="banner err hidden"></div>

<main>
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
  await Promise.all([loadProjects(), loadDevices()]);
  state.app = await api("/api/state");
  renderState();
}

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
    }
  } catch (err) {
    showError(err.message);
  }
});

// Mid-take exit rule: leaving the Capture view finalizes any active recording cleanly
window.addEventListener("pagehide", () => {
  if (state.app && state.app.recording && navigator.sendBeacon) {
    navigator.sendBeacon("/api/capture/exit", "{}");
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
) -> http.server.ThreadingHTTPServer:
    """Create a local-only ThreadingHTTPServer bound to 127.0.0.1 serving the Capture UI."""

    class _Handler(http.server.BaseHTTPRequestHandler):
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

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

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
                self._send_json(200, {"projects": controller.list_workspace_projects()})
                return

            if path == "/api/takes":
                self._send_json(200, {"takes": controller.list_takes()})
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
            try:
                body = self._read_json()
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            try:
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

                self._send_json(404, {"error": f"Not found: {path}"})
            except CaptureError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return http.server.ThreadingHTTPServer((host, port), _Handler)


def serve_capture_ui(
    *,
    project_path: Path | None = None,
    port: int = 8765,
    workspace_dir: Path | None = None,
) -> None:
    """Launch the local-only CutForge Capture Studio web UI on 127.0.0.1."""
    controller = CaptureUIController(
        project_path=project_path,
        workspace_dir=workspace_dir,
    )
    server = create_capture_ui_server(controller, host="127.0.0.1", port=port)
    actual_port = server.server_address[1]
    print(f"CutForge Capture Studio UI running locally at http://127.0.0.1:{actual_port}/", flush=True)
    if controller.current_project:
        print(f"  Open project: {controller.current_project}", flush=True)
    else:
        print("  No project open yet — choose a project in the top bar before recording.", flush=True)
    print("  Press Ctrl-C to stop the local UI server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # Ensure any in-progress take is finalized cleanly on server shutdown
        controller.exit_view()
        server.server_close()
