"""Non-destructive Live Edit operations, human formatting, friendly errors, and Simple Studio video cards (v2.14)."""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import urllib.parse
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .media import FFmpegError, probe_media, run_ffmpeg
from .preview_export import (
    PreviewAccessError,
    PreviewNotFoundError,
    find_finished_video,
    find_finished_video_details,
)
from .project_ops import discover_workspace_projects
from .schema import (
    DEFAULT_VIDEO_STYLE,
    MAX_LIVE_EDIT_SPEED,
    MAX_LIVE_EDIT_VOLUME,
    MIN_LIVE_EDIT_SPEED,
    MIN_LIVE_EDIT_VOLUME,
    get_project_paths,
    normalize_video_style_value,
    safe_filename,
)


class LiveEditError(RuntimeError):
    """Raised when a Live Edit operation cannot be applied."""


_UNDO_LOCK = threading.Lock()
_UNDO_STACKS: dict[str, list[str]] = {}
_MAX_UNDO_DEPTH = 30


def _push_undo_snapshot(project_path: Path, raw_text: str) -> None:
    key = str(project_path.resolve())
    with _UNDO_LOCK:
        stack = _UNDO_STACKS.setdefault(key, [])
        stack.append(raw_text)
        if len(stack) > _MAX_UNDO_DEPTH:
            del stack[:-_MAX_UNDO_DEPTH]


def has_undo(project_path: Path) -> bool:
    key = str(project_path.resolve())
    with _UNDO_LOCK:
        return bool(_UNDO_STACKS.get(key))


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_project_json(project_path: Path) -> tuple[Path, dict[str, Any], str]:
    resolved = project_path.resolve()
    if not resolved.is_file():
        raise LiveEditError("That video couldn't be found — pick another one from Videos.")
    raw_text = resolved.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise LiveEditError("That video file couldn't be opened — try a different one.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise LiveEditError("That video file couldn't be opened — try a different one.")
    return resolved, data, raw_text


def _find_segment_index(data: dict[str, Any], segment_id: str) -> int:
    for idx, seg in enumerate(data.get("segments") or []):
        if isinstance(seg, dict) and str(seg.get("id") or "") == segment_id:
            return idx
    raise LiveEditError(f"Scene '{segment_id}' was not found in this video.")


def _probe_segment_source_duration(project_dir: Path, seg: dict[str, Any]) -> float | None:
    candidates: list[str] = []
    narr_audio = seg.get("narration_audio")
    if isinstance(narr_audio, str) and narr_audio.strip():
        candidates.append(narr_audio.strip())
    vis = seg.get("visual")
    if isinstance(vis, dict):
        src = vis.get("source")
        if isinstance(src, str) and src.strip():
            candidates.append(src.strip())
        comp = vis.get("composite")
        if isinstance(comp, dict) and isinstance(comp.get("presenter"), str):
            candidates.append(comp["presenter"].strip())
    for cand in candidates:
        p = Path(cand)
        if not p.is_absolute():
            p = project_dir / p
        if p.is_file():
            try:
                info = probe_media(p)
                if info.duration is not None and info.duration > 0.0:
                    return round(float(info.duration), 3)
            except FFmpegError:
                continue
    return None


def _normalize_scene_view(project_dir: Path, seg: dict[str, Any], index: int) -> dict[str, Any]:
    """Return a user-friendly scene payload for the Live Edit UI and scene list."""
    seg_id = str(seg.get("id") or f"scene_{index + 1}")
    vis = seg.get("visual") if isinstance(seg.get("visual"), dict) else {}
    raw_src = vis.get("source")
    if not raw_src and isinstance(vis.get("composite"), dict):
        raw_src = vis["composite"].get("presenter")
    rel_src = str(raw_src) if isinstance(raw_src, str) and raw_src.strip() else ""

    source_dur = _probe_segment_source_duration(project_dir, seg)
    trim_in = seg.get("trim_in")
    trim_out = seg.get("trim_out")
    speed = float(seg.get("speed", 1.0)) if seg.get("speed") is not None else 1.0
    volume = float(seg.get("volume", 1.0)) if seg.get("volume") is not None else 1.0

    t_in_eff = float(trim_in) if isinstance(trim_in, (int, float)) else 0.0
    t_out_eff = float(trim_out) if isinstance(trim_out, (int, float)) else (source_dur or 0.0)
    span = max(0.0, t_out_eff - t_in_eff) if t_out_eff > t_in_eff else (source_dur or 0.0)
    eff_dur = round(span / max(0.5, speed), 3) if span > 0 else None

    caption_preview = str(seg.get("narration_text") or seg.get("caption_text") or "").strip()
    if len(caption_preview) > 90:
        caption_preview = caption_preview[:87].rstrip() + "…"
    plain_label = f"Scene {index + 1}"
    if caption_preview:
        plain_label = f"Scene {index + 1} — {caption_preview}"

    return {
        "id": seg_id,
        "index": index + 1,
        "label": plain_label,
        "caption_preview": caption_preview,
        "source_rel": rel_src,
        "source_duration": source_dur,
        "trim_in": round(float(trim_in), 3) if isinstance(trim_in, (int, float)) else None,
        "trim_out": round(float(trim_out), 3) if isinstance(trim_out, (int, float)) else None,
        "speed": round(speed, 4),
        "speed_pct": int(round(speed * 100)),
        "volume": round(volume, 4),
        "volume_pct": int(round(volume * 100)),
        "effective_duration": eff_dur,
        "duration_human": human_duration(eff_dur),
        "is_edited": bool(
            (isinstance(trim_in, (int, float)) and trim_in > 0.0)
            or isinstance(trim_out, (int, float))
            or abs(speed - 1.0) >= 1e-4
            or abs(volume - 1.0) >= 1e-4
        ),
    }


def list_video_scenes(project_path: Path) -> dict[str, Any]:
    """List every scene in a video with its non-destructive Live Edit values."""
    resolved, data, _ = _read_project_json(project_path)
    scenes = [
        _normalize_scene_view(resolved.parent, seg, idx)
        for idx, seg in enumerate(data.get("segments") or [])
        if isinstance(seg, dict)
    ]
    total_dur = sum(s["effective_duration"] for s in scenes if isinstance(s.get("effective_duration"), (int, float)))
    return {
        "title": str(data.get("title") or resolved.parent.name),
        "path": str(resolved),
        "style": normalize_video_style_value(data.get("style")) or DEFAULT_VIDEO_STYLE,
        "scenes": scenes,
        "scene_count": len(scenes),
        "duration_seconds": round(total_dur, 2) if total_dur > 0 else None,
        "duration_human": human_duration(total_dur if total_dur > 0 else None),
        "can_undo": has_undo(resolved),
    }


def update_video_style(project_path: Path, style: str) -> dict[str, Any]:
    """Re-stamp a project's video style ("realistic" or "animation") in place.

    Changing the style before building changes which generated plates the
    build produces and — via the style entry in the segment render cache
    key — guarantees renders from the other style are never reused.
    """
    resolved, data, raw_text = _read_project_json(project_path)
    new_style = normalize_video_style_value(style)
    if new_style is None:
        raise LiveEditError("Video style must be Realistic or Animation.")
    _push_undo_snapshot(resolved, raw_text)
    data["style"] = new_style
    _atomic_write_json(resolved, data)
    result = list_video_scenes(resolved)
    result["ok"] = True
    return result


def update_segment_edit(
    project_path: Path,
    segment_id: str,
    *,
    trim_in: float | None = None,
    trim_out: float | None = None,
    speed: float | None = None,
    volume: float | None = None,
    record_undo: bool = False,
) -> dict[str, Any]:
    """Autosave non-destructive trim/speed/volume edits into the project file.

    Source media files are NEVER modified.
    """
    resolved, data, raw_text = _read_project_json(project_path)
    idx = _find_segment_index(data, segment_id)
    seg = data["segments"][idx]

    if trim_in is not None:
        ti = round(float(trim_in), 3)
        if ti < 0.0:
            raise LiveEditError("Start point cannot be less than zero.")
        if ti == 0.0:
            seg.pop("trim_in", None)
        else:
            seg["trim_in"] = ti

    if trim_out is not None:
        to = round(float(trim_out), 3)
        if to <= 0.0:
            raise LiveEditError("End point must be after the start.")
        seg["trim_out"] = to

    eff_in = seg.get("trim_in")
    eff_out = seg.get("trim_out")
    if isinstance(eff_in, (int, float)) and isinstance(eff_out, (int, float)) and eff_out <= eff_in:
        raise LiveEditError("End point must be after the start point.")

    if speed is not None:
        spd = round(float(speed), 4)
        if not (MIN_LIVE_EDIT_SPEED <= spd <= MAX_LIVE_EDIT_SPEED):
            raise LiveEditError("Speed must be between 50% and 200%.")
        if abs(spd - 1.0) < 1e-4:
            seg.pop("speed", None)
        else:
            seg["speed"] = spd

    if volume is not None:
        vol = round(float(volume), 4)
        if not (MIN_LIVE_EDIT_VOLUME <= vol <= MAX_LIVE_EDIT_VOLUME):
            raise LiveEditError("Volume must be between 0% and 150%.")
        if abs(vol - 1.0) < 1e-4:
            seg.pop("volume", None)
        else:
            seg["volume"] = vol

    if record_undo:
        _push_undo_snapshot(resolved, raw_text)

    _atomic_write_json(resolved, data)
    return {
        "saved": True,
        "scene": _normalize_scene_view(resolved.parent, seg, idx),
        "can_undo": has_undo(resolved),
    }


def reset_segment_edit(project_path: Path, segment_id: str) -> dict[str, Any]:
    """Reset one scene back to untouched defaults (trim_in=None, trim_out=None, speed=1.0, volume=1.0)."""
    resolved, data, raw_text = _read_project_json(project_path)
    idx = _find_segment_index(data, segment_id)
    _push_undo_snapshot(resolved, raw_text)

    seg = data["segments"][idx]
    for field in ("trim_in", "trim_out", "speed", "volume"):
        seg.pop(field, None)

    _atomic_write_json(resolved, data)
    return {
        "saved": True,
        "reset": True,
        "scene": _normalize_scene_view(resolved.parent, seg, idx),
        "can_undo": has_undo(resolved),
    }


def _unique_split_id(existing_ids: set[str], base_id: str) -> str:
    n = 2
    while True:
        cand = f"{base_id}_part{n}"
        if cand not in existing_ids:
            return cand
        n += 1


def split_segment_at_playhead(
    project_path: Path,
    segment_id: str,
    playhead_seconds: float,
    *,
    source_duration: float | None = None,
) -> dict[str, Any]:
    """Split one scene into two consecutive scenes at `playhead_seconds`.

    The two resulting scenes' trimmed spans sum to the exact original span.
    Source media files are NEVER modified.
    """
    resolved, data, raw_text = _read_project_json(project_path)
    idx = _find_segment_index(data, segment_id)
    orig = data["segments"][idx]

    orig_in = round(float(orig["trim_in"]), 3) if isinstance(orig.get("trim_in"), (int, float)) else 0.0
    if isinstance(orig.get("trim_out"), (int, float)):
        orig_out = round(float(orig["trim_out"]), 3)
    elif source_duration is not None and source_duration > 0.0:
        orig_out = round(float(source_duration), 3)
    else:
        probed = _probe_segment_source_duration(resolved.parent, orig)
        if probed is None or probed <= 0.0:
            raise LiveEditError("Couldn't measure this clip's length to split it.")
        orig_out = round(float(probed), 3)

    split_at = round(float(playhead_seconds), 3)
    min_piece = 0.1
    if split_at <= orig_in + min_piece or split_at >= orig_out - min_piece:
        raise LiveEditError("Move the playhead inside the clip before splitting.")

    _push_undo_snapshot(resolved, raw_text)

    existing_ids = {str(s.get("id") or "") for s in data["segments"] if isinstance(s, dict)}
    first_seg = copy.deepcopy(orig)
    second_seg = copy.deepcopy(orig)

    first_seg["trim_in"] = orig_in
    first_seg["trim_out"] = split_at

    second_seg["id"] = _unique_split_id(existing_ids, segment_id)
    second_seg["trim_in"] = split_at
    second_seg["trim_out"] = orig_out

    data["segments"][idx : idx + 1] = [first_seg, second_seg]
    _atomic_write_json(resolved, data)

    return {
        "saved": True,
        "split": True,
        "first": _normalize_scene_view(resolved.parent, first_seg, idx),
        "second": _normalize_scene_view(resolved.parent, second_seg, idx + 1),
        "scenes": list_video_scenes(resolved)["scenes"],
        "can_undo": has_undo(resolved),
    }


def undo_last_edit(project_path: Path) -> dict[str, Any]:
    """Undo the last reversible Live Edit action (Split or Reset)."""
    resolved = project_path.resolve()
    key = str(resolved)
    with _UNDO_LOCK:
        stack = _UNDO_STACKS.get(key)
        if not stack:
            raise LiveEditError("Nothing to undo yet.")
        prev_text = stack.pop()

    tmp = Path(f"{resolved}.tmp")
    tmp.write_text(prev_text, encoding="utf-8")
    os.replace(tmp, resolved)
    info = list_video_scenes(resolved)
    info["undone"] = True
    return info


def append_take_as_scene(project_path: Path, rel_take_path: str) -> dict[str, Any]:
    """Append a newly recorded take as a scene in project.json so Capture-to-Edit opens immediately."""
    resolved, data, raw_text = _read_project_json(project_path)
    norm_rel = rel_take_path.replace("\\", "/")
    existing = data.get("segments") or []
    for idx, seg in enumerate(existing):
        if isinstance(seg, dict):
            vis = seg.get("visual") if isinstance(seg.get("visual"), dict) else {}
            if str(vis.get("source") or "").replace("\\", "/") == norm_rel:
                return _normalize_scene_view(resolved.parent, seg, idx)

    _push_undo_snapshot(resolved, raw_text)
    existing_ids = {str(s.get("id") or "") for s in existing if isinstance(s, dict)}
    n = len(existing) + 1
    while f"take_scene_{n:02d}" in existing_ids:
        n += 1
    seg_id = f"take_scene_{n:02d}"
    new_seg: dict[str, Any] = {
        "id": seg_id,
        "theme": "blue",
        "visual": {"source": norm_rel, "mode": "stretch"},
        "narration_audio": norm_rel,
        "caption_text": f"Recorded take {n}",
    }
    data["segments"].append(new_seg)
    _atomic_write_json(resolved, data)
    return _normalize_scene_view(resolved.parent, new_seg, len(data["segments"]) - 1)


def human_duration(seconds: float | None) -> str:
    """Format duration in warm, human words (Family Standard — no raw decimals)."""
    if seconds is None or seconds <= 0.0:
        return "Just started"
    total = int(round(seconds))
    if total < 1:
        return "less than a second"
    if total == 1:
        return "about 1 second"
    if total < 60:
        return f"about {total} seconds"
    mins, secs = divmod(total, 60)
    if mins < 60:
        m_lbl = "1 minute" if mins == 1 else f"{mins} minutes"
        if secs == 0:
            return m_lbl
        s_lbl = "1 second" if secs == 1 else f"{secs} seconds"
        return f"{m_lbl} {s_lbl}"
    hrs, rem_m = divmod(mins, 60)
    h_lbl = "1 hour" if hrs == 1 else f"{hrs} hours"
    if rem_m == 0:
        return h_lbl
    m_lbl = "1 minute" if rem_m == 1 else f"{rem_m} minutes"
    return f"{h_lbl} {m_lbl}"


def friendly_error_message(raw: str) -> str:
    """Translate technical errors into warm Family-Standard language with zero banned words or codes."""
    text = (raw or "").strip()
    low = text.lower()
    if not text:
        return "Something didn't work — please try again."
    if "not found" in low or "no such file" in low or "missing" in low:
        return "That video file couldn't be opened — try a different one."
    if "camera" in low or "microphone" in low or "dshow" in low or "device" in low:
        return "Your camera or microphone isn't ready — check that it's plugged in and try again."
    if "unapproved" in low or "approve" in low:
        return "Check your draft first and tap 'Looks Good — Continue' before making the video."
    if "already running" in low or "in progress" in low or "active" in low:
        return "This video is still being made — wait a moment until it finishes."
    if "timeout" in low or "connection" in low or "unreachable" in low or "refused" in low:
        return "Couldn't reach the writing helper right now — check Connections in Settings and try again."
    if "auth" in low or "401" in low or "403" in low or "key" in low:
        return "Sign-in needs a quick refresh — open Settings → Connections to reconnect."
    if "quota" in low or "429" in low:
        return "Daily limit reached right now — try again a little later."
    if "playhead" in low or "split" in low:
        return "Move the marker into the middle of the clip before splitting."
    if "end point" in low or "trim_out" in low or "trim_in" in low:
        return "Make sure the end handle stays after the start handle."
    # Fallback: strip technical jargon / stack traces so a family member never sees raw errors
    first_line = text.splitlines()[0][:180]
    if any(
        w in first_line.lower()
        for w in (
            "traceback",
            "errno",
            "http ",
            "ffmpeg",
            "ffprobe",
            "json",
            "render",
            "compile",
            "encode",
            "segment",
            "provider",
            "model",
            "token",
            "preset",
            "export",
            "bank",
            "parameter",
            "configure",
        )
    ):
        return "That didn't go through — check your clip or settings and try again."
    return first_line


def extract_first_frame_thumbnail(project_path: Path, out_png: Path) -> Path:
    """Create or return a cached 16:9 first-frame thumbnail PNG for a video card."""
    resolved = project_path.resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if out_png.is_file() and out_png.stat().st_size > 0:
        return out_png

    media_cand: Path | None = None
    title = resolved.parent.name
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
        title = str(data.get("title") or title)
        found_finished = find_finished_video(resolved)
        if found_finished is not None:
            media_cand = found_finished
        if media_cand is None:
            for seg in data.get("segments") or []:
                if not isinstance(seg, dict):
                    continue
                vis = seg.get("visual") if isinstance(seg.get("visual"), dict) else {}
                src = vis.get("source")
                if not src and isinstance(vis.get("composite"), dict):
                    src = vis["composite"].get("background") or vis["composite"].get("presenter")
                if isinstance(src, str) and src.strip():
                    p = Path(src.strip())
                    if not p.is_absolute():
                        p = resolved.parent / p
                    if p.is_file():
                        media_cand = p
                        break
    except Exception:
        media_cand = None

    if media_cand is not None:
        try:
            info = probe_media(media_cand)
            tmp = Path(f"{out_png}.tmp.png")
            if info.is_image:
                with Image.open(media_cand) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((480, 270))
                    rgb.save(tmp, format="PNG")
            else:
                run_ffmpeg(
                    [
                        "-i",
                        str(media_cand),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=480:270:force_original_aspect_ratio=increase,crop=480:270",
                        "-f",
                        "image2",
                        str(tmp),
                    ],
                    description=f"extract video card thumbnail for {title}",
                )
            if tmp.is_file() and tmp.stat().st_size > 0:
                os.replace(tmp, out_png)
                return out_png
        except Exception:
            pass

    # Clean warm fallback card thumbnail when media isn't on disk yet
    im = Image.new("RGB", (480, 270), (34, 46, 66))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((18, 18, 462, 252), radius=16, fill=(44, 60, 86), outline=(88, 128, 184), width=2)
    draw.polygon([(222, 102), (222, 168), (274, 135)], fill=(125, 211, 252))
    label = (title or "New Video")[:34]
    draw.text((28, 212), label, fill=(232, 240, 252))
    tmp = Path(f"{out_png}.tmp.png")
    im.save(tmp, format="PNG")
    os.replace(tmp, out_png)
    return out_png


def list_home_video_cards(workspace_dir: Path) -> list[dict[str, Any]]:
    """Build Home-screen video cards (plain title, human duration, Draft/Ready/Done status, thumbnail URL)."""
    cards: list[dict[str, Any]] = []
    for item in discover_workspace_projects(workspace_dir):
        proj_path = Path(item["path"]).resolve()
        title = str(item.get("title") or item.get("name") or proj_path.parent.name)
        status = "Draft"
        total_dur: float | None = None
        scene_count = 0
        has_output = False
        finished_path: Path | None = None
        finder_source = "none"
        try:
            data = json.loads(proj_path.read_text(encoding="utf-8"))
            title = str(data.get("title") or title)
            segs = [s for s in (data.get("segments") or []) if isinstance(s, dict)]
            scene_count = len(segs)
            match = find_finished_video_details(proj_path)
            finished_path = match.primary
            finder_source = match.source
            if finished_path is not None:
                status = "Done"
                has_output = True
                try:
                    info = probe_media(finished_path)
                    total_dur = info.duration
                except FFmpegError:
                    total_dur = None
            elif scene_count > 0:
                status = "Ready"
                # Estimate human duration from first probed segments quickly
                dur_sum = 0.0
                for seg in segs:
                    sd = _probe_segment_source_duration(proj_path.parent, seg)
                    if sd:
                        t_in = float(seg.get("trim_in") or 0.0)
                        t_out = float(seg.get("trim_out") or sd)
                        spd = float(seg.get("speed") or 1.0)
                        dur_sum += max(0.0, (min(sd, t_out) - t_in) / max(0.5, spd))
                total_dur = dur_sum if dur_sum > 0 else None
        except Exception:
            pass

        play_url = (
            f"/api/videos/play?path={urllib.parse.quote(str(proj_path), safe='')}"
            if has_output
            else None
        )
        cards.append(
            {
                "name": item.get("name") or proj_path.parent.name,
                "title": title,
                "path": str(proj_path),
                "rel": item.get("rel") or proj_path.name,
                "status": status,
                "scene_count": scene_count,
                "duration_seconds": round(total_dur, 2) if total_dur else None,
                "duration_human": human_duration(total_dur),
                "has_output": has_output,
                "playable_path": str(finished_path) if finished_path is not None else None,
                "finder_source": finder_source,
                "play_url": play_url,
                "thumb_slug": safe_filename(f"{proj_path.parent.name}_{title}"),
            }
        )
    return cards


def check_library_videos(workspace_dir: Path) -> list[dict[str, Any]]:
    """Inspect every video in `workspace_dir` for `cutforge videos check`."""
    rows: list[dict[str, Any]] = []
    for card in list_home_video_cards(workspace_dir):
        found = bool(card.get("has_output") and card.get("playable_path"))
        rows.append(
            {
                "title": card["title"],
                "name": card["name"],
                "project_path": card["path"],
                "status": card["status"],
                "found": found,
                "playable_path": card["playable_path"] if found else "none",
                "finder_source": card.get("finder_source") or "none",
            }
        )
    return rows


def format_videos_check(rows: list[dict[str, Any]], *, workspace_dir: Path | None = None) -> str:
    """Format plain one-line-per-video diagnostic output for `cutforge videos check`."""
    if not rows:
        loc = f" in {workspace_dir.resolve()}" if workspace_dir is not None else ""
        return f"No videos found{loc}."
    lines: list[str] = []
    for row in rows:
        verdict = "found" if row["found"] else "none"
        path_str = row["playable_path"] if row["found"] else "none"
        lines.append(f"{row['title']} | status={row['status']} | playable={verdict} | path={path_str}")
    return "\n".join(lines)


def resolve_video_play_file(workspace_dir: Path, project_path_str: str) -> Path:
    """Resolve the finished playable video file for a home card using the single canonical finder.

    Enforces strict confinement inside `workspace_dir` (raises PreviewAccessError on escape
    and PreviewNotFoundError when the video or its finished file does not exist).
    """
    ws_root = workspace_dir.resolve()
    raw_ref = (project_path_str or "").strip()
    if not raw_ref:
        raise PreviewNotFoundError("That video couldn't be found.")

    cand = Path(raw_ref)
    if not cand.is_absolute():
        cand = (ws_root / cand).resolve()
    else:
        cand = cand.resolve()

    try:
        cand.relative_to(ws_root)
    except ValueError as exc:
        raise PreviewAccessError("That video is outside your videos folder.") from exc

    if not cand.is_file():
        raise PreviewNotFoundError("That video couldn't be found.")

    found = find_finished_video(cand)
    if found is not None:
        resolved_out = found.resolve()
        try:
            resolved_out.relative_to(ws_root)
        except ValueError as exc:
            raise PreviewAccessError("That video is outside your videos folder.") from exc
        return resolved_out

    raise PreviewNotFoundError("This video doesn't have a finished file to play yet.")
