"""In-app Preview HTTP Range serving, build output discovery, and Export downloads (v2.5).

Acts strictly on files already produced by CutForge builds:
- Preview never modifies, renames, or re-encodes files.
- Export downloads serve exact on-disk MP4 files with Content-Disposition: attachment.
- Path confinement refuses any request outside the active project directory.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import get_project_paths

RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$", re.IGNORECASE)
STREAM_CHUNK_BYTES = 65_536
EXCLUDED_ARCHIVE_NAMES = {
    "youtube_token.json",
    "youtube_oauth_client.json",
    "token.json",
    "credentials.json",
}


class PreviewError(RuntimeError):
    """Base error for Preview / Export operations."""


class PreviewAccessError(PreviewError):
    """Raised when a requested path escapes the active project directory (HTTP 403)."""


class PreviewNotFoundError(PreviewError):
    """Raised when a requested media file does not exist on disk (HTTP 404)."""


class RangeNotSatisfiableError(PreviewError):
    """Raised when an HTTP Range header cannot be satisfied for the file size (HTTP 416)."""

    def __init__(self, file_size: int) -> None:
        self.file_size = file_size
        super().__init__(f"Requested range not satisfiable for file of size {file_size} bytes.")


@dataclass(frozen=True)
class ByteRange:
    start: int
    end: int
    total: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    @property
    def content_range_header(self) -> str:
        return f"bytes {self.start}-{self.end}/{self.total}"


def guess_media_content_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".webm":
        return "video/webm"
    if ext == ".mov":
        return "video/quicktime"
    if ext == ".srt":
        return "application/x-subrip; charset=utf-8"
    if ext == ".wav":
        return "audio/wav"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def parse_byte_range(range_header: str, file_size: int) -> ByteRange:
    """Parse a single RFC 9110 `bytes=start-end` Range header against `file_size`."""
    if file_size <= 0:
        raise RangeNotSatisfiableError(file_size)

    raw = range_header.strip()
    # If multiple comma-separated ranges are requested, satisfy the first range cleanly
    if "," in raw:
        raw = raw.split(",", 1)[0].strip()

    m = RANGE_HEADER_RE.match(raw)
    if not m:
        raise RangeNotSatisfiableError(file_size)

    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        raise RangeNotSatisfiableError(file_size)

    if not start_s:
        # Suffix byte range: bytes=-N
        suffix = int(end_s)
        if suffix <= 0:
            raise RangeNotSatisfiableError(file_size)
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_s)
        if start >= file_size:
            raise RangeNotSatisfiableError(file_size)
        if not end_s:
            end = file_size - 1
        else:
            end = min(int(end_s), file_size - 1)
        if end < start:
            raise RangeNotSatisfiableError(file_size)

    return ByteRange(start=start, end=end, total=file_size)


def resolve_project_media_path(project_path: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `project_path.parent`; refuse any path traversal."""
    if not rel_path or not isinstance(rel_path, str) or not rel_path.strip():
        raise PreviewAccessError("Missing media file path.")

    project_dir = project_path.resolve().parent
    raw = rel_path.strip()
    cand_raw = Path(raw)

    # Reject absolute paths or Windows drive-relative tricks that point outside project_dir
    if cand_raw.is_absolute():
        resolved = cand_raw.resolve()
    else:
        resolved = (project_dir / cand_raw).resolve()

    try:
        if not resolved.is_relative_to(project_dir):
            raise PreviewAccessError(
                f"Access refused: requested path '{raw}' lies outside the current project directory."
            )
    except ValueError:
        raise PreviewAccessError(
            f"Access refused: requested path '{raw}' lies outside the current project directory."
        ) from None

    # Never serve credentials or token files even if someone dropped one inside a project directory
    if resolved.name.lower() in EXCLUDED_ARCHIVE_NAMES:
        raise PreviewAccessError(f"Access refused: '{resolved.name}' cannot be served via preview.")

    if not resolved.is_file():
        raise PreviewNotFoundError(f"File not found: {raw}")

    return resolved


def _read_project_json_safe(project_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(project_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _load_prefill_metadata(project_path: Path, raw_project: dict[str, Any]) -> dict[str, Any]:
    """Extract YouTube pre-upload form prefills (title, description, tags) from project or parent draft."""
    title = str(raw_project.get("title") or project_path.stem).strip()
    description = ""
    tags: list[str] = []

    if isinstance(raw_project.get("description"), str):
        description = raw_project["description"].strip()
    yt_meta = raw_project.get("youtube")
    if isinstance(yt_meta, dict):
        if not description and isinstance(yt_meta.get("description_draft"), str):
            description = yt_meta["description_draft"].strip()
        if isinstance(yt_meta.get("tags"), list):
            tags = [str(t).strip() for t in yt_meta["tags"] if str(t).strip()]
    if not tags and isinstance(raw_project.get("tags"), list):
        tags = [str(t).strip() for t in raw_project["tags"] if str(t).strip()]

    # If project lives inside `<draft>/compiled/project.json`, also read sibling `../script-plan.json`
    if not description or not tags:
        plan_cand = project_path.resolve().parent.parent / "script-plan.json"
        if plan_cand.is_file():
            try:
                plan_data = json.loads(plan_cand.read_text(encoding="utf-8"))
                p_yt = plan_data.get("youtube") if isinstance(plan_data, dict) else None
                if isinstance(p_yt, dict):
                    if not description and isinstance(p_yt.get("description_draft"), str):
                        description = p_yt["description_draft"].strip()
                    if not tags and isinstance(p_yt.get("tags"), list):
                        tags = [str(t).strip() for t in p_yt["tags"] if str(t).strip()]
            except (OSError, json.JSONDecodeError):
                pass

    return {
        "title": title,
        "description": description,
        "tags": tags,
    }


def _file_descriptor(
    project_dir: Path,
    path: Path,
    *,
    kind: str,
    label: str,
    download_kind: str | None = None,
) -> dict[str, Any]:
    exists = path.is_file()
    try:
        rel = path.resolve().relative_to(project_dir).as_posix()
    except ValueError:
        rel = path.name
    size = path.stat().st_size if exists else 0
    import urllib.parse

    preview_url = f"/api/preview/file?path={urllib.parse.quote(rel, safe='/')}"
    download_url = f"/api/export/download?kind={download_kind}" if download_kind else None
    return {
        "kind": kind,
        "label": label,
        "filename": path.name,
        "rel_path": rel,
        "exists": exists,
        "size_bytes": size,
        "preview_url": preview_url,
        "download_url": download_url,
    }


def discover_project_outputs(project_path: Path | None) -> dict[str, Any]:
    """Inspect build outputs (web encode, master, SRT, rendered segments) for the open project."""
    if project_path is None or not project_path.is_file():
        return {
            "project_open": False,
            "project_path": None,
            "project_title": None,
            "export_enabled": False,
            "export_disabled_reason": "Open a CutForge project and run a build to enable Export.",
            "default_upload_kind": None,
            "outputs": {"web": None, "master": None, "srt": None},
            "segments": [],
            "export_items": [],
            "metadata": {"title": "", "description": "", "tags": []},
        }

    resolved_proj = project_path.resolve()
    project_dir = resolved_proj.parent
    raw = _read_project_json_safe(resolved_proj)
    title = str(raw.get("title") or resolved_proj.stem).strip()
    paths = get_project_paths(resolved_proj, title)

    web_desc = _file_descriptor(project_dir, paths.web_path, kind="web", label="Web encode (size-capped)", download_kind="web")
    master_desc = _file_descriptor(project_dir, paths.master_path, kind="master", label="Master (high quality)", download_kind="master")
    srt_desc = _file_descriptor(project_dir, paths.srt_path, kind="srt", label="Captions (SRT)", download_kind=None)

    # Discover rendered segment MP4s from <project>.cache/segments/
    segments_list: list[dict[str, Any]] = []
    seg_cache_dir = paths.cache_dir / "segments"
    report_cache_keys: dict[str, str] = {}
    if paths.report_json_path.is_file():
        try:
            rep = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            for entry in rep.get("segments") or []:
                if isinstance(entry, dict) and entry.get("id") and entry.get("cache_key"):
                    report_cache_keys[str(entry["id"])] = str(entry["cache_key"])
        except (OSError, json.JSONDecodeError):
            pass

    seen_seg_files: set[Path] = set()
    if seg_cache_dir.is_dir():
        # Prefer active segments from the latest report in timeline order first
        for seg_id, ckey in report_cache_keys.items():
            cand = seg_cache_dir / f"{seg_id}_{ckey}.mp4"
            if cand.is_file():
                seen_seg_files.add(cand.resolve())
                desc = _file_descriptor(project_dir, cand, kind="segment", label=f"Segment: {seg_id}")
                desc["segment_id"] = seg_id
                segments_list.append(desc)
        # Include any additional rendered segment MP4s in cache/segments/
        for mp4 in sorted(seg_cache_dir.glob("*.mp4")):
            if mp4.resolve() in seen_seg_files:
                continue
            seg_id = mp4.stem.rsplit("_", 1)[0] if "_" in mp4.stem else mp4.stem
            desc = _file_descriptor(project_dir, mp4, kind="segment", label=f"Segment: {seg_id}")
            desc["segment_id"] = seg_id
            segments_list.append(desc)

    has_web = bool(web_desc["exists"])
    has_master = bool(master_desc["exists"])
    export_enabled = has_web or has_master
    default_upload_kind = "web" if has_web else ("master" if has_master else None)

    export_items = [
        {
            "id": "download_web",
            "label": "Download — Web encode",
            "enabled": has_web,
            "default": True,
            "download_url": web_desc["download_url"] if has_web else None,
            "filename": web_desc["filename"],
        },
        {
            "id": "download_master",
            "label": "Download — Master",
            "enabled": has_master,
            "default": False,
            "download_url": master_desc["download_url"] if has_master else None,
            "filename": master_desc["filename"],
        },
        {
            "id": "upload_youtube",
            "label": "Upload to YouTube…",
            "enabled": export_enabled,
            "default": False,
            "upload_kind": default_upload_kind,
        },
    ]

    return {
        "project_open": True,
        "project_path": str(resolved_proj),
        "project_title": title,
        "export_enabled": export_enabled,
        "export_disabled_reason": (
            None
            if export_enabled
            else "Build the project first to enable Export (no master or web encode exists yet)."
        ),
        "default_upload_kind": default_upload_kind,
        "outputs": {
            "web": web_desc,
            "master": master_desc,
            "srt": srt_desc,
        },
        "segments": segments_list,
        "export_items": export_items,
        "metadata": _load_prefill_metadata(resolved_proj, raw),
    }


def resolve_export_download_path(project_path: Path, kind: str) -> Path:
    """Resolve the exact on-disk file for Export -> Download (`web` or `master`)."""
    raw = _read_project_json_safe(project_path.resolve())
    title = str(raw.get("title") or project_path.stem).strip()
    paths = get_project_paths(project_path.resolve(), title)
    clean_kind = (kind or "").strip().lower()
    if clean_kind == "web":
        target = paths.web_path
    elif clean_kind == "master":
        target = paths.master_path
    else:
        raise PreviewAccessError(f"Unknown download kind {kind!r}; expected 'web' or 'master'.")

    if not target.is_file():
        raise PreviewNotFoundError(f"Export file not found: {target.name}")
    return target


def export_project_archive(project_path: Path, out_zip: Path) -> Path:
    """Package a project directory for sharing while structurally excluding any OAuth/credential files."""
    resolved_proj = project_path.resolve()
    project_dir = resolved_proj.parent
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = Path(f"{out_zip}.tmp")

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(project_dir):
            dirnames[:] = [
                d for d in sorted(dirnames)
                if d not in ("__pycache__", ".git", "credentials") and not d.endswith(".cache")
            ]
            for fn in sorted(filenames):
                low = fn.lower()
                if low in EXCLUDED_ARCHIVE_NAMES or low.endswith(".tmp") or low.startswith("client_secret"):
                    continue
                full = Path(dirpath) / fn
                if full.resolve() == out_zip.resolve() or full.resolve() == tmp_zip.resolve():
                    continue
                rel = full.relative_to(project_dir).as_posix()
                zf.write(full, arcname=rel)

    os.replace(tmp_zip, out_zip)
    return out_zip
