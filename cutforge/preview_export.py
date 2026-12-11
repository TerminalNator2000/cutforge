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

from .schema import get_project_paths, safe_filename

RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$", re.IGNORECASE)
STREAM_CHUNK_BYTES = 65_536
PLAYABLE_VIDEO_EXTS: tuple[str, ...] = (".mp4", ".mov", ".webm")
OUTPUT_SUBDIR_NAMES: tuple[str, ...] = ("exports", "output", "outputs", "renders", "out", "build")
SOURCE_AND_CACHE_DIRS: frozenset[str] = frozenset(
    {
        "clips",
        "takes",
        "sources",
        "source",
        "raw",
        "input",
        "inputs",
        "assets",
        "generated_assets",
        "media",
        "footage",
        "_trash",
        ".cutforge_thumbs",
        "__pycache__",
        ".git",
        "check-frames",
    }
)
_TAKE_OR_CLIP_STEM_RE = re.compile(r"^(?:take|clip|raw|cam|camera|webcam|broll)[-_]?\d+", re.IGNORECASE)
_PREVIEW_HINT_RE = re.compile(r"(?:^|[-_.\s])(preview|proxy|draft|sample|thumb|testsrc)(?:$|[-_.\s])", re.IGNORECASE)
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


@dataclass(frozen=True)
class FinishedVideoMatch:
    """Result from the single canonical finished-video finder shared by Play and Download."""

    primary: Path | None
    web: Path | None
    master: Path | None
    source: str  # "recorded" | "canonical" | "legacy_name" | "exports_subfolder" | "folder_fallback" | "none"


def _add_path_if_str(raw_val: Any, project_dir: Path, out_set: set[Path]) -> None:
    if not isinstance(raw_val, str) or not raw_val.strip():
        return
    p = Path(raw_val.strip())
    resolved = p.resolve() if p.is_absolute() else (project_dir / p).resolve()
    out_set.add(resolved)


def _collect_excluded_source_paths(project_path: Path, raw: dict[str, Any]) -> set[Path]:
    """Collect every path marked as a source clip, take, or input asset so it is NEVER returned as a finished video."""
    project_dir = project_path.resolve().parent
    excluded: set[Path] = set()

    for seg in raw.get("segments") or []:
        if not isinstance(seg, dict):
            continue
        _add_path_if_str(seg.get("narration_audio"), project_dir, excluded)
        mb = seg.get("music_bed")
        if isinstance(mb, dict):
            _add_path_if_str(mb.get("source"), project_dir, excluded)
        vis = seg.get("visual")
        if isinstance(vis, dict):
            _add_path_if_str(vis.get("source"), project_dir, excluded)
            comp = vis.get("composite")
            if isinstance(comp, dict):
                _add_path_if_str(comp.get("background"), project_dir, excluded)
                _add_path_if_str(comp.get("presenter"), project_dir, excluded)
                _add_path_if_str(comp.get("foreground"), project_dir, excluded)

    for list_key in ("webcam_clips", "sources", "source_clips", "takes", "clips", "inputs"):
        items = raw.get(list_key)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, str):
                _add_path_if_str(item, project_dir, excluded)
            elif isinstance(item, dict):
                for fk in ("path", "file", "relative_path", "source", "output_path"):
                    _add_path_if_str(item.get(fk), project_dir, excluded)

    # Exclude any takes registered in clips/takes.json or takes.json
    for takes_file in (project_dir / "clips" / "takes.json", project_dir / "takes.json"):
        if not takes_file.is_file():
            continue
        try:
            tdata = json.loads(takes_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        take_entries = tdata.get("takes") if isinstance(tdata, dict) else (tdata if isinstance(tdata, list) else [])
        if isinstance(take_entries, list):
            for entry in take_entries:
                if isinstance(entry, dict):
                    for fk in ("file", "relative_path", "path", "output_path"):
                        val = entry.get(fk)
                        _add_path_if_str(val, project_dir, excluded)
                        _add_path_if_str(val, takes_file.parent, excluded)

    return excluded


def _sibling_project_outputs(project_path: Path) -> tuple[bool, set[Path]]:
    """Detect whether `project_path.parent` holds multiple CutForge projects and collect sibling outputs."""
    resolved = project_path.resolve()
    project_dir = resolved.parent
    sibling_outputs: set[Path] = set()
    sibling_count = 0
    for cand in project_dir.glob("*.json"):
        if cand.resolve() == resolved:
            continue
        if cand.name.endswith((".report.json", ".capture.json", ".timings.json", ".schema.json", ".request.json")):
            continue
        if cand.name in ("takes.json", "request.json", "script-plan.json", "movie-plan.json", "status.json", "_trash_meta.json"):
            continue
        other = _read_project_json_safe(cand)
        if isinstance(other.get("title"), str) and isinstance(other.get("segments"), list):
            sibling_count += 1
            op = get_project_paths(cand.resolve(), str(other["title"]))
            sibling_outputs.add(op.web_path.resolve())
            sibling_outputs.add(op.master_path.resolve())
    return sibling_count == 0, sibling_outputs


def _is_valid_playable_output(
    cand: Path,
    project_dir: Path,
    excluded_paths: set[Path],
    *,
    allow_take_name: bool = False,
) -> bool:
    try:
        res = cand.resolve()
    except OSError:
        return False
    if not res.is_file():
        return False
    try:
        if res.stat().st_size <= 0:
            return False
    except OSError:
        return False
    if res.suffix.lower() not in PLAYABLE_VIDEO_EXTS:
        return False
    low_name = res.name.lower()
    if low_name.endswith((".tmp", ".part")) or ".tmp." in low_name:
        return False
    try:
        rel_parts = res.relative_to(project_dir).parts
    except ValueError:
        return False
    if res in excluded_paths:
        return False
    for part in rel_parts[:-1]:
        pl = part.lower()
        if pl in SOURCE_AND_CACHE_DIRS or pl.endswith((".cache", ".frames", ".draft")):
            return False
    if not allow_take_name and _TAKE_OR_CLIP_STEM_RE.match(res.stem):
        return False
    return True


def _is_master_filename(path: Path) -> bool:
    low = path.name.lower()
    stem = path.stem.lower()
    return ".master." in low or stem == "master" or stem.endswith(("_master", "-master"))


def _is_web_filename(path: Path) -> bool:
    low = path.name.lower()
    stem = path.stem.lower()
    return ".web." in low or stem == "web" or stem.endswith(("_web", "-web"))


def _rank_finished_candidates(candidates: list[Path]) -> list[Path]:
    """Order playable candidates preferring finished renders over previews/proxies and larger files first."""

    def _sort_key(p: Path) -> tuple[int, int, int, str]:
        is_preview = 1 if _PREVIEW_HINT_RE.search(p.stem) else 0
        is_web = 0 if _is_web_filename(p) else 1
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        return (is_preview, is_web, -size, p.name.lower())

    return sorted(candidates, key=_sort_key)


def _extract_recorded_outputs(
    project_path: Path,
    raw: dict[str, Any],
    excluded_paths: set[Path],
) -> tuple[Path | None, Path | None]:
    """Tier 1: read output paths recorded in project.json or sibling build report JSON."""
    project_dir = project_path.resolve().parent
    web_cands: list[Path] = []
    master_cands: list[Path] = []
    generic_cands: list[Path] = []

    def _consider(raw_val: Any, bucket: str) -> None:
        if not isinstance(raw_val, str) or not raw_val.strip():
            return
        p = Path(raw_val.strip())
        resolved = p.resolve() if p.is_absolute() else (project_dir / p).resolve()
        if not _is_valid_playable_output(resolved, project_dir, excluded_paths, allow_take_name=True):
            return
        if bucket == "master" or _is_master_filename(resolved):
            if resolved not in master_cands:
                master_cands.append(resolved)
        elif bucket == "web" or _is_web_filename(resolved):
            if resolved not in web_cands:
                web_cands.append(resolved)
        else:
            if resolved not in generic_cands:
                generic_cands.append(resolved)

    for dict_key in ("outputs", "build_outputs", "export"):
        sec = raw.get(dict_key)
        if isinstance(sec, dict):
            _consider(sec.get("web"), "web")
            _consider(sec.get("web_path"), "web")
            _consider(sec.get("master"), "master")
            _consider(sec.get("master_path"), "master")
            for gk in ("file", "path", "video", "output", "final"):
                _consider(sec.get(gk), "generic")

    for wk in ("web_path", "web_output", "web_file"):
        _consider(raw.get(wk), "web")
    for mk in ("master_path", "master_output", "master_file"):
        _consider(raw.get(mk), "master")
    for gk in (
        "output_path",
        "output_file",
        "output",
        "finished_file",
        "finished_path",
        "rendered_file",
        "render_path",
        "export_path",
        "video_path",
    ):
        _consider(raw.get(gk), "generic")

    # Also check sibling report JSON recorded outputs when dedicated or matching this project
    title = str(raw.get("title") or project_path.stem).strip()
    paths = get_project_paths(project_path.resolve(), title)
    rep_files: list[Path] = []
    if paths.report_json_path.is_file():
        rep_files.append(paths.report_json_path)
    for rep_p in rep_files:
        rep_data = _read_project_json_safe(rep_p)
        rep_out = rep_data.get("outputs") if isinstance(rep_data.get("outputs"), dict) else {}
        if isinstance(rep_out, dict):
            _consider(rep_out.get("web"), "web")
            _consider(rep_out.get("master"), "master")
            _consider(rep_out.get("file"), "generic")

    best_web = web_cands[0] if web_cands else (generic_cands[0] if generic_cands else None)
    best_master = master_cands[0] if master_cands else None
    return best_web, best_master


def find_finished_video_details(project_path: Path | None) -> FinishedVideoMatch:
    """Single canonical finder for a video's finished playable/downloadable file across all CutForge versions.

    Search order (strictly skipping any file marked as a source clip or take):
      1. Recorded output path in project data (project.json / report JSON).
      2. Known output names in the project folder across versions (current + legacy v2.13.x & earlier).
      3. `exports/` or `output/` (and `outputs/`, `renders/`, `out/`, `build/`) subfolder inside the project folder.
      4. Fallback: any playable video file (.mp4, .mov, .webm) in the project folder,
         preferring the largest finished render over previews or clips.
    """
    if project_path is None:
        return FinishedVideoMatch(primary=None, web=None, master=None, source="none")
    resolved_proj = project_path.resolve()
    if not resolved_proj.is_file():
        return FinishedVideoMatch(primary=None, web=None, master=None, source="none")

    project_dir = resolved_proj.parent
    raw = _read_project_json_safe(resolved_proj)
    title = str(raw.get("title") or resolved_proj.stem).strip()
    paths = get_project_paths(resolved_proj, title)

    excluded_paths = _collect_excluded_source_paths(resolved_proj, raw)
    is_dedicated_dir, sibling_outputs = _sibling_project_outputs(resolved_proj)
    excluded_all = excluded_paths | sibling_outputs

    # --- Tier 1: Recorded output paths in project data ---
    rec_web, rec_master = _extract_recorded_outputs(resolved_proj, raw, excluded_all)
    if rec_web or rec_master:
        return FinishedVideoMatch(
            primary=rec_web or rec_master,
            web=rec_web,
            master=rec_master,
            source="recorded",
        )

    # --- Tier 2: Known output names in the project folder across versions ---
    can_web = paths.web_path.resolve() if _is_valid_playable_output(paths.web_path, project_dir, excluded_all) else None
    can_master = paths.master_path.resolve() if _is_valid_playable_output(paths.master_path, project_dir, excluded_all) else None
    if can_web or can_master:
        return FinishedVideoMatch(
            primary=can_web or can_master,
            web=can_web,
            master=can_master,
            source="canonical",
        )

    # Legacy names in project_dir (stem / folder / slug / generic names / renamed *.web.* or *.master.*)
    slug_under = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    slug_dash = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    stems: list[str] = []
    for st in (safe_filename(title), resolved_proj.stem, project_dir.name if is_dedicated_dir else "", slug_under, slug_dash):
        if st and st not in stems:
            stems.append(st)

    legacy_web_names: list[str] = []
    legacy_master_names: list[str] = []
    legacy_generic_names: list[str] = []
    for st in stems:
        for ext in PLAYABLE_VIDEO_EXTS:
            legacy_web_names.extend([f"{st}.web{ext}", f"{st}_web{ext}", f"{st}-web{ext}"])
            legacy_master_names.extend([f"{st}.master{ext}", f"{st}_master{ext}", f"{st}-master{ext}"])
            legacy_generic_names.extend([f"{st}_final{ext}", f"{st}-final{ext}", f"{st}{ext}"])

    if is_dedicated_dir:
        for ext in PLAYABLE_VIDEO_EXTS:
            legacy_web_names.append(f"web{ext}")
            legacy_master_names.append(f"master{ext}")
            for base in ("final", "output", "render", "export", "video", "movie", "episode"):
                legacy_generic_names.append(f"{base}{ext}")

    leg_web: Path | None = None
    leg_master: Path | None = None

    for nm in legacy_web_names:
        cand = project_dir / nm
        if _is_valid_playable_output(cand, project_dir, excluded_all):
            leg_web = cand.resolve()
            break
    for nm in legacy_master_names:
        cand = project_dir / nm
        if _is_valid_playable_output(cand, project_dir, excluded_all):
            leg_master = cand.resolve()
            break

    # In a dedicated project folder, also match any renamed `*.web.*` / `*.master.*` left by v2.13.x or earlier
    if is_dedicated_dir and (leg_web is None or leg_master is None):
        dir_videos = [
            f.resolve()
            for f in project_dir.iterdir()
            if f.is_file() and _is_valid_playable_output(f, project_dir, excluded_all)
        ]
        if leg_web is None:
            w_hits = _rank_finished_candidates([f for f in dir_videos if _is_web_filename(f)])
            if w_hits:
                leg_web = w_hits[0]
        if leg_master is None:
            m_hits = _rank_finished_candidates([f for f in dir_videos if _is_master_filename(f)])
            if m_hits:
                leg_master = m_hits[0]

    if leg_web is None and leg_master is None:
        for nm in legacy_generic_names:
            cand = project_dir / nm
            if _is_valid_playable_output(cand, project_dir, excluded_all):
                leg_web = cand.resolve()
                break

    if leg_web or leg_master:
        return FinishedVideoMatch(
            primary=leg_web or leg_master,
            web=leg_web,
            master=leg_master,
            source="legacy_name",
        )

    # --- Tier 3: exports/ or output/ subfolder inside the project folder ---
    if is_dedicated_dir:
        sub_videos: list[Path] = []
        for child in sorted(project_dir.iterdir(), key=lambda c: c.name.lower()):
            if not child.is_dir():
                continue
            if child.name.lower() not in OUTPUT_SUBDIR_NAMES:
                continue
            for f in child.rglob("*"):
                if f.is_file() and _is_valid_playable_output(f, project_dir, excluded_all):
                    sub_videos.append(f.resolve())
        if sub_videos:
            ranked_sub = _rank_finished_candidates(sub_videos)
            sub_web = next((f for f in ranked_sub if _is_web_filename(f)), None)
            sub_master = next((f for f in ranked_sub if _is_master_filename(f)), None)
            if sub_web is None and sub_master is None:
                sub_web = ranked_sub[0]
            return FinishedVideoMatch(
                primary=sub_web or sub_master or ranked_sub[0],
                web=sub_web,
                master=sub_master,
                source="exports_subfolder",
            )

        # --- Tier 4: Fallback playable video (.mp4, .mov, .webm) anywhere non-excluded in project_dir ---
        fallback_videos: list[Path] = []
        for f in project_dir.rglob("*"):
            if f.is_file() and _is_valid_playable_output(f, project_dir, excluded_all):
                fallback_videos.append(f.resolve())
        if fallback_videos:
            ranked_fb = _rank_finished_candidates(fallback_videos)
            fb_primary = ranked_fb[0]
            fb_master = fb_primary if _is_master_filename(fb_primary) else None
            fb_web = None if fb_master else fb_primary
            return FinishedVideoMatch(
                primary=fb_primary,
                web=fb_web,
                master=fb_master,
                source="folder_fallback",
            )

    return FinishedVideoMatch(primary=None, web=None, master=None, source="none")


def find_finished_video(project_path: Path | None) -> Path | None:
    """Return the single canonical finished, playable video file for a project (or None)."""
    return find_finished_video_details(project_path).primary


def discover_project_outputs(project_path: Path | None) -> dict[str, Any]:
    """Inspect build outputs (web encode, master, SRT, rendered segments) using the unified finder."""
    if project_path is None or not project_path.is_file():
        return {
            "project_open": False,
            "project_path": None,
            "project_title": None,
            "export_enabled": False,
            "export_disabled_reason": "Open a CutForge project and run a build to enable Export.",
            "default_upload_kind": None,
            "primary_output": None,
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
    match = find_finished_video_details(resolved_proj)

    web_target = match.web if match.web is not None else paths.web_path
    master_target = match.master if match.master is not None else paths.master_path
    web_desc = _file_descriptor(project_dir, web_target, kind="web", label="Web encode (size-capped)", download_kind="web")
    master_desc = _file_descriptor(project_dir, master_target, kind="master", label="Master (high quality)", download_kind="master")
    srt_desc = _file_descriptor(project_dir, paths.srt_path, kind="srt", label="Captions (SRT)", download_kind=None)

    # Ensure descriptors strictly reflect the unified finder (never marking an excluded source clip as exists)
    if match.web is None:
        web_desc["exists"] = False
        web_desc["size_bytes"] = 0
    if match.master is None:
        master_desc["exists"] = False
        master_desc["size_bytes"] = 0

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
    export_enabled = match.primary is not None
    default_upload_kind = "web" if has_web else ("master" if has_master else None)
    primary_desc = web_desc if has_web else (master_desc if has_master else None)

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
        "primary_output": primary_desc,
        "finder_source": match.source,
        "outputs": {
            "web": web_desc,
            "master": master_desc,
            "srt": srt_desc,
        },
        "segments": segments_list,
        "export_items": export_items,
        "metadata": _load_prefill_metadata(resolved_proj, raw),
    }


def resolve_export_download_path(project_path: Path, kind: str = "default") -> Path:
    """Resolve the exact on-disk file for Export -> Download using the single canonical finder."""
    resolved_proj = project_path.resolve()
    match = find_finished_video_details(resolved_proj)
    clean_kind = (kind or "default").strip().lower()
    if clean_kind == "default":
        target = match.primary
    elif clean_kind == "web":
        target = match.web
    elif clean_kind == "master":
        target = match.master
    else:
        raise PreviewAccessError(f"Unknown download kind {kind!r}; expected 'web', 'master', or 'default'.")

    if target is None or not target.is_file():
        raise PreviewNotFoundError(f"Export file not found for {clean_kind!r}.")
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
