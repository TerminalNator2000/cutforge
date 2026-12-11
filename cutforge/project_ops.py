"""Guarded Project Delete, Trash, Restore, Permanent Delete & Audit Log (v2.9.0).

Rules enforced identically across UI and CLI:
- Two-step safeguard: every trash or permanent-delete requires `confirm=True` AND
  an exact `confirm_name` matching the project name/title (no single-call delete path).
- Soft delete first: moves the project into `<workspace>/_trash/<project>-<timestamp>/`.
- Restore brings the trashed project back to its exact original location intact.
- Permanent delete is allowed ONLY on already-trashed projects, with its own confirmation.
- Active build refusal: refuses to trash/delete while a build is running on the project.
- Cross-project reference warning: detects other projects referencing assets inside this project.
- Audit log: every delete / restore / permanent-delete appends a timestamped redacted entry
  to `<workspace>/_cutforge_ops.log` (never contains API keys or tokens).
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .provider_config import redact_all_keys
from .schema import get_project_paths, safe_filename


TRASH_DIR_NAME = "_trash"
TRASH_META_FILENAME = "_trash_meta.json"
OPS_LOG_FILENAME = "_cutforge_ops.log"

_SKIP_JSON_NAMES = {
    "takes.json",
    "request.json",
    "script-plan.json",
    "movie-plan.json",
    "status.json",
    "generation-report.json",
    "compile-report.json",
    TRASH_META_FILENAME,
}
_SKIP_DIR_PARTS = {TRASH_DIR_NAME, ".git", "__pycache__", "node_modules", "bank", "dist", "build", "output"}


class ProjectOpsError(RuntimeError):
    """Base error for project delete / restore / purge operations."""


class ProjectDeleteRefusalError(ProjectOpsError):
    """Raised when a delete is refused (missing confirmation, active build, not trashed, etc.)."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp_compact() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y%m%d-%H%M%S") + f"-{now.microsecond // 1000:03d}"


def get_trash_dir(workspace_dir: Path) -> Path:
    return (workspace_dir.resolve() / TRASH_DIR_NAME).resolve()


def get_ops_log_path(workspace_dir: Path) -> Path:
    return (workspace_dir.resolve() / OPS_LOG_FILENAME).resolve()


def append_ops_log(
    workspace_dir: Path,
    *,
    action: str,
    project_name: str,
    path: Path | str,
    detail: str = "",
) -> Path:
    """Append a single redacted audit line to `<workspace>/_cutforge_ops.log`."""
    log_path = get_ops_log_path(workspace_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = _utc_now_iso()
    entry = f"{ts} | {action.upper()} | project={project_name} | path={path}"
    if detail:
        entry += f" | {detail}"
    safe_line = redact_all_keys(entry) + "\n"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(safe_line)
    return log_path


def _is_cutforge_project_json(path: Path) -> dict[str, Any] | None:
    if path.name in _SKIP_JSON_NAMES:
        return None
    if path.name.endswith((".capture.json", ".report.json", ".timings.json", ".schema.json", ".request.json")):
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(raw, dict) and isinstance(raw.get("title"), str) and isinstance(raw.get("segments"), list):
        return raw
    return None


def _dir_size_and_count(path: Path) -> tuple[int, int]:
    if path.is_file():
        try:
            return path.stat().st_size, 1
        except OSError:
            return 0, 0
    total = 0
    count = 0
    if path.is_dir():
        for f in path.rglob("*"):
            if f.is_file():
                try:
                    total += f.stat().st_size
                    count += 1
                except OSError:
                    pass
    return total, count


def _project_display_name(project_path: Path, raw: dict[str, Any]) -> str:
    """Return a stable, human-friendly identifier for a project (folder name if project.json, else stem)."""
    if project_path.name.lower() == "project.json":
        return project_path.parent.name
    return project_path.stem


def discover_workspace_projects(workspace_dir: Path) -> list[dict[str, Any]]:
    """List all active CutForge projects inside `workspace_dir` (excluding `_trash/`)."""
    root = workspace_dir.resolve()
    found: list[dict[str, Any]] = []
    if not root.is_dir():
        return found

    for candidate in sorted(root.rglob("*.json")):
        try:
            rel_parts = candidate.relative_to(root).parts
        except ValueError:
            continue
        if any(part in _SKIP_DIR_PARTS or part.endswith((".cache", ".frames")) for part in rel_parts):
            continue
        raw = _is_cutforge_project_json(candidate)
        if raw is None:
            continue
        found.append(
            {
                "name": _project_display_name(candidate, raw),
                "title": str(raw["title"]),
                "path": str(candidate.resolve()),
                "rel": candidate.relative_to(root).as_posix(),
                "dir": str(candidate.parent.resolve()),
            }
        )
    return found


def resolve_project_entry(workspace_dir: Path, project_ref: str | Path) -> dict[str, Any]:
    """Resolve a project by path, relative path, name, or title inside `workspace_dir`."""
    root = workspace_dir.resolve()
    ref_str = str(project_ref).strip()
    if not ref_str:
        raise ProjectOpsError("Project name or path is required.")

    projects = discover_workspace_projects(root)

    # 1. Exact path / relative path match
    cand_path = Path(ref_str)
    if not cand_path.is_absolute():
        cand_resolved = (root / cand_path).resolve()
    else:
        cand_resolved = cand_path.resolve()

    for proj in projects:
        p = Path(proj["path"]).resolve()
        if p == cand_resolved or p.parent == cand_resolved:
            return proj
        if proj["rel"].lower() == ref_str.replace("\\", "/").lower():
            return proj

    # 2. Exact name or title match (case-insensitive)
    matches = [
        proj
        for proj in projects
        if proj["name"].lower() == ref_str.lower() or proj["title"].lower() == ref_str.lower()
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        rels = ", ".join(m["rel"] for m in matches)
        raise ProjectOpsError(f"Ambiguous project name {ref_str!r}; matches: {rels}. Specify its relative path.")

    raise ProjectOpsError(f"Project {ref_str!r} not found in workspace {root}.")


def _collect_project_asset_paths(project_path: Path, raw: dict[str, Any]) -> list[Path]:
    """Extract all resolved file paths referenced by segments of a project.json."""
    base = project_path.parent.resolve()
    refs: list[Path] = []

    def _add(raw_p: Any) -> None:
        if not isinstance(raw_p, str) or not raw_p.strip():
            return
        p = Path(raw_p.strip())
        resolved = p.resolve() if p.is_absolute() else (base / p).resolve()
        refs.append(resolved)

    for seg in raw.get("segments") or []:
        if not isinstance(seg, dict):
            continue
        _add(seg.get("narration_audio"))
        _add(seg.get("timings"))
        mb = seg.get("music_bed")
        if isinstance(mb, dict):
            _add(mb.get("source"))
        vis = seg.get("visual")
        if isinstance(vis, dict):
            _add(vis.get("source"))
            comp = vis.get("composite")
            if isinstance(comp, dict):
                _add(comp.get("background"))
                _add(comp.get("presenter"))
                _add(comp.get("foreground"))
    return refs


def _determine_project_removal_targets(
    workspace_dir: Path,
    project_path: Path,
    raw: dict[str, Any],
    all_projects: list[dict[str, Any]],
) -> tuple[str, list[Path]]:
    """Determine whether to move the whole dedicated folder or only this project's files."""
    root = workspace_dir.resolve()
    p_dir = project_path.parent.resolve()
    same_dir_projects = [
        pr for pr in all_projects if Path(pr["path"]).resolve().parent == p_dir
    ]
    # Dedicated folder if not workspace root itself and only this project lives inside it
    if p_dir != root and len(same_dir_projects) == 1:
        return "folder", [p_dir]

    # Shared folder: collect only this project's JSON + generated cache/frames/renders/reports
    paths = get_project_paths(project_path, str(raw["title"]))
    candidates = [
        project_path.resolve(),
        paths.cache_dir,
        paths.frames_dir,
        paths.master_path,
        paths.web_path,
        paths.srt_path,
        paths.report_json_path,
        paths.report_txt_path,
        project_path.parent / ".cutforge_thumbs" / f"{project_path.stem}.thumb.png",
    ]
    targets = [c.resolve() for c in candidates if c.exists()]
    return "artifacts", targets


def _find_cross_project_references(
    target_project_path: Path,
    removal_targets: list[Path],
    all_projects: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Detect any OTHER project referencing assets located inside `removal_targets`."""
    refs_found: list[dict[str, str]] = []
    target_res = target_project_path.resolve()

    def _is_inside_targets(p: Path) -> bool:
        for t in removal_targets:
            if p == t or t in p.parents:
                return True
        return False

    for other in all_projects:
        other_path = Path(other["path"]).resolve()
        if other_path == target_res:
            continue
        other_raw = _is_cutforge_project_json(other_path)
        if other_raw is None:
            continue
        for asset_p in _collect_project_asset_paths(other_path, other_raw):
            if _is_inside_targets(asset_p):
                refs_found.append(
                    {
                        "referencing_project": other["name"],
                        "referencing_title": other["title"],
                        "referencing_path": other["rel"],
                        "referenced_asset": str(asset_p),
                    }
                )
    return refs_found


def inspect_project_for_delete(
    workspace_dir: Path,
    project_ref: str | Path,
    *,
    active_build_checker: Callable[[Path], bool] | None = None,
) -> dict[str, Any]:
    """Inspect a project before deletion: list files, cache, renders, total size, active build & refs."""
    root = workspace_dir.resolve()
    all_projects = discover_workspace_projects(root)
    entry = resolve_project_entry(root, project_ref)
    proj_path = Path(entry["path"]).resolve()
    raw = _is_cutforge_project_json(proj_path)
    if raw is None:
        raise ProjectOpsError(f"Could not read project JSON: {proj_path}")

    scope, targets = _determine_project_removal_targets(root, proj_path, raw, all_projects)
    paths = get_project_paths(proj_path, str(raw["title"]))

    total_bytes = 0
    total_files = 0
    for t in targets:
        b, c = _dir_size_and_count(t)
        total_bytes += b
        total_files += c

    cache_bytes, _ = _dir_size_and_count(paths.cache_dir) if paths.cache_dir.exists() else (0, 0)
    renders: list[dict[str, Any]] = []
    for rp in (paths.master_path, paths.web_path, paths.srt_path):
        if rp.is_file():
            renders.append({"name": rp.name, "size_bytes": rp.stat().st_size})

    active_build = False
    if active_build_checker is not None:
        for t in targets:
            if active_build_checker(t if t.is_dir() else t.parent):
                active_build = True
                break

    cross_refs = _find_cross_project_references(proj_path, targets, all_projects)

    return {
        "name": entry["name"],
        "title": entry["title"],
        "path": str(proj_path),
        "rel": entry["rel"],
        "scope": scope,
        "targets": [str(t) for t in targets],
        "file_count": total_files,
        "total_bytes": total_bytes,
        "cache_exists": paths.cache_dir.exists(),
        "cache_bytes": cache_bytes,
        "renders": renders,
        "active_build": active_build,
        "cross_references": cross_refs,
    }


def _confirm_matches(confirm_name: str | None, expected_name: str, expected_title: str) -> bool:
    if not confirm_name or not str(confirm_name).strip():
        return False
    given = str(confirm_name).strip()
    return given == expected_name or given == expected_title


def trash_project(
    workspace_dir: Path,
    project_ref: str | Path,
    *,
    confirm: bool = False,
    confirm_name: str | None = None,
    active_build_checker: Callable[[Path], bool] | None = None,
) -> dict[str, Any]:
    """Soft-delete a project into `<workspace>/_trash/<name>-<timestamp>/` with two-step safeguard."""
    root = workspace_dir.resolve()
    info = inspect_project_for_delete(root, project_ref, active_build_checker=active_build_checker)

    if info["active_build"]:
        raise ProjectDeleteRefusalError(
            f"Cannot delete project '{info['name']}' while a build is currently running on it. "
            "Wait for the build to finish or cancel it first."
        )

    if not confirm or not _confirm_matches(confirm_name, info["name"], info["title"]):
        raise ProjectDeleteRefusalError(
            f"Two-step delete confirmation required: pass confirm=True and type exact project name "
            f"'{info['name']}' (or '{info['title']}') to move it to trash."
        )

    trash_root = get_trash_dir(root)
    trash_root.mkdir(parents=True, exist_ok=True)
    trash_id = f"{safe_filename(info['name'])}-{_utc_stamp_compact()}"
    entry_dir = trash_root / trash_id
    payload_dir = entry_dir / "payload"
    payload_dir.mkdir(parents=True, exist_ok=True)

    moved_records: list[dict[str, str]] = []
    for idx, src_str in enumerate(info["targets"]):
        src = Path(src_str)
        if not src.exists():
            continue
        dest_name = f"{idx:02d}_{src.name}"
        dest = payload_dir / dest_name
        shutil.move(str(src), str(dest))
        moved_records.append({"original_path": str(src), "payload_name": dest_name})

    meta = {
        "trash_id": trash_id,
        "name": info["name"],
        "title": info["title"],
        "original_project_path": info["path"],
        "original_rel": info["rel"],
        "scope": info["scope"],
        "total_bytes": info["total_bytes"],
        "file_count": info["file_count"],
        "trashed_at_utc": _utc_now_iso(),
        "moved": moved_records,
    }
    meta_path = entry_dir / TRASH_META_FILENAME
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    append_ops_log(
        root,
        action="TRASH",
        project_name=info["name"],
        path=entry_dir,
        detail=f"original={info['path']} bytes={info['total_bytes']}",
    )
    return meta


def list_trashed_projects(workspace_dir: Path) -> list[dict[str, Any]]:
    """Return all trashed projects in `<workspace>/_trash/`, newest first."""
    trash_root = get_trash_dir(workspace_dir)
    if not trash_root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for sub in sorted(trash_root.iterdir(), reverse=True):
        if not sub.is_dir():
            continue
        meta_p = sub / TRASH_META_FILENAME
        if not meta_p.is_file():
            continue
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                meta["trash_path"] = str(sub.resolve())
                entries.append(meta)
        except (OSError, json.JSONDecodeError):
            continue
    return entries


def _resolve_trash_entry(workspace_dir: Path, trash_ref: str) -> tuple[Path, dict[str, Any]]:
    trash_root = get_trash_dir(workspace_dir)
    clean = (trash_ref or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ProjectDeleteRefusalError(f"Invalid trash ID {trash_ref!r}.")
    entry_dir = (trash_root / clean).resolve()
    try:
        entry_dir.relative_to(trash_root)
    except ValueError as exc:
        raise ProjectDeleteRefusalError("Target is not inside workspace trash.") from exc
    meta_p = entry_dir / TRASH_META_FILENAME
    if not entry_dir.is_dir() or not meta_p.is_file():
        raise ProjectDeleteRefusalError(
            f"Trashed project '{clean}' not found in {trash_root}. "
            "Only already-trashed projects can be restored or permanently deleted."
        )
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    return entry_dir, meta


def restore_trashed_project(workspace_dir: Path, trash_id: str) -> dict[str, Any]:
    """Restore a trashed project back to its exact original location intact."""
    root = workspace_dir.resolve()
    entry_dir, meta = _resolve_trash_entry(root, trash_id)
    payload_dir = entry_dir / "payload"
    moved = meta.get("moved") or []

    # Check none of the destination paths already exist before moving anything
    for item in moved:
        orig = Path(item["original_path"])
        if orig.exists():
            raise ProjectDeleteRefusalError(
                f"Cannot restore '{meta['name']}': destination already exists ({orig})."
            )

    for item in moved:
        src = payload_dir / item["payload_name"]
        dest = Path(item["original_path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))

    shutil.rmtree(entry_dir, ignore_errors=True)
    append_ops_log(
        root,
        action="RESTORE",
        project_name=meta["name"],
        path=meta["original_project_path"],
        detail=f"from_trash={trash_id}",
    )
    return {
        "restored": True,
        "trash_id": trash_id,
        "name": meta["name"],
        "title": meta["title"],
        "project_path": meta["original_project_path"],
    }


def permanent_delete_trashed_project(
    workspace_dir: Path,
    trash_id: str,
    *,
    confirm: bool = False,
    confirm_name: str | None = None,
) -> dict[str, Any]:
    """Permanently delete an ALREADY-TRASHED project after its own explicit second confirmation."""
    root = workspace_dir.resolve()
    entry_dir, meta = _resolve_trash_entry(root, trash_id)

    if not confirm or not _confirm_matches(confirm_name, meta["name"], meta["title"]):
        raise ProjectDeleteRefusalError(
            f"Permanent delete requires confirm=True and exact project name "
            f"'{meta['name']}' (or '{meta['title']}')."
        )

    shutil.rmtree(entry_dir)
    append_ops_log(
        root,
        action="PERMANENT_DELETE",
        project_name=meta["name"],
        path=entry_dir,
        detail=f"original={meta['original_project_path']} bytes={meta.get('total_bytes', 0)}",
    )
    return {
        "deleted": True,
        "trash_id": trash_id,
        "name": meta["name"],
        "title": meta["title"],
    }
