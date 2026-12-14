"""Staged, resumable builds (v2.16 WS5).

Episode builds used to be all-or-nothing: the Ep. 12 build (2026-12-14) died at the
final assembly step and the recovery had to audit the package by hand to discover
what was actually on disk. Builds now run as named stages with a manifest:

    scan -> script -> voices -> shots -> gates -> assembly

The manifest (`<project>.cache/build_manifest.json`) records the build fingerprint,
per-stage status, which segments are rendered, and which presenter segments are
gate-verified. The fingerprint is the v2.14.4 cache discipline applied at stage
level: sha256 over the project file hash, the tool version, the video style, and
every segment's parameter-keyed cache key. A fingerprint mismatch discards the
manifest (full rebuild); a match lets `build --resume` skip gate re-verification for
segments the manifest records as verified whose cached renders are still valid —
their gate evidence stands from the run that produced it.

A failed build's manifest names the stage, the segment, and the error, so the next
run (or a human) resumes from the failure point instead of guessing.

Pure Python stdlib — zero external dependencies, zero network calls.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .cache import sha256_file, sha256_json

STAGE_ORDER: tuple[str, ...] = ("scan", "script", "voices", "shots", "gates", "assembly")
MANIFEST_NAME = "build_manifest.json"


def manifest_path(cache_dir: Path) -> Path:
    return cache_dir / MANIFEST_NAME


def compute_build_fingerprint(
    *,
    project_path: Path,
    style: str | None,
    segment_cache_keys: list[str],
) -> str:
    """Stage-level fingerprint: project bytes + tool version + style + segment keys."""
    return sha256_json(
        {
            "kind": "cutforge_build_manifest",
            "project_sha256": sha256_file(project_path),
            "tool_version": __version__,
            "style": style,
            "segment_cache_keys": list(segment_cache_keys),
        }
    )


def new_manifest(*, fingerprint: str, project_title: str) -> dict[str, Any]:
    return {
        "version": 1,
        "fingerprint": fingerprint,
        "project_title": project_title,
        "tool_version": __version__,
        "status": "in_progress",
        "stages": {stage: "pending" for stage in STAGE_ORDER},
        "rendered_segments": [],
        "verified_segments": [],
        "failed_stage": None,
        "failed_segment": None,
        "error": None,
        "updated_at": _now_iso(),
    }


def load_manifest(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != 1:
        return None
    return data


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = _now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def mark_stage(manifest: dict[str, Any], stage: str, status: str) -> None:
    manifest.setdefault("stages", {})[stage] = status


def record_segment_rendered(manifest: dict[str, Any], segment_id: str) -> None:
    rendered = manifest.setdefault("rendered_segments", [])
    if segment_id not in rendered:
        rendered.append(segment_id)


def record_segment_verified(manifest: dict[str, Any], segment_id: str) -> None:
    verified = manifest.setdefault("verified_segments", [])
    if segment_id not in verified:
        verified.append(segment_id)


def record_failure(
    manifest: dict[str, Any], *, stage: str, segment_id: str | None, error: str
) -> None:
    manifest["status"] = "failed"
    manifest["failed_stage"] = stage
    manifest["failed_segment"] = segment_id
    manifest["error"] = error
    mark_stage(manifest, stage, "failed")


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
