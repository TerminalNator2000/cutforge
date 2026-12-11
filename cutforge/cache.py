"""Deterministic SHA-256 content hashing and cache key generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .schema import CardSpec, VisualTreatmentSpec, canonical_treatment_dict


CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming chunks


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file's contents using constant memory."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_json(payload: Any) -> str:
    """Compute hex SHA-256 of a canonical JSON structure."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_segment_cache_key(
    *,
    visual_hash: str,
    narration_hash: str,
    cards: Sequence[CardSpec],
    theme: str,
    visual_mode: str,
    width: int,
    height: int,
    fps: int,
    visual_start: float = 0.0,
    visual_treatment: VisualTreatmentSpec | None = None,
    composite: dict[str, Any] | None = None,
    speaking: dict[str, Any] | None = None,
    live_edit: dict[str, Any] | None = None,
    tool_version: str = __version__,
) -> str:
    """Compute the deterministic render cache key for a single segment."""
    payload: dict[str, Any] = {
        "visual_hash": visual_hash,
        "narration_hash": narration_hash,
        "cards": [c.to_cache_dict() for c in cards],
        "theme": theme,
        "visual_mode": visual_mode,
        "visual_start": round(float(visual_start), 6),
        "visual_treatment": canonical_treatment_dict(visual_treatment, visual_mode=visual_mode),
        "width": width,
        "height": height,
        "fps": fps,
        "tool_version": tool_version,
    }
    if composite is not None:
        payload["composite"] = composite
    if speaking is not None:
        payload["speaking"] = speaking
    if live_edit is not None:
        payload["live_edit"] = live_edit
    return sha256_json(payload)[:24]
