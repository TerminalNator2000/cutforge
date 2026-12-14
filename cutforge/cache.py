"""Deterministic SHA-256 content hashing and cache key generation."""

from __future__ import annotations

import hashlib
import json
import math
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


def zoom_ramp_cache_dict(
    visual_treatment: VisualTreatmentSpec | None,
    *,
    visual_mode: str,
    duration: float,
    fps: int,
) -> dict[str, Any]:
    """Canonical zoom-ramp render parameters for cache keying.

    The push-in/pull-out ramp is a function of the segment's rendered
    duration: the zoom travels from ``start`` to ``end`` across the whole
    span (``ceil(duration * fps)`` frames) around the fixed center anchor
    (0.5, 0.5). Keying these values means a render produced for one span
    can never be silently reused for a segment with a different span —
    the stale-cache failure behind the Ep. 11 / Special #2 fast zooms
    (QC-Zoom-Drift-2026-12-12: a ~2.5s-window render reused at 7.5s
    zoomed at ~3x the design rate).
    """
    zoom = canonical_treatment_dict(visual_treatment, visual_mode=visual_mode)["zoom"]
    mode = str(zoom["mode"])
    rate = float(zoom["rate"])
    if mode == "push_in":
        start, end = 1.0, 1.0 + rate
    elif mode == "pull_out":
        start, end = 1.0 + rate, 1.0
    else:
        start, end = 1.0, 1.0
    return {
        "mode": mode,
        "rate": round(rate, 6),
        "start": round(start, 6),
        "end": round(end, 6),
        "span_seconds": round(float(duration), 6),
        "span_frames": max(1, math.ceil(float(duration) * int(fps))),
        "anchor": [0.5, 0.5],
    }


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
    duration: float | None = None,
    zoom_ramp: dict[str, Any] | None = None,
    composite: dict[str, Any] | None = None,
    speaking: dict[str, Any] | None = None,
    live_edit: dict[str, Any] | None = None,
    style: str | None = None,
    tool_version: str = __version__,
) -> str:
    """Compute the deterministic render cache key for a single segment.

    `style` (v2.15.0) is included whenever the caller supplies it so a
    segment rendered in one video style can never be reused for the other
    style. Callers that omit it (legacy paths) keep the pre-v2.15.0 key.
    """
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
    if duration is not None:
        payload["duration"] = round(float(duration), 6)
    if zoom_ramp is not None:
        payload["zoom_ramp"] = zoom_ramp
    if composite is not None:
        payload["composite"] = composite
    if speaking is not None:
        payload["speaking"] = speaking
    if live_edit is not None:
        payload["live_edit"] = live_edit
    if style is not None:
        payload["style"] = str(style).strip().lower()
    return sha256_json(payload)[:24]
