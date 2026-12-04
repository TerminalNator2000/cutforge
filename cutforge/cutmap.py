"""Phrase timings (cut-map) file parsing and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TIMINGS_SCHEMA_VERSION = 1
TIMINGS_DURATION_EPSILON = 0.05


@dataclass(frozen=True)
class PhraseEntry:
    index: int
    start: float
    end: float
    text: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class TimingsFile:
    timings_path: Path
    version: int
    audio: str
    phrases: tuple[PhraseEntry, ...]

    def resolve_audio_path(self) -> Path:
        p = Path(self.audio)
        return p if p.is_absolute() else (self.timings_path.parent / p)

    def span_for_range(self, first: int, last: int) -> tuple[float, float]:
        return (self.phrases[first].start, self.phrases[last].end)

    def joined_text(self, first: int, last: int) -> str | None:
        parts = [
            p.text.strip()
            for p in self.phrases[first : last + 1]
            if p.text is not None and p.text.strip()
        ]
        return " ".join(parts) if parts else None


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def load_timings_file(timings_path: Path) -> tuple[TimingsFile | None, list[tuple[str, str, str]]]:
    """Parse and validate a timings JSON file.

    Returns (TimingsFile | None, list of (level, location, message) tuples).
    """
    resolved = timings_path.resolve()
    issues: list[tuple[str, str, str]] = []
    loc_root = f"timings '{resolved.name}'"

    if not resolved.exists():
        issues.append(("error", loc_root, f"Timings file not found: {resolved}"))
        return None, issues

    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        issues.append(("error", loc_root, f"Invalid JSON in timings file: {exc}"))
        return None, issues

    if not isinstance(raw, dict):
        issues.append(("error", loc_root, "Top-level JSON value in timings file must be an object."))
        return None, issues

    version = raw.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version != TIMINGS_SCHEMA_VERSION:
        issues.append(
            (
                "error",
                f"{loc_root}.version",
                f"Unsupported timings version {version!r}; expected {TIMINGS_SCHEMA_VERSION}.",
            )
        )
        version_val = -1
    else:
        version_val = version

    audio = raw.get("audio")
    if not isinstance(audio, str) or not audio.strip():
        issues.append(("error", f"{loc_root}.audio", "Missing or empty 'audio' path string."))
        audio_val = ""
    else:
        audio_val = audio.strip()
        audio_path = Path(audio_val)
        if not audio_path.is_absolute():
            audio_path = resolved.parent / audio_path
        if not audio_path.exists():
            issues.append(
                (
                    "error",
                    f"{loc_root}.audio",
                    f"Referenced narration audio file not found: {audio_val} (resolved: {audio_path})",
                )
            )

    raw_phrases = raw.get("phrases")
    if not isinstance(raw_phrases, list) or len(raw_phrases) == 0:
        issues.append(("error", f"{loc_root}.phrases", "'phrases' must be a non-empty array."))
        return None, issues

    parsed: list[PhraseEntry] = []
    prev_start: float | None = None
    prev_end: float | None = None

    for idx, p_raw in enumerate(raw_phrases):
        p_loc = f"{loc_root}.phrases[{idx}]"
        if not isinstance(p_raw, dict):
            issues.append(("error", p_loc, "Phrase entry must be a JSON object."))
            continue

        start = p_raw.get("start")
        end = p_raw.get("end")
        valid_bounds = True

        if not _is_number(start) or float(start) < 0:
            issues.append(("error", p_loc, "'start' must be a number >= 0."))
            valid_bounds = False
        if not _is_number(end):
            issues.append(("error", p_loc, "'end' must be a number."))
            valid_bounds = False

        if valid_bounds:
            start_f = float(start)
            end_f = float(end)
            if end_f <= start_f:
                issues.append(("error", p_loc, f"'end' ({end_f:.3f}s) must be greater than 'start' ({start_f:.3f}s)."))
                valid_bounds = False
            elif prev_start is not None and prev_end is not None:
                if start_f < prev_start:
                    issues.append(
                        (
                            "error",
                            p_loc,
                            f"Phrases must be sorted by 'start' ({start_f:.3f}s < previous start {prev_start:.3f}s).",
                        )
                    )
                elif start_f < prev_end - 1e-6:
                    issues.append(
                        (
                            "error",
                            p_loc,
                            f"Phrase overlaps previous phrase ({start_f:.3f}s < previous end {prev_end:.3f}s).",
                        )
                    )
            if valid_bounds:
                prev_start = start_f
                prev_end = end_f
        else:
            start_f = 0.0
            end_f = 0.0

        text = p_raw.get("text")
        if text is not None and not isinstance(text, str):
            issues.append(("error", f"{p_loc}.text", "'text' must be a string if provided."))
            text = None

        parsed.append(PhraseEntry(index=idx, start=start_f, end=end_f, text=text))

    tf = TimingsFile(
        timings_path=resolved,
        version=version_val,
        audio=audio_val,
        phrases=tuple(parsed),
    )
    return tf, issues
