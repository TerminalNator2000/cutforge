"""Episode SRT caption generation from probed segment timings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


MAX_WORDS_PER_CUE = 11
SENTENCE_BREAK_MIN_WORDS = 5
CLAUSE_BREAK_MIN_WORDS = 8


@dataclass(frozen=True)
class CaptionSegmentInput:
    segment_id: str
    offset_seconds: float
    duration_seconds: float
    text: str | None


@dataclass(frozen=True)
class CaptionCue:
    index: int
    start_seconds: float
    end_seconds: float
    text: str
    segment_id: str = ""


def split_into_cues(text: str, max_words: int = MAX_WORDS_PER_CUE) -> list[str]:
    """Split narration text into readable cues of at most `max_words` words."""
    words = text.split()
    if not words:
        return []

    cues: list[str] = []
    buf: list[str] = []
    for word in words:
        buf.append(word)
        count = len(buf)
        ends_sentence = word[-1] in ".!?"
        ends_clause = word[-1] in ",;:\u2014"
        if count >= max_words:
            cues.append(" ".join(buf))
            buf = []
        elif ends_sentence and count >= SENTENCE_BREAK_MIN_WORDS:
            cues.append(" ".join(buf))
            buf = []
        elif ends_clause and count >= CLAUSE_BREAK_MIN_WORDS:
            cues.append(" ".join(buf))
            buf = []

    if buf:
        # Avoid tiny 1-2 word orphan cue if merging stays <= max_words
        if cues and len(buf) <= 2 and len(cues[-1].split()) + len(buf) <= max_words:
            cues[-1] = f"{cues[-1]} {' '.join(buf)}"
        else:
            cues.append(" ".join(buf))
    return cues


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    secs = total_s % 60
    total_m = total_s // 60
    mins = total_m % 60
    hours = total_m // 60
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_caption_cues(
    segments: Sequence[CaptionSegmentInput],
    *,
    max_words: int = MAX_WORDS_PER_CUE,
) -> list[CaptionCue]:
    """Distribute cue timings proportionally across each segment's probed duration."""
    all_cues: list[CaptionCue] = []
    cue_index = 1

    for seg in segments:
        if not seg.text or not seg.text.strip():
            continue
        if seg.duration_seconds <= 0:
            continue

        cue_texts = split_into_cues(seg.text, max_words=max_words)
        if not cue_texts:
            continue

        weights = [max(1, len(c)) for c in cue_texts]
        total_weight = sum(weights)

        cursor = seg.offset_seconds
        seg_end = seg.offset_seconds + seg.duration_seconds

        for idx, (cue_text, weight) in enumerate(zip(cue_texts, weights)):
            if idx == len(cue_texts) - 1:
                cue_end = seg_end
            else:
                cue_dur = seg.duration_seconds * (weight / total_weight)
                cue_end = min(seg_end, cursor + cue_dur)

            # Guarantee strictly positive duration for SRT players
            if cue_end <= cursor:
                cue_end = cursor + 0.05

            all_cues.append(
                CaptionCue(
                    index=cue_index,
                    start_seconds=cursor,
                    end_seconds=cue_end,
                    text=cue_text,
                    segment_id=seg.segment_id,
                )
            )
            cue_index += 1
            cursor = cue_end

    return all_cues


def render_srt(cues: Sequence[CaptionCue]) -> str:
    """Serialize cues to standard SubRip (.srt) text."""
    blocks: list[str] = []
    for cue in cues:
        start_ts = format_srt_timestamp(cue.start_seconds)
        end_ts = format_srt_timestamp(cue.end_seconds)
        blocks.append(f"{cue.index}\n{start_ts} --> {end_ts}\n{cue.text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_srt_with_counts(
    segments: Sequence[CaptionSegmentInput],
    out_path: Path,
    *,
    max_words: int = MAX_WORDS_PER_CUE,
) -> tuple[int, dict[str, int]]:
    """Generate and atomically write an episode SRT file.

    Returns (total_cue_count, {segment_id: cue_count}).
    """
    cues = build_caption_cues(segments, max_words=max_words)
    per_segment: dict[str, int] = {seg.segment_id: 0 for seg in segments}
    for cue in cues:
        per_segment[cue.segment_id] = per_segment.get(cue.segment_id, 0) + 1

    content = render_srt(cues)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{out_path}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, out_path)
    return len(cues), per_segment


def write_srt(
    segments: Sequence[CaptionSegmentInput],
    out_path: Path,
    *,
    max_words: int = MAX_WORDS_PER_CUE,
) -> int:
    """Generate and atomically write an episode SRT file; returns total cue count."""
    total, _ = write_srt_with_counts(segments, out_path, max_words=max_words)
    return total
