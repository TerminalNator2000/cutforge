"""JSON and human-readable build report generation."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class SegmentReportEntry:
    id: str
    theme: str
    visual_source: str
    visual_mode: str
    offset_seconds: float
    probed_duration: float
    cards_rendered: int
    cache_key: str
    cache_status: str  # "hit", "miss", "skipped"
    caption_cues: int = 0
    visual_treatment: str = "none"
    capture_provenance: dict[str, Any] | None = None
    composite: dict[str, Any] | None = None


@dataclass
class BuildReport:
    tool_version: str
    built_at_utc: str
    title: str
    lane: str
    project_file: str
    partial_only: list[str] | None
    planned_duration_seconds: float
    master_duration_seconds: float | None
    master_path: str | None
    master_size_bytes: int | None
    web_path: str | None
    web_size_bytes: int | None
    web_size_cap_mb: float
    srt_path: str | None
    caption_cue_count: int
    cache_hits: int
    cache_misses: int
    segments: list[SegmentReportEntry]
    frame_check_paths: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for seg in data.get("segments", []):
            if seg.get("composite") is None:
                seg.pop("composite", None)
        return data


def _fmt_mb(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "n/a"
    return f"{size_bytes / 1_000_000:.2f} MB ({size_bytes:,} bytes)"


def format_human_report(report: BuildReport) -> str:
    lines: list[str] = [
        f"CutForge Build Report — {report.title}",
        "=" * 78,
        f"Lane:            {report.lane or '(none)'}",
        f"Project:         {report.project_file}",
        f"Built (UTC):     {report.built_at_utc}",
        f"Tool version:    {report.tool_version}",
        f"Planned runtime: {report.planned_duration_seconds:.2f}s",
    ]
    if report.partial_only:
        lines.append(f"Partial build:   --only {','.join(report.partial_only)} (master assembly skipped)")
    else:
        master_dur = f"{report.master_duration_seconds:.2f}s" if report.master_duration_seconds is not None else "n/a"
        lines.append(f"Master runtime:  {master_dur}")
        lines.append(f"Master file:     {report.master_path}  [{_fmt_mb(report.master_size_bytes)}]")
        if report.web_path:
            lines.append(
                f"Web file:        {report.web_path}  [{_fmt_mb(report.web_size_bytes)} / cap {report.web_size_cap_mb:.1f} MB]"
            )
        else:
            lines.append("Web file:        (skipped)")
        lines.append(f"Captions (SRT):  {report.srt_path}  ({report.caption_cue_count} cues)")

    lines.append(f"Segment cache:   {report.cache_hits} hit(s), {report.cache_misses} miss(es)")
    lines.append("")
    lines.append("Segments:")
    lines.append(
        f"  {'ID':<16} {'Offset':>8} {'Dur':>8} {'Theme':<10} {'Mode':<8} {'Cards':>5} {'Cues':>5} {'Cache':<7} Treatment"
    )
    lines.append("  " + "-" * 94)
    for seg in report.segments:
        lines.append(
            f"  {seg.id:<16} {seg.offset_seconds:>7.2f}s {seg.probed_duration:>7.2f}s "
            f"{seg.theme:<10} {seg.visual_mode:<8} {seg.cards_rendered:>5d} {seg.caption_cues:>5d} "
            f"{seg.cache_status:<7} {seg.visual_treatment}"
        )

    captured_segs = [seg for seg in report.segments if seg.capture_provenance]
    if captured_segs:
        lines.append("")
        lines.append(f"Capture Provenance ({len(captured_segs)} segment(s)):")
        for seg in captured_segs:
            cp = seg.capture_provenance or {}
            res_str = f"{cp.get('actual_width')}x{cp.get('actual_height')}@{cp.get('actual_fps')}fps"
            lines.append(
                f"  - {seg.id}: {cp.get('source')} | camera={cp.get('camera')} | "
                f"mic={cp.get('microphone') or 'none'} | {res_str} [{cp.get('backend')}]"
            )

    composite_segs = [seg for seg in report.segments if seg.composite]
    if composite_segs:
        lines.append("")
        lines.append(f"Composite Scenes ({len(composite_segs)} segment(s)):")
        for seg in composite_segs:
            comp = seg.composite or {}
            layers = comp.get("layers") or {}
            key = comp.get("key") or {}
            place = comp.get("placement") or {}
            fg_label = layers.get("foreground") or "none"
            lines.append(
                f"  - {seg.id}: bg={layers.get('background')} ({layers.get('background_mode')}) | "
                f"presenter={layers.get('presenter')} | fg={fg_label} | "
                f"key={key.get('color')} sim={key.get('similarity')} blend={key.get('blend')} "
                f"despill={str(key.get('despill')).lower()} | "
                f"placement={place.get('anchor')} scale={place.get('scale')}"
            )

    if report.frame_check_paths:
        lines.append("")
        lines.append(f"Verification frames ({len(report.frame_check_paths)}):")
        for fp in report.frame_check_paths:
            lines.append(f"  - {fp}")

    if report.warnings:
        lines.append("")
        lines.append(f"Warnings ({len(report.warnings)}):")
        for w in report.warnings:
            lines.append(f"  ! {w}")

    return "\n".join(lines) + "\n"


def write_build_report(report: BuildReport, json_path: Path, txt_path: Path) -> str:
    """Atomically write both JSON and human-readable reports; return human text."""
    human = format_human_report(report)

    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = Path(f"{json_path}.tmp")
    tmp_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_json, json_path)

    tmp_txt = Path(f"{txt_path}.tmp")
    tmp_txt.write_text(human, encoding="utf-8")
    os.replace(tmp_txt, txt_path)
    return human


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
