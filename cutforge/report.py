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
    speaking_geometry: dict[str, Any] | None = None
    # v2.16 WS3: blocking presenter-gate outcome for this segment's render
    # ({"passed", "attempts": [...], "final": {...}}); None for ungated segments.
    presenter_gate: dict[str, Any] | None = None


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
    movie_report: dict[str, Any] | None = None
    generation: dict[str, Any] | None = None
    style: str = "realistic"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for seg in data.get("segments", []):
            if seg.get("composite") is None:
                seg.pop("composite", None)
            if seg.get("speaking_geometry") is None:
                seg.pop("speaking_geometry", None)
            if seg.get("presenter_gate") is None:
                seg.pop("presenter_gate", None)
        if data.get("movie_report") is None:
            data.pop("movie_report", None)
        if data.get("generation") is None:
            data.pop("generation", None)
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
        f"Video style:     {report.style}",
        f"Planned runtime: {report.planned_duration_seconds:.2f}s",
    ]
    if report.generation:
        g_prov = report.generation.get("provider", "unknown")
        g_mod = report.generation.get("model", "unknown")
        g_tag = " [MOCK]" if report.generation.get("is_mock") or str(g_prov).lower() == "mock" else ""
        lines.append(f"LLM Provider:    {g_prov} / {g_mod}{g_tag}")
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

    speaking_segs = [seg for seg in report.segments if seg.speaking_geometry]
    if speaking_segs:
        lines.append("")
        lines.append(f"Speaking Geometry — Plate-Measured ({len(speaking_segs)} segment(s)):")
        for seg in speaking_segs:
            sg = seg.speaking_geometry or {}
            lines.append(
                f"  - {seg.id}: method={sg.get('measurement_method')} | mode={sg.get('animation_mode')} | "
                f"mouth_box={sg.get('measured_mouth_box')} | lip_line_y={sg.get('lip_line_y')} | "
                f"jaw_pivot_y={sg.get('jaw_pivot_y')} | hw_zone_top_y={sg.get('jaw_hardware_zone_top_y')} | "
                f"mouth_is_open={sg.get('mouth_is_open')} | hw_max_disp={sg.get('hardware_zone_max_displacement_px')}px"
            )

    gated_segs = [seg for seg in report.segments if seg.presenter_gate]
    if gated_segs:
        lines.append("")
        lines.append(f"Presenter Gates — Blocking, Pre-Assembly ({len(gated_segs)} segment(s)):")
        for seg in gated_segs:
            pg = seg.presenter_gate or {}
            attempts = pg.get("attempts") or []
            final = pg.get("final") or {}
            gate_bits = ", ".join(
                f"{name}={g.get('status')}" for name, g in (final.get("gates") or {}).items()
            )
            lines.append(
                f"  - {seg.id}: {'PASS' if pg.get('passed') else 'FAIL'} "
                f"after {len(attempts)} attempt(s) | {gate_bits}"
            )

    if report.movie_report:
        mr = report.movie_report
        lines.append("")
        lines.append("Movie Report (Prompt-to-Movie):")
        lines.append(f"  Tier / Tone:     {mr.get('tier', 'n/a')} | {mr.get('tone', 'n/a')}")
        est = mr.get("plan_estimate") or mr.get("estimate") or {}
        act = mr.get("actuals") or {}
        lines.append(
            f"  Plan Estimate:   {est.get('scene_count', 0)} scene(s), {est.get('shot_count', 0)} shot(s) "
            f"({est.get('motion_shot_count', 0)} motion, {est.get('still_shot_count', 0)} still, "
            f"{est.get('speaking_shot_count', 0)} speaking)"
        )
        lines.append(
            f"  Build Actuals:   {act.get('total_segments', act.get('total_segment_count', 0))} segment(s) "
            f"({act.get('motion_shot_count', 0)} motion, {act.get('still_fallback_count', 0)} still-fallback, "
            f"{act.get('speaking_shot_count', 0)} speaking)"
        )
        fbs = mr.get("still_fallbacks") or []
        lines.append(f"  Still Fallbacks: {len(fbs)}")
        for fb in fbs:
            lines.append(
                f"    - scene={fb.get('scene_id')} shot={fb.get('shot_id')} "
                f"(segment={fb.get('segment_id')}): {fb.get('reason')}"
            )
        uv = mr.get("uncast_or_voice_only") or []
        if uv:
            lines.append(f"  Voice-Only / Uncast ({len(uv)}):")
            for item in uv:
                cid = item.get("character_id", item.get("id"))
                lines.append(f"    - {cid} ({item.get('name')}): {item.get('casting_status')}")
        stages = mr.get("stages") or {}
        if stages:
            stage_str = ", ".join(f"{k}={v}" for k, v in stages.items())
            lines.append(f"  Stage Status:    {stage_str}")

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
