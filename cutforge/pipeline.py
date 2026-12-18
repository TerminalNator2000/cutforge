"""Deterministic 7-step CutForge build pipeline, probing, checking, loop-guard, frame capture, and splicing."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

from . import __version__
from .bank import (
    BankError,
    CharacterRecord,
    ModelLockError,
    enforce_designated_model_lock,
    get_character,
    resolve_bank_db_path,
)
from .cache import compute_segment_cache_key, sha256_file, sha256_json, zoom_ramp_cache_dict
from .captions import CaptionSegmentInput, write_srt_with_counts
from .capture import load_capture_provenance
from .cards import FontNotFoundError, ResolvedFonts, render_card_png, resolve_fonts
from .cutmap import TIMINGS_DURATION_EPSILON
from .media import (
    FFmpegError,
    MediaInfo,
    VerificationError,
    atomic_tmp_path,
    ffmpeg_concat_escape,
    probe_duration,
    probe_media,
    run_ffmpeg,
    verify_and_commit,
)
from .narration import (
    LOUDNORM_FILTER,
    PreparedNarration,
    TTSError,
    build_episode_narration,
    prepare_segment_narration,
)
from .report import BuildReport, SegmentReportEntry, utc_now_iso, write_build_report
from .schema import (
    CompositeSpec,
    CropBox,
    ProjectPaths,
    ProjectSpec,
    SOLID_BACKDROP_NOTE,
    SegmentSpec,
    ValidationIssue,
    VisualSpec,
    VisualTreatmentSpec,
    ZoomSpec,
    canonical_treatment_dict,
    check_image_has_alpha,
    get_project_paths,
    is_box_off_frame,
    load_project,
    resolve_crop_box,
    resolve_presenter_placement,
    safe_filename,
)
from .gates import (
    check_presenter_cut_continuity,
    check_presenter_zoom_integrity,
    run_segment_gates,
)
from .staged_build import (
    compute_build_fingerprint,
    load_manifest,
    manifest_path,
    mark_stage,
    new_manifest,
    record_failure,
    record_segment_rendered,
    record_segment_verified,
    write_manifest,
)
from .performance import (
    PROFILES as PERFORMANCE_PROFILE_DEFS,
    MissingPerformanceProfile,
    apply_performance_to_video,
    build_performance_lock,
    measure_mask_top_edge,
    render_performance_plate_video,
    resolve_performance_profile,
)
from .movie_verify import verify_movie_project
from .speaking import (
    PaintedCavityError,
    RegistrationMismatch,
    _load_plate_image,
    measure_plate_geometry,
    measured_geometry_from_dict,
    render_speaking_plate_video,
    resolve_speaking_registration,
    screen_speaking_plate,
    verify_speaking_motion,
)


DURATION_TOLERANCE_SECONDS = 0.5
CARD_WINDOW_EPSILON = 0.05
WEB_AUDIO_BPS = 96_000
WEB_MAX_VIDEO_BPS = 8_000_000
WEB_MIN_VIDEO_BPS = 100_000


class BuildError(RuntimeError):
    """Raised when check, plan, or build fails."""


@dataclass(frozen=True)
class PlannedCompositeLayers:
    background_path: Path
    background_info: MediaInfo
    background_hash: str
    presenter_path: Path
    presenter_info: MediaInfo
    presenter_hash: str
    foreground_path: Path | None
    foreground_info: MediaInfo | None
    foreground_hash: str | None
    placement_box: tuple[int, int, int, int]  # (px, py, pw, ph)


@dataclass(frozen=True)
class PlannedSpeakingSpec:
    pair_id: str
    mouth_box: tuple[float, float, float, float]
    mode: str  # "plate" | "passthrough" | "frozen" | "performance" (v2.16 WS2)
    canvas_mouth_box: tuple[float, float, float, float]
    painted_cavity: bool | None = None
    measured_geometry: dict[str, Any] | None = None
    # v2.16 WS1: caller-asserted lip line checked against the plate measurement at
    # plan and render time (RegistrationMismatch on disagreement). Never rendered on.
    supplied_lip_line_y: float | None = None
    # v2.16 WS2: resolved bank performance profile name ("full" | "printed-mask" |
    # "covered-mouth") or None when the pair carries no profile (legacy path).
    performance_profile: str | None = None
    # v2.16 WS3: repair attempts may halve performance amplitude; carried in the
    # speaking cache key so a repaired render never collides with the failed one.
    performance_amplitude_scale: float = 1.0
    # v2.16 WS2: measured warp-lock for masked profiles (pixel-space dict from
    # performance.PerformanceLock.to_dict(), measured at plan time).
    performance_lock: dict[str, Any] | None = None


@dataclass(frozen=True)
class PlannedSegment:
    spec: SegmentSpec
    visual_path: Path
    visual_info: MediaInfo
    visual_hash: str
    narration: PreparedNarration
    offset_seconds: float
    cache_key: str
    cached_render_path: Path
    composite_layers: PlannedCompositeLayers | None = None
    speaking: PlannedSpeakingSpec | None = None
    effective_duration: float | None = None

    @property
    def duration(self) -> float:
        if self.effective_duration is not None:
            return self.effective_duration
        return self.narration.probed_duration

    @property
    def end_seconds(self) -> float:
        return self.offset_seconds + self.duration


@dataclass(frozen=True)
class EpisodePlan:
    project: ProjectSpec
    paths: ProjectPaths
    segments: tuple[PlannedSegment, ...]
    total_duration: float
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class CheckResult:
    project: ProjectSpec | None
    issues: tuple[ValidationIssue, ...]
    probed_durations: dict[str, float]
    evidence_paths: tuple[str, ...] = ()
    screening_results: tuple[dict[str, Any], ...] = ()

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _validate_timings_audio_bounds(project: ProjectSpec) -> list[ValidationIssue]:
    """Probe each referenced timings audio file and verify every phrase end fits inside it."""
    issues: list[ValidationIssue] = []
    for t_path, tf in project.timings_files.items():
        audio_path = tf.resolve_audio_path()
        if not audio_path.exists():
            continue
        try:
            audio_dur = probe_duration(audio_path)
        except (FFmpegError, VerificationError) as exc:
            issues.append(
                ValidationIssue(
                    "error",
                    f"timings '{t_path.name}'.audio",
                    f"Cannot probe narration audio {audio_path}: {exc}",
                )
            )
            continue
        for phrase in tf.phrases:
            if phrase.end > audio_dur + TIMINGS_DURATION_EPSILON:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"timings '{t_path.name}'.phrases[{phrase.index}]",
                        f"Phrase end ({phrase.end:.3f}s) exceeds probed audio duration ({audio_dur:.3f}s).",
                    )
                )
    return issues


def _validate_visual_probed(
    seg: SegmentSpec,
    v_info: MediaInfo,
    v_path: Path,
) -> list[ValidationIssue]:
    """Validate visual.start and custom crop box against probed visual dimensions/duration."""
    issues: list[ValidationIssue] = []
    loc = f"segment '{seg.id}'"

    if not v_info.has_video:
        issues.append(ValidationIssue("error", f"{loc}.visual", f"Visual file has no video stream: {v_path}"))
        return issues

    # visual.start validation
    if seg.visual.start > 0:
        if v_info.is_image or seg.visual.mode == "still":
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.visual.start",
                    f"'visual.start' ({seg.visual.start:.2f}s) cannot be > 0 for still image '{seg.visual.source}'.",
                )
            )
        elif v_info.duration is not None and seg.visual.start >= v_info.duration:
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.visual.start",
                    f"'visual.start' ({seg.visual.start:.2f}s) must be less than probed source duration "
                    f"({v_info.duration:.2f}s) for '{seg.visual.source}'.",
                )
            )

    # Custom crop box validation against probed source dimensions
    if seg.visual_treatment is not None and isinstance(seg.visual_treatment.crop, CropBox):
        box = seg.visual_treatment.crop
        if v_info.width is not None and v_info.height is not None:
            if box.x + box.w > v_info.width or box.y + box.h > v_info.height:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.visual_treatment.crop",
                        f"Custom crop ({box.x},{box.y},{box.w}x{box.h}) exceeds source dimensions "
                        f"({v_info.width}x{v_info.height}) for '{seg.visual.source}'.",
                    )
                )

    return issues


def _validate_composite_probed(
    seg: SegmentSpec,
    project: ProjectSpec,
    visual_info_cache: dict[Path, MediaInfo],
) -> tuple[
    list[ValidationIssue],
    Path | None,
    MediaInfo | None,
    Path | None,
    MediaInfo | None,
    Path | None,
    MediaInfo | None,
    tuple[int, int, int, int] | None,
]:
    """Probe and validate all composite layers (background, presenter, optional foreground) and placement."""
    issues: list[ValidationIssue] = []
    loc = f"segment '{seg.id}'"
    comp = seg.visual.composite
    if comp is None:
        issues.append(
            ValidationIssue("error", f"{loc}.visual.composite", "Missing composite specification.")
        )
        return issues, None, None, None, None, None, None, None

    bg_path: Path | None = None
    bg_info: MediaInfo | None = None
    if comp.background:
        cand = comp.resolve_background(project.base_dir).resolve()
        if cand.is_file():
            bg_path = cand
            try:
                bg_info = visual_info_cache.get(cand)
                if bg_info is None:
                    bg_info = probe_media(cand)
                    visual_info_cache[cand] = bg_info
                if not bg_info.has_video:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.background",
                            f"Composite background has no video stream: {cand}",
                        )
                    )
            except FFmpegError as exc:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.visual.composite.background",
                        f"Cannot probe composite background '{comp.background}': {exc}",
                    )
                )

    pres_path: Path | None = None
    pres_info: MediaInfo | None = None
    placement_box: tuple[int, int, int, int] | None = None
    if comp.presenter:
        cand = comp.resolve_presenter(project.base_dir).resolve()
        if cand.is_file():
            pres_path = cand
            try:
                pres_info = visual_info_cache.get(cand)
                if pres_info is None:
                    pres_info = probe_media(cand)
                    visual_info_cache[cand] = pres_info
                if not pres_info.has_video:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.presenter",
                            f"Composite presenter has no video stream: {cand}. {SOLID_BACKDROP_NOTE}",
                        )
                    )
                elif pres_info.is_image and not (seg.speaking and seg.speaking_mode != "passthrough" and seg.speaking_animate):
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.presenter",
                            f"Composite presenter '{comp.presenter}' is a still image, expected a video take. "
                            f"{SOLID_BACKDROP_NOTE}",
                        )
                    )
                else:
                    px, py, pw, ph = resolve_presenter_placement(
                        comp.placement,
                        canvas_w=project.width,
                        canvas_h=project.height,
                        presenter_w=pres_info.width or project.width,
                        presenter_h=pres_info.height or project.height,
                    )
                    placement_box = (px, py, pw, ph)
                    if is_box_off_frame(px, py, pw, ph, project.width, project.height):
                        issues.append(
                            ValidationIssue(
                                "error",
                                f"{loc}.visual.composite.placement",
                                f"Placement ({comp.placement.anchor}, x={px}, y={py}, size={pw}x{ph}) "
                                f"places presenter completely off-frame for canvas {project.width}x{project.height}.",
                            )
                        )
            except FFmpegError as exc:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.visual.composite.presenter",
                        f"Cannot probe composite presenter '{comp.presenter}': {exc}",
                    )
                )

    fg_path: Path | None = None
    fg_info: MediaInfo | None = None
    if comp.foreground:
        cand_fg = comp.resolve_foreground(project.base_dir)
        if cand_fg is not None:
            cand = cand_fg.resolve()
            if cand.is_file():
                fg_path = cand
                has_alpha, alpha_err = check_image_has_alpha(cand)
                if not has_alpha and alpha_err:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.foreground",
                            alpha_err,
                        )
                    )
                try:
                    fg_info = visual_info_cache.get(cand)
                    if fg_info is None:
                        fg_info = probe_media(cand)
                        visual_info_cache[cand] = fg_info
                    if not fg_info.has_video:
                        issues.append(
                            ValidationIssue(
                                "error",
                                f"{loc}.visual.composite.foreground",
                                f"Composite foreground has no image/video stream: {cand}",
                            )
                        )
                except FFmpegError as exc:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.foreground",
                            f"Cannot probe composite foreground '{comp.foreground}': {exc}",
                        )
                    )

    # Custom crop box on a composite segment operates on the canvas-sized composite render
    if seg.visual_treatment is not None and isinstance(seg.visual_treatment.crop, CropBox):
        box = seg.visual_treatment.crop
        if box.x + box.w > project.width or box.y + box.h > project.height:
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.visual_treatment.crop",
                    f"Custom crop ({box.x},{box.y},{box.w}x{box.h}) exceeds composite canvas dimensions "
                    f"({project.width}x{project.height}).",
                )
            )

    return issues, bg_path, bg_info, pres_path, pres_info, fg_path, fg_info, placement_box


def _intervals_overlap(
    ints_a: Sequence[tuple[float, float]],
    ints_b: Sequence[tuple[float, float]],
) -> bool:
    for a0, a1 in ints_a:
        for b0, b1 in ints_b:
            if max(a0, b0) < min(a1, b1) - 1e-6:
                return True
    return False


@dataclass(frozen=True)
class _LoopGuardSegRecord:
    spec: SegmentSpec
    offset: float
    duration: float
    end: float
    source_hash: str
    source_duration: float | None
    canonical_treatment: dict[str, Any]
    intervals: tuple[tuple[float, float], ...]
    range_start: float
    range_end: float


def loop_guard_issues(
    project: ProjectSpec,
    durations: dict[str, float],
    *,
    visual_info_cache: dict[Path, MediaInfo] | None = None,
    visual_hash_cache: dict[Path, str] | None = None,
) -> list[ValidationIssue]:
    """Run mechanical loop-guard checks (Detectors A & B). Always emits warnings, never errors."""
    lg = project.loop_guard
    if not lg.enabled:
        return []

    v_info_map: dict[Path, MediaInfo] = dict(visual_info_cache) if visual_info_cache else {}
    v_hash_map: dict[Path, str] = dict(visual_hash_cache) if visual_hash_cache else {}

    records: list[_LoopGuardSegRecord] = []
    issues: list[ValidationIssue] = []

    cursor = 0.0
    for idx, seg in enumerate(project.segments):
        dur = durations.get(seg.id)
        if dur is None or dur <= 0:
            continue

        offset = cursor
        end = offset + dur
        if idx < len(project.segments) - 1:
            if project.crossfade:
                cursor += dur - project.crossfade_seconds
            else:
                cursor += dur + project.gap_seconds
        else:
            cursor += dur

        is_composite = seg.visual.kind == "composite" and seg.visual.composite is not None
        if is_composite and seg.visual.composite is not None:
            if not seg.visual.composite.presenter:
                continue
            v_path = seg.visual.composite.resolve_presenter(project.base_dir).resolve()
        else:
            if not seg.visual.source:
                continue
            v_path = seg.visual.resolve_path(project.base_dir).resolve()
        if not v_path.exists():
            continue

        if v_path not in v_info_map:
            try:
                v_info_map[v_path] = probe_media(v_path)
            except FFmpegError:
                continue
        v_info = v_info_map[v_path]
        if not v_info.has_video:
            continue

        if v_path not in v_hash_map:
            v_hash_map[v_path] = sha256_file(v_path)
        src_hash = v_hash_map[v_path]

        vt = seg.visual_treatment
        speed = vt.speed if vt is not None else 1.0
        start = 0.0 if is_composite else seg.visual.start
        mode = "stretch" if is_composite else seg.visual.mode
        src_dur = v_info.duration
        span = dur * speed
        canon = canonical_treatment_dict(vt, visual_mode=mode)
        if is_composite and seg.visual.composite is not None:
            canon = {**canon, "composite": seg.visual.composite.to_report_dict()}

        # Compute consumed source interval(s) for Detector A
        if mode == "still" or v_info.is_image:
            intervals: tuple[tuple[float, float], ...] = ((0.0, float("inf")),)
            disp_start, disp_end = 0.0, dur
        elif mode == "loop" and src_dur is not None and src_dur > 0:
            if span >= src_dur - 1e-6:
                intervals = ((0.0, src_dur),)
            else:
                s0 = start % src_dur
                e0 = s0 + span
                if e0 <= src_dur:
                    intervals = ((s0, e0),)
                else:
                    intervals = ((s0, src_dur), (0.0, e0 - src_dur))
            disp_start, disp_end = start, start + span
        else:
            # stretch (no wrap)
            end_pos = min(src_dur, start + span) if (src_dur is not None and src_dur > 0) else (start + span)
            intervals = ((start, max(start, end_pos)),)
            disp_start, disp_end = start, end_pos

        records.append(
            _LoopGuardSegRecord(
                spec=seg,
                offset=offset,
                duration=dur,
                end=end,
                source_hash=src_hash,
                source_duration=src_dur,
                canonical_treatment=canon,
                intervals=intervals,
                range_start=disp_start,
                range_end=disp_end,
            )
        )

        # Detector B — stretched past unique motion
        max_unique = lg.max_unique_motion_seconds
        if dur > max_unique + 1e-6:
            if mode == "loop" and src_dur is not None and src_dur > 0:
                unique = span if span <= src_dur else src_dur
                if unique < dur - 1e-6:
                    issues.append(
                        ValidationIssue(
                            "warning",
                            f"segment '{seg.id}'",
                            f"segment duration ({dur:.2f}s) exceeds max_unique_motion_seconds ({max_unique:g}s) "
                            f"with only {unique:.2f}s of unique source motion from '{seg.visual.source}' "
                            f"(source {src_dur:.2f}s, speed {speed:.2f}x) — motion will visibly repeat.",
                        )
                    )
            elif mode == "stretch" and src_dur is not None and src_dur > 0:
                remainder = max(0.0, src_dur - start)
                if remainder < dur - 1e-6:
                    issues.append(
                        ValidationIssue(
                            "warning",
                            f"segment '{seg.id}'",
                            f"segment duration ({dur:.2f}s) exceeds max_unique_motion_seconds ({max_unique:g}s) "
                            f"and '{seg.visual.source}' has only {remainder:.2f}s remaining after start {start:.2f}s — "
                            f"the clip will freeze on its last frame.",
                        )
                    )
            elif mode == "still":
                has_zoom_treatment = vt is not None and vt.zoom.mode in ("push_in", "pull_out")
                if not has_zoom_treatment:
                    issues.append(
                        ValidationIssue(
                            "warning",
                            f"segment '{seg.id}'",
                            f"still segment duration ({dur:.2f}s) exceeds max_unique_motion_seconds ({max_unique:g}s) "
                            f"without an explicit zoom treatment (push_in/pull_out) — static frame may feel stalled.",
                        )
                    )

    # Detector A — reuse too soon
    for i in range(len(records)):
        earlier = records[i]
        for j in range(i + 1, len(records)):
            later = records[j]
            if earlier.source_hash != later.source_hash:
                continue
            if earlier.canonical_treatment != later.canonical_treatment:
                continue
            if not _intervals_overlap(earlier.intervals, later.intervals):
                continue
            gap_since_end = later.offset - earlier.end
            if gap_since_end <= lg.window_seconds + 1e-6:
                issues.append(
                    ValidationIssue(
                        "warning",
                        f"segment '{later.spec.id}'",
                        f"reuses '{later.spec.visual.source}' source range "
                        f"{later.range_start:.2f}–{later.range_end:.2f}s already used by "
                        f"segment '{earlier.spec.id}' {max(0.0, gap_since_end):.2f}s earlier "
                        f"(within the {lg.window_seconds:g}s loop-guard window) with identical treatment — "
                        f"this motion will read as a loop. Change the crop, zoom, speed, mirror, or source range.",
                    )
                )

    return issues

def _check_model_lock_issue(
    pair_id: str | None,
    character_name: str | None,
    loc: str,
    project: ProjectSpec,
    db_path: Path | None,
) -> ValidationIssue | None:
    """Enforce the bank's designated-model lock (v2.13) for a selected pair."""
    if not pair_id:
        return None
    try:
        enforce_designated_model_lock(
            pair_id,
            character_name=character_name,
            db_path=db_path,
            search_roots=(project.base_dir,),
        )
    except ModelLockError as exc:
        return ValidationIssue("error", loc, str(exc))
    except BankError:
        return None
    return None


def _resolve_speaking_pair(
    seg: SegmentSpec,
    project: ProjectSpec,
    db_path: Path | None,
) -> tuple[CharacterRecord | None, bool, ValidationIssue | None]:
    """Resolve bank pair for a speaking segment.

    Returns `(record, exempt_mask_frozen, error_issue)`.
    """
    if not seg.speaking:
        return None, False, None

    loc = f"segment '{seg.id}'.speaking"
    pair_id = seg.presenter_id or project.presenter_id
    if not pair_id:
        return (
            None,
            False,
            ValidationIssue(
                "error",
                loc,
                f"Speaking segment '{seg.id}' must specify 'presenter_id' (a banked character pair).",
            ),
        )

    try:
        resolved_db = resolve_bank_db_path(db_path, search_roots=(project.base_dir,), require_exists=True)
        rec = get_character(pair_id, db_path=resolved_db)
    except BankError as exc:
        return (
            None,
            False,
            ValidationIssue(
                "error",
                loc,
                f"Speaking segment '{seg.id}' cannot resolve banked pair '{pair_id}': {exc}",
            ),
        )

    if rec.mask_frozen:
        return rec, True, None

    if rec.mouth_box is None:
        return (
            rec,
            False,
            ValidationIssue(
                "error",
                loc,
                f"Speaking segment '{seg.id}' references banked pair '{rec.id}' ({rec.name}) which has no mouth_box "
                f"configured. Set it with `cutforge bank set-mouth-box {rec.id} x,y,w,h` "
                "(or mark mask_frozen if this host wears a printed mask).",
            ),
        )
    return rec, False, None


def _effective_speaking_mode(seg: SegmentSpec, v_info: MediaInfo) -> str:
    if not seg.speaking_animate:
        return "frozen"
    if seg.speaking_mode == "plate":
        return "plate"
    if seg.speaking_mode == "passthrough":
        return "passthrough"
    return "plate" if (v_info.is_image or seg.visual.mode == "still") else "passthrough"


def _map_mouth_box_to_canvas(
    mouth_box: tuple[float, float, float, float],
    placement_box: tuple[int, int, int, int] | None,
    canvas_w: int,
    canvas_h: int,
) -> tuple[float, float, float, float]:
    if placement_box is None or canvas_w <= 0 or canvas_h <= 0:
        return mouth_box
    px, py, pw, ph = placement_box
    rx, ry, rw, rh = mouth_box
    cx = max(0.0, min(0.99, (px + rx * pw) / float(canvas_w)))
    cy = max(0.0, min(0.99, (py + ry * ph) / float(canvas_h)))
    cw = max(0.01, min(1.0 - cx, (rw * pw) / float(canvas_w)))
    ch = max(0.01, min(1.0 - cy, (rh * ph) / float(canvas_h)))
    return (round(cx, 6), round(cy, 6), round(cw, 6), round(ch, 6))


def check_project(
    project_path: Path,
    *,
    tts_cmd_override: str | None = None,
    gap_override: float | None = None,
    crossfade_override: bool | None = None,
    db_path: Path | None = None,
) -> CheckResult:
    """Validate schema, files, timings, themes, treatments, fonts, media readability, card windows, speaking shots, and loop-guard.

    Collects ALL problems rather than stopping at the first error.
    """
    project, issues = load_project(
        project_path,
        tts_cmd_override=tts_cmd_override,
        gap_override=gap_override,
        crossfade_override=crossfade_override,
    )
    probed_durations: dict[str, float] = {}

    if project is None:
        return CheckResult(project=None, issues=tuple(issues), probed_durations=probed_durations)

    paths = get_project_paths(project.project_path, project.title)

    # Validate timings files' audio bounds
    issues.extend(_validate_timings_audio_bounds(project))

    # Check fonts if any cards exist
    has_any_cards = any(len(seg.cards) > 0 for seg in project.segments)
    if has_any_cards:
        try:
            resolve_fonts()
        except FontNotFoundError as exc:
            issues.append(ValidationIssue("error", "fonts", str(exc)))

    visual_info_cache: dict[Path, MediaInfo] = {}
    evidence_paths: list[str] = []
    screening_results: list[dict[str, Any]] = []
    evidence_dir = project.base_dir / f"{safe_filename(project.title)}.check_evidence"

    # Designated-model lock check at project level (v2.13)
    proj_lock_issue = _check_model_lock_issue(
        project.presenter_id,
        project.character,
        "project.presenter_id",
        project,
        db_path,
    )
    if proj_lock_issue is not None:
        issues.append(proj_lock_issue)

    # Probe existing visuals and narrations to catch corrupt media, bounds violations, and card overflows
    for seg in project.segments:
        loc = f"segment '{seg.id}'"

        # Designated-model lock check at segment level (v2.13)
        if seg.presenter_id or seg.character:
            seg_pair_id = seg.presenter_id or project.presenter_id
            seg_char = seg.character or project.character
            seg_lock_issue = _check_model_lock_issue(
                seg_pair_id,
                seg_char,
                f"{loc}.presenter_id",
                project,
                db_path,
            )
            if seg_lock_issue is not None:
                issues.append(seg_lock_issue)

        # Visual media probe (if file exists)
        seg_v_path: Path | None = None
        seg_v_info: MediaInfo | None = None
        seg_placement_box: tuple[int, int, int, int] | None = None
        comp_cache_payload_chk: dict[str, Any] | None = None

        if seg.visual.kind == "composite":
            (
                comp_issues,
                bg_p,
                bg_i,
                pres_p,
                pres_i,
                fg_p,
                fg_i,
                pbox,
            ) = _validate_composite_probed(seg, project, visual_info_cache)
            issues.extend(comp_issues)
            seg_v_path = pres_p
            seg_v_info = pres_i
            seg_placement_box = pbox
            if seg.visual.composite is not None and bg_p is not None and pres_p is not None:
                comp_cache_payload_chk = {
                    "background_hash": sha256_file(bg_p),
                    "background_mode": seg.visual.composite.background_mode,
                    "presenter_hash": sha256_file(pres_p),
                    "foreground_hash": sha256_file(fg_p) if fg_p is not None else None,
                    "key": seg.visual.composite.key.to_cache_dict(),
                    "placement": seg.visual.composite.placement.to_cache_dict(),
                }
        elif seg.visual.source:
            v_path = seg.visual.resolve_path(project.base_dir).resolve()
            if v_path.exists():
                try:
                    v_info = visual_info_cache.get(v_path)
                    if v_info is None:
                        v_info = probe_media(v_path)
                        visual_info_cache[v_path] = v_info
                    issues.extend(_validate_visual_probed(seg, v_info, v_path))
                    seg_v_path = v_path
                    seg_v_info = v_info
                except FFmpegError as exc:
                    issues.append(
                        ValidationIssue("error", f"{loc}.visual", f"Cannot probe visual file {v_path}: {exc}")
                    )

        # Narration probe for card window, speaking-shot & loop-guard validation
        seg_dur: float | None = None
        seg_audio_path: Path | None = None
        seg_narration_prep: PreparedNarration | None = None
        if seg.narration_audio:
            a_path = seg.resolve_narration_audio(project.base_dir)
            if a_path is not None and a_path.exists():
                try:
                    if seg.treatment is not None or seg.speaking:
                        prep = prepare_segment_narration(project, seg, paths.cache_dir)
                        seg_dur = prep.probed_duration
                        seg_audio_path = prep.wav_path
                        seg_narration_prep = prep
                    else:
                        seg_dur = probe_duration(a_path)
                        seg_audio_path = a_path
                    probed_durations[seg.id] = seg_dur
                except (FFmpegError, VerificationError, FileNotFoundError) as exc:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.narration_audio",
                            f"Cannot probe narration audio {a_path}: {exc}",
                        )
                    )
        elif seg.timings is not None and seg.phrases is not None:
            t_path = seg.resolve_timings_path(project.base_dir)
            if t_path is not None:
                tf = project.timings_files.get(t_path.resolve())
                if tf is not None:
                    a_path = tf.resolve_audio_path()
                    if a_path.exists():
                        try:
                            if seg.treatment is not None or seg.speaking:
                                prep = prepare_segment_narration(project, seg, paths.cache_dir)
                                seg_dur = prep.probed_duration
                                seg_audio_path = prep.wav_path
                                seg_narration_prep = prep
                            else:
                                # Verify audio probes cleanly, then use exact phrase span for non-rendering check
                                audio_dur = probe_duration(a_path)
                                s_start, s_end = tf.span_for_range(seg.phrases[0], seg.phrases[1])
                                if s_end <= audio_dur + TIMINGS_DURATION_EPSILON:
                                    seg_dur = s_end - s_start
                                    seg_audio_path = a_path
                            if seg_dur is not None:
                                probed_durations[seg.id] = seg_dur
                        except (FFmpegError, VerificationError, FileNotFoundError) as exc:
                            issues.append(
                                ValidationIssue(
                                    "error",
                                    f"{loc}.timings",
                                    f"Cannot probe timings audio {a_path}: {exc}",
                                )
                            )
        elif seg.narration_text:
            try:
                prep = prepare_segment_narration(project, seg, paths.cache_dir)
                seg_dur = prep.probed_duration
                seg_audio_path = prep.wav_path
                seg_narration_prep = prep
                probed_durations[seg.id] = seg_dur
            except (TTSError, FFmpegError, VerificationError) as exc:
                issues.append(
                    ValidationIssue(
                        "warning",
                        f"{loc}.narration_text",
                        f"Could not synthesize/probe narration during check ({exc}); card bounds will be checked on build.",
                    )
                )

        # Speaking-shot validation & calibrated hard-fail mouth-motion check (v2.7)
        if seg.speaking:
            spk_rec, spk_exempt, spk_err = _resolve_speaking_pair(seg, project, db_path)
            if spk_err is not None:
                issues.append(spk_err)
            elif spk_rec is not None and spk_rec.mouth_box is not None and seg_v_path is not None and seg_v_info is not None:
                eff_mode = _effective_speaking_mode(seg, seg_v_info)
                # v2.13 Plate screening (runs before animation is accepted on every speaking plate,
                # including mask_frozen if explicitly marked speaking with a mouth_box)
                if eff_mode in ("plate", "frozen") or seg_v_info.is_image or seg.visual.mode == "still":
                    try:
                        screen_ev_path = evidence_dir / f"{seg.id}_plate_screen.png"
                        screen_res = screen_speaking_plate(
                            seg_v_path,
                            spk_rec.mouth_box,
                            evidence_out_path=screen_ev_path,
                        )
                        screening_results.append({"segment_id": seg.id, "pair_id": spk_rec.id, **screen_res.to_dict()})
                        if screen_res.evidence_path:
                            evidence_paths.append(screen_res.evidence_path)
                        if not screen_res.passed:
                            issues.append(
                                ValidationIssue(
                                    "error",
                                    f"{loc}.plate_screening (pair '{spk_rec.id}')",
                                    f"Plate screening FAILED for segment '{seg.id}' (pair '{spk_rec.id}', "
                                    f"plate '{seg_v_path.name}'): {screen_res.reason}",
                                )
                            )
                        if (
                            not spk_exempt
                            and eff_mode == "plate"
                            and seg.speaking_painted_cavity is True
                            and screen_res.geometry.mouth_is_open
                        ):
                            issues.append(
                                ValidationIssue(
                                    "error",
                                    f"{loc}.speaking_painted_cavity (pair '{spk_rec.id}')",
                                    f"Painted oral cavity REFUSED for segment '{seg.id}' (pair '{spk_rec.id}'): "
                                    f"plate '{seg_v_path.name}' was measured as already open-mouthed "
                                    f"(open_interior_score={screen_res.geometry.open_interior_score:.3f}); "
                                    "animation must be warp-only.",
                                )
                            )
                    except (FFmpegError, VerificationError, OSError) as exc:
                        issues.append(
                            ValidationIssue(
                                "error",
                                f"{loc}.plate_screening (pair '{spk_rec.id}')",
                                f"Plate screening errored for segment '{seg.id}' (pair '{spk_rec.id}'): {exc}",
                            )
                        )

                if not spk_exempt and seg_audio_path is not None:
                    canvas_mb = _map_mouth_box_to_canvas(
                        spk_rec.mouth_box,
                        seg_placement_box if seg.visual.kind == "composite" else None,
                        project.width,
                        project.height,
                    )
                    # Must mirror the plan-side speaking_cache_payload EXACTLY (same
                    # keys/values) or the rebuilt cache key will not find the render.
                    try:
                        _chk_prof = resolve_performance_profile(spk_rec)
                    except MissingPerformanceProfile:
                        _chk_prof = None
                    _chk_perf_name = (
                        _chk_prof.name
                        if (_chk_prof is not None and _chk_prof.lock_mode == "none")
                        else None
                    )
                    spk_cache_payload: dict[str, Any] = {
                        "pair_id": spk_rec.id,
                        "mouth_box": list(spk_rec.mouth_box),
                        "mode": eff_mode,
                        "painted_cavity": seg.speaking_painted_cavity,
                        "supplied_lip_line_y": seg.speaking_lip_line_y,
                        "performance_profile": _chk_perf_name,
                    }
                    rendered_cand: Path | None = None
                    if seg_narration_prep is not None:
                        expected_key = compute_segment_cache_key(
                            visual_hash=sha256_file(seg_v_path),
                            narration_hash=seg_narration_prep.wav_hash,
                            cards=seg.cards,
                            theme=seg.theme,
                            visual_mode=seg.visual.mode,
                            width=project.width,
                            height=project.height,
                            fps=project.fps,
                            visual_start=seg.visual.start,
                            visual_treatment=seg.visual_treatment,
                            duration=seg_dur,
                            zoom_ramp=(
                                zoom_ramp_cache_dict(
                                    seg.visual_treatment,
                                    visual_mode=seg.visual.mode,
                                    duration=seg_dur,
                                    fps=project.fps,
                                )
                                if seg_dur is not None
                                else None
                            ),
                            composite=comp_cache_payload_chk,
                            speaking=spk_cache_payload,
                            style=project.style,
                            tool_version=__version__,
                        )
                        cand_mp4 = paths.cache_dir / "segments" / f"{seg.id}_{expected_key}.mp4"
                        if cand_mp4.is_file() and cand_mp4.stat().st_size > 0:
                            rendered_cand = cand_mp4

                    media_to_check: Path | None = None
                    box_to_check = spk_rec.mouth_box
                    if rendered_cand is not None:
                        media_to_check = rendered_cand
                        box_to_check = canvas_mb
                    elif eff_mode in ("frozen", "passthrough"):
                        media_to_check = seg_v_path
                        box_to_check = spk_rec.mouth_box

                    if media_to_check is not None:
                        try:
                            motion_res = verify_speaking_motion(
                                media_to_check,
                                seg_audio_path,
                                box_to_check,
                                duration=seg_dur,
                                evidence_dir=evidence_dir,
                                evidence_prefix=f"{seg.id}_speaking",
                            )
                            evidence_paths.extend(motion_res.evidence_paths)
                            if not motion_res.passed:
                                issues.append(
                                    ValidationIssue(
                                        "error",
                                        f"{loc} (pair '{spk_rec.id}')",
                                        f"Speaking-shot verification FAILED for segment '{seg.id}' (pair '{spk_rec.id}'): "
                                        f"{motion_res.reason}",
                                    )
                                )
                        except (FFmpegError, VerificationError, OSError) as exc:
                            issues.append(
                                ValidationIssue(
                                    "error",
                                    f"{loc} (pair '{spk_rec.id}')",
                                    f"Speaking-shot verification errored for segment '{seg.id}' (pair '{spk_rec.id}'): {exc}",
                                )
                            )

        if seg.music_bed is not None:
            mb_path = seg.resolve_music_bed_source(project.base_dir)
            if mb_path is None or not mb_path.is_file():
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.music_bed.source",
                        f"Music bed audio file not found: {mb_path or seg.music_bed.source}",
                    )
                )

        if seg_dur is not None:
            for c_idx, card in enumerate(seg.cards):
                if card.end > seg_dur + CARD_WINDOW_EPSILON:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.cards[{c_idx}]",
                            f"Card window ({card.start:.2f}s–{card.end:.2f}s) exceeds segment "
                            f"probed narration duration ({seg_dur:.2f}s).",
                        )
                    )
            if project.crossfade and len(project.segments) > 1 and seg_dur <= project.crossfade_seconds * 2:
                issues.append(
                    ValidationIssue(
                        "error",
                        loc,
                        f"Segment duration ({seg_dur:.2f}s) is too short for {project.crossfade_seconds:.2f}s crossfade.",
                    )
                )

    # Loop-guard mechanical check (warnings only)
    issues.extend(loop_guard_issues(project, probed_durations, visual_info_cache=visual_info_cache))

    # Prompt-to-Movie verification (v2.8: captions, fallback disclosure honesty, cycle-offset SSIM)
    if project.movie_meta is not None:
        rendered_for_chk: dict[str, Path] = {}
        seg_cache_dir = paths.cache_dir / "segments"
        if seg_cache_dir.is_dir():
            for seg in project.segments:
                cands = sorted(
                    seg_cache_dir.glob(f"{seg.id}_*.mp4"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if cands and cands[0].stat().st_size > 0:
                    rendered_for_chk[seg.id] = cands[0]
        mv_issues, _ = verify_movie_project(
            project,
            paths,
            probed_durations,
            rendered_segments=rendered_for_chk,
        )
        issues.extend(mv_issues)

    return CheckResult(
        project=project,
        issues=tuple(issues),
        probed_durations=probed_durations,
        evidence_paths=tuple(evidence_paths),
        screening_results=tuple(screening_results),
    )


def plan_project(
    project_path: Path,
    *,
    tts_cmd_override: str | None = None,
    gap_override: float | None = None,
    crossfade_override: bool | None = None,
    strict_check: bool = True,
    db_path: Path | None = None,
) -> EpisodePlan:
    """Step 1: Probe every visual and narration source and compute deterministic timeline."""
    project, issues = load_project(
        project_path,
        tts_cmd_override=tts_cmd_override,
        gap_override=gap_override,
        crossfade_override=crossfade_override,
    )
    if project is None:
        msg = "\n".join(i.format() for i in issues)
        raise BuildError(f"Project failed validation:\n{msg}")

    errors = [i for i in issues if i.level == "error"]
    warnings = [i.format() for i in issues if i.level == "warning"]
    if strict_check and errors:
        full_check = check_project(
            project_path,
            tts_cmd_override=tts_cmd_override,
            gap_override=gap_override,
            crossfade_override=crossfade_override,
            db_path=db_path,
        )
        msg = "\n".join(i.format() for i in full_check.issues)
        raise BuildError(f"Project check failed with {len(full_check.errors)} error(s):\n{msg}")

    # Validate timings audio bounds before slicing
    timings_errors = _validate_timings_audio_bounds(project)
    if strict_check and timings_errors:
        msg = "\n".join(i.format() for i in timings_errors)
        raise BuildError(f"Timings validation failed with {len(timings_errors)} error(s):\n{msg}")

    paths = get_project_paths(project.project_path, project.title)
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    segments_cache_dir = paths.cache_dir / "segments"
    segments_cache_dir.mkdir(parents=True, exist_ok=True)

    planned: list[PlannedSegment] = []
    post_probe_errors: list[ValidationIssue] = []
    visual_info_cache: dict[Path, MediaInfo] = {}
    visual_hash_cache: dict[Path, str] = {}
    probed_durations: dict[str, float] = {}

    # Designated-model lock check at project level (v2.13)
    proj_lock_issue = _check_model_lock_issue(
        project.presenter_id,
        project.character,
        "project.presenter_id",
        project,
        db_path,
    )
    if proj_lock_issue is not None:
        post_probe_errors.append(proj_lock_issue)

    cursor = 0.0
    for idx, seg in enumerate(project.segments):
        if seg.presenter_id or seg.character:
            seg_lock_issue = _check_model_lock_issue(
                seg.presenter_id or project.presenter_id,
                seg.character or project.character,
                f"segment '{seg.id}'.presenter_id",
                project,
                db_path,
            )
            if seg_lock_issue is not None:
                post_probe_errors.append(seg_lock_issue)
        comp_layers: PlannedCompositeLayers | None = None
        composite_cache_payload: dict[str, Any] | None = None

        if seg.visual.kind == "composite":
            (
                comp_issues,
                bg_path,
                bg_info,
                pres_path,
                pres_info,
                fg_path,
                fg_info,
                placement_box,
            ) = _validate_composite_probed(seg, project, visual_info_cache)
            if comp_issues:
                post_probe_errors.extend(comp_issues)
            if (
                bg_path is None
                or bg_info is None
                or not bg_info.has_video
                or pres_path is None
                or pres_info is None
                or not pres_info.has_video
                or placement_box is None
                or seg.visual.composite is None
            ):
                continue

            if bg_path not in visual_hash_cache:
                visual_hash_cache[bg_path] = sha256_file(bg_path)
            if pres_path not in visual_hash_cache:
                visual_hash_cache[pres_path] = sha256_file(pres_path)
            fg_hash: str | None = None
            if fg_path is not None:
                if fg_path not in visual_hash_cache:
                    visual_hash_cache[fg_path] = sha256_file(fg_path)
                fg_hash = visual_hash_cache[fg_path]

            comp_spec = seg.visual.composite
            comp_layers = PlannedCompositeLayers(
                background_path=bg_path,
                background_info=bg_info,
                background_hash=visual_hash_cache[bg_path],
                presenter_path=pres_path,
                presenter_info=pres_info,
                presenter_hash=visual_hash_cache[pres_path],
                foreground_path=fg_path,
                foreground_info=fg_info,
                foreground_hash=fg_hash,
                placement_box=placement_box,
            )
            composite_cache_payload = {
                "background_hash": comp_layers.background_hash,
                "background_mode": comp_spec.background_mode,
                "presenter_hash": comp_layers.presenter_hash,
                "foreground_hash": comp_layers.foreground_hash,
                "key": comp_spec.key.to_cache_dict(),
                "placement": comp_spec.placement.to_cache_dict(),
            }
            v_path = pres_path
            v_info = pres_info
            v_hash = comp_layers.presenter_hash
        else:
            v_path = seg.visual.resolve_path(project.base_dir).resolve()
            if v_path not in visual_info_cache:
                visual_info_cache[v_path] = probe_media(v_path)
            v_info = visual_info_cache[v_path]

            vis_issues = _validate_visual_probed(seg, v_info, v_path)
            if vis_issues:
                post_probe_errors.extend(vis_issues)
                if not v_info.has_video:
                    continue

            if v_path not in visual_hash_cache:
                visual_hash_cache[v_path] = sha256_file(v_path)
            v_hash = visual_hash_cache[v_path]

        narration = prepare_segment_narration(project, seg, paths.cache_dir)
        base_dur = narration.probed_duration
        eff_dur: float | None = None
        dur = base_dur
        if seg.has_live_edit_overrides:
            t_in = max(0.0, seg.trim_in or 0.0)
            t_out = seg.trim_out if seg.trim_out is not None else base_dur
            if t_in >= base_dur:
                post_probe_errors.append(
                    ValidationIssue(
                        "error",
                        f"segment '{seg.id}'.trim_in",
                        f"trim_in ({t_in:.2f}s) must be less than probed duration ({base_dur:.2f}s).",
                    )
                )
            else:
                clamped_out = min(base_dur, t_out)
                trimmed_span = max(0.05, clamped_out - t_in)
                eff_dur = round(trimmed_span / float(seg.speed), 6)
                dur = eff_dur
        probed_durations[seg.id] = dur

        for c_idx, card in enumerate(seg.cards):
            if card.end > dur + CARD_WINDOW_EPSILON:
                post_probe_errors.append(
                    ValidationIssue(
                        "error",
                        f"segment '{seg.id}'.cards[{c_idx}]",
                        f"Card window ({card.start:.2f}s–{card.end:.2f}s) exceeds probed narration duration ({dur:.2f}s).",
                    )
                )

        if project.crossfade and len(project.segments) > 1 and dur <= project.crossfade_seconds * 2:
            post_probe_errors.append(
                ValidationIssue(
                    "error",
                    f"segment '{seg.id}'",
                    f"Segment duration ({dur:.2f}s) is too short for {project.crossfade_seconds:.2f}s crossfade.",
                )
            )

        speaking_plan: PlannedSpeakingSpec | None = None
        speaking_cache_payload: dict[str, Any] | None = None
        if seg.speaking:
            spk_rec, spk_exempt, spk_err = _resolve_speaking_pair(seg, project, db_path)
            if spk_err is not None:
                post_probe_errors.append(spk_err)
            elif not spk_exempt and spk_rec is not None and spk_rec.mouth_box is not None:
                eff_mode = _effective_speaking_mode(seg, v_info)
                measured_geom_dict: dict[str, Any] | None = None
                if eff_mode == "plate":
                    spk_w = (comp_layers.presenter_info.width or project.width) if comp_layers is not None else project.width
                    spk_h = (comp_layers.presenter_info.height or project.height) if comp_layers is not None else project.height
                    if spk_w > 2 and spk_w % 2 == 1:
                        spk_w -= 1
                    if spk_h > 2 and spk_h % 2 == 1:
                        spk_h -= 1
                    try:
                        plate_im = _load_plate_image(v_path, width=spk_w, height=spk_h)
                        registration = None
                        if seg.speaking_lip_line_y is not None:
                            registration = resolve_speaking_registration(
                                plate_im,
                                spk_rec.mouth_box,
                                supplied_lip_line_y=seg.speaking_lip_line_y,
                            )
                            geom = registration.geometry
                        else:
                            geom = measure_plate_geometry(plate_im, spk_rec.mouth_box)
                        if seg.speaking_painted_cavity is True and geom.mouth_is_open:
                            raise PaintedCavityError(
                                f"Painted oral cavity REFUSED for segment '{seg.id}' (pair '{spk_rec.id}'): "
                                f"plate '{v_path.name}' was measured as already open-mouthed "
                                f"(open_interior_score={geom.open_interior_score:.3f}); "
                                "animation must be warp-only."
                            )
                        measured_geom_dict = geom.to_dict()
                        if registration is not None:
                            measured_geom_dict["registration"] = registration.to_dict()
                    except (PaintedCavityError, VerificationError, FFmpegError, OSError) as exc:
                        post_probe_errors.append(
                            ValidationIssue(
                                "error",
                                f"segment '{seg.id}'.speaking",
                                str(exc),
                            )
                        )
                canvas_mb = _map_mouth_box_to_canvas(
                    spk_rec.mouth_box,
                    comp_layers.placement_box if comp_layers is not None else None,
                    project.width,
                    project.height,
                )
                # v2.16 WS2: the pair's performance profile rides the plan. A masked
                # profile (lock != none) on a mouth-animated pair is inconsistent bank
                # data and fails closed; no profile keeps the legacy path with a warning.
                perf_name: str | None = None
                try:
                    _prof = resolve_performance_profile(spk_rec)
                except MissingPerformanceProfile as exc:
                    _prof = None
                    post_probe_errors.append(
                        ValidationIssue("error", f"segment '{seg.id}'.speaking", str(exc))
                    )
                if _prof is not None:
                    if _prof.lock_mode != "none":
                        post_probe_errors.append(
                            ValidationIssue(
                                "error",
                                f"segment '{seg.id}'.speaking",
                                f"Bank pair '{spk_rec.id}' carries masked performance profile '{_prof.name}' " 
                                "but is not marked mask_frozen; a masked profile requires a mask_frozen pair " 
                                "(its mouth is never animated). Fix the bank record.",
                            )
                        )
                    else:
                        perf_name = _prof.name
                elif spk_rec.performance_profile is None and eff_mode == "plate":
                    warnings.append(
                        f"[warning] segment '{seg.id}'.speaking: bank pair '{spk_rec.id}' has no " 
                        "performance_profile (v2.16 WS2); the legacy jaw-only path is used. Set one with " 
                        f"`cutforge bank set-performance-profile {spk_rec.id} full`."
                    )
                speaking_plan = PlannedSpeakingSpec(
                    pair_id=spk_rec.id,
                    mouth_box=spk_rec.mouth_box,
                    mode=eff_mode,
                    canvas_mouth_box=canvas_mb,
                    painted_cavity=seg.speaking_painted_cavity,
                    measured_geometry=measured_geom_dict,
                    supplied_lip_line_y=seg.speaking_lip_line_y,
                    performance_profile=perf_name,
                )
                speaking_cache_payload = {
                    "pair_id": spk_rec.id,
                    "mouth_box": list(spk_rec.mouth_box),
                    "mode": eff_mode,
                    "painted_cavity": seg.speaking_painted_cavity,
                    "supplied_lip_line_y": seg.speaking_lip_line_y,
                    "performance_profile": perf_name,
                }
            elif spk_exempt and spk_rec is not None and spk_rec.performance_profile is not None:
                # v2.16 WS2: masked pair WITH a performance profile -> performance mode.
                # The warp-lock is MEASURED on the plate here (mask top edge for
                # covered-mouth; the banked mouth box for printed-mask) and rides the
                # plan + cache payload, so a re-measured lock re-renders.
                try:
                    _prof = resolve_performance_profile(spk_rec)
                    if _prof is None:
                        raise MissingPerformanceProfile(
                            f"Bank pair '{spk_rec.id}' performance_profile did not resolve."
                        )
                    spk_w = (comp_layers.presenter_info.width or project.width) if comp_layers is not None else project.width
                    spk_h = (comp_layers.presenter_info.height or project.height) if comp_layers is not None else project.height
                    if spk_w > 2 and spk_w % 2 == 1:
                        spk_w -= 1
                    if spk_h > 2 and spk_h % 2 == 1:
                        spk_h -= 1
                    plate_im = _load_plate_image(v_path, width=spk_w, height=spk_h)
                    mask_top_y = measure_mask_top_edge(plate_im) if _prof.lock_mode == "below-y" else None
                    lock = build_performance_lock(
                        _prof, (spk_w, spk_h), mouth_box=spk_rec.mouth_box, mask_top_y=mask_top_y
                    )
                    lock_dict = lock.to_dict()
                    lock_dict["profile"] = _prof.name
                    lock_dict["plate_size"] = [spk_w, spk_h]
                    if mask_top_y is not None:
                        lock_dict["mask_top_y"] = round(float(mask_top_y), 6)
                    mb = spk_rec.mouth_box if spk_rec.mouth_box is not None else (0.0, 0.0, 0.0, 0.0)
                    canvas_mb = _map_mouth_box_to_canvas(
                        mb,
                        comp_layers.placement_box if comp_layers is not None else None,
                        project.width,
                        project.height,
                    )
                    speaking_plan = PlannedSpeakingSpec(
                        pair_id=spk_rec.id,
                        mouth_box=mb,
                        mode="performance",
                        canvas_mouth_box=canvas_mb,
                        performance_profile=_prof.name,
                        performance_lock=lock_dict,
                    )
                    speaking_cache_payload = {
                        "pair_id": spk_rec.id,
                        "mouth_box": list(mb),
                        "mode": "performance",
                        "performance_profile": _prof.name,
                        "performance_lock": lock_dict,
                    }
                except (MissingPerformanceProfile, VerificationError, FFmpegError, OSError) as exc:
                    post_probe_errors.append(
                        ValidationIssue(
                            "error",
                            f"segment '{seg.id}'.speaking",
                            str(exc),
                        )
                    )
            elif spk_exempt and spk_rec is not None:
                warnings.append(
                    f"[warning] segment '{seg.id}'.speaking: masked bank pair '{spk_rec.id}' has no " 
                    "performance_profile (v2.16 WS2); it will render as a still plate. Set one with " 
                    f"`cutforge bank set-performance-profile {spk_rec.id} <full|printed-mask|covered-mouth>`."
                )

        cache_key = compute_segment_cache_key(
            visual_hash=v_hash,
            narration_hash=narration.wav_hash,
            cards=seg.cards,
            theme=seg.theme,
            visual_mode=seg.visual.mode,
            width=project.width,
            height=project.height,
            fps=project.fps,
            visual_start=seg.visual.start,
            visual_treatment=seg.visual_treatment,
            duration=dur,
            zoom_ramp=zoom_ramp_cache_dict(
                seg.visual_treatment,
                visual_mode=seg.visual.mode,
                duration=dur,
                fps=project.fps,
            ),
            composite=composite_cache_payload,
            speaking=speaking_cache_payload,
            live_edit=seg.live_edit_cache_dict(),
            style=project.style,
            tool_version=__version__,
        )
        cached_render_path = segments_cache_dir / f"{seg.id}_{cache_key}.mp4"

        planned.append(
            PlannedSegment(
                spec=seg,
                visual_path=v_path,
                visual_info=v_info,
                visual_hash=v_hash,
                narration=narration,
                offset_seconds=cursor,
                cache_key=cache_key,
                cached_render_path=cached_render_path,
                composite_layers=comp_layers,
                speaking=speaking_plan,
                effective_duration=eff_dur,
            )
        )

        if idx < len(project.segments) - 1:
            if project.crossfade:
                cursor += dur - project.crossfade_seconds
            else:
                cursor += dur + project.gap_seconds
        else:
            cursor += dur

    if post_probe_errors:
        msg = "\n".join(i.format() for i in post_probe_errors)
        raise BuildError(f"Post-probe validation failed with {len(post_probe_errors)} error(s):\n{msg}")

    # Run loop-guard with complete probed durations (warnings only)
    lg_issues = loop_guard_issues(
        project,
        probed_durations,
        visual_info_cache=visual_info_cache,
        visual_hash_cache=visual_hash_cache,
    )
    warnings.extend(i.format() for i in lg_issues)

    return EpisodePlan(
        project=project,
        paths=paths,
        segments=tuple(planned),
        total_duration=cursor,
        warnings=tuple(warnings),
    )


def format_plan_table(plan: EpisodePlan) -> str:
    """Format the probed episode plan for terminal display before rendering."""
    p = plan.project
    join_desc = (
        f"crossfade {p.crossfade_seconds:.2f}s"
        if p.crossfade
        else f"hard cuts + {p.gap_seconds:.2f}s silence gap"
    )
    lines = [
        f"Episode Plan: {p.title}",
        f"Resolution: {p.width}x{p.height} @ {p.fps}fps | Join: {join_desc} | Cap: {p.size_cap_mb:.1f} MB",
        f"{'#':>2}  {'Segment':<18} {'Offset':>8} {'Duration':>9} {'Theme':<11} {'Mode':<8} {'Cards':>5}",
        "-" * 70,
    ]
    for idx, seg in enumerate(plan.segments, start=1):
        lines.append(
            f"{idx:>2}  {seg.spec.id:<18} {seg.offset_seconds:>7.2f}s {seg.duration:>8.2f}s "
            f"{seg.spec.theme:<11} {seg.spec.visual.mode:<8} {len(seg.spec.cards):>5d}"
        )
    lines.append("-" * 70)
    lines.append(f"Total planned runtime (from probes): {plan.total_duration:.2f}s")
    return "\n".join(lines)


def _is_valid_cached_render(path: Path, expected_duration: float) -> bool:
    if not path.exists():
        return False
    try:
        info = probe_media(path)
    except FFmpegError:
        return False
    if not info.has_video or not info.has_audio or info.duration is None:
        return False
    return abs(info.duration - expected_duration) <= DURATION_TOLERANCE_SECONDS


def _even_ceil(value: float) -> int:
    n = max(2, int(math.ceil(value)))
    return n if n % 2 == 0 else n + 1


# v2.17.0: push-ins/pull-outs are CENTER-LOCKED SUPERSAMPLED CROP zooms.
# ffmpeg's zoompan quantizes its crop window to integer pixels at the
# resolution it runs at; at native resolution (the Ep. 14 episode build
# script's hand-rolled push_stage) or at the old 1.25x upscale, those
# whole-pixel steps land unevenly frame to frame and the push-in reads on
# screen as wandering / drifting instead of travelling straight (Mark's
# flag on Ep. 14, 2026-12-16; the Dec 12 QC had already proven the center
# formulas and anchors right - the remaining defect was quantization).
# The replacement runs the SAME zoompan center formulas at the x4
# supersampled resolution instead: the crop window's integer steps then
# cost 1 supersampled px = 0.25 output px, the window stays centered by
# construction at every frame, and a lanczos downscale to the project
# size smooths what little quantization remains.
ZOOM_SUPERSAMPLE_FACTOR = 4


def _center_locked_zoom_filters(
    W: int,
    H: int,
    FPS: int,
    mode: str,
    rate: float,
    n_frames: int,
    *,
    still: bool = False,
) -> list[str]:
    """Filter list for a center-locked supersampled crop zoom.

    Zoom semantics match the retired zoompan paths: push_in runs
    1 -> 1+rate across the segment's full duration; pull_out runs the same
    ramp in reverse (1+rate -> 1). `n_frames` is the segment's frame
    count; the ramp denominator is n_frames-1 so the final frame lands on
    the end zoom, as the zoompan 'on' ramp did. For still sources
    (`still=True`) a loop+fps pair is inserted so the single frame becomes
    a frame stream before the animated crop.
    """
    ss_w = W * ZOOM_SUPERSAMPLE_FACTOR
    ss_h = H * ZOOM_SUPERSAMPLE_FACTOR
    denom = max(1, n_frames - 1)
    if mode == "push_in":
        z_expr = f"1+{rate:.6f}*min(1,on/{denom})"
    else:
        z_expr = f"{1.0 + rate:.6f}-{rate:.6f}*min(1,on/{denom})"
    filters = [
        f"scale={ss_w}:{ss_h}:force_original_aspect_ratio=increase",
        f"crop={ss_w}:{ss_h}",
    ]
    if still:
        # zoompan generates the frame stream from the single still frame
        # (d = the segment's full frame count); video paths feed it one
        # frame at a time (d = 1) after their own fps stage.
        d_frames = n_frames
    else:
        d_frames = 1
    filters.append(
        f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={d_frames}:s={ss_w}x{ss_h}:fps={FPS}"
    )
    filters.append(f"scale={W}:{H}:flags=lanczos")
    return filters


def _build_visual_filter_chain(
    plan: EpisodePlan,
    seg: PlannedSegment,
) -> tuple[list[str], str]:
    """Build ffmpeg input args for [0:v] and the filter string terminating at [vbase].

    Segments without visual_treatment and with visual.start == 0 keep the exact v1 filtergraph.
    """
    p = plan.project
    W, H, FPS = p.width, p.height, p.fps
    dur = seg.duration
    mode = seg.spec.visual.mode
    has_live_edit = seg.spec.has_live_edit_overrides
    start = seg.spec.trim_in if (has_live_edit and seg.spec.trim_in is not None) else seg.spec.visual.start
    vt = seg.spec.visual_treatment

    # Untreated v1 fast-path (bit-for-bit v1 filtergraph shape; never altered for default segments)
    if vt is None and start == 0.0 and not has_live_edit:
        if mode == "loop":
            in_args = ["-stream_loop", "-1", "-i", str(seg.visual_path)]
            vf = (
                f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
                f"crop={W}:{H},setsar=1,fps={FPS},trim=duration={dur:.6f},setpts=PTS-STARTPTS[vbase]"
            )
            return in_args, vf
        if mode == "stretch":
            in_args = ["-i", str(seg.visual_path)]
            src_dur = seg.visual_info.duration or 0.0
            if src_dur < dur + 0.5:
                extra = max(0.5, dur - src_dur + 1.0)
                vf = (
                    f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
                    f"crop={W}:{H},setsar=1,fps={FPS},"
                    f"tpad=stop_mode=clone:stop_duration={extra:.3f},"
                    f"trim=duration={dur:.6f},setpts=PTS-STARTPTS[vbase]"
                )
            else:
                vf = (
                    f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
                    f"crop={W}:{H},setsar=1,fps={FPS},trim=duration={dur:.6f},setpts=PTS-STARTPTS[vbase]"
                )
            return in_args, vf
        if mode == "still":
            in_args = ["-i", str(seg.visual_path)]
            total_frames = max(1, math.ceil(dur * FPS))
            vf = (
                "[0:v]"
                + ",".join(
                    _center_locked_zoom_filters(
                        W, H, FPS, "push_in", 0.12, total_frames, still=True
                    )
                )
                + f",setsar=1,trim=duration={dur:.6f},setpts=PTS-STARTPTS[vbase]"
            )
            return in_args, vf
        raise BuildError(f"Unsupported visual mode: {mode!r}")

    # Treated / start-offset / Live Edit path (v1.1 + v2.14)
    speed = (vt.speed if vt is not None else 1.0) * (seg.spec.speed if has_live_edit else 1.0)
    mirror = vt.mirror if vt is not None else False
    zoom = vt.zoom if vt is not None else ZoomSpec("none", 0.0)
    zoom_specified = vt.zoom_specified if vt is not None else False

    src_w = seg.visual_info.width or W
    src_h = seg.visual_info.height or H
    crop_box = resolve_crop_box(vt.crop, src_w, src_h, W, H) if vt is not None else None

    filters: list[str] = []

    if mode == "loop":
        in_args = ["-stream_loop", "-1", "-i", str(seg.visual_path)]
        if start > 0.0:
            filters.append(f"trim=start={start:.6f}")
            filters.append("setpts=PTS-STARTPTS")
        if abs(speed - 1.0) >= 1e-6:
            filters.append(f"setpts=PTS/{speed:.6f}")
        if mirror:
            filters.append("hflip")
        if crop_box is not None:
            filters.append(f"crop={crop_box.w}:{crop_box.h}:{crop_box.x}:{crop_box.y}")

        if zoom.mode in ("push_in", "pull_out"):
            n_frames = max(2, int(math.ceil(dur * FPS)))
            filters.extend(
                [
                    f"fps={FPS}",
                    f"trim=duration={dur:.6f}",
                    "setpts=PTS-STARTPTS",
                    *_center_locked_zoom_filters(W, H, FPS, zoom.mode, zoom.rate, n_frames),
                    "setsar=1",
                    f"fps={FPS}",
                    f"trim=duration={dur:.6f}",
                    "setpts=PTS-STARTPTS",
                ]
            )
        else:
            filters.extend(
                [
                    f"scale={W}:{H}:force_original_aspect_ratio=increase",
                    f"crop={W}:{H}",
                    "setsar=1",
                    f"fps={FPS}",
                    f"trim=duration={dur:.6f}",
                    "setpts=PTS-STARTPTS",
                ]
            )
        return in_args, f"[0:v]{','.join(filters)}[vbase]"

    if mode == "stretch":
        if start > 0.0:
            in_args = ["-ss", f"{start:.6f}", "-i", str(seg.visual_path)]
        else:
            in_args = ["-i", str(seg.visual_path)]

        if abs(speed - 1.0) >= 1e-6:
            filters.append(f"setpts=PTS/{speed:.6f}")
        if mirror:
            filters.append("hflip")
        if crop_box is not None:
            filters.append(f"crop={crop_box.w}:{crop_box.h}:{crop_box.x}:{crop_box.y}")

        src_dur = seg.visual_info.duration or 0.0
        eff_src_dur = max(0.0, (src_dur - start) / speed)
        pad_filter: str | None = None
        if eff_src_dur < dur + 0.5:
            extra = max(0.5, dur - eff_src_dur + 1.0)
            pad_filter = f"tpad=stop_mode=clone:stop_duration={extra:.3f}"

        if zoom.mode in ("push_in", "pull_out"):
            n_frames = max(2, int(math.ceil(dur * FPS)))
            filters.append(f"fps={FPS}")
            if pad_filter:
                filters.append(pad_filter)
            filters.extend(
                [
                    f"trim=duration={dur:.6f}",
                    "setpts=PTS-STARTPTS",
                    *_center_locked_zoom_filters(W, H, FPS, zoom.mode, zoom.rate, n_frames),
                    "setsar=1",
                    f"fps={FPS}",
                    f"trim=duration={dur:.6f}",
                    "setpts=PTS-STARTPTS",
                ]
            )
        else:
            filters.extend(
                [
                    f"scale={W}:{H}:force_original_aspect_ratio=increase",
                    f"crop={W}:{H}",
                    "setsar=1",
                    f"fps={FPS}",
                ]
            )
            if pad_filter:
                filters.append(pad_filter)
            filters.extend([f"trim=duration={dur:.6f}", "setpts=PTS-STARTPTS"])
        return in_args, f"[0:v]{','.join(filters)}[vbase]"

    if mode == "still":
        in_args = ["-i", str(seg.visual_path)]
        if mirror:
            filters.append("hflip")
        if crop_box is not None:
            filters.append(f"crop={crop_box.w}:{crop_box.h}:{crop_box.x}:{crop_box.y}")

        eff_mode = zoom.mode if zoom_specified else "push_in"
        eff_rate = zoom.rate if zoom_specified else 0.12

        if eff_mode == "none":
            filters.extend(
                [
                    f"scale={W}:{H}:force_original_aspect_ratio=increase",
                    f"crop={W}:{H}",
                    "setsar=1",
                    "loop=loop=-1:size=1:start=0",
                    f"fps={FPS}",
                    f"trim=duration={dur:.6f}",
                    "setpts=PTS-STARTPTS",
                ]
            )
        else:
            total_frames = max(2, math.ceil(dur * FPS))
            filters.extend(
                [
                    *_center_locked_zoom_filters(
                        W, H, FPS, eff_mode, eff_rate, total_frames, still=True
                    ),
                    "setsar=1",
                    f"trim=duration={dur:.6f}",
                    "setpts=PTS-STARTPTS",
                ]
            )
        return in_args, f"[0:v]{','.join(filters)}[vbase]"

    raise BuildError(f"Unsupported visual mode: {mode!r}")


def build_segment_audio_filter(
    seg: PlannedSegment,
    audio_idx: int,
) -> tuple[str | None, str]:
    """Build optional audio filtergraph for non-destructive Live Edit (trim/speed/volume).

    Returns `(filter_string_or_None, audio_map_spec)`.
    A segment with all-default Live Edit fields returns `(None, f"{audio_idx}:a:0")` — zero new filters.
    """
    if not seg.spec.has_live_edit_overrides:
        return None, f"{audio_idx}:a:0"

    chain: list[str] = []
    t_in = seg.spec.trim_in
    t_out = seg.spec.trim_out
    if (t_in is not None and t_in > 0.0) or t_out is not None:
        parts: list[str] = []
        if t_in is not None and t_in > 0.0:
            parts.append(f"start={t_in:.6f}")
        if t_out is not None:
            parts.append(f"end={t_out:.6f}")
        chain.append("atrim=" + ":".join(parts))
        chain.append("asetpts=PTS-STARTPTS")

    if abs(seg.spec.speed - 1.0) >= 1e-6:
        # Live Edit speed is bounded to [0.5, 2.0], which ffmpeg's atempo handles natively in one stage.
        chain.append(f"atempo={seg.spec.speed:.6f}")

    if abs(seg.spec.volume - 1.0) >= 1e-6:
        chain.append(f"volume={seg.spec.volume:.6f}")

    if not chain:
        return None, f"{audio_idx}:a:0"
    return f"[{audio_idx}:a:0]{','.join(chain)}[abase]", "[abase]"


def _build_composite_filter_chain(
    plan: EpisodePlan,
    seg: PlannedSegment,
) -> tuple[list[str], list[str], str, int]:
    """Build ffmpeg input args and filtergraph for a 3-layer composite segment.

    Stack back-to-front:
      [0:v] background (looping/trimmed video or held still image)
      [1:v] presenter  (chromakey + optional despill + scaled + placed)
      [2:v] foreground (optional RGBA image plate scaled to canvas)

    Returns (input_args, filter_parts, output_label, next_input_index).
    """
    comp = seg.spec.visual.composite
    layers = seg.composite_layers
    if comp is None or layers is None:
        raise BuildError(f"Segment '{seg.spec.id}' is marked composite but missing composite layers.")

    p = plan.project
    W, H, FPS = p.width, p.height, p.fps
    dur = seg.duration

    in_args: list[str] = []
    filter_parts: list[str] = []

    # Input 0: background plate
    if layers.background_info.is_image or comp.background_mode == "still":
        in_args.extend(["-loop", "1", "-framerate", str(FPS), "-i", str(layers.background_path)])
        bg_chain = (
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H},setsar=1,fps={FPS},trim=duration={dur:.6f},setpts=PTS-STARTPTS,format=rgba[bg]"
        )
    elif comp.background_mode == "stretch":
        in_args.extend(["-i", str(layers.background_path)])
        bg_dur = layers.background_info.duration or 0.0
        bg_steps = [
            f"scale={W}:{H}:force_original_aspect_ratio=increase",
            f"crop={W}:{H}",
            "setsar=1",
            f"fps={FPS}",
        ]
        if bg_dur < dur + 0.5:
            extra = max(0.5, dur - bg_dur + 1.0)
            bg_steps.append(f"tpad=stop_mode=clone:stop_duration={extra:.3f}")
        bg_steps.extend([f"trim=duration={dur:.6f}", "setpts=PTS-STARTPTS", "format=rgba"])
        bg_chain = f"[0:v]{','.join(bg_steps)}[bg]"
    else:
        # "loop" (default): shorter videos loop cleanly, longer videos trim cleanly
        in_args.extend(["-stream_loop", "-1", "-i", str(layers.background_path)])
        bg_chain = (
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H},setsar=1,fps={FPS},trim=duration={dur:.6f},setpts=PTS-STARTPTS,format=rgba[bg]"
        )
    filter_parts.append(bg_chain)

    # Input 1: presenter video take (keyed + optional despill + scaled + placed)
    in_args.extend(["-i", str(layers.presenter_path)])
    px, py, pw, ph = layers.placement_box
    key = comp.key

    pres_dur = layers.presenter_info.duration or 0.0
    pres_steps = [f"fps={FPS}"]
    if pres_dur < dur + 0.5:
        extra_p = max(0.5, dur - pres_dur + 1.0)
        pres_steps.append(f"tpad=stop_mode=clone:stop_duration={extra_p:.3f}")
    pres_steps.extend(
        [
            f"trim=duration={dur:.6f}",
            "setpts=PTS-STARTPTS",
            f"chromakey=color={key.color}:similarity={key.similarity:.4f}:blend={key.blend:.4f}",
            "format=rgba",
        ]
    )
    if key.despill:
        pres_steps.append(f"despill=type={key.despill_type}")
    pres_steps.extend([f"scale={pw}:{ph}:flags=lanczos", "setsar=1"])
    filter_parts.append(f"[1:v]{','.join(pres_steps)}[pres]")

    next_idx = 2
    if layers.foreground_path is not None and layers.foreground_info is not None:
        filter_parts.append(f"[bg][pres]overlay=x={px}:y={py}:eof_action=pass[comp1]")
        if layers.foreground_info.is_image:
            in_args.extend(["-loop", "1", "-framerate", str(FPS), "-i", str(layers.foreground_path)])
        else:
            in_args.extend(["-stream_loop", "-1", "-i", str(layers.foreground_path)])
        filter_parts.append(
            f"[2:v]scale={W}:{H}:flags=lanczos,setsar=1,format=rgba,"
            f"fps={FPS},trim=duration={dur:.6f},setpts=PTS-STARTPTS[fg]"
        )
        filter_parts.append("[comp1][fg]overlay=x=0:y=0[vbase]")
        next_idx = 3
    else:
        filter_parts.append(f"[bg][pres]overlay=x={px}:y={py}:eof_action=pass[vbase]")

    return in_args, filter_parts, "[vbase]", next_idx


def _render_composite_base(
    plan: EpisodePlan,
    seg: PlannedSegment,
) -> tuple[Path, MediaInfo]:
    """Render a 3-layer composite scene to a cached intermediate video so existing visual_treatment applies."""
    p = plan.project
    comp = seg.spec.visual.composite
    layers = seg.composite_layers
    if comp is None or layers is None:
        raise BuildError(f"Segment '{seg.spec.id}' missing composite layers.")

    composites_dir = plan.paths.cache_dir / "composites"
    composites_dir.mkdir(parents=True, exist_ok=True)
    base_key = sha256_json(
        {
            "kind": "composite_base",
            "background_hash": layers.background_hash,
            "background_mode": comp.background_mode,
            "presenter_hash": layers.presenter_hash,
            "foreground_hash": layers.foreground_hash,
            "key": comp.key.to_cache_dict(),
            "placement": comp.placement.to_cache_dict(),
            "duration": round(seg.duration, 4),
            "width": p.width,
            "height": p.height,
            "fps": p.fps,
            "tool_version": __version__,
        }
    )[:24]
    base_path = composites_dir / f"{seg.spec.id}_{base_key}.mp4"

    if base_path.exists():
        try:
            info = probe_media(base_path)
            if (
                info.has_video
                and info.duration is not None
                and abs(info.duration - seg.duration) <= DURATION_TOLERANCE_SECONDS
            ):
                return base_path, info
        except FFmpegError:
            pass

    comp_in_args, comp_filters, base_label, _ = _build_composite_filter_chain(plan, seg)
    tmp_base = atomic_tmp_path(base_path)
    run_ffmpeg(
        [
            *comp_in_args,
            "-filter_complex",
            ";".join(comp_filters),
            "-map",
            base_label,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(p.fps),
            "-video_track_timescale",
            "90000",
            "-t",
            f"{seg.duration:.6f}",
            "-f",
            "mp4",
            str(tmp_base),
        ],
        description=f"render composite base for segment '{seg.spec.id}'",
    )
    base_info = verify_and_commit(
        tmp_base,
        base_path,
        expected_duration=seg.duration,
        tolerance=DURATION_TOLERANCE_SECONDS,
        require_video=True,
        require_audio=False,
    )
    return base_path, base_info


def render_segment(
    plan: EpisodePlan,
    seg: PlannedSegment,
    *,
    fonts: ResolvedFonts | None = None,
) -> tuple[Path, bool]:
    """Step 3: Render one segment to H.264/AAC (CRF 19, AAC 160k) with restart-safe caching.

    Returns (cached_mp4_path, cache_hit).
    """
    if _is_valid_cached_render(seg.cached_render_path, seg.duration):
        return seg.cached_render_path, True

    p = plan.project
    W, H, FPS = p.width, p.height, p.fps
    dur = seg.duration

    # Render card PNGs into cache/cards/
    cards_dir = plan.paths.cache_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    card_pngs: list[Path] = []
    if seg.spec.cards:
        resolved_fonts = fonts or resolve_fonts()
        for c_idx, card in enumerate(seg.spec.cards):
            card_path = cards_dir / f"{seg.spec.id}_{seg.cache_key}_card_{c_idx:02d}.png"
            render_card_png(
                card,
                seg.spec.theme,
                card_path,
                canvas_width=W,
                canvas_height=H,
                fonts=resolved_fonts,
            )
            card_pngs.append(card_path)

    # Plate-driven speaking shot (v2.7): animate mouth from line audio into cached MP4,
    # then feed directly into the single existing visual/composite/treatment/card pipeline.
    if seg.speaking is not None and seg.speaking.mode in ("plate", "performance"):
        speaking_dir = plan.paths.cache_dir / "speaking"
        speaking_dir.mkdir(parents=True, exist_ok=True)
        spk_w = (seg.composite_layers.presenter_info.width or W) if seg.composite_layers else W
        spk_h = (seg.composite_layers.presenter_info.height or H) if seg.composite_layers else H
        if spk_w > 2 and spk_w % 2 == 1:
            spk_w -= 1
        if spk_h > 2 and spk_h % 2 == 1:
            spk_h -= 1
        spk_key = sha256_json(
            {
                "kind": "speaking_plate",
                "visual_hash": seg.visual_hash,
                "narration_hash": seg.narration.wav_hash,
                "mouth_box": list(seg.speaking.mouth_box),
                "painted_cavity": seg.speaking.painted_cavity,
                "supplied_lip_line_y": seg.speaking.supplied_lip_line_y,
                "performance_profile": seg.speaking.performance_profile,
                "performance_amplitude_scale": seg.speaking.performance_amplitude_scale,
                "performance_lock": seg.speaking.performance_lock,
                "width": spk_w,
                "height": spk_h,
                "fps": FPS,
                "duration": round(dur, 4),
                "tool_version": __version__,
            }
        )[:24]
        spk_mp4 = speaking_dir / f"{seg.spec.id}_{spk_key}.mp4"
        if _is_valid_cached_render(spk_mp4, dur):
            spk_info = probe_media(spk_mp4)
        elif seg.speaking.mode == "performance":
            # v2.16 WS2: masked-profile performance render (no jaw warp, ever).
            _prof = PERFORMANCE_PROFILE_DEFS[seg.speaking.performance_profile]
            _mb = seg.speaking.mouth_box
            spk_mp4, spk_info = render_performance_plate_video(
                seg.visual_path,
                seg.narration.wav_path,
                spk_mp4,
                profile=_prof,
                mouth_box=_mb if (_mb[2] > 0 and _mb[3] > 0) else None,
                width=spk_w,
                height=spk_h,
                fps=FPS,
                duration=dur,
                amplitude_scale=seg.speaking.performance_amplitude_scale,
            )
        else:
            spk_mp4, spk_info = render_speaking_plate_video(
                seg.visual_path,
                seg.narration.wav_path,
                seg.speaking.mouth_box,
                spk_mp4,
                width=spk_w,
                height=spk_h,
                fps=FPS,
                duration=dur,
                painted_cavity=seg.speaking.painted_cavity,
                supplied_lip_line_y=seg.speaking.supplied_lip_line_y,
            )
            if seg.speaking.performance_profile == "full":
                # v2.16 WS2: performance post-pass — head/eye/body life on top of the
                # jaw warp, as its own cached artifact.
                perf_key = sha256_json(
                    {
                        "kind": "performance_full",
                        "speaking_key": spk_key,
                        "amplitude_scale": seg.speaking.performance_amplitude_scale,
                        "tool_version": __version__,
                    }
                )[:24]
                perf_mp4 = speaking_dir / f"{seg.spec.id}_perf_{perf_key}.mp4"
                if _is_valid_cached_render(perf_mp4, dur):
                    perf_info = probe_media(perf_mp4)
                else:
                    _geom = (
                        measured_geometry_from_dict(seg.speaking.measured_geometry)
                        if seg.speaking.measured_geometry is not None
                        else None
                    )
                    perf_mp4, perf_info = apply_performance_to_video(
                        spk_mp4,
                        perf_mp4,
                        profile=PERFORMANCE_PROFILE_DEFS["full"],
                        mouth_box=seg.speaking.mouth_box,
                        geometry=_geom,
                        fps=FPS,
                        amplitude_scale=seg.speaking.performance_amplitude_scale,
                    )
                spk_mp4, spk_info = perf_mp4, perf_info

        if seg.spec.visual.kind == "composite" and seg.composite_layers is not None:
            new_layers = replace(seg.composite_layers, presenter_path=spk_mp4, presenter_info=spk_info)
            seg = replace(seg, visual_path=spk_mp4, visual_info=spk_info, composite_layers=new_layers)
        else:
            # Composed locked-off speaking frame by default (unless caller explicitly requested zoom)
            eff_vt = seg.spec.visual_treatment
            if eff_vt is None:
                eff_vt = VisualTreatmentSpec(crop="full", zoom=ZoomSpec(mode="none", rate=0.0), zoom_specified=True)
            new_spec = replace(
                seg.spec,
                visual=VisualSpec(source=str(spk_mp4), mode="stretch", start=0.0, kind="standard", composite=None),
                visual_treatment=eff_vt,
            )
            seg = replace(seg, spec=new_spec, visual_path=spk_mp4, visual_info=spk_info)

    if seg.spec.visual.kind == "composite" and seg.composite_layers is not None:
        if seg.spec.visual_treatment is None:
            comp_in_args, filter_parts, current_label, audio_idx = _build_composite_filter_chain(plan, seg)
            args: list[str] = [*comp_in_args]
            args.extend(["-i", str(seg.narration.wav_path)])
            for c_png in card_pngs:
                args.extend(["-i", str(c_png)])
            card_first_idx = audio_idx + 1
        else:
            # Render the composite scene to one segment video first, then feed it through the
            # single existing visual_treatment + card pipeline (no parallel treatment code).
            base_mp4, base_info = _render_composite_base(plan, seg)
            treated_spec = replace(
                seg.spec,
                visual=VisualSpec(source=str(base_mp4), mode="stretch", start=0.0, kind="standard", composite=None),
            )
            treated_seg = replace(seg, spec=treated_spec, visual_path=base_mp4, visual_info=base_info)
            visual_in_args, visual_filter = _build_visual_filter_chain(plan, treated_seg)
            args = [*visual_in_args]
            audio_idx = 1
            args.extend(["-i", str(seg.narration.wav_path)])
            for c_png in card_pngs:
                args.extend(["-i", str(c_png)])
            filter_parts = [visual_filter]
            current_label = "[vbase]"
            card_first_idx = 2
    else:
        visual_in_args, visual_filter = _build_visual_filter_chain(plan, seg)
        args = [*visual_in_args]
        audio_idx = 1
        # Input 1: prepared segment narration WAV
        args.extend(["-i", str(seg.narration.wav_path)])
        # Inputs 2..: card PNG overlays
        for c_png in card_pngs:
            args.extend(["-i", str(c_png)])
        filter_parts = [visual_filter]
        current_label = "[vbase]"
        card_first_idx = 2

    for c_idx, card in enumerate(seg.spec.cards):
        inp_label = f"[{card_first_idx + c_idx}:v]"
        next_label = f"[vc{c_idx}]"
        filter_parts.append(
            f"{current_label}{inp_label}overlay=x={card.x}:y={card.y}:"
            f"enable='between(t,{card.start:.3f},{card.end:.3f})'{next_label}"
        )
        current_label = next_label

    audio_filter, audio_map = build_segment_audio_filter(seg, audio_idx)
    if audio_filter is not None:
        filter_parts.append(audio_filter)

    tmp_path = atomic_tmp_path(seg.cached_render_path)
    args.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            current_label,
            "-map",
            audio_map,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-profile:v",
            "high",
            "-level:v",
            "4.0",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-video_track_timescale",
            "90000",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-t",
            f"{dur:.6f}",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(tmp_path),
        ]
    )

    run_ffmpeg(args, description=f"render segment '{seg.spec.id}'")
    verify_and_commit(
        tmp_path,
        seg.cached_render_path,
        expected_duration=dur,
        tolerance=DURATION_TOLERANCE_SECONDS,
        require_video=True,
        require_audio=True,
    )
    return seg.cached_render_path, False


def _render_gap_clip(
    plan: EpisodePlan,
    preceding_seg: PlannedSegment,
) -> Path:
    """Create a cached frozen-last-frame gap clip matching segment codec params for clean stream-copy concat."""
    p = plan.project
    gap = p.gap_seconds
    gaps_dir = plan.paths.cache_dir / "gaps"
    gaps_dir.mkdir(parents=True, exist_ok=True)

    gap_key = sha256_json(
        {
            "kind": "gap_clip",
            "preceding_key": preceding_seg.cache_key,
            "gap_seconds": gap,
            "width": p.width,
            "height": p.height,
            "fps": p.fps,
            "tool_version": __version__,
        }
    )[:24]
    gap_path = gaps_dir / f"gap_{preceding_seg.spec.id}_{gap_key}.mp4"

    if _is_valid_cached_render(gap_path, gap):
        return gap_path

    last_frame_png = gaps_dir / f"lastframe_{preceding_seg.spec.id}_{gap_key}.png"
    run_ffmpeg(
        [
            "-sseof",
            "-0.15",
            "-i",
            str(preceding_seg.cached_render_path),
            "-frames:v",
            "1",
            "-f",
            "image2",
            str(last_frame_png),
        ],
        description=f"extract last frame of '{preceding_seg.spec.id}'",
    )

    tmp_gap = atomic_tmp_path(gap_path)
    run_ffmpeg(
        [
            "-loop",
            "1",
            "-framerate",
            str(p.fps),
            "-i",
            str(last_frame_png),
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=48000:cl=stereo:d={gap:.6f}",
            "-t",
            f"{gap:.6f}",
            "-vf",
            f"scale={p.width}:{p.height},setsar=1,fps={p.fps}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-profile:v",
            "high",
            "-level:v",
            "4.0",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(p.fps),
            "-video_track_timescale",
            "90000",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(tmp_gap),
        ],
        description=f"render gap clip after '{preceding_seg.spec.id}'",
    )
    verify_and_commit(
        tmp_gap,
        gap_path,
        expected_duration=gap,
        tolerance=0.25,
        require_video=True,
        require_audio=True,
    )
    return gap_path


def assemble_master(plan: EpisodePlan) -> MediaInfo:
    """Step 4: Concat segment renders + loudnormed narration -> <title>.master.mp4.tmp -> probe -> rename."""
    p = plan.project
    master_path = plan.paths.master_path
    tmp_master = atomic_tmp_path(master_path)

    if not p.crossfade or len(plan.segments) == 1:
        any_live_edit = any(seg.spec.has_live_edit_overrides for seg in plan.segments)

        concat_files: list[Path] = []
        for idx, seg in enumerate(plan.segments):
            concat_files.append(seg.cached_render_path)
            if idx < len(plan.segments) - 1 and p.gap_seconds > 0:
                gap_clip = _render_gap_clip(plan, seg)
                concat_files.append(gap_clip)

        concat_list_path = plan.paths.cache_dir / "concat_list.txt"
        concat_list_path.write_text(
            "\n".join(ffmpeg_concat_escape(f) for f in concat_files) + "\n",
            encoding="utf-8",
        )

        if any_live_edit:
            # Preserve per-segment Live Edit audio (atrim / atempo / volume) directly from segment renders.
            run_ffmpeg(
                [
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    "-f",
                    "mp4",
                    str(tmp_master),
                ],
                description="assemble master (live-edit stream copy)",
            )
        else:
            episode_audio_path, _ = build_episode_narration(
                [seg.narration for seg in plan.segments],
                gap_seconds=p.gap_seconds,
                cache_dir=plan.paths.cache_dir,
            )

            run_ffmpeg(
                [
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list_path),
                    "-i",
                    str(episode_audio_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    "-f",
                    "mp4",
                    str(tmp_master),
                ],
                description="assemble master (stream copy)",
            )
    else:
        cf = p.crossfade_seconds
        args: list[str] = []
        for seg in plan.segments:
            args.extend(["-i", str(seg.cached_render_path)])

        v_filters: list[str] = []
        a_filters: list[str] = []

        prev_v = "[0:v]"
        prev_a = "[0:a]"
        running_dur = plan.segments[0].duration

        for idx in range(1, len(plan.segments)):
            offset = max(0.0, running_dur - cf)
            out_v = f"[xv{idx}]"
            out_a = f"[xa{idx}]"
            v_filters.append(
                f"{prev_v}[{idx}:v]xfade=transition=fade:duration={cf:.6f}:offset={offset:.6f}{out_v}"
            )
            a_filters.append(
                f"{prev_a}[{idx}:a]acrossfade=d={cf:.6f}:c1=tri:c2=tri{out_a}"
            )
            prev_v = out_v
            prev_a = out_a
            running_dur = offset + plan.segments[idx].duration

        a_filters.append(f"{prev_a}{LOUDNORM_FILTER}[aout]")
        filter_complex = ";".join([*v_filters, *a_filters])

        args.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                prev_v,
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(p.fps),
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(tmp_master),
            ]
        )
        run_ffmpeg(args, description="assemble master (crossfade)")

    return verify_and_commit(
        tmp_master,
        master_path,
        expected_duration=plan.total_duration,
        tolerance=DURATION_TOLERANCE_SECONDS,
        require_video=True,
        require_audio=True,
    )


def compute_web_video_bitrate(duration_seconds: float, size_cap_mb: float) -> tuple[int, int]:
    """Compute target video bitrate (bps) and cap in bytes for size-capped web encode.

    Uses 1_000_000 bytes/MB so the file is strictly under the cap under both SI MB and MiB.
    Formula: video_bps = ((cap_bytes * 8 / duration) - audio_bps) with 5% headroom.
    """
    cap_bytes = int(size_cap_mb * 1_000_000)
    total_bps = (cap_bytes * 8.0) / duration_seconds
    video_bps = int(total_bps * 0.95 - WEB_AUDIO_BPS)
    if video_bps < WEB_MIN_VIDEO_BPS:
        raise BuildError(
            f"Size cap {size_cap_mb:.1f} MB is too small for {duration_seconds:.1f}s runtime "
            f"(computed video bitrate {video_bps} bps < {WEB_MIN_VIDEO_BPS} bps minimum)."
        )
    video_bps = min(video_bps, WEB_MAX_VIDEO_BPS)
    return video_bps, cap_bytes


def encode_web(plan: EpisodePlan, master_info: MediaInfo) -> MediaInfo:
    """Step 5: Two-pass H.264/AAC size-capped web encode with probe & size verification."""
    assert master_info.duration is not None
    master_dur = master_info.duration
    video_bps, cap_bytes = compute_web_video_bitrate(master_dur, plan.project.size_cap_mb)

    web_path = plan.paths.web_path
    tmp_web = atomic_tmp_path(web_path)
    passlog_prefix = plan.paths.cache_dir / "web_2pass"

    def _run_two_pass(target_vbps: int) -> None:
        maxrate = int(target_vbps * 1.35)
        bufsize = int(target_vbps * 2.0)

        run_ffmpeg(
            [
                "-i",
                str(plan.paths.master_path),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-b:v",
                str(target_vbps),
                "-maxrate",
                str(maxrate),
                "-bufsize",
                str(bufsize),
                "-pix_fmt",
                "yuv420p",
                "-pass",
                "1",
                "-passlogfile",
                str(passlog_prefix),
                "-an",
                "-f",
                "null",
                os.devnull,
            ],
            description="web encode (pass 1)",
        )

        run_ffmpeg(
            [
                "-i",
                str(plan.paths.master_path),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-b:v",
                str(target_vbps),
                "-maxrate",
                str(maxrate),
                "-bufsize",
                str(bufsize),
                "-pix_fmt",
                "yuv420p",
                "-pass",
                "2",
                "-passlogfile",
                str(passlog_prefix),
                "-c:a",
                "aac",
                "-b:a",
                f"{WEB_AUDIO_BPS // 1000}k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(tmp_web),
            ],
            description="web encode (pass 2)",
        )

    try:
        _run_two_pass(video_bps)
        if tmp_web.exists() and tmp_web.stat().st_size > cap_bytes:
            reduced_bps = max(WEB_MIN_VIDEO_BPS, int(video_bps * 0.88))
            _run_two_pass(reduced_bps)
    finally:
        for leftover in plan.paths.cache_dir.glob("web_2pass*"):
            leftover.unlink(missing_ok=True)

    return verify_and_commit(
        tmp_web,
        web_path,
        expected_duration=master_dur,
        tolerance=DURATION_TOLERANCE_SECONDS,
        max_bytes=cap_bytes,
        require_video=True,
        require_audio=True,
    )


def extract_frames(
    plan: EpisodePlan,
    *,
    out_dir: Path | None = None,
) -> list[Path]:
    """Extract one verification PNG per segment start and per card midpoint from master.mp4."""
    master_path = plan.paths.master_path
    if not master_path.exists():
        raise BuildError(f"Master file not found for frame extraction: {master_path}. Run `build` first.")

    master_dur = probe_duration(master_path)
    frames_dir = out_dir or plan.paths.frames_dir
    frames_dir.mkdir(parents=True, exist_ok=True)

    extracted: list[Path] = []
    for seg_idx, seg in enumerate(plan.segments, start=1):
        start_t = min(max(0.0, seg.offset_seconds + min(0.25, seg.duration * 0.1)), max(0.0, master_dur - 0.05))
        start_png = frames_dir / f"seg_{seg_idx:02d}_{seg.spec.id}_start.png"
        _capture_frame(master_path, start_t, start_png)
        extracted.append(start_png)

        for card_idx, card in enumerate(seg.spec.cards, start=1):
            mid_rel = (card.start + card.end) / 2.0
            mid_t = min(max(0.0, seg.offset_seconds + mid_rel), max(0.0, master_dur - 0.05))
            card_png = frames_dir / f"seg_{seg_idx:02d}_{seg.spec.id}_card_{card_idx:02d}_mid.png"
            _capture_frame(master_path, mid_t, card_png)
            extracted.append(card_png)

    return extracted


def _capture_frame(video_path: Path, timestamp_seconds: float, out_path: Path) -> None:
    tmp_path = Path(f"{out_path}.tmp.png")
    run_ffmpeg(
        [
            "-ss",
            f"{timestamp_seconds:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "image2",
            str(tmp_path),
        ],
        description=f"extract frame at {timestamp_seconds:.2f}s",
    )
    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
        raise VerificationError(f"Frame extraction produced empty output for {out_path.name}")
    os.replace(tmp_path, out_path)


class SegmentGateFailure(BuildError):
    """Raised when a presenter segment still fails its blocking gates after bounded
    repair attempts (v2.16 WS3). Assembly never receives an unverified segment."""

    def __init__(self, segment_id: str, attempts: list[dict[str, Any]]) -> None:
        self.segment_id = segment_id
        self.attempts = attempts
        last = attempts[-1] if attempts else {}
        super().__init__(
            f"Presenter gates failed for segment '{segment_id}' after "
            f"{len(attempts)} attempt(s): {last.get('reason', 'no gate report')}"
        )


def _conservative_repair(seg: "PlannedSegment") -> "PlannedSegment":
    """Conservative re-render parameters for a gate-failed presenter segment (WS3).

    Drops the painted cavity (warp-only is the conservative treatment) and halves the
    performance amplitude (floor 0.25). The speaking cache key carries both values, so
    a repaired render never collides with the failed one.
    """
    spk = seg.speaking
    if spk is None:
        return seg
    new_spk = replace(
        spk,
        painted_cavity=False if spk.painted_cavity is not False else spk.painted_cavity,
        performance_amplitude_scale=max(0.25, spk.performance_amplitude_scale * 0.5),
    )
    return replace(seg, speaking=new_spk)


def _run_presenter_cut_gate(
    plan: "EpisodePlan",
    *,
    db_path: Path | None = None,
) -> None:
    """v2.18.0 assembly-level presenter cut-continuity gate.

    For every pair of ADJACENT segments carrying the same banked presenter,
    measure the presenter's face scale at the end of the first segment and
    the start of the second (`check_presenter_cut_continuity`) and block
    assembly when the face jumps across the cut — the ramp-sawtooth /
    punch-in discontinuity that dominated the burned fake-interview mini
    (face +52% and +42% at two of its cuts). Pairs whose face cannot be
    tracked on both sides (a genuinely different plate/angle) are skipped,
    never failed. A pair with no banked mouth_box is likewise UNMEASURABLE
    and skipped, never failed: mouth geometry is a casting-time registration
    the pair may legitimately lack (covered-mouth pairs shipped that way),
    and an unmeasurable cut is not a failed cut — the gate only judges what
    it can see. (The per-segment zoom gate is stricter by design: a zoom is
    an affirmative treatment, so an unverifiable presenter zoom blocks.)
    Raises BuildError listing every failed cut.
    """
    mouth_cache: dict[str, tuple[float, float, float, float] | None] = {}
    failures: list[str] = []
    prev: tuple["PlannedSegment", str, tuple[int, int, int, int] | None] | None = None
    for seg in plan.segments:
        pair_id = seg.spec.presenter_id or plan.project.presenter_id
        if not pair_id:
            prev = None
            continue
        if pair_id not in mouth_cache:
            try:
                db = resolve_bank_db_path(
                    db_path, search_roots=(plan.project.base_dir,), require_exists=True
                )
                rec = get_character(pair_id, db_path=db)
            except BankError as exc:
                raise BuildError(
                    f"Presenter cut gate: cannot resolve banked pair '{pair_id}' for "
                    f"segment '{seg.spec.id}': {exc}"
                )
            mouth_cache[pair_id] = rec.mouth_box
            if rec.mouth_box is None:
                print(
                    f"  [GATE SKIP]  presenter cut gate: banked pair '{pair_id}' has no "
                    "mouth_box — face continuity unmeasurable, skipped (not failed)"
                )
        if mouth_cache[pair_id] is None:
            prev = None
            continue
        vt = seg.spec.visual_treatment
        crop_box: tuple[int, int, int, int] | None = None
        if vt is not None:
            cb = resolve_crop_box(
                vt.crop,
                seg.visual_info.width or plan.project.width,
                seg.visual_info.height or plan.project.height,
                plan.project.width,
                plan.project.height,
            )
            if cb is not None:
                crop_box = (cb.x, cb.y, cb.w, cb.h)
        if prev is not None and prev[1] == pair_id:
            prev_seg, _pid, prev_crop = prev
            prev_vt = prev_seg.spec.visual_treatment
            result = check_presenter_cut_continuity(
                prev_seg.cached_render_path,
                prev_seg.visual_path,
                seg.cached_render_path,
                mouth_cache[pair_id],
                prev_crop_box=prev_crop,
                mirror=(prev_vt.mirror if prev_vt is not None else False),
            )
            if result["status"] == "fail":
                failures.append(f"{prev_seg.spec.id} -> {seg.spec.id}: {result['reason']}")
            elif result["status"] == "pass":
                print(
                    f"  [GATE PASS]  cut {prev_seg.spec.id} -> {seg.spec.id} "
                    f"(presenter cut continuity, jump {result['jump'] * 100:.1f}%)"
                )
            else:
                print(
                    f"  [GATE SKIP]  cut {prev_seg.spec.id} -> {seg.spec.id} "
                    f"({result['reason']})"
                )
        prev = (seg, pair_id, crop_box)
    if failures:
        raise BuildError(
            "Presenter cut-continuity gate failed: " + " | ".join(failures)
        )


def _run_presenter_zoom_gate(
    plan: "EpisodePlan",
    seg: "PlannedSegment",
    *,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """v2.18.0: blocking presenter zoom-integrity gate for treated segments.

    Applies whenever a segment that carries a banked presenter (its own
    `presenter_id`, or the project's) receives a zoom — in an assembly pass
    over a performance render (the fake-interview mini failure, 2026-12-18)
    or directly on a speaking segment. The gate measures the presenter's
    FACE in the treated render (`check_presenter_zoom_integrity`); a failure
    is a hard `SegmentGateFailure` in the gated path and in the plain path
    alike — assembly never receives a presenter segment whose zoom was not
    verified on the face itself. Returns None when no zoom applies or the
    segment carries no presenter.
    """
    vt = seg.spec.visual_treatment
    zoom = vt.zoom if vt is not None else ZoomSpec("none", 0.0)
    zoom_specified = vt.zoom_specified if vt is not None else False
    if seg.speaking is not None:
        # Speaking renders force zoom "none" when no treatment was requested
        # (render_segment substitutes a locked-off treatment), so the still
        # default below never applies to them.
        eff_mode, eff_rate = (zoom.mode, zoom.rate) if vt is not None else ("none", 0.0)
    elif seg.spec.visual.mode == "still" and not zoom_specified:
        # Mirrors _build_visual_filter_chain: an unspecified still treatment
        # defaults to a 0.12 push-in, treated or not.
        eff_mode, eff_rate = "push_in", 0.12
    else:
        eff_mode, eff_rate = zoom.mode, zoom.rate
    if eff_mode not in ("push_in", "pull_out") or eff_rate <= 0:
        return None
    pair_id = seg.spec.presenter_id or plan.project.presenter_id
    if not pair_id:
        return None
    try:
        db = resolve_bank_db_path(
            db_path, search_roots=(plan.project.base_dir,), require_exists=True
        )
        rec = get_character(pair_id, db_path=db)
    except BankError as exc:
        raise BuildError(
            f"Presenter zoom gate: cannot resolve banked pair '{pair_id}' for "
            f"segment '{seg.spec.id}': {exc}"
        )
    if rec.mouth_box is None:
        raise BuildError(
            f"Presenter zoom gate: banked pair '{pair_id}' has no mouth_box, so the "
            f"zoom on segment '{seg.spec.id}' cannot be verified on the face. Set it "
            f"with `cutforge bank set-mouth-box {pair_id} x,y,w,h`."
        )
    src_w = seg.visual_info.width or plan.project.width
    src_h = seg.visual_info.height or plan.project.height
    crop_box: tuple[int, int, int, int] | None = None
    if vt is not None:
        cb = resolve_crop_box(
            vt.crop, src_w, src_h, plan.project.width, plan.project.height
        )
        if cb is not None:
            crop_box = (cb.x, cb.y, cb.w, cb.h)
    result = check_presenter_zoom_integrity(
        seg.cached_render_path,
        seg.visual_path,
        rec.mouth_box,
        zoom_mode=eff_mode,
        zoom_rate=eff_rate,
        duration=seg.duration,
        crop_box=crop_box,
        mirror=(vt.mirror if vt is not None else False),
    )
    entry = {
        "segment_id": seg.spec.id,
        "mode": "presenter_zoom",
        "profile": None,
        "passed": result["status"] == "pass",
        "gates": {"presenter_zoom_integrity": result},
        "reason": result["reason"],
    }
    return {
        "passed": entry["passed"],
        "attempts": [entry],
        "final": entry,
        "repaired": False,
    }


def _render_with_gates(
    plan: "EpisodePlan",
    seg: "PlannedSegment",
    *,
    fonts: "ResolvedFonts | None",
    max_repairs: int = 2,
    resumed_verified: "set[str] | None" = None,
    db_path: Path | None = None,
) -> tuple["PlannedSegment", dict[str, Any], bool]:
    """Render one presenter segment and run its blocking gates (v2.16 WS3).

    On gate failure the segment is re-rendered with conservative parameters (bounded:
    `max_repairs` repair attempts). Returns (final_segment, gate_report, cache_hit).
    Raises `SegmentGateFailure` when the segment still fails after the last attempt.
    """
    # v2.16 WS5: a fingerprint-matching manifest may record this segment as already
    # gate-verified; when its cached render is still valid, the earlier gate
    # evidence stands and the gates are not re-run.
    if resumed_verified and seg.spec.id in resumed_verified and _is_valid_cached_render(seg.cached_render_path, seg.duration):
        resumed_report = {
            "passed": True,
            "attempts": [],
            "final": {
                "segment_id": seg.spec.id,
                "mode": seg.speaking.mode if seg.speaking is not None else None,
                "resumed": True,
                "reason": "Gate verification carried over from the staged-build manifest (fingerprint match); gates not re-run.",
            },
            "repaired": False,
            "resumed": True,
        }
        return seg, resumed_report, True

    evidence_root = plan.paths.cache_dir / "verify"
    geometry = None
    if seg.speaking is not None and seg.speaking.measured_geometry is not None and seg.composite_layers is None:
        try:
            geometry = measured_geometry_from_dict(seg.speaking.measured_geometry)
        except (KeyError, TypeError, ValueError):
            geometry = None

    attempts: list[dict[str, Any]] = []
    current = seg
    first_hit = False
    for attempt in range(max_repairs + 1):
        _, hit = render_segment(plan, current, fonts=fonts)
        if attempt == 0:
            first_hit = hit
        assert current.speaking is not None
        gate = run_segment_gates(
            segment_id=current.spec.id,
            render_path=current.cached_render_path,
            audio_path=current.narration.wav_path,
            canvas_mouth_box=current.speaking.canvas_mouth_box,
            geometry=geometry,
            mode=current.speaking.mode,
            profile_name=current.speaking.performance_profile,
            duration=current.duration,
            evidence_dir=evidence_root,
            plate_path=current.visual_path if current.composite_layers is None else None,
            performance_lock=(
                current.speaking.performance_lock if current.composite_layers is None else None
            ),
        )
        zoom_report = _run_presenter_zoom_gate(plan, current, db_path=db_path)
        if zoom_report is not None:
            zentry = zoom_report["final"]
            gate["gates"]["presenter_zoom_integrity"] = zentry["gates"][
                "presenter_zoom_integrity"
            ]
            if not zentry["passed"]:
                gate["passed"] = False
                gate["reason"] = zentry["reason"]
        gate["attempt"] = attempt
        attempts.append(gate)
        if gate["passed"]:
            report = {
                "passed": True,
                "attempts": attempts,
                "final": gate,
                "repaired": attempt > 0,
            }
            return current, report, first_hit and attempt == 0
        print(
            f"  [GATE FAIL]  segment '{current.spec.id}' attempt {attempt}: {gate['reason']}",
            file=sys.stderr,
        )
        if attempt < max_repairs:
            current = _conservative_repair(current)
            # Force a fresh segment render under the repaired parameters. (The
            # canonical cache path is reused deliberately: the gate re-verifies the
            # artifact on every build, so a repaired render cached under the plan key
            # is re-checked before it can ever reach assembly.)
            try:
                current.cached_render_path.unlink(missing_ok=True)
            except OSError:
                pass
    raise SegmentGateFailure(seg.spec.id, attempts)


def build_project(
    project_path: Path,
    *,
    only_segment_ids: Sequence[str] | None = None,
    skip_web: bool = False,
    tts_cmd_override: str | None = None,
    gap_override: float | None = None,
    crossfade_override: bool | None = None,
    db_path: Path | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    resume: bool = False,
) -> BuildReport:
    """Execute the full deterministic CutForge build pipeline."""
    def _emit_progress(message: str, current: int, total: int) -> None:
        if progress_callback is not None:
            try:
                progress_callback(message, current, total)
            except Exception:
                pass

    _emit_progress("Adding voices…", 0, 1)
    # Step 1: Validate, probe, and plan
    plan = plan_project(
        project_path,
        tts_cmd_override=tts_cmd_override,
        gap_override=gap_override,
        crossfade_override=crossfade_override,
        strict_check=True,
        db_path=db_path,
    )

    for w in plan.warnings:
        print(w, file=sys.stderr)

    print(format_plan_table(plan))
    print("")

    only_set: set[str] | None = None
    if only_segment_ids:
        known_ids = {s.spec.id for s in plan.segments}
        unknown = [sid for sid in only_segment_ids if sid not in known_ids]
        if unknown:
            raise BuildError(
                f"Unknown segment ID(s) in --only: {', '.join(unknown)}. "
                f"Valid IDs: {', '.join(s.spec.id for s in plan.segments)}"
            )
        only_set = set(only_segment_ids)

    fonts: ResolvedFonts | None = None
    if any(len(s.spec.cards) > 0 for s in plan.segments):
        fonts = resolve_fonts()

    # v2.16 WS5: staged-build manifest. Planning completes scan/script/voices; the
    # manifest then tracks shots/gates/assembly so a failed build names its resume
    # point and `resume=True` can carry gate verification across runs.
    fingerprint = compute_build_fingerprint(
        project_path=project_path,
        style=plan.project.style,
        segment_cache_keys=[s.cache_key for s in plan.segments],
    )
    mpath = manifest_path(plan.paths.cache_dir)
    manifest = new_manifest(fingerprint=fingerprint, project_title=plan.project.title)
    resumed_verified: set[str] = set()
    if resume:
        prior = load_manifest(mpath)
        if prior is not None and prior.get("fingerprint") == fingerprint:
            manifest = prior
            manifest["status"] = "in_progress"
            manifest["failed_stage"] = None
            manifest["failed_segment"] = None
            manifest["error"] = None
            resumed_verified = set(manifest.get("verified_segments") or [])
            if resumed_verified:
                print(f"  [RESUME]     carrying gate verification for: {', '.join(sorted(resumed_verified))}")
        elif prior is not None:
            print("  [RESUME]     manifest fingerprint mismatch; starting a full staged build.")
    for _stage in ("scan", "script", "voices"):
        mark_stage(manifest, _stage, "complete")
    mark_stage(manifest, "shots", "in_progress")
    write_manifest(mpath, manifest)

    # Step 3: Sequential cached segment renders
    seg_reports: list[SegmentReportEntry] = []
    cache_hits = 0
    cache_misses = 0

    total_segs = max(1, len(plan.segments))
    for seg_i, seg in enumerate(plan.segments, start=1):
        _emit_progress(f"Building scene {seg_i} of {total_segs}…", seg_i, total_segs + 2)
        cap_prov = load_capture_provenance(seg.visual_path)
        if cap_prov is None:
            narr_audio_path = seg.spec.resolve_narration_audio(plan.project.base_dir)
            cap_prov = load_capture_provenance(narr_audio_path)

        comp_report = (
            seg.spec.visual.composite.to_report_dict()
            if (seg.spec.visual.kind == "composite" and seg.spec.visual.composite is not None)
            else None
        )

        spk_geom_report = (
            seg.speaking.measured_geometry
            if (seg.speaking is not None and seg.speaking.measured_geometry is not None)
            else None
        )

        if only_set is not None and seg.spec.id not in only_set:
            seg_reports.append(
                SegmentReportEntry(
                    id=seg.spec.id,
                    theme=seg.spec.theme,
                    visual_source=seg.spec.visual.source,
                    visual_mode=seg.spec.visual.mode,
                    offset_seconds=round(seg.offset_seconds, 3),
                    probed_duration=round(seg.duration, 3),
                    cards_rendered=len(seg.spec.cards),
                    cache_key=seg.cache_key,
                    cache_status="skipped",
                    caption_cues=0,
                    visual_treatment=seg.spec.visual_treatment_summary,
                    capture_provenance=cap_prov,
                    composite=comp_report,
                    speaking_geometry=spk_geom_report,
                )
            )
            continue

        gate_report: dict[str, Any] | None = None
        _is_gated = seg.speaking is not None and seg.speaking.mode in ("plate", "performance")
        try:
            if _is_gated:
                # v2.16 WS3: presenter segments are gated before they may reach assembly.
                seg, gate_report, hit = _render_with_gates(
                    plan, seg, fonts=fonts, resumed_verified=resumed_verified, db_path=db_path
                )
                print(f"  [GATE PASS]  segment '{seg.spec.id}' ({len(gate_report['attempts'])} attempt(s))")
            else:
                _, hit = render_segment(plan, seg, fonts=fonts)
                gate_report = _run_presenter_zoom_gate(plan, seg, db_path=db_path)
                if gate_report is not None:
                    if gate_report["passed"]:
                        print(
                            f"  [GATE PASS]  segment '{seg.spec.id}' (presenter zoom integrity)"
                        )
                    else:
                        raise SegmentGateFailure(seg.spec.id, gate_report["attempts"])
        except BuildError as exc:
            record_failure(
                manifest,
                stage="gates" if _is_gated else "shots",
                segment_id=seg.spec.id,
                error=str(exc),
            )
            write_manifest(mpath, manifest)
            raise
        record_segment_rendered(manifest, seg.spec.id)
        if gate_report is not None and gate_report.get("passed"):
            record_segment_verified(manifest, seg.spec.id)
        write_manifest(mpath, manifest)
        if hit:
            cache_hits += 1
            status = "hit"
            print(f"  [CACHE HIT]  segment '{seg.spec.id}' ({seg.duration:.2f}s) -> {seg.cached_render_path.name}")
        else:
            cache_misses += 1
            status = "miss"
            print(f"  [RENDERED]   segment '{seg.spec.id}' ({seg.duration:.2f}s) -> {seg.cached_render_path.name}")

        seg_reports.append(
            SegmentReportEntry(
                id=seg.spec.id,
                theme=seg.spec.theme,
                visual_source=seg.spec.visual.source,
                visual_mode=seg.spec.visual.mode,
                offset_seconds=round(seg.offset_seconds, 3),
                probed_duration=round(seg.duration, 3),
                cards_rendered=len(seg.spec.cards),
                cache_key=seg.cache_key,
                cache_status=status,
                caption_cues=0,
                visual_treatment=seg.spec.visual_treatment_summary,
                capture_provenance=cap_prov,
                composite=comp_report,
                speaking_geometry=spk_geom_report,
                presenter_gate=gate_report,
            )
        )

    master_info: MediaInfo | None = None
    web_info: MediaInfo | None = None
    cue_count = 0
    frame_paths: list[Path] = []
    srt_path_str: str | None = None

    # v2.16 WS5: shots/gates stages close out only when every segment is accounted
    # for (a partial --only build leaves them in progress, honestly).
    _all_ids = {s.spec.id for s in plan.segments}
    _gated_ids = {
        s.spec.id
        for s in plan.segments
        if s.speaking is not None and s.speaking.mode in ("plate", "performance")
    }
    if _all_ids <= set(manifest.get("rendered_segments") or []):
        mark_stage(manifest, "shots", "complete")
    if _gated_ids <= set(manifest.get("verified_segments") or []):
        mark_stage(manifest, "gates", "complete")
    write_manifest(mpath, manifest)

    if only_set is None:
        _run_presenter_cut_gate(plan, db_path=db_path)
        _emit_progress("Finishing…", total_segs + 1, total_segs + 2)
        # Step 4: Assemble master
        print("Assembling master...")
        mark_stage(manifest, "assembly", "in_progress")
        write_manifest(mpath, manifest)
        try:
            master_info = assemble_master(plan)
        except BuildError as exc:
            record_failure(manifest, stage="assembly", segment_id=None, error=str(exc))
            write_manifest(mpath, manifest)
            raise
        mark_stage(manifest, "assembly", "complete")
        manifest["status"] = "complete"
        write_manifest(mpath, manifest)
        print(
            f"  [MASTER OK]  {master_info.path.name} "
            f"({master_info.duration:.2f}s, {master_info.size_bytes / 1_000_000:.2f} MB)"
        )

        # Step 5: Web encode
        if not skip_web:
            print("Encoding size-capped web version...")
            web_info = encode_web(plan, master_info)
            print(
                f"  [WEB OK]     {web_info.path.name} "
                f"({web_info.duration:.2f}s, {web_info.size_bytes / 1_000_000:.2f} MB / cap {plan.project.size_cap_mb:.1f} MB)"
            )

        # Step 6: Captions
        caption_inputs = [
            CaptionSegmentInput(
                segment_id=seg.spec.id,
                offset_seconds=seg.offset_seconds,
                duration_seconds=seg.duration,
                text=seg.spec.effective_caption_text,
            )
            for seg in plan.segments
        ]
        cue_count, per_seg_cues = write_srt_with_counts(caption_inputs, plan.paths.srt_path)
        for entry in seg_reports:
            entry.caption_cues = per_seg_cues.get(entry.id, 0)
        srt_path_str = str(plan.paths.srt_path)
        print(f"  [CAPTIONS]   {plan.paths.srt_path.name} ({cue_count} cues)")

        # Verification frames
        frame_paths = extract_frames(plan)
        print(f"  [FRAMES]     {len(frame_paths)} verification frame(s) -> {plan.paths.frames_dir.name}/")
    else:
        print(f"Partial build (--only {','.join(only_segment_ids or [])}): cached selected segment(s); skipped assembly.")

    # Prompt-to-Movie verification & report extension (v2.8)
    movie_report_payload: dict[str, Any] | None = None
    if plan.project.movie_meta is not None:
        rendered_map = {
            s.spec.id: s.cached_render_path
            for s in plan.segments
            if s.cached_render_path.is_file() and s.cached_render_path.stat().st_size > 0
        }
        mv_issues, mv_summary = verify_movie_project(
            plan.project,
            plan.paths,
            {s.spec.id: s.duration for s in plan.segments},
            rendered_segments=rendered_map,
        )
        mv_errors = [i for i in mv_issues if i.level == "error"]
        if only_set is None and mv_errors:
            msg = "\n".join(i.format() for i in mv_errors)
            raise BuildError(f"Prompt-to-Movie verification failed with {len(mv_errors)} error(s):\n{msg}")

        mmeta = plan.project.movie_meta
        compile_actuals = dict(mmeta.get("compile_actuals") or {})
        compile_actuals["probed_duration_seconds"] = round(plan.total_duration, 3)
        compile_actuals["master_duration_seconds"] = (
            round(master_info.duration, 3) if (master_info and master_info.duration) else None
        )
        compile_actuals["caption_cue_count"] = cue_count
        compile_actuals["cache_hits"] = cache_hits
        compile_actuals["cache_misses"] = cache_misses

        stages = dict(mmeta.get("stages") or {})
        stages["audio"] = "ok_loudnorm_-16_lufs"
        stages["assembly"] = "ok" if only_set is None else "partial"
        stages["verification"] = "ok" if not mv_errors else "failed"

        movie_report_payload = {
            "title": mmeta.get("title", plan.project.title),
            "tier": mmeta.get("tier"),
            "tone": mmeta.get("tone"),
            "aspect": mmeta.get("aspect"),
            "approved_by": mmeta.get("approved_by"),
            "approved_at": mmeta.get("approved_at"),
            "plan_estimate": mmeta.get("plan_estimate"),
            "actuals": compile_actuals,
            "still_fallbacks": list(mmeta.get("still_fallbacks") or []),
            "still_fallback_count": len(mmeta.get("still_fallbacks") or []),
            "uncast_or_voice_only": list(mmeta.get("uncast_or_voice_only") or []),
            "character_references": dict(mmeta.get("character_references") or {}),
            "stages": stages,
            "verification": mv_summary,
        }

    # Step 7: Build report
    report = BuildReport(
        tool_version=__version__,
        built_at_utc=utc_now_iso(),
        title=plan.project.title,
        lane=plan.project.lane,
        project_file=str(plan.project.project_path),
        partial_only=list(only_segment_ids) if only_segment_ids else None,
        planned_duration_seconds=round(plan.total_duration, 3),
        master_duration_seconds=round(master_info.duration, 3) if (master_info and master_info.duration) else None,
        master_path=str(master_info.path) if master_info else None,
        master_size_bytes=master_info.size_bytes if master_info else None,
        web_path=str(web_info.path) if web_info else None,
        web_size_bytes=web_info.size_bytes if web_info else None,
        web_size_cap_mb=plan.project.size_cap_mb,
        srt_path=srt_path_str,
        caption_cue_count=cue_count,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        segments=seg_reports,
        frame_check_paths=[str(fp) for fp in frame_paths],
        warnings=list(plan.warnings),
        movie_report=movie_report_payload,
        generation=dict(plan.project.generation_meta) if plan.project.generation_meta else None,
        style=plan.project.style,
    )

    human_summary = write_build_report(report, plan.paths.report_json_path, plan.paths.report_txt_path)
    print("")
    print(human_summary)
    return report


def insert_segment(
    project_path: Path,
    *,
    after_id: str,
    segment_path: Path,
) -> Path:
    """Splice a new segment JSON object immediately after `after_id` in project.json."""
    resolved_project = project_path.resolve()
    resolved_seg = segment_path.resolve()

    if not resolved_project.exists():
        raise BuildError(f"Project file not found: {resolved_project}")
    if not resolved_seg.exists():
        raise BuildError(f"Segment file not found: {resolved_seg}")

    try:
        proj_data = json.loads(resolved_project.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BuildError(f"Invalid JSON in {resolved_project}: {exc}") from exc

    try:
        new_seg = json.loads(resolved_seg.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BuildError(f"Invalid JSON in {resolved_seg}: {exc}") from exc

    if not isinstance(proj_data, dict) or not isinstance(proj_data.get("segments"), list):
        raise BuildError(f"Project file {resolved_project} does not contain a 'segments' array.")
    if not isinstance(new_seg, dict):
        raise BuildError(f"Segment file {resolved_seg} must contain a JSON object.")

    new_id = new_seg.get("id")
    if not isinstance(new_id, str) or not new_id.strip():
        raise BuildError(f"Segment file {resolved_seg} is missing a non-empty 'id'.")

    segments: list[dict] = proj_data["segments"]
    existing_ids = [s.get("id") for s in segments if isinstance(s, dict)]
    if new_id in existing_ids:
        raise BuildError(f"Cannot insert segment: id '{new_id}' already exists in {resolved_project.name}.")

    insert_idx: int | None = None
    for idx, seg in enumerate(segments):
        if isinstance(seg, dict) and seg.get("id") == after_id:
            insert_idx = idx + 1
            break

    if insert_idx is None:
        raise BuildError(
            f"Segment id '{after_id}' not found in {resolved_project.name}. "
            f"Valid IDs: {', '.join(str(x) for x in existing_ids)}"
        )

    segments.insert(insert_idx, new_seg)
    tmp_path = atomic_tmp_path(resolved_project)
    tmp_path.write_text(json.dumps(proj_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, resolved_project)
    return resolved_project
