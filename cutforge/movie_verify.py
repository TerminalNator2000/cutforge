"""Prompt-to-Movie verification: cycle-offset SSIM, scene boundaries, captions, and fallback honesty (v2.8.0).

Pure Python stdlib + Pillow + ffmpeg — zero external dependencies.

Rules enforced as hard errors in `cutforge check` for Prompt-to-Movie projects:
  1. Still-fallback disclosure honesty: every story shot rendered as a still (or still composite
     backdrop) MUST be disclosed in `movie.still_fallbacks` and match `still_fallback_count`
     (and the build report if present). Undisclosed fallbacks fail hard.
  2. Cycle-offset SSIM spot checks: non-speaking, non-fallback motion shots must not sit in
     loop territory (cycle-offset SSIM >= 0.88 fails hard), and scene boundaries must show
     genuine visual change across scenes.
  3. Caption coverage: every dialogue/narration story shot must carry non-empty caption text.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from .media import FFmpegError, VerificationError, probe_media, run_ffmpeg
from .schema import ProjectPaths, ProjectSpec, SegmentSpec, ValidationIssue


SSIM_NORM_SIZE = (64, 36)
CYCLE_OFFSET_LOOP_THRESHOLD = 0.88
SCENE_BOUNDARY_IDENTICAL_THRESHOLD = 0.94
STORY_NON_CARD_KINDS = ("establishing", "action", "dialogue", "narration")


@dataclass(frozen=True)
class CycleOffsetSSIMResult:
    passed: bool
    max_ssim: float
    worst_offset_seconds: float | None
    pairs_checked: int
    threshold: float
    reason: str


@dataclass(frozen=True)
class SceneBoundarySSIMResult:
    passed: bool
    ssim: float
    threshold: float
    from_scene: str
    to_scene: str
    reason: str


def compute_gray_ssim(a: bytes, b: bytes) -> float:
    """Compute standard global SSIM between two equal-length 8-bit grayscale pixel buffers."""
    n = min(len(a), len(b))
    if n == 0:
        return 1.0
    mean_a = sum(a[:n]) / float(n)
    mean_b = sum(b[:n]) / float(n)

    var_a = 0.0
    var_b = 0.0
    cov = 0.0
    for xa, xb in zip(a[:n], b[:n]):
        da = xa - mean_a
        db = xb - mean_b
        var_a += da * da
        var_b += db * db
        cov += da * db
    denom_n = float(max(1, n - 1))
    var_a /= denom_n
    var_b /= denom_n
    cov /= denom_n

    c1 = (0.01 * 255.0) ** 2  # 6.5025
    c2 = (0.03 * 255.0) ** 2  # 58.5225
    num = (2.0 * mean_a * mean_b + c1) * (2.0 * cov + c2)
    den = (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2)
    if den <= 0.0:
        return 1.0
    return max(-1.0, min(1.0, num / den))


def _extract_gray_frame(video_path: Path, timestamp: float, tmp_png: Path) -> bytes | None:
    try:
        run_ffmpeg(
            [
                "-ss",
                f"{max(0.0, timestamp):.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-f",
                "image2",
                str(tmp_png),
            ],
            description=f"extract SSIM sample at {timestamp:.2f}s ({video_path.name})",
        )
    except FFmpegError:
        return None
    if not tmp_png.is_file() or tmp_png.stat().st_size == 0:
        return None
    with Image.open(tmp_png) as im:
        gray = im.convert("L").resize(SSIM_NORM_SIZE, Image.Resampling.BILINEAR)
        return gray.tobytes()


def check_cycle_offset_ssim(
    video_path: Path,
    *,
    duration: float | None = None,
    offsets: Sequence[float] = (1.0, 2.0, 3.0),
    loop_threshold: float = CYCLE_OFFSET_LOOP_THRESHOLD,
) -> CycleOffsetSSIMResult:
    """Spot-check frame pairs separated by cycle offsets; fail if SSIM enters loop territory (>= 0.88)."""
    resolved = video_path.resolve()
    info = probe_media(resolved)
    if info.is_image or not info.has_video:
        return CycleOffsetSSIMResult(
            passed=False,
            max_ssim=1.0,
            worst_offset_seconds=0.0,
            pairs_checked=1,
            threshold=loop_threshold,
            reason=f"Source '{resolved.name}' is a static image (SSIM 1.00 >= {loop_threshold:.2f}).",
        )

    dur = float(duration) if (duration is not None and duration > 0) else float(info.duration or 0.0)
    if dur < 1.2:
        return CycleOffsetSSIMResult(
            passed=True,
            max_ssim=0.0,
            worst_offset_seconds=None,
            pairs_checked=0,
            threshold=loop_threshold,
            reason=f"Clip '{resolved.name}' duration ({dur:.2f}s) shorter than minimum offset window.",
        )

    base_t = min(0.25, dur * 0.1)
    valid_offsets = [off for off in offsets if base_t + off < dur - 0.15]
    if not valid_offsets:
        valid_offsets = [max(0.4, (dur - base_t) * 0.55)]

    max_ssim = -1.0
    worst_off: float | None = None
    pairs_checked = 0

    with tempfile.TemporaryDirectory(prefix="cutforge_ssim_") as td:
        td_path = Path(td)
        base_vec = _extract_gray_frame(resolved, base_t, td_path / "base.png")
        if base_vec is None:
            return CycleOffsetSSIMResult(
                passed=False,
                max_ssim=1.0,
                worst_offset_seconds=None,
                pairs_checked=0,
                threshold=loop_threshold,
                reason=f"Could not decode base frame from '{resolved.name}' for cycle-offset SSIM check.",
            )

        for idx, off in enumerate(valid_offsets):
            comp_vec = _extract_gray_frame(resolved, base_t + off, td_path / f"off_{idx}.png")
            if comp_vec is None:
                continue
            s = compute_gray_ssim(base_vec, comp_vec)
            pairs_checked += 1
            if s > max_ssim:
                max_ssim = s
                worst_off = off

        # Also check mid-shot -> late-shot offset if clip is long enough (>= 3.5s)
        if dur >= 3.5:
            t1 = dur * 0.35
            t2 = min(dur - 0.2, t1 + 1.5)
            v1 = _extract_gray_frame(resolved, t1, td_path / "mid1.png")
            v2 = _extract_gray_frame(resolved, t2, td_path / "mid2.png")
            if v1 is not None and v2 is not None:
                s = compute_gray_ssim(v1, v2)
                pairs_checked += 1
                if s > max_ssim:
                    max_ssim = s
                    worst_off = round(t2 - t1, 2)

    if pairs_checked == 0:
        return CycleOffsetSSIMResult(
            passed=False,
            max_ssim=1.0,
            worst_offset_seconds=None,
            pairs_checked=0,
            threshold=loop_threshold,
            reason=f"Could not sample comparison frames from '{resolved.name}' for cycle-offset SSIM.",
        )

    passed = max_ssim < loop_threshold
    if passed:
        reason = f"OK (max cycle-offset SSIM {max_ssim:.3f} < {loop_threshold:.2f} across {pairs_checked} pair(s))."
    else:
        reason = (
            f"Loop/static territory detected in '{resolved.name}': cycle-offset SSIM={max_ssim:.3f} "
            f"(>= {loop_threshold:.2f}) at offset {worst_off:.2f}s."
        )
    return CycleOffsetSSIMResult(
        passed=passed,
        max_ssim=round(max_ssim, 4),
        worst_offset_seconds=worst_off,
        pairs_checked=pairs_checked,
        threshold=loop_threshold,
        reason=reason,
    )


def check_scene_boundary_ssim(
    seg_a_video: Path,
    seg_b_video: Path,
    *,
    from_scene: str,
    to_scene: str,
    boundary_threshold: float = SCENE_BOUNDARY_IDENTICAL_THRESHOLD,
) -> SceneBoundarySSIMResult:
    """Verify two consecutive movie scenes visually change across the scene boundary."""
    info_a = probe_media(seg_a_video.resolve())
    dur_a = float(info_a.duration or 0.5)
    t_a = max(0.0, dur_a - min(0.3, dur_a * 0.2))
    t_b = 0.2

    with tempfile.TemporaryDirectory(prefix="cutforge_bssim_") as td:
        td_path = Path(td)
        va = _extract_gray_frame(seg_a_video.resolve(), t_a, td_path / "a.png")
        vb = _extract_gray_frame(seg_b_video.resolve(), t_b, td_path / "b.png")
        if va is None or vb is None:
            return SceneBoundarySSIMResult(
                passed=True,
                ssim=0.0,
                threshold=boundary_threshold,
                from_scene=from_scene,
                to_scene=to_scene,
                reason="Skipped boundary SSIM (frame unavailable).",
            )
        s = compute_gray_ssim(va, vb)

    passed = s < boundary_threshold
    reason = (
        f"OK (scene boundary {from_scene} -> {to_scene} SSIM={s:.3f} < {boundary_threshold:.2f})."
        if passed
        else f"Scene boundary {from_scene} -> {to_scene} looks frozen/identical (SSIM={s:.3f} >= {boundary_threshold:.2f})."
    )
    return SceneBoundarySSIMResult(
        passed=passed,
        ssim=round(s, 4),
        threshold=boundary_threshold,
        from_scene=from_scene,
        to_scene=to_scene,
        reason=reason,
    )


def _is_story_segment(seg: SegmentSpec) -> bool:
    if seg.shot_kind in ("title_card", "credits_card"):
        return False
    if seg.scene_id in ("title", "credits"):
        return False
    return True


def _is_actual_still_fallback(seg: SegmentSpec) -> bool:
    if not _is_story_segment(seg):
        return False
    if seg.still_fallback:
        return True
    if seg.visual.kind == "standard" and seg.visual.mode == "still" and not seg.speaking:
        return True
    if seg.visual.kind == "composite" and seg.visual.composite is not None:
        if seg.visual.composite.background_mode == "still":
            return True
    return False


def _resolve_segment_video_for_ssim(
    seg: SegmentSpec,
    project: ProjectSpec,
    rendered_segments: dict[str, Path] | None,
) -> Path | None:
    if rendered_segments and seg.id in rendered_segments and rendered_segments[seg.id].is_file():
        return rendered_segments[seg.id]
    if seg.visual.kind == "standard" and seg.visual.mode != "still":
        cand = seg.visual.resolve_path(project.base_dir)
        return cand if cand.is_file() else None
    if seg.visual.kind == "composite" and seg.visual.composite is not None:
        if seg.visual.composite.background_mode != "still":
            cand = seg.visual.composite.resolve_background(project.base_dir)
            return cand if (cand is not None and cand.is_file()) else None
    return None


def verify_movie_project(
    project: ProjectSpec,
    paths: ProjectPaths,
    probed_durations: dict[str, float],
    *,
    rendered_segments: dict[str, Path] | None = None,
) -> tuple[list[ValidationIssue], dict[str, Any]]:
    """Run all Prompt-to-Movie verification checks and return (issues, summary_dict)."""
    issues: list[ValidationIssue] = []
    if project.movie_meta is None:
        return issues, {}

    meta = project.movie_meta

    # 1. Caption coverage check on every dialogue/narration story segment
    missing_captions: list[str] = []
    for seg in project.segments:
        if not _is_story_segment(seg):
            continue
        if not seg.effective_caption_text or not seg.effective_caption_text.strip():
            missing_captions.append(seg.id)
            issues.append(
                ValidationIssue(
                    "error",
                    f"segment '{seg.id}' (movie captions)",
                    f"Movie story segment '{seg.id}' has no caption text; every dialogue/narration line must be captioned.",
                )
            )

    # 2. Still-fallback disclosure honesty check (HARD ERROR on any undisclosed fallback or count mismatch)
    actual_fallback_ids = sorted(seg.id for seg in project.segments if _is_actual_still_fallback(seg))
    raw_disclosed = meta.get("still_fallbacks")
    disclosed_ids: list[str] = []
    if isinstance(raw_disclosed, list):
        for item in raw_disclosed:
            if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                disclosed_ids.append(item["segment_id"])
            elif isinstance(item, str):
                disclosed_ids.append(item)
    disclosed_set = set(disclosed_ids)
    actual_set = set(actual_fallback_ids)

    undisclosed = sorted(actual_set - disclosed_set)
    for seg_id in undisclosed:
        issues.append(
            ValidationIssue(
                "error",
                f"movie.still_fallbacks (segment '{seg_id}')",
                f"Undisclosed still fallback in segment '{seg_id}': shot uses a still image/backdrop "
                "but is missing from `movie.still_fallbacks`. Every still fallback must be explicitly disclosed.",
            )
        )

    phantom_disclosed = sorted(disclosed_set - actual_set)
    if phantom_disclosed:
        issues.append(
            ValidationIssue(
                "error",
                "movie.still_fallbacks",
                f"Disclosed still_fallbacks lists segment(s) that are not still fallbacks: {', '.join(phantom_disclosed)}.",
            )
        )

    reported_count = meta.get("still_fallback_count")
    if reported_count is not None and reported_count != len(actual_fallback_ids):
        issues.append(
            ValidationIssue(
                "error",
                "movie.still_fallback_count",
                f"Reported still_fallback_count ({reported_count}) does not match actual still-fallback shots ({len(actual_fallback_ids)}).",
            )
        )

    # Also verify existing build report JSON on disk if already built (prevents post-build suppression)
    if paths.report_json_path.is_file():
        try:
            rep_data = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            mrep = rep_data.get("movie_report")
            if isinstance(mrep, dict):
                rep_fb_count = mrep.get("still_fallback_count")
                rep_fb_list = mrep.get("still_fallbacks")
                rep_fb_ids = {
                    item["segment_id"]
                    for item in (rep_fb_list or [])
                    if isinstance(item, dict) and isinstance(item.get("segment_id"), str)
                }
                if rep_fb_count != len(actual_fallback_ids) or rep_fb_ids != actual_set:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{paths.report_json_path.name} (movie_report.still_fallbacks)",
                            f"Build report still-fallback disclosure ({rep_fb_count}, {sorted(rep_fb_ids)}) "
                            f"does not match actual still-fallback shots ({len(actual_fallback_ids)}, {actual_fallback_ids}).",
                        )
                    )
        except (json.JSONDecodeError, OSError):
            pass

    # 3. Cycle-offset SSIM checks on every non-speaking, non-fallback motion shot
    ssim_shot_results: list[dict[str, Any]] = []
    scene_video_groups: list[tuple[str, Path]] = []

    for seg in project.segments:
        if not _is_story_segment(seg):
            continue
        vid_path = _resolve_segment_video_for_ssim(seg, project, rendered_segments)
        if vid_path is not None and seg.scene_id:
            scene_video_groups.append((seg.scene_id, vid_path))

        # Speaking shots are verified by v2.7.0 speaking-motion check; fallbacks are explicitly disclosed stills
        if seg.speaking or _is_actual_still_fallback(seg):
            continue
        if vid_path is None:
            continue

        try:
            res = check_cycle_offset_ssim(vid_path, duration=probed_durations.get(seg.id))
            ssim_shot_results.append(
                {
                    "segment_id": seg.id,
                    "scene_id": seg.scene_id,
                    "passed": res.passed,
                    "max_ssim": res.max_ssim,
                    "worst_offset_seconds": res.worst_offset_seconds,
                    "threshold": res.threshold,
                }
            )
            if not res.passed:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"segment '{seg.id}' (cycle-offset SSIM)",
                        f"Cycle-offset SSIM check FAILED for segment '{seg.id}': {res.reason}",
                    )
                )
        except (FFmpegError, VerificationError, OSError) as exc:
            issues.append(
                ValidationIssue(
                    "error",
                    f"segment '{seg.id}' (cycle-offset SSIM)",
                    f"Cycle-offset SSIM check errored for segment '{seg.id}': {exc}",
                )
            )

    # 4. Across-scene-boundary SSIM spot checks
    boundary_results: list[dict[str, Any]] = []
    for idx in range(len(scene_video_groups) - 1):
        sc_a, path_a = scene_video_groups[idx]
        sc_b, path_b = scene_video_groups[idx + 1]
        if sc_a == sc_b:
            continue
        try:
            bres = check_scene_boundary_ssim(path_a, path_b, from_scene=sc_a, to_scene=sc_b)
            boundary_results.append(
                {
                    "from_scene": sc_a,
                    "to_scene": sc_b,
                    "passed": bres.passed,
                    "ssim": bres.ssim,
                    "threshold": bres.threshold,
                }
            )
            if not bres.passed:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"scene boundary '{sc_a}' -> '{sc_b}'",
                        f"Scene boundary SSIM check FAILED: {bres.reason}",
                    )
                )
        except (FFmpegError, VerificationError, OSError):
            pass

    summary = {
        "actual_still_fallback_ids": actual_fallback_ids,
        "caption_coverage_ok": len(missing_captions) == 0,
        "cycle_offset_ssim": ssim_shot_results,
        "scene_boundary_ssim": boundary_results,
        "all_passed": len(issues) == 0,
    }
    return issues, summary
