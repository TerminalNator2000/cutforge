"""Blocking per-segment presenter gates (v2.16 WS3).

Verification used to run on the finished movie (`movie_verify`) or at `check` time on
whatever render happened to be cached. These gates run INSIDE the build, on each
presenter segment's actual render, BEFORE assembly: a segment that fails is re-rendered
with conservative parameters (bounded attempts, driven by `pipeline`) or the build
stops with a named failure. Assembly never receives an unverified presenter segment.

Gate set for plate-mode speaking segments:
  - speaking_motion: mouth-region MAD vs anchor MAD (`verify_speaking_motion`).
  - darkening_profile: the aggregate speech-peak darkening must peak inside the band
    around the PLATE-MEASURED lip seam (`verify_darkening_profile`) — the independent
    positional measurement whose absence let the Shy Faux debut gate pass a build
    registered 14.5px off the seam (2026-12-13).
  - ssim_motion: face-region SSIM between speech-peak frames and the closed-mouth frame
    must stay below the frozen/loop ceiling. (Full-frame cycle-offset SSIM cannot gate
    a single speaking segment: a good render measures 1.0 between two closed-mouth
    frames, because the plate around the mouth is legitimately still. The loop
    signature that matters at segment level is "the face never changes", which is what
    this gate measures.)
  - drift: anchor-region translation between early and late frames. A hard gate for
    unprofiled (legacy) renders, where any anchor shift is unintended; a recorded
    readout for profiled segments, whose sway is intended motion (WS2).

Pure Python stdlib + Pillow + ffmpeg — zero external dependencies, zero network calls.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from .media import FFmpegError, probe_media, run_ffmpeg
from .movie_verify import compute_gray_ssim
from .performance import lock_from_dict, measure_region_mad
from .speaking import (
    MeasuredSpeakingGeometry,
    _crop_gray_vector,
    _relative_to_pixel_box,
    extract_audio_envelope,
    pick_peak_and_closed_timestamps,
    verify_darkening_profile,
    verify_speaking_motion,
)

# Face-region SSIM ceiling for the segment loop/frozen signature: a genuinely animated
# speaking render measured 0.9924 on the calibration fixtures; a frozen render is 1.0.
SEGMENT_FACE_SSIM_CEILING = 0.998
# Anchor drift budget (show rule, 2026-12-10): <= +/-2px per 4s of segment.
DRIFT_BUDGET_PX_PER_4S = 2.0


@dataclass(frozen=True)
class DriftResult:
    shift_px: float
    shift_x_px: int
    shift_y_px: int
    rate_px_per_4s: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shift_px": round(float(self.shift_px), 3),
            "shift_x_px": int(self.shift_x_px),
            "shift_y_px": int(self.shift_y_px),
            "rate_px_per_4s": round(float(self.rate_px_per_4s), 3),
            "reason": self.reason,
        }


def _extract_frame(media_path: Path, timestamp: float, out_png: Path) -> Image.Image | None:
    try:
        run_ffmpeg(
            [
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(media_path),
                "-frames:v",
                "1",
                "-f",
                "image2",
                str(out_png),
            ],
            description=f"gate frame at {timestamp:.2f}s ({media_path.name})",
        )
    except FFmpegError:
        return None
    if not out_png.is_file() or out_png.stat().st_size == 0:
        return None
    with Image.open(out_png) as im:
        return im.convert("RGB")


def _face_box_for_mouth(
    mouth_box: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """Expand a mouth box to a face-region box (same expansion as speaking evidence crops)."""
    mx, my, mw, mh = _relative_to_pixel_box(mouth_box, width, height)
    x0 = max(0, int(mx - 0.9 * mw))
    x1 = min(width, int(mx + mw + 0.9 * mw))
    y0 = max(0, int(my - 2.4 * mh))
    y1 = min(height, int(my + mh + 1.6 * mh))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return (0, 0, width, height)
    return (x0, y0, x1, y1)


def check_face_motion_ssim(
    media_path: Path,
    audio_path: Path,
    mouth_box: tuple[float, float, float, float],
    *,
    duration: float | None = None,
    ceiling: float = SEGMENT_FACE_SSIM_CEILING,
) -> dict[str, Any]:
    """Face-region SSIM between speech-peak frames and the closed-mouth frame."""
    info = probe_media(media_path)
    if info.is_image or not info.has_video:
        return {
            "status": "fail",
            "max_ssim": 1.0,
            "ceiling": ceiling,
            "reason": f"Source '{media_path.name}' is a static image (face SSIM 1.00).",
        }
    env = extract_audio_envelope(
        audio_path, fps=int(round(info.fps or 30)), duration_override=duration
    )
    peak_ts, closed_ts = pick_peak_and_closed_timestamps(env, num_peaks=3)
    W = int(info.width or 0)
    H = int(info.height or 0)
    if not peak_ts or W <= 0 or H <= 0:
        return {
            "status": "fail",
            "max_ssim": None,
            "ceiling": ceiling,
            "reason": "No speech-peak timestamps available for the SSIM motion gate.",
        }
    face_box = _face_box_for_mouth(mouth_box, W, H)
    with tempfile.TemporaryDirectory(prefix="cutforge_ssim_") as td:
        td_path = Path(td)
        closed_im = _extract_frame(media_path, closed_ts, td_path / "closed.png")
        if closed_im is None:
            return {
                "status": "fail",
                "max_ssim": None,
                "ceiling": ceiling,
                "reason": "Could not extract the closed-mouth frame for the SSIM motion gate.",
            }
        closed_vec = _crop_gray_vector(closed_im, face_box)
        max_ssim: float | None = None
        for idx, ts in enumerate(peak_ts):
            peak_im = _extract_frame(media_path, ts, td_path / f"peak_{idx}.png")
            if peak_im is None:
                continue
            s = compute_gray_ssim(_crop_gray_vector(peak_im, face_box), closed_vec)
            if max_ssim is None or s > max_ssim:
                max_ssim = s
    if max_ssim is None:
        return {
            "status": "fail",
            "max_ssim": None,
            "ceiling": ceiling,
            "reason": "Could not extract any speech-peak frame for the SSIM motion gate.",
        }
    passed = max_ssim < ceiling
    return {
        "status": "pass" if passed else "fail",
        "max_ssim": round(float(max_ssim), 4),
        "ceiling": ceiling,
        "reason": (
            f"Face-region peak-vs-closed SSIM {max_ssim:.4f} < {ceiling:.3f}: the face changes with speech."
            if passed
            else f"Face-region peak-vs-closed SSIM {max_ssim:.4f} >= {ceiling:.3f}: the face reads as a frozen/looped plate across speech."
        ),
    }


def _mean_abs_diff(a: Image.Image, b: Image.Image) -> float:
    diff = ImageChops.difference(a, b).convert("L")
    hist = diff.histogram()
    total = sum(i * c for i, c in enumerate(hist))
    count = sum(hist)
    return total / float(max(1, count))


def measure_anchor_drift(
    media_path: Path,
    mouth_box: tuple[float, float, float, float],
    *,
    duration: float | None = None,
    max_search_px: int = 4,
) -> DriftResult:
    """Best-fit translation of a static anchor region (forehead band) across the segment."""
    info = probe_media(media_path)
    dur = float(duration) if duration else float(info.duration or 0.0)
    if info.is_image or not info.has_video or dur <= 0.2:
        return DriftResult(0.0, 0, 0, 0.0, "Drift not measurable (static or too short); treated as 0.")
    W = int(info.width or 0)
    H = int(info.height or 0)
    mx, my, mw, mh = _relative_to_pixel_box(mouth_box, W, H)
    ax0 = max(0, mx)
    ax1 = min(W, mx + mw)
    ay0 = max(0, int(my - 1.9 * mh))
    ay1 = max(ay0 + 4, int(my - 1.0 * mh))
    if ax1 <= ax0 + 8 or ay1 <= ay0 + 4:
        return DriftResult(0.0, 0, 0, 0.0, "Anchor region too small to measure drift; treated as 0.")
    t0 = max(0.05, dur * 0.08)
    t1 = max(t0 + 0.1, dur * 0.92)
    with tempfile.TemporaryDirectory(prefix="cutforge_drift_") as td:
        td_path = Path(td)
        im0 = _extract_frame(media_path, t0, td_path / "a.png")
        im1 = _extract_frame(media_path, t1, td_path / "b.png")
    if im0 is None or im1 is None:
        return DriftResult(0.0, 0, 0, 0.0, "Drift frames could not be extracted; treated as 0.")
    g0 = im0.convert("L")
    g1 = im1.convert("L")
    ref = g0.crop((ax0, ay0, ax1, ay1))
    best: tuple[float, int, int] | None = None
    for dy in range(-max_search_px, max_search_px + 1):
        for dx in range(-max_search_px, max_search_px + 1):
            bx0, by0 = ax0 + dx, ay0 + dy
            bx1, by1 = ax1 + dx, ay1 + dy
            if bx0 < 0 or by0 < 0 or bx1 > W or by1 > H:
                continue
            cand = g1.crop((bx0, by0, bx1, by1))
            score = _mean_abs_diff(ref, cand)
            if best is None or score < best[0]:
                best = (score, dx, dy)
    if best is None:
        return DriftResult(0.0, 0, 0, 0.0, "Drift search found no comparable window; treated as 0.")
    _score, bdx, bdy = best
    shift = math.hypot(float(bdx), float(bdy))
    span = max(0.1, t1 - t0)
    rate = shift / span * 4.0
    return DriftResult(
        shift_px=shift,
        shift_x_px=bdx,
        shift_y_px=bdy,
        rate_px_per_4s=rate,
        reason=f"Anchor best-fit shift ({bdx:+d}, {bdy:+d})px over {span:.2f}s = {rate:.2f}px/4s.",
    )


# Performance-mode gates (WS2): the locked zone must not move between two render
# frames (inter-frame zone MAD stays at encode-noise level), while the allowed zone
# must show real performance motion (a still plate with a push-in fails presence).
PERF_ZONE_MAD_CEILING = 1.0
PERF_PRESENCE_MAD_FLOOR = 0.4


def _performance_boxes(
    lock: Any, width: int, height: int
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Split the frame into (locked_boxes, allowed_boxes) for a performance lock."""
    if lock.mode == "below-y" and lock.lock_below_y_px is not None:
        ly = max(0, min(height, lock.lock_below_y_px))
        return [(0, ly, width, height)], [(0, 0, width, ly)]
    if lock.mode == "mouth-zone" and lock.mouth_box_px is not None:
        mx, my, mw, mh = lock.mouth_box_px
        x0, y0 = max(0, mx), max(0, my)
        x1, y1 = min(width, mx + mw), min(height, my + mh)
        allowed = []
        if y0 > 4:
            allowed.append((0, 0, width, y0))
        if y1 < height - 4:
            allowed.append((0, y1, width, height))
        if x0 > 4:
            allowed.append((0, y0, x0, y1))
        if x1 < width - 4:
            allowed.append((x1, y0, width, y1))
        return [(x0, y0, x1, y1)], allowed
    return [], [(0, 0, width, height)]


def check_performance_gates(
    render_path: Path,
    *,
    performance_lock: dict[str, Any] | None,
    duration: float,
) -> dict[str, dict[str, Any]]:
    """WS2 gate pair for performance-mode segments: lock integrity + motion presence."""
    info = probe_media(render_path)
    W = int(info.width or 0)
    H = int(info.height or 0)
    dur = float(duration or info.duration or 0.0)
    if info.is_image or not info.has_video or W <= 0 or H <= 0 or dur <= 0.3:
        return {
            "performance_presence": {
                "status": "fail",
                "reason": "Performance gate requires a real video render of usable duration.",
            },
            "locked_zone_integrity": {
                "status": "fail",
                "reason": "Performance gate requires a real video render of usable duration.",
            },
        }
    if performance_lock is None:
        return {
            "performance_presence": {
                "status": "fail",
                "reason": "No performance lock recorded on the plan for this performance segment.",
            },
            "locked_zone_integrity": {
                "status": "fail",
                "reason": "No performance lock recorded on the plan for this performance segment.",
            },
        }
    lock = lock_from_dict(performance_lock, plate_size=(W, H))
    locked_boxes, allowed_boxes = _performance_boxes(lock, W, H)
    t0 = max(0.05, dur * 0.10)
    t1 = max(t0 + 0.2, dur * 0.62)
    with tempfile.TemporaryDirectory(prefix="cutforge_perf_") as td:
        td_path = Path(td)
        im0 = _extract_frame(render_path, t0, td_path / "a.png")
        im1 = _extract_frame(render_path, t1, td_path / "b.png")
    if im0 is None or im1 is None:
        return {
            "performance_presence": {"status": "fail", "reason": "Performance gate frames could not be extracted."},
            "locked_zone_integrity": {"status": "fail", "reason": "Performance gate frames could not be extracted."},
        }
    allowed_mad = max((measure_region_mad(im0, im1, b) for b in allowed_boxes), default=0.0)
    presence_passed = allowed_mad > PERF_PRESENCE_MAD_FLOOR
    presence = {
        "status": "pass" if presence_passed else "fail",
        "allowed_zone_mad": round(float(allowed_mad), 4),
        "floor": PERF_PRESENCE_MAD_FLOOR,
        "reason": (
            f"Allowed-zone inter-frame MAD {allowed_mad:.3f} > {PERF_PRESENCE_MAD_FLOOR}: performance motion is present."
            if presence_passed
            else f"Allowed-zone inter-frame MAD {allowed_mad:.3f} <= {PERF_PRESENCE_MAD_FLOOR}: the presenter reads as a still plate (push-in-only presence is not a performance)."
        ),
    }
    if not locked_boxes:
        integrity: dict[str, Any] = {
            "status": "pass",
            "zone_mad": 0.0,
            "reason": "Profile carries no locked zone; nothing to hold still.",
        }
    else:
        zone_mad = max(measure_region_mad(im0, im1, b) for b in locked_boxes)
        integrity_passed = zone_mad <= PERF_ZONE_MAD_CEILING and zone_mad <= 0.5 * allowed_mad + 0.5
        integrity = {
            "status": "pass" if integrity_passed else "fail",
            "zone_mad": round(float(zone_mad), 4),
            "ceiling": PERF_ZONE_MAD_CEILING,
            "reason": (
                f"Locked-zone inter-frame MAD {zone_mad:.3f} stays at encode-noise level: the mask/mouth zone did not move."
                if integrity_passed
                else f"Locked-zone inter-frame MAD {zone_mad:.3f} exceeds the encode-noise ceiling: the locked zone MOVED (lock failure)."
            ),
        }
    return {"performance_presence": presence, "locked_zone_integrity": integrity}


def run_segment_gates(
    *,
    segment_id: str,
    render_path: Path,
    audio_path: Path,
    canvas_mouth_box: tuple[float, float, float, float],
    geometry: MeasuredSpeakingGeometry | None,
    mode: str,
    profile_name: str | None,
    duration: float,
    evidence_dir: Path | None = None,
    plate_path: Path | None = None,
    performance_lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the blocking gate set for one rendered presenter segment (v2.16 WS3).

    Returns a JSON-able report: {"segment_id", "passed", "gates": {name: {...}}, "reason"}.
    Each gate entry carries "status" ("pass" | "fail" | "skipped") plus its metrics.
    The segment passes iff no applicable gate fails.
    """
    gates: dict[str, dict[str, Any]] = {}

    if mode == "plate":
        motion = verify_speaking_motion(
            render_path,
            audio_path,
            canvas_mouth_box,
            duration=duration,
            evidence_dir=evidence_dir,
            evidence_prefix=f"{segment_id}_speaking",
        )
        gates["speaking_motion"] = {
            "status": "pass" if motion.passed else "fail",
            "mouth_mad": motion.mouth_mad,
            "anchor_mad": motion.anchor_mad,
            "excess_mad": motion.excess_mad,
            "evidence_paths": list(motion.evidence_paths),
            "reason": motion.reason,
        }

        if geometry is not None:
            dark = verify_darkening_profile(
                render_path, audio_path, geometry, duration=duration
            )
            gates["darkening_profile"] = {"status": "pass" if dark.passed else "fail", **dark.to_dict()}
        else:
            gates["darkening_profile"] = {
                "status": "skipped",
                "reason": "No plate-space measured geometry available for this segment "
                "(composite placement); positional darkening gate not applicable.",
            }

        gates["ssim_motion"] = check_face_motion_ssim(
            render_path, audio_path, canvas_mouth_box, duration=duration
        )

        drift = measure_anchor_drift(render_path, canvas_mouth_box, duration=duration)
        drift_gate = dict(drift.to_dict())
        if profile_name is None:
            over = drift.rate_px_per_4s > DRIFT_BUDGET_PX_PER_4S
            drift_gate["status"] = "fail" if over else "pass"
            if over:
                drift_gate["reason"] += (
                    f" Exceeds the {DRIFT_BUDGET_PX_PER_4S:.1f}px/4s drift budget for an unprofiled render."
                )
        else:
            drift_gate["status"] = "pass"
            drift_gate["reason"] += " Recorded as a readout: profiled performance motion is intended."
        gates["drift"] = drift_gate
    elif mode == "performance":
        gates.update(
            check_performance_gates(
                render_path, performance_lock=performance_lock, duration=duration
            )
        )
        gates["speaking_motion"] = {
            "status": "skipped",
            "reason": "Masked profiles never receive mouth animation; the mouth-motion "
            "gate is replaced by locked-zone integrity + performance presence.",
        }
    else:
        gates["speaking_motion"] = {
            "status": "skipped",
            "reason": f"No presenter gate set applies to mode '{mode}'.",
        }

    failed = [name for name, g in gates.items() if g.get("status") == "fail"]
    passed = not failed
    return {
        "segment_id": segment_id,
        "mode": mode,
        "profile": profile_name,
        "passed": passed,
        "gates": gates,
        "reason": (
            "All applicable presenter gates passed."
            if passed
            else f"Presenter gate(s) failed: {', '.join(failed)}."
        ),
    }
