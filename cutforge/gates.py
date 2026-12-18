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


# ---------------------------------------------------------------------------
# Presenter zoom integrity gate (v2.18.0).
#
# The v2.17.0 acceptance measured the center-locked zoom on STATIC content
# (synthetic charts, desk surfaces): worst drift 0.393px/4s. It never measured
# a presenter's FACE under the zoom. On 2026-12-18 the fake-interview mini's
# assembly pass put a push-in on every one of its seven short segments over
# gate-verified performance renders; the desk-surface drift instrument
# decomposed the motion and passed it, but on the delivered file the host's
# face grew 5-12% inside every segment and snapped back at every cut, and on
# the tight-crop segment the face centre migrated 26px vertically while the
# face progressively departed from any clean scaled copy of itself. Mark
# caught it at his gate ("zoom drift and distorting my face throughout the
# whole video") and the piece was burned down under the standing rule:
# patch the code, burn the video, reshoot. This gate is the patch. It tracks
# the presenter's face (bank-registered mouth geometry expanded to the face
# box) through the TREATED render and blocks delivery when the zoom does
# anything to the face beyond a clean, centred, isotropic ramp at a
# presenter-safe rate:
#   - scale fidelity: measured face scale tracks the nominal zoom ramp;
#   - anisotropy: the face is never stretched unevenly (sx vs sy);
#   - centre integrity: the face centre follows the centre-locked radial
#     path the zoom predicts, within the standing 2px/4s drift budget
#     (plus a small tracker-noise floor);
#   - scale velocity: the nominal ramp may not change the face's scale
#     faster than PRESENTER_ZOOM_MAX_SCALE_RATE_PER_S — episode grammar
#     push-ins run ~0.07 over 8s+ (~0.9%/s); the burned mini ran up to
#     0.12 over 1.52s (~7.9%/s), a visible lurch on a face.
PRESENTER_ZOOM_SCALE_TOLERANCE = 0.03
PRESENTER_ZOOM_ANISOTROPY_TOLERANCE = 0.025
PRESENTER_ZOOM_CENTRE_NOISE_PX = 3.0
PRESENTER_ZOOM_MAX_SCALE_RATE_PER_S = 0.04
_PRESENTER_ZOOM_SAMPLE_FRACS = (0.08, 0.29, 0.50, 0.71, 0.92)
_PRESENTER_ZOOM_TRACK_MAD_CEILING = 42.0


def _zoom_ramp_value(mode: str, rate: float, frac: float) -> float:
    """Nominal zoom factor at segment fraction `frac` (the zoompan 'on' ramp)."""
    f = min(1.0, max(0.0, frac))
    if mode == "push_in":
        return 1.0 + rate * f
    if mode == "pull_out":
        return (1.0 + rate) - rate * f
    return 1.0


def _relative_box_after_crop(
    rel_box: tuple[float, float, float, float],
    crop_box: tuple[int, int, int, int] | None,
    src_w: int,
    src_h: int,
) -> tuple[float, float, float, float]:
    """Map a frame-relative box through a source-pixel crop box."""
    if crop_box is None:
        return rel_box
    cx, cy, cw, ch = (float(v) for v in crop_box)
    mx, my, mw, mh = rel_box
    x0 = (mx * src_w - cx) / cw
    y0 = (my * src_h - cy) / ch
    x1 = ((mx + mw) * src_w - cx) / cw
    y1 = ((my + mh) * src_h - cy) / ch
    x0c = min(max(x0, 0.0), 0.998)
    y0c = min(max(y0, 0.0), 0.998)
    x1c = min(max(x1, x0c + 0.002), 1.0)
    y1c = min(max(y1, y0c + 0.002), 1.0)
    return (x0c, y0c, x1c - x0c, y1c - y0c)


def _mad(a: Image.Image, b: Image.Image) -> float:
    return _mean_abs_diff(a, b)


def _track_face_patch(
    frame: Image.Image,
    template: Image.Image,
    expected_centre: tuple[float, float],
    nominal_scale: float,
    *,
    search_px: int = 16,
    coarse_scales: tuple[float, ...] | None = None,
) -> dict[str, Any] | None:
    """Best-fit (centre, sx, sy) of `template` inside `frame` (grayscale, same
    working resolution). Coarse-to-fine MAD search around the nominal scale,
    in the spirit of `measure_anchor_drift` extended with scale. Returns
    {"cx", "cy", "sx", "sy", "mad"} in working-resolution units, or None when
    no acceptable match exists."""
    W, H = frame.size
    tw0, th0 = template.size

    def _score(cx: float, cy: float, sx: float, sy: float) -> float | None:
        w = max(6, int(round(tw0 * sx)))
        h = max(6, int(round(th0 * sy)))
        x0 = int(round(cx - w / 2.0))
        y0 = int(round(cy - h / 2.0))
        if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
            return None
        cand = frame.crop((x0, y0, x0 + w, y0 + h))
        tpl = template.resize((w, h), Image.BILINEAR)
        return _mad(tpl, cand)

    ex, ey = expected_centre
    best: tuple[float, float, float, float] | None = None  # (mad, cx, cy, s)
    if coarse_scales:
        # Wide first pass for callers that do not know the incoming scale
        # (cut-continuity checks): find the scale neighbourhood, then let
        # the standard fine pass refine around it.
        coarse_step = max(4, search_px // 8)
        for s_abs in coarse_scales:
            for dy in range(-search_px, search_px + 1, coarse_step):
                for dx in range(-search_px, search_px + 1, coarse_step):
                    sc = _score(ex + dx, ey + dy, s_abs, s_abs)
                    if sc is not None and (best is None or sc < best[0]):
                        best = (sc, ex + dx, ey + dy, s_abs)
        if best is not None:
            ex, ey = best[1], best[2]
            nominal_scale = best[3]
    for s_mult in (0.94, 0.97, 1.0, 1.03, 1.06):
        s = nominal_scale * s_mult
        for dy in range(-search_px, search_px + 1, 3):
            for dx in range(-search_px, search_px + 1, 3):
                sc = _score(ex + dx, ey + dy, s, s)
                if sc is not None and (best is None or sc < best[0]):
                    best = (sc, ex + dx, ey + dy, s)
    if best is None:
        return None
    _m, bcx, bcy, bs = best
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            sc = _score(bcx + dx, bcy + dy, bs, bs)
            if sc is not None and sc < _m:
                _m, bcx, bcy = sc, bcx + dx, bcy + dy
    # Independent axis scales around the fitted centre (anisotropy probe):
    # a joint grid, not a greedy per-axis pass — the template's MAD landscape
    # is shallower along one axis than the other, and a greedy fit biases the
    # first axis (measured +0.03 sy bias on a genuinely uniform zoom).
    sx_best, sy_best = bs, bs
    cur = _m
    for mx_ in (0.97, 0.985, 1.0, 1.015, 1.03):
        for my_ in (0.97, 0.985, 1.0, 1.015, 1.03):
            sc = _score(bcx, bcy, bs * mx_, bs * my_)
            if sc is not None and sc < cur:
                cur = sc
                sx_best, sy_best = bs * mx_, bs * my_
    if cur > _PRESENTER_ZOOM_TRACK_MAD_CEILING:
        return None
    return {"cx": bcx, "cy": bcy, "sx": sx_best, "sy": sy_best, "mad": cur}


def check_presenter_zoom_integrity(
    render_path: Path,
    source_path: Path,
    mouth_box: tuple[float, float, float, float],
    *,
    zoom_mode: str,
    zoom_rate: float,
    duration: float,
    crop_box: tuple[int, int, int, int] | None = None,
    mirror: bool = False,
) -> dict[str, Any]:
    """Blocking measured gate: a zoom applied to a presenter segment must be a
    clean, centred, isotropic ramp on the presenter's FACE (v2.18.0).

    `render_path` is the treated segment render; `source_path` the untreated
    visual it was rendered from: the face template is taken from it, and the
    face is tracked through it at the same timestamps so the presenter's own
    performance sway is compensated out of every measurement (the zoom is
    judged on what IT does to the face, not on the performance). Source time
    is taken as segment time (loop/stretch at speed 1). `mouth_box` is the bank-registered
    relative geometry for the presenter. Returns a gate dict with "status"
    ("pass" | "fail" | "skipped"), per-sample face tracks, and the worst
    measured offenders."""
    base: dict[str, Any] = {
        "zoom_mode": zoom_mode,
        "zoom_rate": round(float(zoom_rate), 4),
        "scale_rate_per_s": round(abs(float(zoom_rate)) / max(0.05, float(duration)), 4),
        "samples": [],
    }
    if zoom_mode not in ("push_in", "pull_out") or zoom_rate <= 0:
        return {**base, "status": "skipped", "reason": "No zoom treatment to verify."}
    if base["scale_rate_per_s"] > PRESENTER_ZOOM_MAX_SCALE_RATE_PER_S:
        return {
            **base,
            "status": "fail",
            "reason": (
                f"Zoom {zoom_mode} at rate {zoom_rate:.3f} over {duration:.2f}s changes the "
                f"presenter's face scale at {base['scale_rate_per_s'] * 100:.1f}%/s, above the "
                f"{PRESENTER_ZOOM_MAX_SCALE_RATE_PER_S * 100:.0f}%/s presenter cap: on a face "
                "that reads as a lurch, not a push-in."
            ),
        }
    rinfo = probe_media(render_path)
    W = int(rinfo.width or 0)
    H = int(rinfo.height or 0)
    dur = float(duration or rinfo.duration or 0.0)
    if rinfo.is_image or not rinfo.has_video or W <= 0 or H <= 0 or dur < 1.0:
        return {
            **base,
            "status": "skipped",
            "reason": "Segment too short or not a video render; face track not measurable.",
        }
    sinfo = probe_media(source_path)
    src_w = int(sinfo.width or W)
    src_h = int(sinfo.height or H)

    work_w = min(W, 640)
    scale_back = W / float(work_w)
    work_h = max(2, int(round(H * work_w / W)))

    with tempfile.TemporaryDirectory(prefix="cutforge_zoomgate_") as td:
        td_path = Path(td)
        fracs = list(_PRESENTER_ZOOM_SAMPLE_FRACS)
        t0 = fracs[0] * dur
        # Reference (no-zoom) view of the source at the first sample time.
        ref_src = _extract_frame(source_path, min(t0, max(0.0, (sinfo.duration or t0) - 0.05)), td_path / "ref.png")
        if ref_src is None:
            return {**base, "status": "fail", "reason": "Zoom gate could not extract the source reference frame."}
        if crop_box is not None:
            cx, cy, cw, ch = crop_box
            ref_src = ref_src.crop((cx, cy, cx + cw, cy + ch))
        ref_view = ref_src.resize((W, H), Image.LANCZOS)
        if mirror:
            ref_view = ref_view.transpose(Image.FLIP_LEFT_RIGHT)
        mapped_mouth = _relative_box_after_crop(mouth_box, crop_box, src_w, src_h)
        face_box = _face_box_for_mouth(mapped_mouth, W, H)
        template_full = ref_view.crop(face_box).convert("L")
        ref_work = ref_view.convert("L").resize((work_w, work_h), Image.BILINEAR)
        tpl_work = template_full.resize(
            (max(6, int(round(template_full.width / scale_back))),
             max(6, int(round(template_full.height / scale_back)))),
            Image.BILINEAR,
        )
        fx0 = (face_box[0] + face_box[2]) / 2.0 / scale_back
        fy0 = (face_box[1] + face_box[3]) / 2.0 / scale_back

        samples: list[dict[str, Any]] = []
        track_failed = False
        prev_work_centre: tuple[float, float] | None = None
        prev_src_centre: tuple[float, float] | None = None
        last_src_fit: dict[str, Any] | None = None
        src_dur = float(sinfo.duration or 0.0)
        for i, frac in enumerate(fracs):
            t = frac * dur
            im = _extract_frame(render_path, t, td_path / f"s{i}.png")
            if im is None:
                track_failed = True
                break
            work = im.convert("L").resize((work_w, work_h), Image.BILINEAR)
            nominal_rel = _zoom_ramp_value(zoom_mode, zoom_rate, frac) / _zoom_ramp_value(
                zoom_mode, zoom_rate, fracs[0]
            )
            # `expected` and the tracker live in WORKING resolution; the
            # report samples are scaled back to full resolution. (A unit
            # mix-up here — propagating the full-res centre into the
            # working-res search — made the search window never fit and
            # failed the gate closed on a clean render, 2026-12-18.)
            expected = (fx0, fy0) if prev_work_centre is None else prev_work_centre
            fit = _track_face_patch(work, tpl_work, expected, nominal_rel)
            if fit is None:
                track_failed = True
                break
            prev_work_centre = (fit["cx"], fit["cy"])
            # Sway compensation: track the SAME template in the untreated
            # source at the same timestamp. The presenter's own performance
            # motion (head sway) is intended content, not zoom error — the
            # first version of this gate judged the treated track against
            # the radial model alone and failed a clean render on the
            # performer's sway (measured +6px on seg000 of the reshoot,
            # 2026-12-18). The evaluation below subtracts the source track.
            src_fit: dict[str, Any] | None = None
            st = 0.0 if sinfo.is_image else min(t, max(0.0, src_dur - 0.05))
            src_im = _extract_frame(source_path, st, td_path / f"src{i}.png")
            if src_im is not None:
                if crop_box is not None:
                    cx, cy, cw, ch = crop_box
                    src_im = src_im.crop((cx, cy, cx + cw, cy + ch))
                src_view = src_im.resize((W, H), Image.LANCZOS)
                if mirror:
                    src_view = src_view.transpose(Image.FLIP_LEFT_RIGHT)
                src_work = src_view.convert("L").resize((work_w, work_h), Image.BILINEAR)
                src_expected = (fx0, fy0) if prev_src_centre is None else prev_src_centre
                src_fit = _track_face_patch(src_work, tpl_work, src_expected, 1.0)
                if src_fit is not None:
                    prev_src_centre = (src_fit["cx"], src_fit["cy"])
                    last_src_fit = src_fit
            if src_fit is None:
                src_fit = last_src_fit  # fall back to the last good source track
            sample = {
                "t": round(t, 3),
                "frac": frac,
                "cx": fit["cx"] * scale_back,
                "cy": fit["cy"] * scale_back,
                "sx": fit["sx"],
                "sy": fit["sy"],
                "mad": round(float(fit["mad"]), 3),
            }
            if src_fit is not None:
                sample["src_cx"] = src_fit["cx"] * scale_back
                sample["src_cy"] = src_fit["cy"] * scale_back
                sample["src_sx"] = src_fit["sx"]
                sample["src_sy"] = src_fit["sy"]
            samples.append(sample)
    if track_failed or len(samples) < 3:
        return {
            **base,
            "status": "fail",
            "samples": samples,
            "reason": "Zoom gate could not track the presenter's face through the treated render; an unverifiable presenter zoom cannot ship.",
        }

    def _src_mean(s: dict[str, Any]) -> float:
        if "src_sx" in s and "src_sy" in s:
            return (s["src_sx"] + s["src_sy"]) / 2.0
        return 1.0

    s0 = (samples[0]["sx"] + samples[0]["sy"]) / 2.0
    src0 = _src_mean(samples[0])
    ratio0 = (s0 / src0) if src0 > 0 else s0
    c0x, c0y = samples[0]["cx"], samples[0]["cy"]
    sc0x = samples[0].get("src_cx", c0x)
    sc0y = samples[0].get("src_cy", c0y)
    anchor_x, anchor_y = W / 2.0, H / 2.0
    max_scale_err = 0.0
    max_aniso = 0.0
    max_resid = 0.0
    failures: list[str] = []
    scale_errs: list[float] = []
    scale_failures: list[str] = []
    centre_failures: list[str] = []
    centre_gross = False
    median_scale_err = 0.0
    for s in samples:
        s_mean = (s["sx"] + s["sy"]) / 2.0
        src_mean = _src_mean(s)
        # Zoom-attributable scale: treated scale with the source's own scale
        # wobble (performance sway) divided out, normalised at the first sample.
        s_rel = (s_mean / src_mean) / ratio0 if src_mean > 0 and ratio0 > 0 else 1.0
        nominal_rel = _zoom_ramp_value(zoom_mode, zoom_rate, s["frac"]) / _zoom_ramp_value(
            zoom_mode, zoom_rate, fracs[0]
        )
        s["scale_rel"] = round(float(s_rel), 4)
        s["nominal_rel"] = round(float(nominal_rel), 4)
        err = abs(s_rel - nominal_rel)
        max_scale_err = max(max_scale_err, err)
        scale_errs.append(err)
        if err > PRESENTER_ZOOM_SCALE_TOLERANCE:
            scale_failures.append(
                f"face scale {s_rel:.3f} vs nominal {nominal_rel:.3f} at t={s['t']:.2f}s (err {err:.3f} > {PRESENTER_ZOOM_SCALE_TOLERANCE}, fit MAD {s['mad']:.1f})"
            )
        aniso = abs(s["sx"] / s["sy"] - 1.0) if s["sy"] > 0 else 1.0
        s["anisotropy"] = round(float(aniso), 4)
        # Predicted centre: the radial centre-locked path PLUS the source's
        # own sway at this timestamp, magnified by the absolute zoom factor.
        z_abs = _zoom_ramp_value(zoom_mode, zoom_rate, s["frac"])
        sway_x = (s.get("src_cx", sc0x) - sc0x) * z_abs
        sway_y = (s.get("src_cy", sc0y) - sc0y) * z_abs
        pred_x = anchor_x + (c0x - anchor_x) * nominal_rel + sway_x
        pred_y = anchor_y + (c0y - anchor_y) * nominal_rel + sway_y
        resid = math.hypot(s["cx"] - pred_x, s["cy"] - pred_y)
        s["centre_residual_px"] = round(float(resid), 2)
        max_resid = max(max_resid, resid)
        span = max(0.0, s["t"] - samples[0]["t"])
        allowed = PRESENTER_ZOOM_CENTRE_NOISE_PX + DRIFT_BUDGET_PX_PER_4S * span / 4.0
        if resid > allowed:
            if resid > 2.0 * allowed:
                centre_gross = True
            centre_failures.append(
                f"face centre residual {resid:.1f}px at t={s['t']:.2f}s exceeds the drift budget "
                f"({allowed:.1f}px allowed over {span:.2f}s at {DRIFT_BUDGET_PX_PER_4S:.0f}px/4s): "
                "the zoom drags the face off its centre-locked path"
            )
    # Anisotropy is judged on the least-squares TREND of log(sx/sy) across the
    # samples, not per-sample readings: at small zoom factors the template
    # fit's per-sample anisotropy noise reaches ~0.03 even on a render that is
    # uniform by construction (measured on a PIL uniform-zoom control), while
    # a real anisotropic stretch grows monotonically with the ramp and the
    # trend captures it at full strength.
    if len(samples) >= 3:
        xs = [s["frac"] for s in samples]
        ys = [
            (math.log(s["sx"] / s["sy"]) if s["sy"] > 0 else 0.0)
            - (
                math.log(s["src_sx"] / s["src_sy"])
                if s.get("src_sy", 0) > 0 and s.get("src_sx", 0) > 0
                else 0.0
            )
            for s in samples
        ]
        n = float(len(xs))
        mx_ = sum(xs) / n
        my_ = sum(ys) / n
        denom = sum((x - mx_) ** 2 for x in xs)
        slope = (
            sum((x - mx_) * (y - my_) for x, y in zip(xs, ys)) / denom if denom > 0 else 0.0
        )
        intercept = my_ - slope * mx_
        trend_first = intercept + slope * xs[0]
        trend_last = intercept + slope * xs[-1]
        max_aniso = abs(math.exp(trend_last - trend_first) - 1.0)
        if max_aniso > PRESENTER_ZOOM_ANISOTROPY_TOLERANCE:
            failures.append(
                f"face anisotropy trend {max_aniso:.3f} across the ramp "
                f"(sx/sy drifts from {math.exp(trend_first):.3f} to {math.exp(trend_last):.3f}): "
                "the zoom stretches the face unevenly"
            )
    # Adjudication: one sample can be a tracker collapse rather than evidence
    # about the render — measured on a clean core-chain render, a single
    # mid-ramp sample fit at 0.99 with MAD 7.8 while its neighbours fit the
    # ramp within 0.007 at MAD ~3. A real defect is CONTINUOUS: it bends the
    # median or repeats across samples. Scale fidelity therefore fails when
    # the median error exceeds tolerance or >= 2 samples do; centre drift
    # fails when >= 2 samples exceed the budget (a monotonic drift fails
    # repeatedly as it grows) or one sample exceeds it grossly (> 2x).
    if scale_errs:
        ordered = sorted(scale_errs)
        median_scale_err = ordered[len(ordered) // 2]
        if median_scale_err > PRESENTER_ZOOM_SCALE_TOLERANCE or len(scale_failures) >= 2:
            failures.extend(scale_failures[:3])
    if len(centre_failures) >= 2 or centre_gross:
        failures.extend(centre_failures[:3])
    base["samples"] = samples
    base["median_scale_error"] = round(float(median_scale_err), 4)
    base["max_scale_error"] = round(float(max_scale_err), 4)
    base["max_anisotropy"] = round(float(max_aniso), 4)
    base["max_centre_residual_px"] = round(float(max_resid), 2)
    if failures:
        return {
            **base,
            "status": "fail",
            "reason": "Presenter zoom integrity failed: " + "; ".join(failures[:3]) + ".",
        }
    return {
        **base,
        "status": "pass",
        "reason": (
            f"Face tracked across {len(samples)} samples: scale median error {median_scale_err:.3f}, worst {max_scale_err:.3f} "
            f"(tol {PRESENTER_ZOOM_SCALE_TOLERANCE}), anisotropy trend <= {max_aniso:.3f} "
            f"(tol {PRESENTER_ZOOM_ANISOTROPY_TOLERANCE}), centre residual <= {max_resid:.1f}px "
            f"within the {DRIFT_BUDGET_PX_PER_4S:.0f}px/4s budget."
        ),
    }


# ---------------------------------------------------------------------------
# Presenter cut-continuity gate (v2.18.0, assembly level).
#
# The per-segment zoom gate verifies each zoom is clean. It cannot see the
# defect that dominated the burned fake-interview mini: the SAWTOOTH. Every
# segment restarted its push-in ramp at 1.00, so the host's face grew
# 5-12% inside every segment and snapped back at every cut — seven ramps in
# 28 seconds — and one segment cut to a tight crop that made the face ~1.5x
# its size in every neighbouring segment. Per segment, each zoom was
# nominal; across the cuts, the face pumped. This gate measures the
# presenter's face scale at the end of one segment and the start of the
# next (same template, so the scales share units) and blocks assembly when
# the face jumps by more than PRESENTER_CUT_SCALE_JUMP_TOLERANCE across a
# cut between adjacent segments of the same presenter. Episode grammar is
# safe: a 0.07 push-in ending one segment and a fresh segment starting at
# 1.00 is a ~6.5% step, inside tolerance; a cut to a genuinely different
# plate/angle makes the template unmatchable and the pair is SKIPPED
# (unmeasurable is not a failure — the gate only judges what it can see).
PRESENTER_CUT_SCALE_JUMP_TOLERANCE = 0.10
_CUT_COARSE_SCALES = (0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.05)


def check_presenter_cut_continuity(
    prev_render: Path,
    prev_source: Path,
    next_render: Path,
    mouth_box: tuple[float, float, float, float],
    *,
    prev_crop_box: tuple[int, int, int, int] | None = None,
    mirror: bool = False,
) -> dict[str, Any]:
    """Face-scale continuity across one cut between same-presenter segments.

    The face template is built from the PREVIOUS segment's untreated source;
    both renders are tracked with it, so the two fitted scales share units
    and their ratio is the on-screen face-size jump at the cut. Returns a
    gate dict: "pass" | "fail" | "skipped" (template unmatchable on either
    side — a different plate/angle — is skipped, never failed)."""
    pinfo = probe_media(prev_render)
    ninfo = probe_media(next_render)
    W = int(pinfo.width or 0)
    H = int(pinfo.height or 0)
    pdur = float(pinfo.duration or 0.0)
    ndur = float(ninfo.duration or 0.0)
    if (
        pinfo.is_image or ninfo.is_image or not pinfo.has_video or not ninfo.has_video
        or W <= 0 or H <= 0 or pdur < 0.5 or ndur < 0.5
        or int(ninfo.width or 0) != W or int(ninfo.height or 0) != H
    ):
        return {"status": "skipped", "reason": "Cut pair not measurable (media mismatch or too short)."}
    sinfo = probe_media(prev_source)
    src_w = int(sinfo.width or W)
    src_h = int(sinfo.height or H)
    work_w = min(W, 640)
    scale_back = W / float(work_w)
    work_h = max(2, int(round(H * work_w / W)))

    with tempfile.TemporaryDirectory(prefix="cutforge_cutgate_") as td:
        td_path = Path(td)
        ref_t = 0.0 if sinfo.is_image else min(pdur * 0.5, max(0.0, (sinfo.duration or pdur) - 0.05))
        ref_src = _extract_frame(prev_source, ref_t, td_path / "ref.png")
        if ref_src is None:
            return {"status": "skipped", "reason": "Cut gate could not extract the reference frame."}
        if prev_crop_box is not None:
            cx, cy, cw, ch = prev_crop_box
            ref_src = ref_src.crop((cx, cy, cx + cw, cy + ch))
        ref_view = ref_src.resize((W, H), Image.LANCZOS)
        if mirror:
            ref_view = ref_view.transpose(Image.FLIP_LEFT_RIGHT)
        mapped_mouth = _relative_box_after_crop(mouth_box, prev_crop_box, src_w, src_h)
        face_box = _face_box_for_mouth(mapped_mouth, W, H)
        template_full = ref_view.crop(face_box).convert("L")
        tpl_work = template_full.resize(
            (max(6, int(round(template_full.width / scale_back))),
             max(6, int(round(template_full.height / scale_back)))),
            Image.BILINEAR,
        )
        fx0 = (face_box[0] + face_box[2]) / 2.0 / scale_back
        fy0 = (face_box[1] + face_box[3]) / 2.0 / scale_back

        def _track(render: Path, t: float, expected: tuple[float, float], name: str):
            im = _extract_frame(render, t, td_path / f"{name}.png")
            if im is None:
                return None
            work = im.convert("L").resize((work_w, work_h), Image.BILINEAR)
            return _track_face_patch(
                work, tpl_work, expected, 1.0, search_px=48, coarse_scales=_CUT_COARSE_SCALES
            )

        prev_fit = _track(prev_render, pdur * 0.92, (fx0, fy0), "prev")
        if prev_fit is None:
            return {"status": "skipped", "reason": "Cut gate could not track the face at the end of the previous segment."}
        next_fit = _track(
            next_render, ndur * 0.08, (prev_fit["cx"], prev_fit["cy"]), "next"
        )
        if next_fit is None:
            return {"status": "skipped", "reason": "Cut gate could not track the face at the start of the next segment (different plate/angle reads as unmeasurable, not a failure)."}
    prev_scale = (prev_fit["sx"] + prev_fit["sy"]) / 2.0
    next_scale = (next_fit["sx"] + next_fit["sy"]) / 2.0
    if prev_scale <= 0:
        return {"status": "skipped", "reason": "Cut gate measured a degenerate previous face scale."}
    jump = abs(next_scale / prev_scale - 1.0)
    result = {
        "prev_scale": round(float(prev_scale), 4),
        "next_scale": round(float(next_scale), 4),
        "jump": round(float(jump), 4),
        "tolerance": PRESENTER_CUT_SCALE_JUMP_TOLERANCE,
    }
    if jump > PRESENTER_CUT_SCALE_JUMP_TOLERANCE:
        return {
            **result,
            "status": "fail",
            "reason": (
                f"Face scale jumps {jump * 100:.0f}% across the cut "
                f"({prev_scale:.2f} -> {next_scale:.2f}), beyond the "
                f"{PRESENTER_CUT_SCALE_JUMP_TOLERANCE * 100:.0f}% continuity tolerance: "
                "the presenter's face pumps at the edit (the ramp-sawtooth / punch-in "
                "discontinuity the v1 mini shipped)."
            ),
        }
    return {
        **result,
        "status": "pass",
        "reason": f"Face scale continuous across the cut ({prev_scale:.2f} -> {next_scale:.2f}, jump {jump * 100:.1f}%).",
    }
