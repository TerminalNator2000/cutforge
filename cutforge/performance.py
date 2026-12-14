"""Procedural presenter performance motion (v2.16 WS2).

CutForge's speaking animation used to be jaw-warp only: a presenter was a still plate
with a moving mouth, and viewers named the result on 2026-12-14 ("static plates").
This module adds the performance layer the bank's per-pair `performance_profile`
drives:

  - "full"          (Cyborg Mark): jaw warp (speaking.py) PLUS performance motion —
                    bounded head sway, a gentle nod, breathing scale, and blinks.
  - "printed-mask"  (Guide Faux): head/body performance motion with ZERO displacement
                    in the printed mouth zone (his printed mouth stays frozen by
                    design); no blinks (the eyes are printed too).
  - "covered-mouth" (Shy Faux): performance motion ABOVE the mask line only — head
                    movement, nods, eye/brow/blink life. The mask region is
                    warp-locked: displacement is exactly 0.0 at and below the mask's
                    measured top edge, and no mouth animation is ever applied.

Locking is enforced by construction AND verified numerically, reusing the jaw-hardware
zero-falloff pattern from speaking.py: the analytic displacement field returns exactly
(0.0, 0.0) inside a locked zone, the renderer composites the locked region back from
the unmoved source frame, and `measure_zone_max_delta` proves byte-exactness on real
rendered frames.

Amplitudes are conservative newscast energy (the Desk Energy +1 ceiling: composed
presence, never performative), scaled by plate height against a 720px reference.

Pure Python stdlib + Pillow + ffmpeg — zero external dependencies, zero network calls.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .bank import PERFORMANCE_PROFILES, CharacterRecord
from .media import (
    FFmpegError,
    MediaInfo,
    VerificationError,
    atomic_tmp_path,
    probe_media,
    resolve_binary,
    verify_and_commit,
)
from .speaking import _load_plate_image, extract_audio_envelope


class MissingPerformanceProfile(VerificationError):
    """Raised when the performance path is invoked for a presenter with no profile.

    The performance pipeline fails closed: it never silently falls back to a still
    plate with a push-in.
    """


@dataclass(frozen=True)
class PerformanceProfile:
    name: str  # "full" | "printed-mask" | "covered-mouth"
    lock_mode: str  # "none" | "mouth-zone" | "below-y"
    max_sway_x_px: float  # at the 720px reference height
    max_sway_y_px: float
    nod_amplitude_px: float
    breathing_scale: float  # max fractional zoom-in from breathing (e.g. 0.004)
    blink_enabled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "lock_mode": self.lock_mode,
            "max_sway_x_px": self.max_sway_x_px,
            "max_sway_y_px": self.max_sway_y_px,
            "nod_amplitude_px": self.nod_amplitude_px,
            "breathing_scale": self.breathing_scale,
            "blink_enabled": self.blink_enabled,
        }


PROFILES: dict[str, PerformanceProfile] = {
    "full": PerformanceProfile(
        name="full",
        lock_mode="none",
        max_sway_x_px=3.0,
        max_sway_y_px=2.2,
        nod_amplitude_px=1.6,
        breathing_scale=0.004,
        blink_enabled=True,
    ),
    "printed-mask": PerformanceProfile(
        name="printed-mask",
        lock_mode="mouth-zone",
        max_sway_x_px=2.6,
        max_sway_y_px=2.0,
        nod_amplitude_px=1.4,
        breathing_scale=0.0035,
        blink_enabled=False,
    ),
    "covered-mouth": PerformanceProfile(
        name="covered-mouth",
        lock_mode="below-y",
        max_sway_x_px=2.4,
        max_sway_y_px=1.8,
        nod_amplitude_px=1.2,
        breathing_scale=0.003,
        blink_enabled=True,
    ),
}

_REFERENCE_HEIGHT = 720.0
# Deterministic motion periods (seconds). Slow, unsynchronized cycles read as life,
# not as a loop, at segment scale.
_SWAY_X_PERIOD = 7.3
_SWAY_Y_PERIOD = 5.9
_NOD_PERIOD = 11.7
_BREATH_PERIOD = 4.7
_BLINK_PERIOD = 4.3
_BLINK_CENTER = 2.15
_BLINK_HALF_WIDTH = 0.11


def resolve_performance_profile(record: CharacterRecord | None) -> PerformanceProfile | None:
    """Resolve a bank record's performance profile; None when the pair carries none."""
    if record is None or record.performance_profile is None:
        return None
    name = str(record.performance_profile).strip().lower()
    if name not in PROFILES:
        raise MissingPerformanceProfile(
            f"Bank pair '{record.id}' carries unknown performance_profile "
            f"{record.performance_profile!r}; expected one of: {', '.join(PERFORMANCE_PROFILES)}."
        )
    return PROFILES[name]


def require_performance_profile(record: CharacterRecord | None) -> PerformanceProfile:
    """Resolve a profile or fail closed (never a silent still-plate fallback)."""
    profile = resolve_performance_profile(record)
    if profile is None:
        who = f"bank pair '{record.id}'" if record is not None else "the presenter"
        raise MissingPerformanceProfile(
            f"No performance profile resolved for {who}: the presenter performance "
            "pipeline fails closed rather than emitting a still plate with a push-in. "
            "Set one with `cutforge bank set-performance-profile`."
        )
    return profile


@dataclass(frozen=True)
class PerformanceLock:
    """The warp-locked region for a masked profile, in plate pixel coordinates."""

    mode: str  # "none" | "mouth-zone" | "below-y"
    mouth_box_px: tuple[int, int, int, int] | None = None  # (x, y, w, h), mouth-zone mode
    lock_below_y_px: int | None = None  # below-y mode: rows >= this are locked
    margin_px: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "mouth_box_px": list(self.mouth_box_px) if self.mouth_box_px else None,
            "lock_below_y_px": self.lock_below_y_px,
            "margin_px": self.margin_px,
        }


def lock_from_dict(data: dict[str, Any], plate_size: tuple[int, int] | None = None) -> PerformanceLock:
    """Rebuild a PerformanceLock from its `to_dict()` form.

    Pixel coordinates are stored in the plate space they were measured in
    (`data["plate_size"]` when present); when `plate_size` is given and differs,
    coordinates are rescaled proportionally.
    """
    mode = str(data.get("mode") or "none")
    sx = sy = 1.0
    src = data.get("plate_size")
    if plate_size is not None and isinstance(src, (list, tuple)) and len(src) == 2 and src[0] and src[1]:
        sx = float(plate_size[0]) / float(src[0])
        sy = float(plate_size[1]) / float(src[1])
    mb = data.get("mouth_box_px")
    mouth_box_px = None
    if isinstance(mb, (list, tuple)) and len(mb) == 4:
        mouth_box_px = (
            int(round(float(mb[0]) * sx)),
            int(round(float(mb[1]) * sy)),
            int(round(float(mb[2]) * sx)),
            int(round(float(mb[3]) * sy)),
        )
    ly = data.get("lock_below_y_px")
    return PerformanceLock(
        mode=mode,
        mouth_box_px=mouth_box_px,
        lock_below_y_px=int(round(float(ly) * sy)) if ly is not None else None,
        margin_px=int(round(float(data.get("margin_px") or 0) * sx)),
    )


def measure_mask_top_edge(
    plate_rgb: Image.Image,
    *,
    search_lo: float = 0.25,
    search_hi: float = 0.70,
) -> float:
    """Measure the mask's top edge on a covered-mouth plate (relative y in [0, 1)).

    Scans the central face band for the strongest sustained horizontal edge (vertical
    luma gradient, 3-row smoothed). On a masked presenter the mask's upper boundary —
    where mask material meets skin at the nose bridge — is that edge. Measured from
    the plate, never assumed.
    """
    W, H = plate_rgb.size
    gray = plate_rgb.convert("L")
    pix = gray.tobytes()
    cx0 = int(W * 0.30)
    cx1 = max(cx0 + 4, int(W * 0.70))
    y0 = max(1, int(H * search_lo))
    y1 = min(H - 2, int(H * search_hi))

    def _grad(y: int) -> float:
        total = 0
        base_hi = (y + 1) * W
        base_lo = (y - 1) * W
        for x in range(cx0, cx1):
            total += abs(pix[base_hi + x] - pix[base_lo + x])
        return total / float(cx1 - cx0)

    best_y = y0
    best_score = -1.0
    for y in range(y0, y1 + 1):
        score = (_grad(max(y0, y - 1)) + _grad(y) + _grad(min(y1, y + 1))) / 3.0
        if score > best_score:
            best_score = score
            best_y = y
    return best_y / float(H)


def build_performance_lock(
    profile: PerformanceProfile,
    plate_size: tuple[int, int],
    *,
    mouth_box: tuple[float, float, float, float] | None = None,
    mask_top_y: float | None = None,
) -> PerformanceLock:
    """Build the pixel-space lock for a profile on a plate of the given size."""
    W, H = plate_size
    if profile.lock_mode == "mouth-zone":
        if mouth_box is None:
            raise MissingPerformanceProfile(
                f"Profile '{profile.name}' locks the printed mouth zone, but no mouth_box "
                "is available to locate it. Set the pair's mouth box in the bank first."
            )
        mx = int(round(mouth_box[0] * W))
        my = int(round(mouth_box[1] * H))
        mw = int(round(mouth_box[2] * W))
        mh = int(round(mouth_box[3] * H))
        margin = max(3, mh // 6)
        return PerformanceLock(
            mode="mouth-zone",
            mouth_box_px=(mx, my, mw, mh),
            margin_px=margin,
        )
    if profile.lock_mode == "below-y":
        if mask_top_y is None:
            raise MissingPerformanceProfile(
                f"Profile '{profile.name}' locks at/below the mask's top edge, but no "
                "mask_top_y measurement was supplied."
            )
        return PerformanceLock(
            mode="below-y",
            lock_below_y_px=int(round(float(mask_top_y) * H)),
        )
    return PerformanceLock(mode="none")


@dataclass(frozen=True)
class MotionState:
    dx: float
    dy: float
    scale: float
    blink: float  # 0.0 (open) .. 1.0 (fully closed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dx": round(self.dx, 4),
            "dy": round(self.dy, 4),
            "scale": round(self.scale, 6),
            "blink": round(self.blink, 4),
        }


def performance_motion_at(
    t: float,
    profile: PerformanceProfile,
    plate_size: tuple[int, int],
    *,
    amplitude_scale: float = 1.0,
) -> MotionState:
    """Deterministic procedural performance state at time `t` (seconds)."""
    _W, H = plate_size
    h_scale = float(H) / _REFERENCE_HEIGHT
    amp = float(amplitude_scale)
    dx = profile.max_sway_x_px * h_scale * amp * math.sin(2.0 * math.pi * t / _SWAY_X_PERIOD)
    sway_y = profile.max_sway_y_px * h_scale * amp * math.sin(2.0 * math.pi * t / _SWAY_Y_PERIOD + 1.3)
    nod_phase = math.sin(2.0 * math.pi * t / _NOD_PERIOD)
    nod = profile.nod_amplitude_px * h_scale * amp * (max(0.0, nod_phase) ** 2)
    dy = sway_y + nod
    breath = 0.5 + 0.5 * math.sin(2.0 * math.pi * t / _BREATH_PERIOD + 0.6)
    scale = 1.0 + profile.breathing_scale * breath
    blink = 0.0
    if profile.blink_enabled:
        phase = t % _BLINK_PERIOD
        blink = max(0.0, 1.0 - abs(phase - _BLINK_CENTER) / _BLINK_HALF_WIDTH)
    return MotionState(dx=dx, dy=dy, scale=scale, blink=blink)


def _is_locked(x: int, y: int, lock: PerformanceLock) -> bool:
    if lock.mode == "below-y":
        return lock.lock_below_y_px is not None and y >= lock.lock_below_y_px
    if lock.mode == "mouth-zone" and lock.mouth_box_px is not None:
        mx, my, mw, mh = lock.mouth_box_px
        return mx <= x < mx + mw and my <= y < my + mh
    return False


def performance_displacement_at(
    x: int,
    y: int,
    t: float,
    profile: PerformanceProfile,
    lock: PerformanceLock,
    plate_size: tuple[int, int],
    *,
    amplitude_scale: float = 1.0,
) -> tuple[float, float]:
    """Effective displacement of plate pixel (x, y) at time t, AFTER lock compositing.

    Returns exactly (0.0, 0.0) inside the locked zone — that is the property the
    zero-displacement verification samples.
    """
    if _is_locked(x, y, lock):
        return (0.0, 0.0)
    st = performance_motion_at(t, profile, plate_size, amplitude_scale=amplitude_scale)
    W, H = plate_size
    cx, cy = W / 2.0, H / 2.0
    # Content moves by (dx, dy) plus breathing zoom about the centre.
    return (st.dx + (st.scale - 1.0) * (x - cx), st.dy + (st.scale - 1.0) * (y - cy))


def sample_performance_displacement_in_locked_zone(
    profile: PerformanceProfile,
    lock: PerformanceLock,
    plate_size: tuple[int, int],
    *,
    amplitude_scale: float = 1.0,
    sample_times: tuple[float, ...] = (0.0, 1.37, 2.9, 4.4),
) -> float:
    """Peak absolute effective displacement sampled across the locked zone."""
    W, H = plate_size
    max_disp = 0.0
    if lock.mode == "below-y" and lock.lock_below_y_px is not None:
        xs = range(0, W, max(1, W // 24))
        ys = range(lock.lock_below_y_px, H, max(1, max(1, (H - lock.lock_below_y_px) // 12)))
        points = [(x, y) for y in ys for x in xs]
    elif lock.mode == "mouth-zone" and lock.mouth_box_px is not None:
        mx, my, mw, mh = lock.mouth_box_px
        xs = range(mx, mx + mw, max(1, mw // 12))
        ys = range(my, my + mh, max(1, mh // 6))
        points = [(x, y) for y in ys for x in xs]
    else:
        return 0.0
    for t in sample_times:
        for x, y in points:
            dx, dy = performance_displacement_at(
                x, y, t, profile, lock, plate_size, amplitude_scale=amplitude_scale
            )
            max_disp = max(max_disp, abs(dx), abs(dy))
    return max_disp


def verify_performance_lock_zero(
    profile: PerformanceProfile,
    lock: PerformanceLock,
    plate_size: tuple[int, int],
    *,
    amplitude_scale: float = 1.0,
) -> float:
    """Numerically verify locked-zone displacement is strictly 0.0 (jaw-hardware pattern)."""
    max_disp = sample_performance_displacement_in_locked_zone(
        profile, lock, plate_size, amplitude_scale=amplitude_scale
    )
    if max_disp > 0.0:
        raise VerificationError(
            f"Performance lock leaked: max displacement {max_disp:.4f}px inside the "
            f"'{lock.mode}' locked zone for profile '{profile.name}' (must be exactly 0.0)."
        )
    return max_disp


def measure_zone_max_delta(img_a: Image.Image, img_b: Image.Image, lock: PerformanceLock) -> int:
    """Max per-channel absolute pixel delta inside the locked zone between two frames.

    Ground-truth frame-level verification: 0 means the locked region is byte-identical
    to the source frame (the renderer composites it back untouched).
    """
    if img_a.size != img_b.size:
        raise VerificationError("Zone delta requires same-size frames.")
    W, H = img_a.size
    a = img_a.convert("RGB").tobytes()
    b = img_b.convert("RGB").tobytes()
    if lock.mode == "below-y" and lock.lock_below_y_px is not None:
        rows = range(lock.lock_below_y_px, H)
        spans = [(0, W)]
    elif lock.mode == "mouth-zone" and lock.mouth_box_px is not None:
        mx, my, mw, mh = lock.mouth_box_px
        rows = range(max(0, my), min(H, my + mh))
        spans = [(max(0, mx), min(W, mx + mw))]
    else:
        return 0
    max_delta = 0
    for y in rows:
        for x0, x1 in spans:
            base = (y * W + x0) * 3
            end = (y * W + x1) * 3
            row_a = a[base:end]
            row_b = b[base:end]
            for i in range(0, len(row_a), 3):
                d = abs(row_a[i] - row_b[i])
                if d > max_delta:
                    max_delta = d
                d = abs(row_a[i + 1] - row_b[i + 1])
                if d > max_delta:
                    max_delta = d
                d = abs(row_a[i + 2] - row_b[i + 2])
                if d > max_delta:
                    max_delta = d
    return max_delta


def measure_region_mad(img_a: Image.Image, img_b: Image.Image, box: tuple[int, int, int, int]) -> float:
    """Mean absolute per-channel difference inside a pixel box (motion presence readout)."""
    x0, y0, x1, y1 = box
    ca = img_a.convert("RGB").crop((x0, y0, x1, y1)).tobytes()
    cb = img_b.convert("RGB").crop((x0, y0, x1, y1)).tobytes()
    if len(ca) != len(cb) or not ca:
        return 0.0
    total = 0
    for i in range(len(ca)):
        total += abs(ca[i] - cb[i])
    return total / float(len(ca))


def default_eye_band(
    plate_size: tuple[int, int],
    *,
    lip_line_y: float | None = None,
    mouth_h: float | None = None,
    mask_top_y: float | None = None,
) -> tuple[int, int]:
    """Estimate the eye band (pixel rows) for blink application.

    Derived from measured plate landmarks when available: eyes sit ~2.6 mouth-heights
    above the lip line; for a covered-mouth plate they sit above the mask's top edge.
    """
    _W, H = plate_size
    if lip_line_y is not None and mouth_h is not None:
        center = (lip_line_y - 2.6 * mouth_h) * H
        half = 0.55 * mouth_h * H
    elif mask_top_y is not None:
        center = (mask_top_y - 0.17) * H
        half = 0.05 * H
    else:
        center = 0.38 * H
        half = 0.05 * H
    y0 = int(max(0, round(center - half)))
    y1 = int(min(H, round(center + half)))
    if y1 <= y0 + 2:
        y0, y1 = max(0, int(0.33 * H)), min(H, int(0.43 * H))
    return (y0, y1)


def apply_performance(
    frame_rgb: Image.Image,
    t: float,
    profile: PerformanceProfile,
    lock: PerformanceLock,
    *,
    amplitude_scale: float = 1.0,
    eye_band: tuple[int, int] | None = None,
) -> Image.Image:
    """Apply one frame of procedural performance motion with lock compositing.

    Steps: (1) overscan the source slightly so sway/zoom sampling stays in-frame;
    (2) affine-move by the motion state (sway + nod + breathing zoom about centre);
    (3) blink squash inside the eye band; (4) composite the locked region back from
    the UNMOVED frame — feathered just outside the lock boundary, byte-exact inside it.
    """
    W, H = frame_rgb.size
    st = performance_motion_at(t, profile, (W, H), amplitude_scale=amplitude_scale)

    # (1) Overscan: sample from a 103% centre crop so shifts never read the edge.
    big = frame_rgb.resize((int(W * 1.03) + 2, int(H * 1.03) + 2), Image.Resampling.BILINEAR)
    ox = (big.size[0] - W) // 2
    oy = (big.size[1] - H) // 2
    work = big.crop((ox, oy, ox + W, oy + H))

    # (2) Affine: input = centre + (output - centre)/scale - shift  (zoom-in only).
    s = max(1.0, st.scale)
    cx, cy = W / 2.0, H / 2.0
    a = 1.0 / s
    c = cx - cx / s - st.dx
    f = cy - cy / s - st.dy
    moved = work.transform((W, H), Image.Transform.AFFINE, (a, 0.0, c, 0.0, a, f), resample=Image.Resampling.BILINEAR)

    # (3) Blink: vertical squash of the eye band toward its centre.
    if profile.blink_enabled and st.blink > 0.02 and eye_band is not None:
        ey0, ey1 = eye_band
        ey0 = max(0, min(H - 2, ey0))
        ey1 = max(ey0 + 2, min(H, ey1))
        band = moved.crop((0, ey0, W, ey1))
        bh = ey1 - ey0
        k = 1.0 - 0.45 * st.blink  # sampling stretch -> content squashes toward centre
        bcy = bh / 2.0
        band = band.transform(
            (W, bh),
            Image.Transform.AFFINE,
            (1.0, 0.0, 0.0, 0.0, 1.0 / k, bcy - bcy / k),
            resample=Image.Resampling.BILINEAR,
        )
        moved.paste(band, (0, ey0))

    if lock.mode == "none":
        return moved

    # (4) Lock compositing from the unmoved frame.
    feather = max(2, H // 90)
    mask = Image.new("L", (W, H), 255)  # 255 = take moved, 0 = take original
    if lock.mode == "below-y" and lock.lock_below_y_px is not None:
        ly = max(0, min(H, lock.lock_below_y_px))
        # Feather band ABOVE the lock line: alpha ramps 255 -> 0 approaching the line;
        # at and below the line alpha is 0 (original, byte-exact after the re-paste).
        mp = mask.load()
        for y in range(max(0, ly - feather), ly):
            alpha = int(round(255 * (y - (ly - feather)) / float(feather)))
            for x in range(W):
                mp[x, y] = alpha
        for y in range(ly, H):
            for x in range(W):
                mp[x, y] = 0
        out = Image.composite(moved, frame_rgb, mask)
        # Guarantee byte-exactness at/below the line regardless of resampling.
        out.paste(frame_rgb.crop((0, ly, W, H)), (0, ly))
        return out

    if lock.mode == "mouth-zone" and lock.mouth_box_px is not None:
        mx, my, mw, mh = lock.mouth_box_px
        x0 = max(0, mx - lock.margin_px)
        y0 = max(0, my - lock.margin_px)
        x1 = min(W, mx + mw + lock.margin_px)
        y1 = min(H, my + mh + lock.margin_px)
        # Alpha 0 inside the exact zone, feathered ring outside it.
        from PIL import ImageDraw, ImageFilter

        mdraw = ImageDraw.Draw(mask)
        mdraw.rectangle((x0, y0, x1, y1), fill=0)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1.0, feather / 2.0)))
        out = Image.composite(moved, frame_rgb, mask)
        # Guarantee byte-exactness inside the exact mouth zone.
        out.paste(frame_rgb.crop((mx, my, mx + mw, my + mh)), (mx, my))
        return out

    return moved


def render_performance_plate_video(
    plate_path: Path,
    audio_path: Path,
    out_mp4: Path,
    *,
    profile: PerformanceProfile,
    mouth_box: tuple[float, float, float, float] | None = None,
    width: int,
    height: int,
    fps: int = 30,
    duration: float | None = None,
    amplitude_scale: float = 1.0,
    lock_out: dict[str, Any] | None = None,
) -> tuple[Path, MediaInfo]:
    """Render a performance-only plate video (masked profiles: no jaw warp, ever).

    The lock is built and numerically verified BEFORE any frame is produced; a lock
    that leaks raises instead of rendering. For "covered-mouth" the mask's top edge is
    measured on the plate itself.
    """
    env = extract_audio_envelope(audio_path, fps=fps, duration_override=duration)
    dur = env.duration
    if dur <= 0:
        raise VerificationError(f"Cannot render performance plate: non-positive audio duration ({dur}).")

    base_rgb = _load_plate_image(plate_path, width, height)
    mask_top_y: float | None = None
    if profile.lock_mode == "below-y":
        mask_top_y = measure_mask_top_edge(base_rgb)
    lock = build_performance_lock(
        profile, (width, height), mouth_box=mouth_box, mask_top_y=mask_top_y
    )
    verify_performance_lock_zero(profile, lock, (width, height), amplitude_scale=amplitude_scale)
    if lock_out is not None:
        lock_out.clear()
        lock_out.update(lock.to_dict())
        lock_out["profile"] = profile.to_dict()
        if mask_top_y is not None:
            lock_out["mask_top_y"] = round(float(mask_top_y), 6)

    eye_band = default_eye_band((width, height), mask_top_y=mask_top_y)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = atomic_tmp_path(out_mp4)
    if tmp_mp4.exists():
        tmp_mp4.unlink()
    cmd = [
        resolve_binary("ffmpeg"),
        "-hide_banner",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-video_track_timescale",
        "90000",
        "-t",
        f"{dur:.6f}",
        "-f",
        "mp4",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    assert proc.stderr is not None
    try:
        n_frames = len(env.openness_per_frame)
        for i in range(n_frames):
            t = i / float(fps)
            frame = apply_performance(
                base_rgb, t, profile, lock, amplitude_scale=amplitude_scale, eye_band=eye_band
            )
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    stderr_bytes = proc.stderr.read()
    proc.stderr.close()
    rc = proc.wait()
    if rc != 0:
        raise FFmpegError(f"render performance plate failed for {plate_path.name}", cmd, rc, stderr_bytes.decode("utf-8", errors="replace"))

    info = verify_and_commit(tmp_mp4, out_mp4, expected_duration=dur, tolerance=0.5, require_video=True, require_audio=False)
    return out_mp4, info


def apply_performance_to_video(
    in_mp4: Path,
    out_mp4: Path,
    *,
    profile: PerformanceProfile,
    mouth_box: tuple[float, float, float, float] | None = None,
    geometry: Any | None = None,
    fps: int = 30,
    amplitude_scale: float = 1.0,
    lock_out: dict[str, Any] | None = None,
) -> tuple[Path, MediaInfo]:
    """Post-pass: add performance motion to an existing (jaw-warped) speaking render.

    Used for the "full" profile: speaking.py produces the mouth animation, this pass
    adds head/eye/body performance on top. Frames are streamed through ffmpeg
    rawvideo pipes (no full-clip memory load). The lock (if any) is verified before
    the first frame is written.
    """
    info_in = probe_media(in_mp4)
    if info_in.is_image or not info_in.has_video:
        raise VerificationError(f"Performance post-pass requires a video input, got '{in_mp4.name}'.")
    W = int(info_in.width or 0)
    H = int(info_in.height or 0)
    dur = float(info_in.duration or 0.0)
    if W <= 0 or H <= 0 or dur <= 0:
        raise VerificationError(f"Performance post-pass: unusable input geometry for '{in_mp4.name}'.")

    lock = build_performance_lock(profile, (W, H), mouth_box=mouth_box)
    verify_performance_lock_zero(profile, lock, (W, H), amplitude_scale=amplitude_scale)
    if lock_out is not None:
        lock_out.clear()
        lock_out.update(lock.to_dict())
        lock_out["profile"] = profile.to_dict()

    lip_line_y = getattr(geometry, "lip_line_y", None) if geometry is not None else None
    mouth_h = None
    if geometry is not None and getattr(geometry, "measured_mouth_box", None):
        mouth_h = float(geometry.measured_mouth_box[3])
    eye_band = default_eye_band((W, H), lip_line_y=lip_line_y, mouth_h=mouth_h)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = atomic_tmp_path(out_mp4)
    if tmp_mp4.exists():
        tmp_mp4.unlink()

    dec = subprocess.Popen(
        [
            resolve_binary("ffmpeg"), "-hide_banner", "-y",
            "-i", str(in_mp4),
            "-an", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-r", str(fps), "pipe:1",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    enc = subprocess.Popen(
        [
            resolve_binary("ffmpeg"), "-hide_banner", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-r", str(fps), "-video_track_timescale", "90000",
            "-f", "mp4", str(tmp_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    assert dec.stdout is not None and enc.stdin is not None and enc.stderr is not None
    frame_bytes = W * H * 3
    idx = 0
    try:
        while True:
            raw = dec.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            frame = Image.frombytes("RGB", (W, H), raw)
            out_frame = apply_performance(
                frame, idx / float(fps), profile, lock,
                amplitude_scale=amplitude_scale, eye_band=eye_band,
            )
            enc.stdin.write(out_frame.tobytes())
            idx += 1
        enc.stdin.close()
    except BrokenPipeError:
        pass
    dec.wait()
    enc_stderr = enc.stderr.read()
    enc.stderr.close()
    rc = enc.wait()
    if rc != 0:
        raise FFmpegError(
            f"performance post-pass failed for {in_mp4.name}",
            ["ffmpeg", "..."], rc, enc_stderr.decode("utf-8", errors="replace"),
        )
    info = verify_and_commit(tmp_mp4, out_mp4, expected_duration=dur, tolerance=0.75, require_video=True, require_audio=False)
    return out_mp4, info
