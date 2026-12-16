"""Offline measured-geometry speaking-shot animation, plate screening, and verification (v2.13.0).

Pure Python stdlib + Pillow + ffmpeg — zero external dependencies, zero network calls.

Core rules:
  1. Plate screening (`screen_speaking_plate`): scans the region below the measured lip line
     for dark, mouth-scale sub-lip geometry (flesh beard tufts or slotted metal jaw hinges)
     that jaw articulation turns into a perceived "second mouth". Flagged plates FAIL hard,
     and viewed full-face evidence crops are saved for every screened plate.
  2. Measured geometry (`measure_plate_geometry`): derives mouth box, lip line, jaw pivot,
     jaw-hardware zone, and open-mouth state directly from pixel edge/contrast analysis on
     the plate itself (seeded by the bank mouth box, never trusting a bare bbox alone).
  3. No painted cavity over an open mouth: if the plate's mouth is already open (teeth or
     dark oral interior visible), animation runs warp-only. Requesting a synthetic painted
     cavity on an open-mouth plate raises `PaintedCavityError`.
  4. Zero warp falloff in the jaw-hardware zone: jaw displacement hits exact 0.0 at and
     below `jaw_hardware_zone_top_y`, numerically verified before rendering so chin/jaw
     hardware never articulates with speech.
  5. Speaking verification (`verify_speaking_motion`): measures mouth-region MAD across
     speech-active peaks vs pauses AND emits viewed full-face crops at peak jaw drop plus
     a closed-mouth frame.
"""

from __future__ import annotations

import array
from collections import deque
import math
import os
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .media import (
    FFmpegError,
    MediaInfo,
    VerificationError,
    atomic_tmp_path,
    probe_media,
    resolve_binary,
    run_ffmpeg,
    verify_and_commit,
)


# Calibrated motion thresholds (0..255 grayscale Mean Absolute Difference on 64x48 normalized crops).
# - Frozen plate (H.264 re-encoded): mouth_mad ~= 0.00 - 0.40
# - Plate-driven speaking shot:      mouth_mad ~= 10.0 - 45.0, excess_mad ~= 10.0 - 45.0
# - Passthrough speaking video:      mouth_mad >= 5.0,         excess_mad >= 3.0
SPEAKING_MOTION_THRESHOLD_MAD = 3.5
SPEAKING_EXCESS_THRESHOLD_MAD = 2.0
CROP_NORM_SIZE = (64, 48)
ANIMATION_LEVELS = 16

# Calibrated plate-screening thresholds (proven against tuft, slotted-hinge, and clean banked fixtures)
SCREENING_DARK_DROP_THRESHOLD = 36.0
SCREENING_MAX_REGION_LUMA = 108.0
SCREENING_HALO_CONTRAST_MIN = 30.0
SCREENING_MIN_FILL_RATIO = 0.40  # distinguishes solid tufts/hinge slots from thin curved jawline contours


class PaintedCavityError(VerificationError):
    """Raised when a synthetic painted oral cavity is requested on an already-open mouth plate."""


# v2.16 (WS1): a caller-supplied lip line may disagree with the plate measurement by at
# most this many plate pixels before the registration is refused outright. The CERN
# (2026-12-12, ~8.5px at render height) and Shy Faux debut (2026-12-13, ~14.5px) defects
# were both supplied registrations rendered without ever being checked against the plate.
REGISTRATION_TOLERANCE_PX = 2.0


class RegistrationMismatch(VerificationError):
    """Raised when caller-supplied registration disagrees with plate-measured geometry (v2.16 WS1).

    Carries both values so the build report can record exactly what was supplied vs what
    the plate measured. Rendering NEVER proceeds on the supplied value.
    """

    def __init__(
        self,
        *,
        supplied_lip_line_y_px: float,
        measured_lip_line_y_px: float,
        tolerance_px: float,
        plate_size: tuple[int, int],
        detail: str = "",
    ) -> None:
        self.supplied_lip_line_y_px = float(supplied_lip_line_y_px)
        self.measured_lip_line_y_px = float(measured_lip_line_y_px)
        self.tolerance_px = float(tolerance_px)
        self.plate_size = (int(plate_size[0]), int(plate_size[1]))
        delta = abs(self.supplied_lip_line_y_px - self.measured_lip_line_y_px)
        msg = (
            f"RegistrationMismatch: caller-supplied lip line y={self.supplied_lip_line_y_px:.2f}px "
            f"disagrees with plate-measured lip line y={self.measured_lip_line_y_px:.2f}px "
            f"by {delta:.2f}px (tolerance {self.tolerance_px:.2f}px) on a "
            f"{self.plate_size[0]}x{self.plate_size[1]} plate. Refusing to render on the "
            f"supplied registration; the plate measurement is the only registration."
        )
        if detail:
            msg += f" {detail}"
        super().__init__(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": "RegistrationMismatch",
            "supplied_lip_line_y_px": round(self.supplied_lip_line_y_px, 3),
            "measured_lip_line_y_px": round(self.measured_lip_line_y_px, 3),
            "tolerance_px": round(self.tolerance_px, 3),
            "plate_size": [int(self.plate_size[0]), int(self.plate_size[1])],
        }


@dataclass(frozen=True)
class RegistrationResolution:
    """Outcome of resolving a speaking registration against the plate (v2.16 WS1)."""

    geometry: MeasuredSpeakingGeometry
    supplied_lip_line_y: float | None  # relative [0, 1), as supplied (None = not supplied)
    supplied_lip_line_y_px: float | None
    measured_lip_line_y_px: float
    tolerance_px: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "supplied_lip_line_y": (
                round(float(self.supplied_lip_line_y), 6) if self.supplied_lip_line_y is not None else None
            ),
            "supplied_lip_line_y_px": (
                round(float(self.supplied_lip_line_y_px), 3) if self.supplied_lip_line_y_px is not None else None
            ),
            "measured_lip_line_y_px": round(float(self.measured_lip_line_y_px), 3),
            "tolerance_px": round(float(self.tolerance_px), 3),
            "checked": self.supplied_lip_line_y_px is not None,
        }


@dataclass(frozen=True)
class AudioEnvelope:
    duration: float
    fps: int
    rms_per_frame: tuple[float, ...]
    openness_per_frame: tuple[float, ...]  # normalized [0.0, 1.0]
    speech_active_frames: tuple[int, ...]
    pause_frames: tuple[int, ...]


@dataclass(frozen=True)
class MeasuredSpeakingGeometry:
    seed_box: tuple[float, float, float, float]
    measured_mouth_box: tuple[float, float, float, float]
    lip_line_y: float
    lower_lip_y: float
    jaw_pivot_y: float
    jaw_hardware_zone_top_y: float
    mouth_is_open: bool
    open_interior_score: float
    animation_mode: str  # "warp_only" | "measured_jaw_warp"
    hardware_zone_max_displacement_px: float
    plate_size: tuple[int, int]
    measurement_method: str = "plate_contrast_edge_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "measurement_method": self.measurement_method,
            "plate_size": [int(self.plate_size[0]), int(self.plate_size[1])],
            "seed_mouth_box": [round(float(v), 6) for v in self.seed_box],
            "measured_mouth_box": [round(float(v), 6) for v in self.measured_mouth_box],
            "lip_line_y": round(float(self.lip_line_y), 6),
            "lower_lip_y": round(float(self.lower_lip_y), 6),
            "jaw_pivot_y": round(float(self.jaw_pivot_y), 6),
            "jaw_hardware_zone_top_y": round(float(self.jaw_hardware_zone_top_y), 6),
            "mouth_is_open": bool(self.mouth_is_open),
            "open_interior_score": round(float(self.open_interior_score), 4),
            "animation_mode": self.animation_mode,
            "hardware_zone_max_displacement_px": round(float(self.hardware_zone_max_displacement_px), 6),
        }


@dataclass(frozen=True)
class FlaggedPlateRegion:
    rel_box: tuple[float, float, float, float]  # (x, y, w, h) relative to plate
    pixel_box: tuple[int, int, int, int]  # (x, y, w, h) in plate pixels
    area_px: int
    mean_luma: float
    surrounding_luma: float
    contrast_drop: float
    kind: str = "sub_lip_mouth_like_geometry"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "rel_box": [round(float(v), 6) for v in self.rel_box],
            "pixel_box": [int(v) for v in self.pixel_box],
            "area_px": int(self.area_px),
            "mean_luma": round(float(self.mean_luma), 2),
            "surrounding_luma": round(float(self.surrounding_luma), 2),
            "contrast_drop": round(float(self.contrast_drop), 2),
        }


@dataclass(frozen=True)
class PlateScreeningResult:
    passed: bool
    plate_path: str
    geometry: MeasuredSpeakingGeometry
    flagged_regions: tuple[FlaggedPlateRegion, ...]
    evidence_path: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "plate_path": self.plate_path,
            "geometry": self.geometry.to_dict(),
            "flagged_regions": [r.to_dict() for r in self.flagged_regions],
            "evidence_path": self.evidence_path,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DarkeningProfileResult:
    """Positional darkening check outcome (v2.16 WS3).

    The aggregate per-row darkening profile across speech-peak frames must peak INSIDE
    the band around the plate-measured lip seam. This is the independent positional
    measurement the Shy Faux debut gate lacked (2026-12-13): it is computed from the
    rendered frames against the MEASURED seam, so a build registered on a wrong line
    fails here even if its own paperwork says otherwise.
    """

    passed: bool
    argmax_y_px: float | None
    band_lo_px: float
    band_hi_px: float
    peak_timestamps: tuple[float, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "argmax_y_px": (round(float(self.argmax_y_px), 2) if self.argmax_y_px is not None else None),
            "band_lo_px": round(float(self.band_lo_px), 2),
            "band_hi_px": round(float(self.band_hi_px), 2),
            "peak_timestamps": [round(float(t), 3) for t in self.peak_timestamps],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SpeakingCheckResult:
    passed: bool
    mouth_mad: float
    anchor_mad: float
    excess_mad: float
    threshold_mad: float
    threshold_excess_mad: float
    sample_timestamps: tuple[float, ...]
    reason: str
    evidence_paths: tuple[str, ...] = ()
    peak_timestamps: tuple[float, ...] = ()
    closed_timestamp: float | None = None


def _ensure_pcm16_mono_wav(audio_path: Path, tmp_dir: Path) -> Path:
    """Return a 16-bit mono PCM WAV path (converting via ffmpeg if needed)."""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if wf.getsampwidth() == 2 and wf.getnframes() > 0:
                    return audio_path
        except (wave.Error, OSError):
            pass

    out_wav = tmp_dir / "envelope_mono16.wav"
    run_ffmpeg(
        [
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(out_wav),
        ],
        description=f"decode mono PCM WAV for speaking envelope ({audio_path.name})",
    )
    return out_wav


# --- Envelope shaping (v2.16.1) ------------------------------------------------
# Measured 2026-12-15 (Cyborg-Mouth-Sync-Measurement-2026-12-15.md): the driver's
# TIMING is exact (lag 0 frames on 44/44 rendered segments across Eps. 12+13) — the
# defects Mark saw were SHAPE, identical in both episodes:
#   1. the mouth never fully closed in pauses (openness floor ~0.18-0.20 from the
#      release-smoothing tail plus low-level audio passing the gate, then lifted
#      by the old `norm ** 0.72` map);
#   2. the top end pegged (the power map compressed dynamics so moderate and loud
#      speech rendered nearly the same openness);
#   3. syllabic transients blurred (derivative correlation ~0.52 vs bulk ~0.84).
# The shaping below is the fix, applied in `extract_audio_envelope`:
#   * LINEAR amplitude map (no power lift): driver 1.0 -> full open, mid values
#     stay proportional instead of pegging toward the top;
#   * asymmetric one-pole smoothing with a fast attack and a faster release, plus
#     a transient-emphasis lead term that leans the smoothed value toward the raw
#     envelope on fast changes, restoring syllabic edges;
#   * a silence floor: shaped openness under ENVELOPE_SILENCE_FLOOR snaps to a
#     true 0.0 (smoother state included), so pauses render a fully closed mouth.
# The old 3.2 Hz "rhythm" modulation is removed: it fabricated periodic jaw
# motion uncorrelated with the audio — exactly the motion that reads as bad sync.
ENVELOPE_ATTACK = 0.75
ENVELOPE_RELEASE = 0.55
ENVELOPE_TRANSIENT_EMPHASIS = 0.30
ENVELOPE_SILENCE_FLOOR = 0.08


def shape_openness_envelope(raw_open: Sequence[float]) -> list[float]:
    """Shape a raw per-frame openness series into the driver envelope (v2.16.1).

    Pure function of the raw series so tests and the golden corpus exercise the
    exact production shaping on synthetic fixtures. Input values are the linear
    gate-normalized openness in [0.0, 1.0] (0.0 on pause frames).
    """
    shaped: list[float] = []
    prev = 0.0
    for val in raw_open:
        target = min(1.0, max(0.0, float(val)))
        k = ENVELOPE_ATTACK if target >= prev else ENVELOPE_RELEASE
        cur = prev + k * (target - prev)
        # Transient emphasis: on fast movement, lean toward the raw target so
        # syllable onsets/offsets keep their edges instead of smearing.
        cur += ENVELOPE_TRANSIENT_EMPHASIS * (target - cur)
        cur = min(1.0, max(0.0, cur))
        if cur < ENVELOPE_SILENCE_FLOOR:
            cur = 0.0
        shaped.append(cur)
        prev = cur
    return shaped


def extract_audio_envelope(
    audio_path: Path,
    *,
    fps: int = 30,
    duration_override: float | None = None,
) -> AudioEnvelope:
    """Compute per-frame speech RMS energy and normalized mouth openness [0.0, 1.0]."""
    resolved = audio_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    with tempfile.TemporaryDirectory(prefix="cutforge_env_") as td:
        wav_path = _ensure_pcm16_mono_wav(resolved, Path(td))
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_bytes = wf.readframes(n_frames)

    samples = array.array("h")
    samples.frombytes(raw_bytes)
    if n_channels > 1:
        mono = array.array("h", (samples[i] for i in range(0, len(samples), n_channels)))
    else:
        mono = samples

    actual_dur = (len(mono) / float(sample_rate)) if sample_rate > 0 else 0.0
    duration = float(duration_override) if (duration_override is not None and duration_override > 0) else actual_dur
    total_frames = max(2, int(math.ceil(duration * fps)))
    samples_per_frame = max(1, int(round(sample_rate / float(fps)))) if sample_rate > 0 else 1

    rms_vals: list[float] = []
    n_mono = len(mono)
    for fi in range(total_frames):
        s0 = min(n_mono, fi * samples_per_frame)
        s1 = min(n_mono, s0 + samples_per_frame)
        if s1 <= s0:
            rms_vals.append(0.0)
            continue
        acc = 0.0
        for s in mono[s0:s1]:
            acc += float(s) * float(s)
        rms_vals.append(math.sqrt(acc / float(s1 - s0)) / 32768.0)

    sorted_rms = sorted(rms_vals)
    p15 = sorted_rms[int(0.15 * (len(sorted_rms) - 1))]
    p95 = sorted_rms[int(0.95 * (len(sorted_rms) - 1))]
    dyn = max(0.0, p95 - p15)

    # Gate pauses cleanly; if track is completely silent (p95 < 0.002), openness stays 0.0
    if p95 < 0.002:
        raw_open = [0.0] * total_frames
        speech_frames: list[int] = []
        pause_frames = list(range(total_frames))
    else:
        if dyn < 0.005:
            gate = p95 * 0.25
            span = max(1e-6, p95 - gate)
        else:
            gate = p15 + 0.10 * dyn
            span = max(1e-6, p95 - gate)

        raw_open = []
        speech_frames = []
        pause_frames = []
        for idx, r in enumerate(rms_vals):
            if r <= gate:
                raw_open.append(0.0)
                pause_frames.append(idx)
            else:
                norm = min(1.0, max(0.0, (r - gate) / span))
                # v2.16.1: linear amplitude map — the old `norm ** 0.72` lift
                # compressed the driver's dynamic range and pegged the top end.
                raw_open.append(norm)
                if norm >= 0.35:
                    speech_frames.append(idx)

    # v2.16.1 envelope shaping: fast asymmetric attack/release, transient
    # emphasis, and a silence floor that snaps to a true closed mouth. (The
    # pre-v2.16.1 chain — 0.58/0.42 smoothing, a 0.03 snap, and a 3.2 Hz rhythm
    # modulation on pause-poor tracks — is removed; see the shaping note above
    # `shape_openness_envelope`.)
    smoothed = shape_openness_envelope(raw_open)

    return AudioEnvelope(
        duration=duration,
        fps=fps,
        rms_per_frame=tuple(rms_vals),
        openness_per_frame=tuple(smoothed),
        speech_active_frames=tuple(speech_frames),
        pause_frames=tuple(pause_frames),
    )


def pick_speech_sample_timestamps(
    envelope: AudioEnvelope,
    *,
    max_samples: int = 10,
) -> tuple[float, ...]:
    """Select timestamps spanning speech-active peaks and pauses using the audio energy envelope."""
    total = len(envelope.openness_per_frame)
    if total == 0 or envelope.duration <= 0:
        return (0.0,)

    fps = float(envelope.fps)
    dur = envelope.duration
    safe_end = max(0.05, dur - (1.5 / fps))

    chosen_frames: list[int] = []

    if envelope.speech_active_frames:
        n_active_bins = min(6, max(3, max_samples // 2 + 1))
        step = max(1, total // n_active_bins)
        for b in range(n_active_bins):
            lo = b * step
            hi = total if b == n_active_bins - 1 else min(total, (b + 1) * step)
            candidates = [f for f in envelope.speech_active_frames if lo <= f < hi]
            if candidates:
                best = max(candidates, key=lambda f: envelope.rms_per_frame[f])
                chosen_frames.append(best)

    if envelope.pause_frames:
        n_pause = min(4, len(envelope.pause_frames))
        if n_pause == 1:
            chosen_frames.append(envelope.pause_frames[0])
        else:
            for k in range(n_pause):
                pos = int(round(k * (len(envelope.pause_frames) - 1) / float(n_pause - 1)))
                chosen_frames.append(envelope.pause_frames[pos])

    if len(set(chosen_frames)) < 6:
        for k in range(8):
            frac = 0.08 + (0.84 * k / 7.0)
            chosen_frames.append(min(total - 1, max(0, int(round(frac * (total - 1))))))

    unique_ts: list[float] = []
    for f in sorted(set(chosen_frames)):
        ts = min(safe_end, max(0.0, f / fps))
        if not unique_ts or (ts - unique_ts[-1]) >= 0.06:
            unique_ts.append(round(ts, 3))
        if len(unique_ts) >= max_samples:
            break
    return tuple(unique_ts or [0.0])


def pick_peak_and_closed_timestamps(
    envelope: AudioEnvelope,
    *,
    num_peaks: int = 3,
    min_separation_s: float = 0.25,
) -> tuple[tuple[float, ...], float]:
    """Choose widest-open peak jaw-drop timestamps plus one closed-mouth timestamp from the envelope."""
    total = len(envelope.openness_per_frame)
    if total == 0 or envelope.duration <= 0:
        return ((0.0,), 0.0)

    fps = float(envelope.fps)
    safe_end = max(0.05, envelope.duration - (1.5 / fps))
    openness = envelope.openness_per_frame

    # Rank frames by widest openness (tie-break by RMS energy)
    ranked = sorted(range(total), key=lambda i: (openness[i], envelope.rms_per_frame[i]), reverse=True)
    peaks: list[float] = []
    for fi in ranked:
        ts = round(min(safe_end, max(0.0, fi / fps)), 3)
        if all(abs(ts - prev) >= min_separation_s for prev in peaks):
            peaks.append(ts)
            if len(peaks) >= num_peaks:
                break
    if not peaks:
        peaks.append(round(min(safe_end, envelope.duration * 0.5), 3))
    peaks.sort()

    # Closed-mouth frame: lowest openness (prefer an interior pause frame if present)
    if envelope.pause_frames:
        # Pick a pause frame away from the extreme edge when possible
        mid_idx = len(envelope.pause_frames) // 2
        closed_fi = min(envelope.pause_frames, key=lambda i: (openness[i], abs(i - envelope.pause_frames[mid_idx])))
    else:
        closed_fi = min(range(total), key=lambda i: (openness[i], envelope.rms_per_frame[i]))
    closed_ts = round(min(safe_end, max(0.0, closed_fi / fps)), 3)
    return tuple(peaks), closed_ts


def _relative_to_pixel_box(
    rel_box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    rx, ry, rw, rh = rel_box
    mx = max(0, min(width - 4, int(round(rx * width))))
    my = max(0, min(height - 4, int(round(ry * height))))
    mw = max(4, min(width - mx, int(round(rw * width))))
    mh = max(4, min(height - my, int(round(rh * height))))
    return (mx, my, mw, mh)


def _load_plate_image(plate_path: Path, width: int | None = None, height: int | None = None) -> Image.Image:
    """Load an image plate (or frame 0 of a video plate) as RGB, optionally fitted to (width, height)."""
    resolved = plate_path.resolve()
    info = probe_media(resolved)
    if info.is_image:
        with Image.open(resolved) as im:
            rgb = im.convert("RGB")
            if width and height:
                return ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS)
            return rgb

    with tempfile.TemporaryDirectory(prefix="cutforge_plate_") as td:
        frame0 = Path(td) / "frame0.png"
        run_ffmpeg(
            ["-i", str(resolved), "-frames:v", "1", "-f", "image2", str(frame0)],
            description=f"extract base frame from {resolved.name}",
        )
        with Image.open(frame0) as im:
            rgb = im.convert("RGB")
            if width and height:
                return ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS)
            return rgb


def _median_float(values: list[float], default: float = 150.0) -> float:
    if not values:
        return default
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def jaw_warp_displacement_px(
    y_px: float,
    openness: float,
    *,
    lip_y_px: float,
    hw_top_y_px: float,
    mouth_h_px: float,
) -> float:
    """Vertical jaw displacement in pixels at row `y_px`.

    Smoothly drops the lower lip & upper chin while decaying to EXACTLY 0.0 at and below
    `hw_top_y_px` (the top of the measured jaw-hardware zone).
    """
    if openness <= 0.02:
        return 0.0
    if y_px < lip_y_px or y_px >= hw_top_y_px:
        return 0.0
    span = hw_top_y_px - lip_y_px
    if span <= 2.0:
        return 0.0
    t = (y_px - lip_y_px) / span
    if t <= 0.0 or t >= 1.0:
        return 0.0
    max_drop = float(openness) * min(max(3.0, mouth_h_px * 0.36), span * 0.52)
    weight = math.sin(math.pi * t) ** 2
    return max_drop * weight


def sample_warp_displacement_in_hardware_zone(
    geom: MeasuredSpeakingGeometry,
    *,
    openness: float = 1.0,
) -> float:
    """Sample peak absolute warp displacement across every row of the measured jaw-hardware zone."""
    _, H = geom.plate_size
    lip_y_px = geom.lip_line_y * H
    hw_top_px = int(math.ceil(geom.jaw_hardware_zone_top_y * H))
    mouth_h_px = max(4.0, geom.measured_mouth_box[3] * H)
    max_disp = 0.0
    for y in range(max(0, hw_top_px), H):
        d = abs(
            jaw_warp_displacement_px(
                float(y),
                openness,
                lip_y_px=lip_y_px,
                hw_top_y_px=float(hw_top_px),
                mouth_h_px=mouth_h_px,
            )
        )
        if d > max_disp:
            max_disp = d
    return max_disp


def verify_warp_falloff_zero_in_hardware_zone(geom: MeasuredSpeakingGeometry) -> float:
    """Numerically verify that full-jaw-drop warp displacement is strictly 0.0 in the hardware zone."""
    max_disp = sample_warp_displacement_in_hardware_zone(geom, openness=1.0)
    if max_disp > 0.0:
        raise VerificationError(
            f"Jaw warp falloff leaked into measured jaw-hardware zone "
            f"(max displacement={max_disp:.4f}px at y>={geom.jaw_hardware_zone_top_y:.4f}; must be 0.0)."
        )
    return max_disp


def measure_plate_geometry(
    plate_rgb: Image.Image,
    seed_mouth_box: tuple[float, float, float, float],
) -> MeasuredSpeakingGeometry:
    """Measure mouth box, lip line, jaw pivot, jaw-hardware zone, and open-mouth state on the plate.

    Uses `seed_mouth_box` ONLY to focus the search window; all returned geometry values are
    measured from pixel luminance/contrast analysis on the actual plate.
    """
    W, H = plate_rgb.size
    gray = plate_rgb.convert("L")
    pix = gray.tobytes()

    def _luma(x: int, y: int) -> int:
        cx = max(0, min(W - 1, x))
        cy = max(0, min(H - 1, y))
        return pix[cy * W + cx]

    sx, sy, sw, sh = _relative_to_pixel_box(seed_mouth_box, W, H)
    # Sample surrounding cheek/upper-lip reference luminance (above & flanking the mouth seed)
    skin_samples: list[float] = []
    cheek_y0 = max(0, sy - max(4, sh // 2))
    cheek_y1 = min(H - 1, sy + sh // 3)
    for y in range(cheek_y0, max(cheek_y0 + 1, cheek_y1), max(1, (cheek_y1 - cheek_y0) // 6)):
        for x in range(max(0, sx - sw // 5), min(W, sx + sw + sw // 5), max(1, sw // 10)):
            # Exclude interior of seed mouth box
            if sx + sw // 8 <= x <= sx + sw - sw // 8 and sy + sh // 6 <= y <= sy + sh - sh // 6:
                continue
            v = float(_luma(x, y))
            if v >= 65.0:
                skin_samples.append(v)
    skin_ref = _median_float(skin_samples, default=165.0)

    # 1. Measure lip line Y: central 60% of seed width, strictly within the mouth band
    # (never expand downward past the seed box into chin tufts or jaw-hinge hardware)
    cx0 = sx + max(1, int(round(sw * 0.20)))
    cx1 = max(cx0 + 2, sx + int(round(sw * 0.80)))
    search_y0 = max(1, sy + int(round(sh * 0.04)))
    search_y1 = min(H - 2, sy + max(6, int(round(sh * 0.84))))

    row_means: dict[int, float] = {}
    row_mins: dict[int, float] = {}
    row_maxs: dict[int, float] = {}
    row_scores: dict[int, float] = {}
    for y in range(search_y0, search_y1 + 1):
        vals = [float(_luma(x, y)) for x in range(cx0, cx1)]
        rmean = sum(vals) / float(len(vals))
        rmin = min(vals)
        rmax = max(vals)
        row_means[y] = rmean
        row_mins[y] = rmin
        row_maxs[y] = rmax

    best_lip_y = sy + sh // 2
    best_lip_score = -1e9
    center_prior_y = sy + 0.42 * sh
    for y in range(search_y0 + 1, search_y1):
        # Darkness below surrounding skin + vertical edge gradient + centrality prior
        dark_drop = max(0.0, skin_ref - row_means[y])
        v_grad = abs(row_means[y + 1] - row_means[y - 1])
        dist_pen = abs(y - center_prior_y) / max(1.0, float(sh))
        score = dark_drop * 1.25 + v_grad * 0.65 - dist_pen * 34.0
        row_scores[y] = score
        if score > best_lip_score:
            best_lip_score = score
            best_lip_y = y

    # 2. Measure upper & lower lip boundaries around best_lip_y
    lip_contrast_thresh = max(16.0, (skin_ref - row_means.get(best_lip_y, skin_ref)) * 0.35)
    upper_lip_y = best_lip_y
    for y in range(best_lip_y, max(search_y0, best_lip_y - max(3, int(round(sh * 0.55)))) - 1, -1):
        if (skin_ref - row_means.get(y, skin_ref)) >= lip_contrast_thresh or (
            row_maxs.get(y, 0.0) >= skin_ref + 18.0
        ):
            upper_lip_y = y
        else:
            break

    lower_lip_y = best_lip_y
    for y in range(best_lip_y, min(search_y1, best_lip_y + max(3, int(round(sh * 0.55)))) + 1):
        if (skin_ref - row_means.get(y, skin_ref)) >= lip_contrast_thresh or (
            row_maxs.get(y, 0.0) >= skin_ref + 18.0
        ):
            lower_lip_y = y
        else:
            break

    # Ensure sensible minimum lip band height
    if lower_lip_y - upper_lip_y < max(4, int(round(sh * 0.16))):
        half = max(2, int(round(sh * 0.18)))
        upper_lip_y = max(0, best_lip_y - half)
        lower_lip_y = min(H - 1, best_lip_y + half)

    # 3. Refine horizontal mouth corners within seed width
    lip_x0, lip_x1 = sx, sx + sw - 1
    active_cols: list[int] = []
    for x in range(sx, min(W, sx + sw)):
        col_vals = [float(_luma(x, y)) for y in range(upper_lip_y, lower_lip_y + 1)]
        c_drop = skin_ref - (sum(col_vals) / float(len(col_vals)))
        if c_drop >= max(14.0, lip_contrast_thresh * 0.75) or max(col_vals) >= skin_ref + 20.0:
            active_cols.append(x)
    if len(active_cols) >= max(6, int(round(sw * 0.35))):
        pad_x = max(2, int(round(sw * 0.08)))
        lip_x0 = max(0, min(active_cols) - pad_x)
        lip_x1 = min(W - 1, max(active_cols) + pad_x)

    measured_w = max(8, lip_x1 - lip_x0 + 1)
    # Measured mouth box wraps upper & lower lips with a tight measured vertical margin
    pad_y = max(3, int(round(max(sh * 0.22, (lower_lip_y - upper_lip_y) * 0.35))))
    mb_y0 = max(0, upper_lip_y - pad_y)
    mb_y1 = min(H - 1, lower_lip_y + pad_y)
    measured_h = max(8, mb_y1 - mb_y0 + 1)
    measured_box = (
        round(lip_x0 / float(W), 6),
        round(mb_y0 / float(H), 6),
        round(measured_w / float(W), 6),
        round(measured_h / float(H), 6),
    )

    # 4. Detect already-open mouth (visible teeth and/or deep dark oral interior)
    int_x0 = lip_x0 + max(1, int(round(measured_w * 0.18)))
    int_x1 = max(int_x0 + 2, lip_x1 - max(1, int(round(measured_w * 0.18))))
    int_y0 = upper_lip_y
    int_y1 = lower_lip_y
    dark_cut = min(74.0, skin_ref - 58.0)
    teeth_cut = max(198.0, skin_ref + 16.0)

    dark_rows = 0
    teeth_rows = 0
    total_int_px = 0
    dark_px = 0
    teeth_px = 0
    for y in range(int_y0, int_y1 + 1):
        row_dark = 0
        row_teeth = 0
        row_n = max(1, int_x1 - int_x0)
        for x in range(int_x0, int_x1):
            lv = float(_luma(x, y))
            total_int_px += 1
            if lv <= dark_cut:
                dark_px += 1
                row_dark += 1
            if lv >= teeth_cut:
                teeth_px += 1
                row_teeth += 1
        if row_dark / float(row_n) >= 0.35:
            dark_rows += 1
        if row_teeth / float(row_n) >= 0.28:
            teeth_rows += 1

    dark_frac = dark_px / float(max(1, total_int_px))
    teeth_frac = teeth_px / float(max(1, total_int_px))
    # Open mouth: either teeth + dark cavity visible, OR a substantial dark oral interior height
    has_teeth_and_cavity = (teeth_rows >= 2 and dark_rows >= 2) or (teeth_frac >= 0.12 and dark_frac >= 0.12)
    has_deep_cavity = dark_rows >= max(5, int(round(sh * 0.24))) and dark_frac >= 0.28
    mouth_is_open = bool(has_teeth_and_cavity or has_deep_cavity)
    open_score = min(1.0, dark_frac * 1.4 + teeth_frac * 1.6)

    # 5. Measure jaw-hardware zone top below lower lip:
    # Detect earliest high-contrast below-lip horizontal seam/hardware edge, clamped to safe band
    min_hw_y = min(H - 2, lower_lip_y + max(5, int(round(sh * 0.22))))
    default_hw_y = min(H - 2, lower_lip_y + max(10, int(round(sh * 0.52))))
    hw_top_y = default_hw_y
    scan_hw_end = min(H - 2, lower_lip_y + max(16, int(round(sh * 1.25))))
    for y in range(min_hw_y, scan_hw_end):
        row_vals = [float(_luma(x, y)) for x in range(int_x0, int_x1)]
        rmean = sum(row_vals) / float(max(1, len(row_vals)))
        # Any dark chin/hardware feature below lower lip starts the hardware zone ABOVE it!
        if rmean < skin_ref - 36.0 and rmean < 110.0:
            hw_top_y = max(min_hw_y, y - 2)
            break

    jaw_pivot_y_px = max(0, upper_lip_y - max(2, int(round(sh * 0.08))))
    anim_mode = "warp_only" if mouth_is_open else "measured_jaw_warp"

    geom = MeasuredSpeakingGeometry(
        seed_box=tuple(round(float(v), 6) for v in seed_mouth_box),  # type: ignore[arg-type]
        measured_mouth_box=measured_box,
        lip_line_y=round(best_lip_y / float(H), 6),
        lower_lip_y=round(lower_lip_y / float(H), 6),
        jaw_pivot_y=round(jaw_pivot_y_px / float(H), 6),
        jaw_hardware_zone_top_y=round(hw_top_y / float(H), 6),
        mouth_is_open=mouth_is_open,
        open_interior_score=round(open_score, 4),
        animation_mode=anim_mode,
        hardware_zone_max_displacement_px=0.0,
        plate_size=(W, H),
    )
    hw_disp = verify_warp_falloff_zero_in_hardware_zone(geom)
    return MeasuredSpeakingGeometry(
        seed_box=geom.seed_box,
        measured_mouth_box=geom.measured_mouth_box,
        lip_line_y=geom.lip_line_y,
        lower_lip_y=geom.lower_lip_y,
        jaw_pivot_y=geom.jaw_pivot_y,
        jaw_hardware_zone_top_y=geom.jaw_hardware_zone_top_y,
        mouth_is_open=geom.mouth_is_open,
        open_interior_score=geom.open_interior_score,
        animation_mode=geom.animation_mode,
        hardware_zone_max_displacement_px=hw_disp,
        plate_size=geom.plate_size,
    )


def resolve_speaking_registration(
    plate_rgb: Image.Image,
    seed_mouth_box: tuple[float, float, float, float],
    *,
    supplied_lip_line_y: float | None = None,
    supplied_mouth_box: tuple[float, float, float, float] | None = None,
    tolerance_px: float = REGISTRATION_TOLERANCE_PX,
) -> RegistrationResolution:
    """Resolve a speaking registration against the plate itself (v2.16 WS1).

    The plate measurement (`measure_plate_geometry`) is the ONLY registration that may
    render. Caller-supplied values are claims to be checked, never coordinates to be
    trusted:

    - `supplied_lip_line_y` (relative [0, 1)): the measured lip line must agree within
      `tolerance_px` plate pixels, else `RegistrationMismatch` is raised carrying both
      values.
    - `supplied_mouth_box` (relative x, y, w, h): the measured lip line must fall inside
      the supplied box's vertical span (expanded by `tolerance_px`); a box that does not
      even contain the measured seam is a registration on a different feature and raises
      `RegistrationMismatch` as well.
    """
    geom = measure_plate_geometry(plate_rgb, seed_mouth_box)
    W, H = geom.plate_size
    measured_px = geom.lip_line_y * float(H)

    supplied_px: float | None = None
    if supplied_lip_line_y is not None:
        supplied_px = float(supplied_lip_line_y) * float(H)
        if abs(supplied_px - measured_px) > float(tolerance_px):
            raise RegistrationMismatch(
                supplied_lip_line_y_px=supplied_px,
                measured_lip_line_y_px=measured_px,
                tolerance_px=float(tolerance_px),
                plate_size=(W, H),
            )
    if supplied_mouth_box is not None:
        _bx, by, _bw, bh = (float(v) for v in supplied_mouth_box)
        box_top_px = by * float(H)
        box_bot_px = (by + bh) * float(H)
        if measured_px < box_top_px - float(tolerance_px) or measured_px > box_bot_px + float(tolerance_px):
            raise RegistrationMismatch(
                supplied_lip_line_y_px=(box_top_px + box_bot_px) / 2.0,
                measured_lip_line_y_px=measured_px,
                tolerance_px=float(tolerance_px),
                plate_size=(W, H),
                detail=(
                    f"Supplied mouth box vertical span [{box_top_px:.2f}px, {box_bot_px:.2f}px] "
                    f"does not contain the measured lip line."
                ),
            )

    return RegistrationResolution(
        geometry=geom,
        supplied_lip_line_y=(float(supplied_lip_line_y) if supplied_lip_line_y is not None else None),
        supplied_lip_line_y_px=supplied_px,
        measured_lip_line_y_px=measured_px,
        tolerance_px=float(tolerance_px),
    )


def _full_face_crop_box(
    mouth_box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Compute a generous full-face crop box (eyes + nose + mouth + chin/jaw) from mouth_box."""
    mx, my, mw, mh = _relative_to_pixel_box(mouth_box, width, height)
    cx = mx + mw / 2.0
    cy = my + mh / 2.0
    face_w = max(mw * 2.4, width * 0.42)
    face_h = max(mh * 4.8, height * 0.72)
    x0 = max(0, int(round(cx - face_w * 0.50)))
    x1 = min(width, int(round(cx + face_w * 0.50)))
    y0 = max(0, int(round(cy - face_h * 0.62)))
    y1 = min(height, int(round(cy + face_h * 0.38)))
    if x1 - x0 < 32:
        x0, x1 = 0, width
    if y1 - y0 < 32:
        y0, y1 = 0, height
    return (x0, y0, x1, y1)


def screen_speaking_plate(
    plate_path: Path,
    seed_mouth_box: tuple[float, float, float, float],
    *,
    evidence_out_path: Path | None = None,
    width: int | None = None,
    height: int | None = None,
) -> PlateScreeningResult:
    """Screen a speaking plate for dark mouth-like sub-lip geometry (tufts, slotted jaw hinges).

    Scans below the measured lip line regardless of texture/material (flesh or hardware).
    Always emits a marked full-face evidence crop when `evidence_out_path` is provided.
    """
    resolved = plate_path.resolve()
    plate_rgb = _load_plate_image(resolved, width=width, height=height)
    W, H = plate_rgb.size
    geom = measure_plate_geometry(plate_rgb, seed_mouth_box)

    gray = plate_rgb.convert("L")
    pix = gray.tobytes()

    def _luma(x: int, y: int) -> int:
        return pix[max(0, min(H - 1, y)) * W + max(0, min(W - 1, x))]

    mx, my, mw, mh = _relative_to_pixel_box(geom.measured_mouth_box, W, H)
    seed_x, seed_y, seed_w, seed_h = _relative_to_pixel_box(seed_mouth_box, W, H)
    ref_mw = max(mw, seed_w)
    ref_mh = max(mh, seed_h)
    lip_y_px = int(round(geom.lip_line_y * H))
    lower_lip_y_px = int(round(geom.lower_lip_y * H))

    # Reference face/chin luminance sampled beside and just below mouth corners
    chin_samples: list[float] = []
    flank_y0 = max(0, lip_y_px - ref_mh // 2)
    flank_y1 = min(H - 1, lower_lip_y_px + int(round(ref_mh * 0.9)))
    for y in range(flank_y0, max(flank_y0 + 1, flank_y1), max(1, (flank_y1 - flank_y0) // 10)):
        for x in (
            range(max(0, mx - int(round(ref_mw * 0.28))), max(0, mx - 2)),
            range(min(W, mx + mw + 2), min(W, mx + mw + int(round(ref_mw * 0.28)))),
        ):
            for px in x:
                lv = float(_luma(px, y))
                if lv >= 70.0:
                    chin_samples.append(lv)
    # Also include upper-lip skin strip right above the mouth
    for y in range(max(0, my - max(3, ref_mh // 4)), max(0, my)):
        for x in range(mx, min(W, mx + mw), max(1, mw // 12)):
            lv = float(_luma(x, y))
            if lv >= 70.0:
                chin_samples.append(lv)
    chin_ref = _median_float(chin_samples, default=160.0)

    # Sub-lip screening window: strictly below the lower lip down through chin/jaw level
    scan_y0 = min(H - 1, lower_lip_y_px + max(3, int(round(ref_mh * 0.14))))
    scan_y1 = min(H - 1, lower_lip_y_px + max(20, int(round(ref_mh * 1.85))))
    scan_x0 = max(0, mx - int(round(ref_mw * 0.22)))
    scan_x1 = min(W - 1, mx + mw + int(round(ref_mw * 0.22)))

    dark_thresh = min(SCREENING_MAX_REGION_LUMA, chin_ref - SCREENING_DARK_DROP_THRESHOLD)
    pw = max(1, scan_x1 - scan_x0 + 1)
    ph = max(1, scan_y1 - scan_y0 + 1)
    mask = bytearray(pw * ph)
    for dy in range(ph):
        yy = scan_y0 + dy
        row_off = dy * pw
        for dx in range(pw):
            if float(_luma(scan_x0 + dx, yy)) < dark_thresh:
                mask[row_off + dx] = 1

    # 4-connected BFS to extract discrete dark regions below the lip line
    visited = bytearray(pw * ph)
    flagged: list[FlaggedPlateRegion] = []
    min_w = max(8, int(round(ref_mw * 0.18)))
    max_w = int(round(ref_mw * 1.40))
    min_h = max(3, int(round(ref_mh * 0.08)))
    max_h = max(12, int(round(ref_mh * 0.95)))
    min_area = max(24, int(round(0.03 * ref_mw * ref_mh)))

    for dy in range(ph):
        for dx in range(pw):
            idx0 = dy * pw + dx
            if not mask[idx0] or visited[idx0]:
                continue
            q: deque[tuple[int, int]] = deque([(dx, dy)])
            visited[idx0] = 1
            bx0 = bx1 = dx
            by0 = by1 = dy
            area = 0
            luma_sum = 0.0
            while q:
                cx, cy = q.popleft()
                area += 1
                luma_sum += float(_luma(scan_x0 + cx, scan_y0 + cy))
                if cx < bx0:
                    bx0 = cx
                if cx > bx1:
                    bx1 = cx
                if cy < by0:
                    by0 = cy
                if cy > by1:
                    by1 = cy
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < pw and 0 <= ny < ph:
                        ni = ny * pw + nx
                        if mask[ni] and not visited[ni]:
                            visited[ni] = 1
                            q.append((nx, ny))

            cw = bx1 - bx0 + 1
            ch = by1 - by0 + 1
            abs_x0 = scan_x0 + bx0
            abs_y0 = scan_y0 + by0
            abs_x1 = scan_x0 + bx1
            abs_y1 = scan_y0 + by1

            if area < min_area or cw < min_w or cw > max_w or ch < min_h or ch > max_h:
                continue

            # Solid dark cavities/tufts/hinge-slots fill their bounding box (>=40%),
            # whereas thin curved jawline/chin contour strokes are hollow (~15%).
            fill_ratio = area / float(max(1, cw * ch))
            if fill_ratio < SCREENING_MIN_FILL_RATIO:
                continue

            # Exclude continuous torso/suit/neck/background extending past the bottom of the scan band
            if by1 >= ph - 2:
                below_bright = 0
                below_tot = 0
                for ty in range(min(H - 1, abs_y1 + 1), min(H, abs_y1 + 7)):
                    for tx in range(abs_x0, abs_x1 + 1, max(1, cw // 8)):
                        below_tot += 1
                        if float(_luma(tx, ty)) >= dark_thresh + 18.0:
                            below_bright += 1
                if below_tot == 0 or (below_bright / float(below_tot)) < 0.45:
                    continue

            # Require genuine chin/face contrast surrounding the region (bounded inside the lower face/jaw)
            halo_vals: list[float] = []
            for tx in range(max(0, abs_x0 - 3), min(W, abs_x1 + 4), max(1, cw // 10)):
                for ty in (max(0, abs_y0 - 3), min(H - 1, abs_y1 + 3)):
                    halo_vals.append(float(_luma(tx, ty)))
            for ty in range(max(0, abs_y0), min(H, abs_y1 + 1), max(1, ch // 4)):
                for tx in (max(0, abs_x0 - 4), min(W - 1, abs_x1 + 4)):
                    halo_vals.append(float(_luma(tx, ty)))
            surr_luma = _median_float(halo_vals, default=chin_ref)
            mean_luma = luma_sum / float(area)
            contrast_drop = surr_luma - mean_luma
            if contrast_drop < SCREENING_HALO_CONTRAST_MIN:
                continue

            # Require lighter face/chin surface specifically BELOW the region (not an open dark collar edge)
            below_vals = [
                float(_luma(tx, min(H - 1, abs_y1 + d)))
                for d in (2, 4)
                for tx in range(abs_x0, abs_x1 + 1, max(1, cw // 8))
            ]
            if _median_float(below_vals, default=0.0) < mean_luma + 22.0:
                continue

            flagged.append(
                FlaggedPlateRegion(
                    rel_box=(
                        round(abs_x0 / float(W), 6),
                        round(abs_y0 / float(H), 6),
                        round(cw / float(W), 6),
                        round(ch / float(H), 6),
                    ),
                    pixel_box=(abs_x0, abs_y0, cw, ch),
                    area_px=area,
                    mean_luma=round(mean_luma, 2),
                    surrounding_luma=round(surr_luma, 2),
                    contrast_drop=round(contrast_drop, 2),
                )
            )

    passed = len(flagged) == 0
    ev_str: str | None = None
    if evidence_out_path is not None:
        ev_out = evidence_out_path.resolve()
        ev_out.parent.mkdir(parents=True, exist_ok=True)
        annotated = plate_rgb.copy()
        draw = ImageDraw.Draw(annotated)
        # Draw measured mouth box (green), lip line (cyan), hardware zone line (amber), flagged regions (red)
        draw.rectangle((mx, my, mx + mw, my + mh), outline=(64, 224, 128), width=2)
        draw.line((max(0, mx - 18), lip_y_px, min(W - 1, mx + mw + 18), lip_y_px), fill=(55, 224, 240), width=2)
        hw_y_px = int(round(geom.jaw_hardware_zone_top_y * H))
        draw.line((max(0, mx - 18), hw_y_px, min(W - 1, mx + mw + 18), hw_y_px), fill=(255, 196, 64), width=2)
        for idx, reg in enumerate(flagged, start=1):
            rx, ry, rw, rh = reg.pixel_box
            draw.rectangle((rx - 2, ry - 2, rx + rw + 2, ry + rh + 2), outline=(255, 64, 64), width=3)
            draw.text((max(2, rx), max(2, ry - 14)), f"FLAG#{idx} (-{reg.contrast_drop:.0f})", fill=(255, 90, 90))

        fx0, fy0, fx1, fy1 = _full_face_crop_box(geom.measured_mouth_box, W, H)
        face_crop = annotated.crop((fx0, fy0, fx1, fy1))
        cdraw = ImageDraw.Draw(face_crop)
        banner_col = (24, 150, 84) if passed else (196, 36, 42)
        banner_txt = (
            f"PLATE SCREEN: PASS ({resolved.name})"
            if passed
            else f"PLATE SCREEN: FAIL ({len(flagged)} sub-lip region(s) flagged)"
        )
        cdraw.rectangle((0, 0, face_crop.width, 20), fill=banner_col)
        cdraw.text((6, 4), banner_txt, fill=(255, 255, 255))
        tmp_ev = atomic_tmp_path(ev_out)
        face_crop.save(tmp_ev, format="PNG")
        os.replace(tmp_ev, ev_out)
        ev_str = str(ev_out)

    if passed:
        reason = (
            f"Plate '{resolved.name}' passed sub-lip screening "
            f"(lip_line_y={geom.lip_line_y:.4f}, mouth_is_open={geom.mouth_is_open}, 0 flagged regions)."
        )
    else:
        coords_desc = "; ".join(
            f"rel=({r.rel_box[0]:.3f},{r.rel_box[1]:.3f},{r.rel_box[2]:.3f},{r.rel_box[3]:.3f}) "
            f"px=({r.pixel_box[0]},{r.pixel_box[1]},{r.pixel_box[2]}x{r.pixel_box[3]}) "
            f"drop={r.contrast_drop:.1f}"
            for r in flagged
        )
        reason = (
            f"Plate '{resolved.name}' FAILED plate screening: detected {len(flagged)} dark mouth-like "
            f"region(s) below the lip line (lip_line_y={geom.lip_line_y:.4f}): {coords_desc}. "
            "Retouch or replace the plate so sub-lip tufts/jaw hinges cannot articulate as a second mouth."
        )

    return PlateScreeningResult(
        passed=passed,
        plate_path=str(resolved),
        geometry=geom,
        flagged_regions=tuple(flagged),
        evidence_path=ev_str,
        reason=reason,
    )


def _render_measured_jaw_warp_frame(
    base_rgb: Image.Image,
    geom: MeasuredSpeakingGeometry,
    openness: float,
    *,
    allow_painted_cavity: bool,
) -> Image.Image:
    """Render one speaking frame using plate-measured geometry and strict zero-in-hardware-zone falloff.

    - For open-mouth plates (`geom.mouth_is_open` is True), `allow_painted_cavity` is ALWAYS False
      (warp-only: stretches the plate's own mouth interior with zero synthetic oral ellipse).
    - Every pixel at `y >= jaw_hardware_zone_top_y` has exact 0.0 displacement and is untouched.
    """
    if openness <= 0.02:
        return base_rgb

    W, H = base_rgb.size
    mx, my, mw, mh = _relative_to_pixel_box(geom.measured_mouth_box, W, H)
    lip_y_px = geom.lip_line_y * H
    hw_top_y_px = int(math.ceil(geom.jaw_hardware_zone_top_y * H))
    hw_top_y_px = max(int(round(lip_y_px)) + 4, min(H - 1, hw_top_y_px))

    pad_x = max(3, int(round(mw * 0.14)))
    x0 = max(0, mx - pad_x)
    x1 = min(W - 1, mx + mw + pad_x)
    # Warp starts just above the lip line for open mouths (to stretch interior) or at lip line for closed mouths
    warp_y0 = max(0, int(math.floor(lip_y_px - (mh * 0.18 if geom.mouth_is_open else 0.0))))
    warp_y1 = hw_top_y_px  # exclusive upper bound: row >= hw_top_y_px NEVER changes!

    if x1 <= x0 + 2 or warp_y1 <= warp_y0 + 2:
        return base_rgb

    out = base_rgb.copy()
    src_px = base_rgb.load()
    dst_px = out.load()
    assert src_px is not None and dst_px is not None

    # Precompute smooth horizontal feather weights in [0.0, 1.0]
    span_x = float(max(1, x1 - x0))
    hx_weights: list[float] = []
    for x in range(x0, x1 + 1):
        u = (x - x0) / span_x
        # Flat plateau across central mouth, smooth cosine taper at corners
        if u <= 0.18:
            w = 0.5 * (1.0 - math.cos(math.pi * (u / 0.18)))
        elif u >= 0.82:
            w = 0.5 * (1.0 - math.cos(math.pi * ((1.0 - u) / 0.18)))
        else:
            w = 1.0
        hx_weights.append(w)

    # Inverse-mapped bilinear row warp strictly above hw_top_y_px
    for y in range(warp_y0, warp_y1):
        if y < lip_y_px:
            # Slight upward stretch above lip seam on open-mouth plates only (still 0 below hw_top_y_px)
            if geom.mouth_is_open:
                frac_up = 1.0 - ((lip_y_px - y) / max(1.0, mh * 0.18))
                dy_base = -openness * min(2.5, mh * 0.10) * max(0.0, frac_up)
            else:
                dy_base = 0.0
        else:
            dy_base = jaw_warp_displacement_px(
                float(y),
                openness,
                lip_y_px=lip_y_px,
                hw_top_y_px=float(hw_top_y_px),
                mouth_h_px=float(mh),
            )
        if abs(dy_base) < 1e-4:
            continue

        for i, x in enumerate(range(x0, x1 + 1)):
            dy = dy_base * hx_weights[i]
            if abs(dy) < 1e-4:
                continue
            src_y = max(0.0, min(float(H - 1), float(y) - dy))
            sy0 = int(math.floor(src_y))
            sy1 = min(H - 1, sy0 + 1)
            f = src_y - sy0
            r0, g0, b0 = src_px[x, sy0]
            r1, g1, b1 = src_px[x, sy1]
            dst_px[x, y] = (
                int(round(r0 + (r1 - r0) * f)),
                int(round(g0 + (g1 - g0) * f)),
                int(round(b0 + (b1 - b0) * f)),
            )

    # Closed-mouth plates ONLY: subtle shaded mouth opening strictly inside [lip_y_px, hw_top_y_px - 2]
    if allow_painted_cavity and not geom.mouth_is_open:
        lip_crop = base_rgb.crop((mx, my, mx + mw, my + mh)).resize((8, 8))
        lip_raw = lip_crop.tobytes()
        n_px = max(1, len(lip_raw) // 3)
        avg_r = sum(lip_raw[0::3]) / n_px
        avg_g = sum(lip_raw[1::3]) / n_px
        avg_b = sum(lip_raw[2::3]) / n_px
        if (avg_r + avg_g + avg_b) / 3.0 < 55.0:
            cav_color = (min(255, int(avg_r * 1.9 + 58)), min(255, int(avg_g * 1.5 + 34)), min(255, int(avg_b * 1.5 + 34)))
            lip_edge = (min(255, int(avg_r + 36)), min(255, int(avg_g + 22)), min(255, int(avg_b + 22)))
        else:
            cav_color = (max(12, int(avg_r * 0.22)), max(8, int(avg_g * 0.14)), max(10, int(avg_b * 0.16)))
            lip_edge = (max(24, int(avg_r * 0.55)), max(18, int(avg_g * 0.40)), max(20, int(avg_b * 0.42)))

        avail_h = max(2, (hw_top_y_px - 2) - int(round(lip_y_px)))
        cav_h = min(avail_h, max(2, int(round(openness * mh * 0.42))))
        cav_left = mx + max(1, int(round(mw * 0.10)))
        cav_right = mx + mw - max(1, int(round(mw * 0.10)))
        cav_top = max(0, int(round(lip_y_px)) - max(1, cav_h // 6))
        cav_bot = min(hw_top_y_px - 2, cav_top + cav_h)
        if cav_right > cav_left + 2 and cav_bot > cav_top + 1:
            overlay = out.copy()
            odraw = ImageDraw.Draw(overlay)
            odraw.ellipse((cav_left, cav_top, cav_right, cav_bot), fill=cav_color, outline=lip_edge, width=1)
            if openness >= 0.45 and (cav_bot - cav_top) >= 5:
                t_top = cav_top + 1
                t_bot = min(cav_bot - 1, t_top + max(1, (cav_bot - cav_top) // 4))
                t_left = cav_left + max(2, (cav_right - cav_left) // 6)
                t_right = cav_right - max(2, (cav_right - cav_left) // 6)
                if t_right > t_left + 1 and t_bot >= t_top:
                    odraw.rectangle((t_left, t_top, t_right, t_bot), fill=(212, 206, 198))
            # Hard-clip mask strictly above hw_top_y_px so zero blur bleeds into jaw-hardware zone!
            cav_mask = Image.new("L", (W, H), 0)
            cm_draw = ImageDraw.Draw(cav_mask)
            cm_draw.ellipse((cav_left, cav_top, cav_right, cav_bot), fill=235)
            cav_mask = cav_mask.filter(ImageFilter.GaussianBlur(radius=1.0))
            cm_draw = ImageDraw.Draw(cav_mask)
            cm_draw.rectangle((0, hw_top_y_px, W, H), fill=0)
            out = Image.composite(overlay, out, cav_mask)

    return out


def render_speaking_plate_video(
    plate_path: Path,
    audio_path: Path,
    mouth_box: tuple[float, float, float, float],
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: int = 30,
    duration: float | None = None,
    painted_cavity: bool | None = None,
    geometry_out: dict[str, Any] | None = None,
    supplied_lip_line_y: float | None = None,
) -> tuple[Path, MediaInfo]:
    """Render an offline measured-geometry speaking H.264 video (video-only, matched to narration).

    - Always measures mouth box, lip line, jaw pivot, jaw-hardware zone, and open-mouth state on
      the plate itself (never uses `mouth_box` blindly without plate measurement).
    - Refuses `painted_cavity=True` on an already-open mouth plate (`PaintedCavityError`).
    - Numerically verifies zero warp displacement in the jaw-hardware zone at full jaw drop.
    - If `geometry_out` dict is provided, populates it with `geom.to_dict()` for the build record.
    - v2.16 WS1: when `supplied_lip_line_y` (relative [0, 1)) is provided, it is CHECKED
      against the plate measurement via `resolve_speaking_registration`; a disagreement
      beyond tolerance raises `RegistrationMismatch` and nothing renders on the supplied
      value. The measurement always wins.
    """
    env = extract_audio_envelope(audio_path, fps=fps, duration_override=duration)
    dur = env.duration
    if dur <= 0:
        raise VerificationError(f"Cannot render speaking plate: non-positive audio duration ({dur}).")

    base_rgb = _load_plate_image(plate_path, width, height)
    registration: RegistrationResolution | None = None
    if supplied_lip_line_y is not None:
        registration = resolve_speaking_registration(
            base_rgb, mouth_box, supplied_lip_line_y=supplied_lip_line_y
        )
        geom = registration.geometry
    else:
        geom = measure_plate_geometry(base_rgb, mouth_box)
    verify_warp_falloff_zero_in_hardware_zone(geom)

    if geom.mouth_is_open:
        if painted_cavity is True:
            raise PaintedCavityError(
                f"Refusing to paint a synthetic oral cavity onto already-open mouth plate '{plate_path.name}' "
                f"(open_interior_score={geom.open_interior_score:.2f}). Open-mouth plates must render warp-only "
                "so the plate's own mouth interior stretches without painting a second mouth."
            )
        allow_cavity = False
    else:
        allow_cavity = True if painted_cavity is None else bool(painted_cavity)

    if geometry_out is not None:
        geometry_out.clear()
        geometry_out.update(geom.to_dict())
        geometry_out["painted_cavity_used"] = allow_cavity
        if registration is not None:
            geometry_out["registration"] = registration.to_dict()

    # Pre-render the discrete quantized mouth openness frames once in memory (fast & deterministic)
    level_bytes: list[bytes] = []
    for lv in range(ANIMATION_LEVELS):
        openness = lv / float(ANIMATION_LEVELS - 1)
        frame_im = _render_measured_jaw_warp_frame(
            base_rgb,
            geom,
            openness,
            allow_painted_cavity=allow_cavity,
        )
        level_bytes.append(frame_im.tobytes())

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
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    assert proc.stderr is not None
    try:
        for val in env.openness_per_frame:
            idx = min(ANIMATION_LEVELS - 1, max(0, int(round(val * (ANIMATION_LEVELS - 1)))))
            proc.stdin.write(level_bytes[idx])
        proc.stdin.close()
    except BrokenPipeError:
        pass
    stderr_bytes = proc.stderr.read()
    proc.stderr.close()
    rc = proc.wait()
    if rc != 0:
        stderr_txt = stderr_bytes.decode("utf-8", errors="replace")
        raise FFmpegError(f"render speaking plate failed for {plate_path.name}", cmd, rc, stderr_txt)

    info = verify_and_commit(
        tmp_mp4,
        out_mp4,
        expected_duration=dur,
        tolerance=0.5,
        require_video=True,
        require_audio=False,
    )
    return out_mp4, info


def _crop_gray_vector(im: Image.Image, box: tuple[int, int, int, int]) -> bytes:
    x, y, w, h = box
    crop = im.crop((x, y, x + w, y + h)).convert("L").resize(CROP_NORM_SIZE, Image.Resampling.BILINEAR)
    return crop.tobytes()


def _mad_bytes(a: bytes, b: bytes) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    total = 0
    for ba, bb in zip(a, b):
        diff = ba - bb
        total += diff if diff >= 0 else -diff
    return total / float(n)


def _anchor_box_for_mouth(
    pbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Choose a same-size rigid non-mouth reference patch (above the mouth, or beside if near top)."""
    mx, my, mw, mh = pbox
    if my >= mh + 4:
        ay = max(0, my - int(round(mh * 1.4)))
        return (mx, ay, mw, mh)
    if mx >= mw + 4:
        return (max(0, mx - int(round(mw * 1.3))), my, mw, mh)
    return (min(width - mw, mx + int(round(mw * 1.3))), my, mw, mh)


def _save_speaking_evidence_crop(
    media_path: Path,
    timestamp: float,
    mouth_box: tuple[float, float, float, float],
    out_png: Path,
    label: str,
) -> Path | None:
    """Extract a full-face evidence crop at `timestamp` and annotate with mouth box and label."""
    with tempfile.TemporaryDirectory(prefix="cutforge_spkev_") as td:
        raw_png = Path(td) / "frame.png"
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
                    str(raw_png),
                ],
                description=f"extract speaking evidence frame at {timestamp:.2f}s ({media_path.name})",
            )
        except FFmpegError:
            return None
        if not raw_png.is_file() or raw_png.stat().st_size == 0:
            return None
        with Image.open(raw_png) as im:
            rgb = im.convert("RGB")
            W, H = rgb.size
            mx, my, mw, mh = _relative_to_pixel_box(mouth_box, W, H)
            draw = ImageDraw.Draw(rgb)
            draw.rectangle((mx, my, mx + mw, my + mh), outline=(64, 224, 128), width=2)
            fx0, fy0, fx1, fy1 = _full_face_crop_box(mouth_box, W, H)
            crop = rgb.crop((fx0, fy0, fx1, fy1))
            cdraw = ImageDraw.Draw(crop)
            cdraw.rectangle((0, 0, crop.width, 20), fill=(20, 32, 48))
            cdraw.text((6, 4), f"{label} @ t={timestamp:.2f}s", fill=(240, 248, 255))
            out_png.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = atomic_tmp_path(out_png)
            crop.save(tmp_out, format="PNG")
            os.replace(tmp_out, out_png)
            return out_png


def verify_speaking_motion(
    media_path: Path,
    audio_path: Path,
    mouth_box: tuple[float, float, float, float],
    *,
    duration: float | None = None,
    min_mouth_mad: float = SPEAKING_MOTION_THRESHOLD_MAD,
    min_excess_mad: float = SPEAKING_EXCESS_THRESHOLD_MAD,
    evidence_dir: Path | None = None,
    evidence_prefix: str = "speaking",
) -> SpeakingCheckResult:
    """Measure mouth-region motion across speech-active & pause timestamps and emit peak/closed crops.

    Metric:
      Crops `mouth_box` (and a same-size non-mouth anchor patch) from sampled frames, normalizes
      each crop to 64x48 8-bit grayscale, and computes the maximum pairwise Mean Absolute
      Difference (MAD, 0..255 scale):
        - `mouth_mad`:  peak pairwise MAD across sampled mouth crops
        - `anchor_mad`: peak pairwise MAD across sampled non-mouth anchor crops
        - `excess_mad`: max(0, mouth_mad - anchor_mad)

      Passes iff `mouth_mad >= min_mouth_mad` AND `excess_mad >= min_excess_mad`.
      When `evidence_dir` is set, saves viewed full-face crops at the envelope's peak jaw-drop
      timestamps plus one closed-mouth frame.
    """
    resolved_media = media_path.resolve()
    info = probe_media(resolved_media)
    env = extract_audio_envelope(audio_path, fps=int(round(info.fps or 30)), duration_override=duration)
    timestamps = pick_speech_sample_timestamps(env, max_samples=10)
    peak_ts, closed_ts = pick_peak_and_closed_timestamps(env, num_peaks=3)

    if info.is_image:
        return SpeakingCheckResult(
            passed=False,
            mouth_mad=0.0,
            anchor_mad=0.0,
            excess_mad=0.0,
            threshold_mad=min_mouth_mad,
            threshold_excess_mad=min_excess_mad,
            sample_timestamps=timestamps,
            reason=(
                f"Static still image '{resolved_media.name}' has 0.00 mouth motion across speech "
                f"(required MAD >= {min_mouth_mad:.1f})."
            ),
            evidence_paths=(),
            peak_timestamps=peak_ts,
            closed_timestamp=closed_ts,
        )

    mouth_vecs: list[bytes] = []
    anchor_vecs: list[bytes] = []

    with tempfile.TemporaryDirectory(prefix="cutforge_spkchk_") as td:
        td_path = Path(td)
        for idx, ts in enumerate(timestamps):
            frame_png = td_path / f"sample_{idx:02d}.png"
            try:
                run_ffmpeg(
                    [
                        "-ss",
                        f"{ts:.3f}",
                        "-i",
                        str(resolved_media),
                        "-frames:v",
                        "1",
                        "-f",
                        "image2",
                        str(frame_png),
                    ],
                    description=f"sample speaking frame at {ts:.2f}s ({resolved_media.name})",
                )
            except FFmpegError:
                continue
            if not frame_png.is_file() or frame_png.stat().st_size == 0:
                continue
            with Image.open(frame_png) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                pbox = _relative_to_pixel_box(mouth_box, w, h)
                abox = _anchor_box_for_mouth(pbox, w, h)
                mouth_vecs.append(_crop_gray_vector(rgb, pbox))
                anchor_vecs.append(_crop_gray_vector(rgb, abox))

    evidence_saved: list[str] = []
    if evidence_dir is not None:
        ev_root = evidence_dir.resolve()
        ev_root.mkdir(parents=True, exist_ok=True)
        for p_idx, pts in enumerate(peak_ts, start=1):
            out_p = ev_root / f"{evidence_prefix}_peak_{p_idx:02d}_t{pts:.2f}s.png"
            saved = _save_speaking_evidence_crop(resolved_media, pts, mouth_box, out_p, f"PEAK JAW DROP #{p_idx}")
            if saved is not None:
                evidence_saved.append(str(saved))
        closed_p = ev_root / f"{evidence_prefix}_closed_t{closed_ts:.2f}s.png"
        saved_c = _save_speaking_evidence_crop(resolved_media, closed_ts, mouth_box, closed_p, "CLOSED MOUTH")
        if saved_c is not None:
            evidence_saved.append(str(saved_c))

    if len(mouth_vecs) < 2:
        return SpeakingCheckResult(
            passed=False,
            mouth_mad=0.0,
            anchor_mad=0.0,
            excess_mad=0.0,
            threshold_mad=min_mouth_mad,
            threshold_excess_mad=min_excess_mad,
            sample_timestamps=timestamps,
            reason=f"Could not sample at least 2 video frames from '{resolved_media.name}' for speaking-shot check.",
            evidence_paths=tuple(evidence_saved),
            peak_timestamps=peak_ts,
            closed_timestamp=closed_ts,
        )

    max_mouth = 0.0
    max_anchor = 0.0
    for i in range(len(mouth_vecs)):
        for j in range(i + 1, len(mouth_vecs)):
            mm = _mad_bytes(mouth_vecs[i], mouth_vecs[j])
            am = _mad_bytes(anchor_vecs[i], anchor_vecs[j])
            if mm > max_mouth:
                max_mouth = mm
            if am > max_anchor:
                max_anchor = am

    excess = max(0.0, max_mouth - max_anchor)
    passed = (max_mouth >= min_mouth_mad) and (excess >= min_excess_mad)
    if passed:
        reason = (
            f"Speaking motion verified (mouth_mad={max_mouth:.2f} >= {min_mouth_mad:.1f}, "
            f"excess_mad={excess:.2f} >= {min_excess_mad:.1f}, anchor_mad={max_anchor:.2f})."
        )
    else:
        reason = (
            f"Mouth region is static across speech (mouth_mad={max_mouth:.2f} < {min_mouth_mad:.1f} "
            f"or excess_mad={excess:.2f} < {min_excess_mad:.1f}, anchor_mad={max_anchor:.2f})."
        )
    return SpeakingCheckResult(
        passed=passed,
        mouth_mad=round(max_mouth, 3),
        anchor_mad=round(max_anchor, 3),
        excess_mad=round(excess, 3),
        threshold_mad=min_mouth_mad,
        threshold_excess_mad=min_excess_mad,
        sample_timestamps=timestamps,
        reason=reason,
        evidence_paths=tuple(evidence_saved),
        peak_timestamps=peak_ts,
        closed_timestamp=closed_ts,
    )


def measured_geometry_from_dict(data: dict[str, Any]) -> MeasuredSpeakingGeometry:
    """Reconstruct a `MeasuredSpeakingGeometry` from its `to_dict()` build-report form."""
    return MeasuredSpeakingGeometry(
        seed_box=tuple(float(v) for v in data["seed_mouth_box"]),  # type: ignore[arg-type]
        measured_mouth_box=tuple(float(v) for v in data["measured_mouth_box"]),  # type: ignore[arg-type]
        lip_line_y=float(data["lip_line_y"]),
        lower_lip_y=float(data["lower_lip_y"]),
        jaw_pivot_y=float(data["jaw_pivot_y"]),
        jaw_hardware_zone_top_y=float(data["jaw_hardware_zone_top_y"]),
        mouth_is_open=bool(data["mouth_is_open"]),
        open_interior_score=float(data["open_interior_score"]),
        animation_mode=str(data["animation_mode"]),
        hardware_zone_max_displacement_px=float(data["hardware_zone_max_displacement_px"]),
        plate_size=(int(data["plate_size"][0]), int(data["plate_size"][1])),
        measurement_method=str(data.get("measurement_method", "plate_contrast_edge_v1")),
    )


def verify_darkening_profile(
    media_path: Path,
    audio_path: Path,
    geometry: MeasuredSpeakingGeometry,
    *,
    duration: float | None = None,
    band_margin_frac: float = 0.35,
) -> DarkeningProfileResult:
    """Verify that speech-peak darkening lands ON the measured lip seam (v2.16 WS3).

    Extracts frames at the audio envelope's peak jaw-drop timestamps AND at its
    closed-mouth reference timestamps, builds the aggregate per-row mean-luma
    profile over the central 60% of the measured mouth box columns for both sets,
    and profiles the DARKENING DELTA (reference luma minus peak luma, per row).
    The check passes iff the delta's argmax row lies inside the seam band
    `[lip_line_y - margin, lower_lip_y + margin]` (margin = `band_margin_frac` of
    the measured mouth height, in pixels) — i.e. the animation darkens where the
    plate's mouth actually is, not above or below it. The geometry is the plate
    MEASUREMENT; nothing about the render's own assumptions is consulted.

    The delta (reference vs peak) is the hardened mouth-gate doctrine: an
    ABSOLUTE darkness profile is dominated by permanently dark plate features
    (beard mass, jaw hardware, neck struts) that sit below the mouth on real
    plates and never move — on the banked Cyborg plate the absolute profile
    argmax lands on the chin hardware (y=368) for a CORRECT render whose
    delta argmax sits on the seam band (y=317, measured 2026-12-15, White
    House fence minis). The delta isolates what the animation itself darkens.
    """
    resolved_media = media_path.resolve()
    info = probe_media(resolved_media)
    if info.is_image or not info.has_video:
        return DarkeningProfileResult(
            passed=False,
            argmax_y_px=None,
            band_lo_px=0.0,
            band_hi_px=0.0,
            peak_timestamps=(),
            reason=f"Source '{resolved_media.name}' is a static image; no darkening profile exists.",
        )
    W = int(info.width or geometry.plate_size[0])
    H = int(info.height or geometry.plate_size[1])
    # Geometry is measured in plate coordinates; the render shares the plate frame for
    # non-composite segments, so scale relative rows by the render height.
    lip_px = geometry.lip_line_y * H
    lower_px = geometry.lower_lip_y * H
    mouth_h_px = max(4.0, geometry.measured_mouth_box[3] * H)
    margin_px = band_margin_frac * mouth_h_px
    band_lo = lip_px - margin_px
    band_hi = lower_px + margin_px

    env = extract_audio_envelope(
        audio_path, fps=int(round(info.fps or 30)), duration_override=duration
    )
    peak_ts, closed_ts = pick_peak_and_closed_timestamps(env, num_peaks=3)
    if not peak_ts:
        return DarkeningProfileResult(
            passed=False,
            argmax_y_px=None,
            band_lo_px=band_lo,
            band_hi_px=band_hi,
            peak_timestamps=(),
            reason="No speech-peak timestamps could be derived from the narration envelope.",
        )

    mx, my, mw, mh = _relative_to_pixel_box(geometry.measured_mouth_box, W, H)
    cx0 = mx + int(round(mw * 0.20))
    cx1 = max(cx0 + 2, mx + int(round(mw * 0.80)))
    row_lo = max(0, my - int(round(mh * 0.6)))
    row_hi = min(H - 1, my + mh + int(round(mh * 1.2)))

    with tempfile.TemporaryDirectory(prefix="cutforge_darkprof_") as td:
        td_path = Path(td)

        def _row_luma_sums(timestamps: tuple[float, ...], tag: str) -> tuple[dict[int, float], int]:
            sums: dict[int, float] = {}
            used = 0
            for idx, ts in enumerate(timestamps):
                frame_png = td_path / f"{tag}_{idx:02d}.png"
                try:
                    run_ffmpeg(
                        [
                            "-ss",
                            f"{ts:.3f}",
                            "-i",
                            str(resolved_media),
                            "-frames:v",
                            "1",
                            "-f",
                            "image2",
                            str(frame_png),
                        ],
                        description=f"sample darkening-profile frame at {ts:.2f}s ({resolved_media.name})",
                    )
                except FFmpegError:
                    continue
                if not frame_png.is_file() or frame_png.stat().st_size == 0:
                    continue
                with Image.open(frame_png) as im:
                    gray = im.convert("L")
                    if gray.size != (W, H):
                        gray = gray.resize((W, H))
                    pix = gray.tobytes()
                for y in range(row_lo, row_hi + 1):
                    base = y * W
                    total = 0
                    for x in range(cx0, cx1):
                        total += pix[base + x]
                    sums[y] = sums.get(y, 0.0) + total / float(cx1 - cx0)
                used += 1
            return sums, used

        peak_sums, frames_used = _row_luma_sums(peak_ts, "peak")
        ref_sums, ref_used = _row_luma_sums((closed_ts,), "closed")

    if frames_used == 0 or not peak_sums:
        return DarkeningProfileResult(
            passed=False,
            argmax_y_px=None,
            band_lo_px=band_lo,
            band_hi_px=band_hi,
            peak_timestamps=tuple(float(t) for t in peak_ts),
            reason=f"Could not extract any speech-peak frames from '{resolved_media.name}'.",
        )
    if ref_used == 0 or not ref_sums:
        return DarkeningProfileResult(
            passed=False,
            argmax_y_px=None,
            band_lo_px=band_lo,
            band_hi_px=band_hi,
            peak_timestamps=tuple(float(t) for t in peak_ts),
            reason=(
                f"Could not extract any closed-mouth reference frames from "
                f"'{resolved_media.name}': the darkening profile is a reference-vs-peak "
                f"delta and cannot be verified without the reference."
            ),
        )

    # Darkening delta per row: how much darker the row is at speech peaks than
    # in the closed-mouth reference. Static dark features cancel; only the
    # animation's own darkening remains.
    profile: dict[int, float] = {
        y: ref_sums.get(y, 0.0) / ref_used - peak_sums[y] / frames_used for y in peak_sums
    }

    argmax_y = float(max(profile, key=lambda y: profile[y]))
    passed = band_lo <= argmax_y <= band_hi
    if passed:
        reason = (
            f"Darkening-delta argmax at y={argmax_y:.1f}px sits inside the measured seam band "
            f"[{band_lo:.1f}px, {band_hi:.1f}px] (lip line {lip_px:.1f}px) across "
            f"{frames_used} peak frame(s) vs {ref_used} closed-mouth reference frame(s)."
        )
    else:
        reason = (
            f"Darkening-delta argmax at y={argmax_y:.1f}px is OUTSIDE the measured seam band "
            f"[{band_lo:.1f}px, {band_hi:.1f}px] (lip line {lip_px:.1f}px): the animation "
            f"darkens somewhere other than the plate's measured mouth."
        )
    return DarkeningProfileResult(
        passed=passed,
        argmax_y_px=argmax_y,
        band_lo_px=band_lo,
        band_hi_px=band_hi,
        peak_timestamps=tuple(float(t) for t in peak_ts),
        reason=reason,
    )
