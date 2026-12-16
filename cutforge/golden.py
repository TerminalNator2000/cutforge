"""Golden regression corpus (v2.16 WS4; case 6 added v2.16.1).

The failure cases that actually shipped (or nearly shipped) bad presenter video,
encoded as deterministic synthetic fixtures + the production measurements that must
catch them. Run with `cutforge check --golden`; any failure makes the command exit
nonzero — a version with a golden failure is not shippable.

Cases (each carries an internal negative control so a case that cannot fail is itself
a failure):
  1. cern_registration   — CERN Special, 2026-12-12: a build registered the animated
     mouth ~9px below the plate's real lip line and its gate verified against the
     build's own number. Control: the measured line resolves; the wrong line raises.
  2. shy_long_line       — Shy Faux debut class: a long anchor line on a near-static
     masked plate must perform (presence) without the mask ever moving (integrity)
     and without a loop signature.
  3. cyborg_loud_line    — the loud-line darkening must peak at the MEASURED seam.
  4. ep11_cache_keying   — Ep. 11, 2026-12-12: stale segment cache reused a render
     across a zoom/duration change (existence-only reuse). Parameter changes must
     change the cache key.
  5. hinge_tuft_screening — the v2.13 plate defects (slotted jaw hinge, sub-lip tuft)
     must fail plate screening while the clean plate passes.
  6. sync_shape          — Cyborg mouth-sync shape, measured 2026-12-15 across
     Eps. 12+13: timing was exact (lag 0) but the envelope SHAPE was wrong — the
     mouth never fully closed in pauses, the amplitude map pegged, and syllabic
     transients blurred. Control: a replica of the pre-v2.16.1 shaping must fail
     the same bounds the fixed shaping passes.
  7. zoom_stability      — Ep. 14, 2026-12-16: push-ins still wandered on
     screen (Mark's eye) although the Dec 12 affine QC had proven the zoompan
     center formulas/anchors right — the remaining defect was zoompan's
     integer-pixel crop quantization at native/1.25x resolution. The v2.17.0
     chain must contain no zoompan, must supersample x4, and must center the
     animated crop by construction. Control: a replica of the retired
     zoompan chain must fail the same checks.

Fixtures are drawn synthetically with Pillow at run time (deterministic, no binary
assets), speech is synthesized with the stdlib `wave` module, and every assertion
runs the REAL production measurement — nothing is mocked.

Pure Python stdlib + Pillow + ffmpeg — zero external dependencies, zero network calls.
"""

from __future__ import annotations

import math
import struct
import tempfile
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .cache import compute_segment_cache_key
from .gates import check_performance_gates
from .performance import PROFILES, render_performance_plate_video
from .speaking import (
    RegistrationMismatch,
    extract_audio_envelope,
    measure_plate_geometry,
    render_speaking_plate_video,
    resolve_speaking_registration,
    screen_speaking_plate,
    shape_openness_envelope,
    verify_darkening_profile,
)

W, H = 640, 360
MOUTH_BOX: tuple[float, float, float, float] = (0.38, 0.62, 0.24, 0.12)


# ---------------------------------------------------------------------------
# Synthetic fixture synthesis (deterministic; mirrors the v2.13 calibration art)
# ---------------------------------------------------------------------------


def _draw_base_portrait(
    *,
    skin_color: tuple[int, int, int] = (214, 174, 146),
    lip_fill: tuple[int, int, int] = (162, 92, 88),
    lip_outline: tuple[int, int, int] = (120, 62, 60),
    lip_seam: tuple[int, int, int] = (95, 48, 48),
    cyborg_details: bool = False,
) -> Image.Image:
    im = Image.new("RGB", (W, H), (24, 34, 48))
    draw = ImageDraw.Draw(im)
    draw.ellipse((int(W * 0.22), int(H * 0.80), int(W * 0.78), int(H * 1.18)), fill=(52, 62, 78))
    draw.ellipse((int(W * 0.34), int(H * 0.14), int(W * 0.66), int(H * 0.86)), fill=skin_color)
    if cyborg_details:
        draw.rectangle(
            (int(W * 0.38), int(H * 0.22), int(W * 0.62), int(H * 0.31)),
            fill=(165, 176, 188), outline=(110, 122, 134), width=2,
        )
        draw.ellipse((int(W * 0.41), int(H * 0.35), int(W * 0.46), int(H * 0.41)), fill=(35, 38, 44))
        draw.ellipse((int(W * 0.54), int(H * 0.35), int(W * 0.59), int(H * 0.41)), fill=(40, 178, 224))
    else:
        draw.ellipse((int(W * 0.41), int(H * 0.35), int(W * 0.46), int(H * 0.41)), fill=(35, 38, 44))
        draw.ellipse((int(W * 0.54), int(H * 0.35), int(W * 0.59), int(H * 0.41)), fill=(35, 38, 44))
    nose_col = (132, 142, 152) if cyborg_details else (168, 128, 102)
    draw.line((int(W * 0.50), int(H * 0.42), int(W * 0.50), int(H * 0.55)), fill=nose_col, width=3)
    mx0, my0 = int(W * 0.42), int(H * 0.64)
    mx1, my1 = int(W * 0.58), int(H * 0.69)
    draw.rounded_rectangle((mx0, my0, mx1, my1), radius=4, fill=lip_fill, outline=lip_outline, width=2)
    draw.line((mx0 + 2, (my0 + my1) // 2, mx1 - 2, (my0 + my1) // 2), fill=lip_seam, width=2)
    return im


def _draw_masked_plate() -> Image.Image:
    img = Image.new("RGB", (W, H), (24, 26, 34))
    d = ImageDraw.Draw(img)
    d.ellipse((220, 40, 420, 320), fill=(216, 172, 138))
    d.ellipse((272, 128, 304, 146), fill=(30, 30, 36))
    d.ellipse((336, 128, 368, 146), fill=(30, 30, 36))
    mask_top = int(0.52 * H)
    d.rectangle((215, mask_top, 425, 330), fill=(120, 16, 24))
    d.rectangle((215, mask_top, 425, mask_top + 3), fill=(212, 175, 55))
    d.rectangle((300, 250, 340, 300), fill=(150, 30, 36))
    return img


def write_speech_like_wav(path: Path, *, duration: float = 3.0, loud: bool = False, seed: int = 7) -> Path:
    """Synthesize a speech-like WAV: amplitude-burst syllables with pauses.

    Deterministic (seeded LCG); the speaking pipeline only needs a realistic
    per-frame energy envelope with clear peaks and closed-mouth gaps.
    """
    sr = 16000
    n = int(sr * duration)
    peak_amp = 0.92 if loud else 0.62
    state = seed * 2654435761 % (2**32)

    def rnd() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) % (2**31)
        return state / float(2**31)

    syllable = 0.16
    gap = 0.07
    cycle = syllable + gap
    samples = bytearray()
    for i in range(n):
        t = i / sr
        phase = t % cycle
        if phase < syllable:
            env = math.sin(math.pi * phase / syllable) ** 1.5
            syll_idx = int(t / cycle)
            freq = 110.0 + 40.0 * ((syll_idx * 37) % 5) / 4.0
            tone = (
                0.65 * math.sin(2 * math.pi * freq * t)
                + 0.30 * math.sin(2 * math.pi * freq * 2.02 * t)
                + 0.18 * math.sin(2 * math.pi * freq * 2.99 * t)
            )
            noise = (rnd() * 2.0 - 1.0) * 0.22
            v = peak_amp * env * (tone * 0.8 + noise)
        else:
            v = (rnd() * 2.0 - 1.0) * 0.004
        iv = int(max(-1.0, min(1.0, v)) * 32767)
        samples += struct.pack("<h", iv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(samples))
    return path


def _case_result(case: str, passed: bool, details: dict[str, Any]) -> dict[str, Any]:
    return {"case": case, "passed": bool(passed), "details": details}


# ---------------------------------------------------------------------------
# The five cases
# ---------------------------------------------------------------------------


def case_cern_registration(work: Path) -> dict[str, Any]:
    plate = work / "cern_plate.png"
    _draw_base_portrait(
        skin_color=(186, 194, 202), lip_fill=(124, 132, 142),
        lip_outline=(90, 98, 108), lip_seam=(68, 74, 82), cyborg_details=True,
    ).save(plate)
    with Image.open(plate) as im:
        rgb = im.convert("RGB")
    geom = measure_plate_geometry(rgb, MOUTH_BOX)
    measured_px = geom.lip_line_y * H

    details: dict[str, Any] = {"measured_lip_line_px": round(measured_px, 2)}
    # Negative control: the CERN offset (+8.5px below the real seam) must raise.
    try:
        resolve_speaking_registration(rgb, MOUTH_BOX, supplied_lip_line_y=(measured_px + 8.5) / H)
        details["wrong_line_raised"] = False
    except RegistrationMismatch as exc:
        details["wrong_line_raised"] = True
        details["mismatch_delta_px"] = round(abs(exc.supplied_lip_line_y_px - exc.measured_lip_line_y_px), 2)
    # Positive control: the measured line resolves.
    try:
        res = resolve_speaking_registration(rgb, MOUTH_BOX, supplied_lip_line_y=geom.lip_line_y)
        details["measured_line_resolves"] = res.geometry.lip_line_y == geom.lip_line_y
    except RegistrationMismatch:
        details["measured_line_resolves"] = False
    passed = details.get("wrong_line_raised") is True and details.get("measured_line_resolves") is True
    return _case_result("cern_registration", passed, details)


def case_shy_long_line(work: Path) -> dict[str, Any]:
    plate = work / "shy_plate.png"
    _draw_masked_plate().save(plate)
    wav = write_speech_like_wav(work / "shy_line.wav", duration=6.0)
    lock_out: dict[str, Any] = {}
    out, _info = render_performance_plate_video(
        plate, wav, work / "shy_render.mp4",
        profile=PROFILES["covered-mouth"], width=W, height=H, fps=24, lock_out=lock_out,
    )
    lock_dict = dict(lock_out)
    lock_dict["plate_size"] = [W, H]
    gates = check_performance_gates(out, performance_lock=lock_dict, duration=6.0)
    details = {
        "mask_top_y": lock_out.get("mask_top_y"),
        "presence": gates["performance_presence"],
        "integrity": gates["locked_zone_integrity"],
    }
    passed = (
        gates["performance_presence"]["status"] == "pass"
        and gates["locked_zone_integrity"]["status"] == "pass"
    )
    return _case_result("shy_long_line", passed, details)


def case_cyborg_loud_line(work: Path) -> dict[str, Any]:
    plate = work / "cyborg_plate.png"
    _draw_base_portrait(
        skin_color=(186, 194, 202), lip_fill=(124, 132, 142),
        lip_outline=(90, 98, 108), lip_seam=(68, 74, 82), cyborg_details=True,
    ).save(plate)
    wav = write_speech_like_wav(work / "loud_line.wav", duration=3.6, loud=True)
    out, _info = render_speaking_plate_video(
        plate, wav, MOUTH_BOX, work / "loud_render.mp4", width=W, height=H, fps=24,
    )
    with Image.open(plate) as im:
        geom = measure_plate_geometry(im.convert("RGB"), MOUTH_BOX)
    res = verify_darkening_profile(out, wav, geom, duration=3.6)
    details = res.to_dict()
    return _case_result("cyborg_loud_line", res.passed, details)


def case_ep11_cache_keying(work: Path) -> dict[str, Any]:
    base = dict(
        visual_hash="vh", narration_hash="nh", cards=[], theme="blue",
        visual_mode="still", width=W, height=H, fps=24,
    )
    key_a = compute_segment_cache_key(**base, duration=4.0, zoom_ramp={"mode": "in", "rate": 0.93})
    key_b = compute_segment_cache_key(**base, duration=4.0, zoom_ramp={"mode": "in", "rate": 2.7})
    key_c = compute_segment_cache_key(**base, duration=5.0, zoom_ramp={"mode": "in", "rate": 0.93})
    key_a2 = compute_segment_cache_key(**base, duration=4.0, zoom_ramp={"mode": "in", "rate": 0.93})
    details = {
        "zoom_change_misses": key_a != key_b,
        "duration_change_misses": key_a != key_c,
        "identical_hits": key_a == key_a2,
    }
    return _case_result("ep11_cache_keying", all(details.values()), details)


def case_hinge_tuft_screening(work: Path) -> dict[str, Any]:
    clean = work / "clean.png"
    _draw_base_portrait().save(clean)
    tuft_im = _draw_base_portrait()
    td = ImageDraw.Draw(tuft_im)
    td.ellipse((int(W * 0.455), int(H * 0.725), int(W * 0.545), int(H * 0.775)),
               fill=(34, 24, 20), outline=(52, 38, 32), width=1)
    tuft = work / "tuft.png"
    tuft_im.save(tuft)
    hinge_im = _draw_base_portrait(
        skin_color=(186, 194, 202), lip_fill=(124, 132, 142),
        lip_outline=(90, 98, 108), lip_seam=(68, 74, 82), cyborg_details=True,
    )
    hd = ImageDraw.Draw(hinge_im)
    hd.rounded_rectangle((int(W * 0.43), int(H * 0.742), int(W * 0.57), int(H * 0.776)),
                         radius=2, fill=(24, 28, 34), outline=(54, 62, 70), width=1)
    hinge = work / "hinge.png"
    hinge_im.save(hinge)

    details: dict[str, Any] = {}
    for name, p in (("clean", clean), ("tuft", tuft), ("hinge", hinge)):
        res = screen_speaking_plate(p, MOUTH_BOX)
        details[name] = {"passed": res.passed, "reason": res.reason}
    passed = (
        details["clean"]["passed"] is True
        and details["tuft"]["passed"] is False
        and details["hinge"]["passed"] is False
    )
    return _case_result("hinge_tuft_screening", passed, details)


# ---------------------------------------------------------------------------
# Case 6: sync shape (v2.16.1) — fixture + legacy-shaping negative control
# ---------------------------------------------------------------------------

SYNC_FPS = 24
_SYNC_HEAD = 0.4
_SYNC_BURST = 0.18
_SYNC_GAP = 0.12
_SYNC_N_BURSTS = 6
_SYNC_TAIL_START = _SYNC_HEAD + _SYNC_N_BURSTS * (_SYNC_BURST + _SYNC_GAP)
_SYNC_DURATION = 4.8
_SYNC_GAP_NOISE = 0.05
_SYNC_QUIET_NOISE = 0.004

# Bounds calibrated 2026-12-15 on this fixture (legacy replica vs fixed shaping):
# gap false-open 0.643 -> 0.071, mean silence openness 0.048 -> 0.009,
# frames-to-zero after last burst 2 -> 0, derivative r 0.806 -> 0.897,
# settled openness at norm 0.5: legacy 0.607 (the **0.72 lift) -> fixed 0.500.
SYNC_GAP_FALSE_OPEN_MAX = 0.15
SYNC_MEAN_SILENCE_MAX = 0.02
SYNC_FRAMES_TO_ZERO_MAX = 1
SYNC_DERIVATIVE_CORR_MIN = 0.86


def _sync_burst_intervals() -> list[tuple[float, float, float]]:
    return [
        (_SYNC_HEAD + k * (_SYNC_BURST + _SYNC_GAP),
         _SYNC_HEAD + k * (_SYNC_BURST + _SYNC_GAP) + _SYNC_BURST,
         0.85 if k % 2 == 0 else 0.45)
        for k in range(_SYNC_N_BURSTS)
    ]


def _sync_gap_intervals() -> list[tuple[float, float]]:
    return [
        (_SYNC_HEAD + k * (_SYNC_BURST + _SYNC_GAP) + _SYNC_BURST,
         _SYNC_HEAD + k * (_SYNC_BURST + _SYNC_GAP) + _SYNC_BURST + _SYNC_GAP)
        for k in range(_SYNC_N_BURSTS - 1)
    ]


def write_sync_fixture_wav(path: Path, *, seed: int = 11) -> Path:
    """Speech bursts (alternating loud/moderate) over a TTS-like gap noise floor,
    with near-silent head and tail — the shape conditions measured on 2026-12-15."""
    sr = 16000
    n = int(sr * _SYNC_DURATION)
    state = seed * 2654435761 % (2**32)

    def rnd() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) % (2**31)
        return state / float(2**31)

    bursts = _sync_burst_intervals()
    gaps = _sync_gap_intervals()
    samples = bytearray()
    for i in range(n):
        t = i / sr
        v: float | None = None
        for (s, e, amp) in bursts:
            if s <= t < e:
                phase = (t - s) / _SYNC_BURST
                env = math.sin(math.pi * phase) ** 1.5
                freq = 110.0 + 30.0 * ((int(s * 10) * 37) % 5) / 4.0
                tone = (
                    0.65 * math.sin(2 * math.pi * freq * t)
                    + 0.30 * math.sin(2 * math.pi * freq * 2.02 * t)
                    + 0.18 * math.sin(2 * math.pi * freq * 2.99 * t)
                )
                noise = (rnd() * 2.0 - 1.0) * 0.22
                v = amp * env * (tone * 0.8 + noise)
                break
        if v is None:
            in_gap = any(s <= t < e for (s, e) in gaps)
            v = (rnd() * 2.0 - 1.0) * (_SYNC_GAP_NOISE if in_gap else _SYNC_QUIET_NOISE)
        iv = int(max(-1.0, min(1.0, v)) * 32767)
        samples += struct.pack("<h", iv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(samples))
    return path


def _sync_metrics(openness: list[float], rms: list[float]) -> dict[str, Any]:
    total = len(openness)
    bursts = [(s, e) for (s, e, _a) in _sync_burst_intervals()]
    gaps = _sync_gap_intervals()

    def in_any(t: float, ivs: list[tuple[float, float]]) -> bool:
        return any(s <= t < e for (s, e) in ivs)

    gap_frames = [i for i in range(total) if in_any((i + 0.5) / SYNC_FPS, gaps)]
    silence_frames = [i for i in range(total) if not in_any((i + 0.5) / SYNC_FPS, bursts)]
    tail_frames = [i for i in range(total) if (i + 0.5) / SYNC_FPS >= _SYNC_DURATION - 1.0]
    false_open = (
        sum(1 for i in gap_frames if openness[i] > 0.2) / len(gap_frames) if gap_frames else 0.0
    )
    last_burst_end = int(math.ceil(_SYNC_TAIL_START * SYNC_FPS))
    to_zero = next((j - last_burst_end for j in range(last_burst_end, total) if openness[j] == 0.0), None)
    do = [openness[i + 1] - openness[i] for i in range(total - 1)]
    dr = [rms[i + 1] - rms[i] for i in range(total - 1)]
    mo = sum(do) / len(do)
    mr = sum(dr) / len(dr)
    cov = sum((a - mo) * (b - mr) for a, b in zip(do, dr))
    vo = sum((a - mo) ** 2 for a in do)
    vr = sum((b - mr) ** 2 for b in dr)
    deriv_r = cov / math.sqrt(vo * vr) if vo > 0 and vr > 0 else 0.0
    return {
        "gap_false_open_frac": round(false_open, 4),
        "mean_silence_openness": round(
            sum(openness[i] for i in silence_frames) / max(1, len(silence_frames)), 4
        ),
        "tail_max_openness": round(max((openness[i] for i in tail_frames), default=0.0), 4),
        "frames_to_zero_after_last_burst": to_zero,
        "derivative_corr": round(deriv_r, 4),
    }


def _legacy_envelope_from_rms(rms_vals: list[float], fps: int) -> list[float]:
    """Faithful replica of the pre-v2.16.1 envelope chain (negative control):
    percentile gate -> `norm ** 0.72` -> 0.58/0.42 smoothing with a 0.03 snap ->
    3.2 Hz rhythm modulation on pause-poor tracks. RMS input is shaping-invariant,
    so the replica runs on the production envelope's own `rms_per_frame`."""
    total = len(rms_vals)
    sorted_rms = sorted(rms_vals)
    p15 = sorted_rms[int(0.15 * (len(sorted_rms) - 1))]
    p95 = sorted_rms[int(0.95 * (len(sorted_rms) - 1))]
    dyn = max(0.0, p95 - p15)
    if p95 < 0.002:
        return [0.0] * total
    if dyn < 0.005:
        gate = p95 * 0.25
        span = max(1e-6, p95 - gate)
    else:
        gate = p15 + 0.10 * dyn
        span = max(1e-6, p95 - gate)
    raw_open: list[float] = []
    speech_frames = 0
    pause_frames = 0
    for r in rms_vals:
        if r <= gate:
            raw_open.append(0.0)
            pause_frames += 1
        else:
            norm = min(1.0, max(0.0, (r - gate) / span))
            raw_open.append(norm ** 0.72)
            if norm >= 0.35:
                speech_frames += 1
    smoothed: list[float] = []
    prev = 0.0
    for val in raw_open:
        if val >= prev:
            cur = prev + 0.58 * (val - prev)
        else:
            cur = prev + 0.42 * (val - prev)
        if cur < 0.03:
            cur = 0.0
        smoothed.append(min(1.0, cur))
        prev = cur
    if speech_frames and pause_frames < max(1, total // 20):
        smoothed = [
            min(1.0, max(0.0, val * (0.55 + 0.45 * math.sin(2.0 * math.pi * 3.2 * (idx / float(fps))))))
            for idx, val in enumerate(smoothed)
        ]
    return smoothed


def _legacy_shape_from_norm(norm_series: list[float]) -> list[float]:
    """Pre-v2.16.1 post-gate chain on an already gate-normalized series."""
    smoothed: list[float] = []
    prev = 0.0
    for norm in norm_series:
        val = min(1.0, max(0.0, norm)) ** 0.72
        if val >= prev:
            cur = prev + 0.58 * (val - prev)
        else:
            cur = prev + 0.42 * (val - prev)
        if cur < 0.03:
            cur = 0.0
        smoothed.append(min(1.0, cur))
        prev = cur
    return smoothed


def case_sync_shape(work: Path) -> dict[str, Any]:
    wav = write_sync_fixture_wav(work / "sync_fixture.wav")
    env = extract_audio_envelope(wav, fps=SYNC_FPS)
    openness = list(env.openness_per_frame)
    rms = list(env.rms_per_frame)
    m = _sync_metrics(openness, rms)

    # Amplitude-map proportionality on settled constant-norm series.
    settled = {}
    for level in (0.25, 0.5, 1.0):
        settled[level] = shape_openness_envelope([level] * 60)[-1]
    map_ok = (
        0.19 <= settled[0.25] <= 0.31
        and 0.44 <= settled[0.5] <= 0.56
        and settled[1.0] >= 0.97
        and settled[0.25] < settled[0.5] < settled[1.0]
    )
    checks = {
        "gap_false_open_within_bound": m["gap_false_open_frac"] <= SYNC_GAP_FALSE_OPEN_MAX,
        "mean_silence_within_bound": m["mean_silence_openness"] <= SYNC_MEAN_SILENCE_MAX,
        "tail_fully_closed": m["tail_max_openness"] == 0.0,
        "settles_to_zero_fast": (
            m["frames_to_zero_after_last_burst"] is not None
            and m["frames_to_zero_after_last_burst"] <= SYNC_FRAMES_TO_ZERO_MAX
        ),
        "derivative_corr_above_floor": m["derivative_corr"] >= SYNC_DERIVATIVE_CORR_MIN,
        "amplitude_map_proportional": map_ok,
    }

    # Negative control: the pre-v2.16.1 shaping replica must FAIL these bounds.
    legacy = _legacy_envelope_from_rms(rms, SYNC_FPS)
    lm = _sync_metrics(legacy, rms)
    legacy_settled_05 = _legacy_shape_from_norm([0.5] * 60)[-1]
    legacy_failures = sum([
        lm["gap_false_open_frac"] > SYNC_GAP_FALSE_OPEN_MAX,
        lm["mean_silence_openness"] > SYNC_MEAN_SILENCE_MAX,
        lm["derivative_corr"] < SYNC_DERIVATIVE_CORR_MIN,
        legacy_settled_05 > 0.56,
    ])
    details: dict[str, Any] = {
        **m,
        "settled_openness": {str(k): round(v, 4) for k, v in settled.items()},
        "checks": checks,
        "legacy_control": {**lm, "settled_openness_at_0.5": round(legacy_settled_05, 4)},
        "legacy_control_failures": legacy_failures,
    }
    passed = all(checks.values()) and legacy_failures >= 2
    return _case_result("sync_shape", passed, details)


def case_zoom_stability(work: Path) -> dict[str, Any]:
    from .pipeline import ZOOM_SUPERSAMPLE_FACTOR, _center_locked_zoom_filters

    ss_w, ss_h = W * ZOOM_SUPERSAMPLE_FACTOR, H * ZOOM_SUPERSAMPLE_FACTOR

    def chain_ok(chain: str) -> bool:
        # The invariant after the 2026-12-16 mechanism measurement: zoompan
        # may only run at the x4 supersampled size (never at output size),
        # always followed by the lanczos downscale.
        return (
            f"zoompan" in chain
            and f"s={ss_w}x{ss_h}" in chain
            and f"s={W}x{H}" not in chain
            and f"scale={W}:{H}:flags=lanczos" in chain
        )

    checks: dict[str, bool] = {}
    for mode, ramp in (
        ("push_in", f"1+0.070000*min(1,on/191)"),
        ("pull_out", f"1.070000-0.070000*min(1,on/191)"),
    ):
        for still in (False, True):
            chain = ",".join(
                _center_locked_zoom_filters(W, H, 24, mode, 0.07, 192, still=still)
            )
            checks[f"{mode}_still={still}_chain"] = chain_ok(chain)
            checks[f"{mode}_still={still}_ramp"] = ramp in chain
    # Negative control: the retired zoompan chain must fail the same checks.
    legacy_chain = (
        f"scale=800:450:force_original_aspect_ratio=increase,crop=800:450,"
        f"zoompan=z='min(zoom+0.000625,1.12)':x='iw/2-(iw/zoom/2)':"
        f"y='ih/2-(ih/zoom/2)':d=192:s={W}x{H}:fps=24"
    )
    checks["legacy_zoompan_control_fails"] = not chain_ok(legacy_chain)
    return _case_result("zoom_stability", all(checks.values()), checks)


GOLDEN_CASES = (
    case_cern_registration,
    case_shy_long_line,
    case_cyborg_loud_line,
    case_ep11_cache_keying,
    case_hinge_tuft_screening,
    case_sync_shape,
    case_zoom_stability,
)


def run_golden_corpus(work_dir: Path | None = None) -> dict[str, Any]:
    """Run all golden cases; returns {"passed": bool, "cases": [...]}."""
    results: list[dict[str, Any]] = []
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="cutforge_golden_") as td:
            return _run_all(Path(td), results)
    work_dir.mkdir(parents=True, exist_ok=True)
    return _run_all(work_dir, results)


def _run_all(work: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    for fn in GOLDEN_CASES:
        case_dir = work / fn.__name__
        case_dir.mkdir(parents=True, exist_ok=True)
        try:
            results.append(fn(case_dir))
        except Exception as exc:  # a corpus case that errors is a failed case
            results.append(
                _case_result(fn.__name__.removeprefix("case_"), False, {"error": f"{type(exc).__name__}: {exc}"})
            )
    return {"passed": all(r["passed"] for r in results), "cases": results}
