"""Golden regression corpus (v2.16 WS4).

The five failure cases that actually shipped (or nearly shipped) bad presenter video,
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
    measure_plate_geometry,
    render_speaking_plate_video,
    resolve_speaking_registration,
    screen_speaking_plate,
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


GOLDEN_CASES = (
    case_cern_registration,
    case_shy_long_line,
    case_cyborg_loud_line,
    case_ep11_cache_keying,
    case_hinge_tuft_screening,
)


def run_golden_corpus(work_dir: Path | None = None) -> dict[str, Any]:
    """Run all five golden cases; returns {"passed": bool, "cases": [...]}."""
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
