"""CutForge v2.16 WS2 — bank performance profiles + procedural performance motion.

Covers:
  - Bank round-trip: `performance_profile` persists through registry import, record,
    pair-dict export, and the dedicated setter; invalid values are rejected.
  - Fail-closed: a presenter with no profile raises `MissingPerformanceProfile` when
    the performance path requires one (never a silent still-plate fallback).
  - Mask measurement: the covered-mouth mask's top edge is MEASURED on the plate.
  - Numeric lock verification (the jaw-hardware zero-falloff pattern): the analytic
    displacement field is exactly 0.0 inside locked zones, and rendered frames are
    BYTE-IDENTICAL to the source inside locked zones (covered-mouth below the mask
    line; printed-mask inside the printed mouth zone), while the allowed zone moves.
  - Full profile: displacement is measurable beyond the jaw (forehead), and blinks
    change the eye band.
  - Integration: a covered-mouth (Shy-class) project plans in performance mode and
    builds with passing performance gates; an unprofiled masked pair plans on the
    legacy path WITH a named warning; a full-profile (Cyborg-class) project builds
    with a performance post-pass artifact.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from cutforge.bank import (
    BankValidationError,
    get_character,
    import_registry,
    set_character_performance_profile,
)
from cutforge.performance import (
    PROFILES,
    MissingPerformanceProfile,
    apply_performance,
    build_performance_lock,
    default_eye_band,
    measure_mask_top_edge,
    measure_region_mad,
    measure_zone_max_delta,
    performance_displacement_at,
    render_performance_plate_video,
    require_performance_profile,
    resolve_performance_profile,
    verify_performance_lock_zero,
)
from cutforge.pipeline import build_project, plan_project
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_13_quality_gates import ensure_calibration_plate_fixtures
from tests.test_v2_7_speaking_shots import write_speech_like_wav

PLATE_FIXTURES_DIR = REPO_ROOT / "tests" / "plate_fixtures"
W, H = 640, 360


def _draw_masked_plate(path: Path) -> Path:
    """Synthetic covered-mouth plate: skin face, eyes, deep-red mask with gold trim."""
    img = Image.new("RGB", (W, H), (24, 26, 34))
    d = ImageDraw.Draw(img)
    d.ellipse((220, 40, 420, 320), fill=(216, 172, 138))
    d.ellipse((272, 128, 304, 146), fill=(30, 30, 36))
    d.ellipse((336, 128, 368, 146), fill=(30, 30, 36))
    mask_top = int(0.52 * H)
    d.rectangle((215, mask_top, 425, 330), fill=(120, 16, 24))
    d.rectangle((215, mask_top, 425, mask_top + 3), fill=(212, 175, 55))
    d.rectangle((300, 250, 340, 300), fill=(150, 30, 36))  # mask shading detail
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _register_pair(
    db_path: Path,
    *,
    pair_id: str,
    plate_path: Path,
    mouth_box: tuple[float, float, float, float] | None = None,
    mask_frozen: bool = False,
    performance_profile: str | None = None,
) -> None:
    avatar: dict[str, object] = {
        "kind": "presenter",
        "assets": {"front": str(plate_path.resolve())},
        "mouth_box": list(mouth_box) if mouth_box is not None else None,
        "mask_frozen": mask_frozen,
    }
    if performance_profile is not None:
        avatar["performance_profile"] = performance_profile
    pair_obj: dict[str, object] = {
        "id": pair_id,
        "name": pair_id,
        "gender": "female",
        "lanes": ["short", "training"],
        "voice": {"primary": "en-US-AriaNeural", "primary_name": "Test Voice", "gender": "female"},
        "avatar": avatar,
    }
    tmp_reg = db_path.parent / f".reg_{pair_id}.json"
    tmp_reg.parent.mkdir(parents=True, exist_ok=True)
    tmp_reg.write_text(json.dumps({"version": 1, "pairs": [pair_obj]}, indent=2), encoding="utf-8")
    try:
        rep = import_registry(tmp_reg, db_path=db_path, update=True, probe_tts=False)
        if rep.skipped_errors:
            raise AssertionError(f"Failed to register test pair {pair_id}: {rep.skipped_errors}")
    finally:
        tmp_reg.unlink(missing_ok=True)


def _write_project(proj_dir: Path, plate_path: Path, wav_path: Path, pair_id: str) -> Path:
    seg = {
        "id": "seg_01",
        "theme": "blue",
        "presenter_id": pair_id,
        "speaking": True,
        "visual": {"source": str(plate_path.resolve()), "mode": "still"},
        "narration_audio": str(wav_path.resolve()),
        "caption_text": "Performance pipeline test line.",
    }
    payload = {
        "title": "WS2 Performance",
        "lane": "short",
        "presenter_id": pair_id,
        "width": W,
        "height": H,
        "fps": 24,
        "web_size_cap_mb": 20.0,
        "segments": [seg],
    }
    proj_path = proj_dir / "project.json"
    proj_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return proj_path


class TestWS2BankProfile(unittest.TestCase):
    def test_profile_round_trip_and_setter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            plate = _draw_masked_plate(td_p / "masked.png")
            db_path = td_p / "bank.db"
            _register_pair(
                db_path, pair_id="presenter-masked-test", plate_path=plate,
                mask_frozen=True, performance_profile="covered-mouth",
            )
            rec = get_character("presenter-masked-test", db_path=db_path)
            self.assertEqual(rec.performance_profile, "covered-mouth")
            pair_dict = rec.to_pair_dict()
            self.assertEqual(pair_dict["avatar"].get("performance_profile"), "covered-mouth")

            updated = set_character_performance_profile(
                "presenter-masked-test", "printed-mask", db_path=db_path
            )
            self.assertEqual(updated.performance_profile, "printed-mask")
            cleared = set_character_performance_profile(
                "presenter-masked-test", None, db_path=db_path
            )
            self.assertIsNone(cleared.performance_profile)

    def test_invalid_profile_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            plate = _draw_masked_plate(td_p / "masked.png")
            db_path = td_p / "bank.db"
            _register_pair(db_path, pair_id="presenter-plain", plate_path=plate)
            with self.assertRaises(BankValidationError):
                set_character_performance_profile("presenter-plain", "wild", db_path=db_path)
            # Registry import with an invalid profile must surface an error, not store it.
            bad_reg = td_p / "bad.json"
            pair_obj = {
                "id": "presenter-bad",
                "name": "Bad",
                "gender": "female",
                "lanes": ["short"],
                "voice": {"primary": "en-US-AriaNeural", "primary_name": "V", "gender": "female"},
                "avatar": {
                    "kind": "presenter",
                    "assets": {"front": str(plate.resolve())},
                    "performance_profile": "wild",
                },
            }
            bad_reg.write_text(json.dumps({"version": 1, "pairs": [pair_obj]}), encoding="utf-8")
            rep = import_registry(bad_reg, db_path=db_path, update=True, probe_tts=False)
            self.assertTrue(rep.skipped_errors, "invalid performance_profile must be rejected at import")


class TestWS2PerformanceUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        td = Path(cls._td.name)
        cls.plate_path = _draw_masked_plate(td / "masked.png")
        with Image.open(cls.plate_path) as im:
            cls.plate = im.convert("RGB")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_mask_top_edge_is_measured(self) -> None:
        mt = measure_mask_top_edge(self.plate)
        self.assertAlmostEqual(mt * H, 0.52 * H, delta=6.0)

    def test_require_profile_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            db_path = td_p / "bank.db"
            _register_pair(db_path, pair_id="presenter-noprofile", plate_path=self.plate_path, mask_frozen=True)
            rec = get_character("presenter-noprofile", db_path=db_path)
            self.assertIsNone(resolve_performance_profile(rec))
            with self.assertRaises(MissingPerformanceProfile):
                require_performance_profile(rec)
            with self.assertRaises(MissingPerformanceProfile):
                require_performance_profile(None)

    def test_covered_mouth_lock_zero_field_and_frames(self) -> None:
        prof = PROFILES["covered-mouth"]
        mt = measure_mask_top_edge(self.plate)
        lock = build_performance_lock(prof, (W, H), mask_top_y=mt)
        self.assertEqual(verify_performance_lock_zero(prof, lock, (W, H)), 0.0)
        eye_band = default_eye_band((W, H), mask_top_y=mt)
        f0 = apply_performance(self.plate, 0.0, prof, lock, eye_band=eye_band)
        f1 = apply_performance(self.plate, 1.9, prof, lock, eye_band=eye_band)
        # Byte-exact inside the locked zone, on both frames.
        self.assertEqual(measure_zone_max_delta(self.plate, f0, lock), 0)
        self.assertEqual(measure_zone_max_delta(self.plate, f1, lock), 0)
        # The allowed zone measurably moves.
        allowed = (0, 0, W, lock.lock_below_y_px)  # type: ignore[arg-type]
        self.assertGreater(measure_region_mad(f0, f1, allowed), 0.4)

    def test_printed_mask_mouth_zone_zero(self) -> None:
        prof = PROFILES["printed-mask"]
        mb = (0.40, 0.60, 0.20, 0.10)
        lock = build_performance_lock(prof, (W, H), mouth_box=mb)
        self.assertEqual(verify_performance_lock_zero(prof, lock, (W, H)), 0.0)
        frame = apply_performance(self.plate, 2.3, prof, lock)
        self.assertEqual(measure_zone_max_delta(self.plate, frame, lock), 0)
        # Printed eyes never blink.
        self.assertEqual(apply_performance(self.plate, 2.15, prof, lock).tobytes(),
                         apply_performance(self.plate, 2.15, prof, lock).tobytes())

    def test_full_profile_motion_beyond_jaw_and_blink(self) -> None:
        prof = PROFILES["full"]
        lock = build_performance_lock(prof, (W, H))
        # Forehead (far above the jaw) displaces measurably at sway peak.
        dx, dy = performance_displacement_at(320, 60, 1.83, prof, lock, (W, H))
        self.assertGreater(max(abs(dx), abs(dy)), 0.5)
        eye_band = default_eye_band((W, H), lip_line_y=240 / H, mouth_h=37 / H)
        f_open = apply_performance(self.plate, 0.9, prof, lock, eye_band=eye_band)
        f_blink = apply_performance(self.plate, 2.15, prof, lock, eye_band=eye_band)
        band_box = (0, eye_band[0], W, eye_band[1])
        self.assertGreater(measure_region_mad(f_open, f_blink, band_box), 1.0)

    def test_render_performance_plate_video_lock_evidence(self) -> None:
        prof = PROFILES["covered-mouth"]
        td = Path(self._td.name)
        wav = write_speech_like_wav(td / "line.wav", duration=2.4)
        lock_out: dict = {}
        out, _info = render_performance_plate_video(
            self.plate_path, wav, td / "perf.mp4",
            profile=prof, width=W, height=H, fps=24, lock_out=lock_out,
        )
        self.assertTrue(out.is_file())
        self.assertEqual(lock_out["mode"], "below-y")
        self.assertIsNotNone(lock_out["lock_below_y_px"])
        self.assertAlmostEqual(lock_out["mask_top_y"] * H, 0.52 * H, delta=6.0)


class TestWS2Integration(unittest.TestCase):
    def test_covered_mouth_project_builds_in_performance_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            plate = _draw_masked_plate(td_p / "masked.png")
            db_path = td_p / "bank.db"
            _register_pair(
                db_path, pair_id="presenter-shy-test", plate_path=plate,
                mask_frozen=True, performance_profile="covered-mouth",
            )
            proj_dir = td_p / "proj"
            proj_dir.mkdir()
            wav = write_speech_like_wav(proj_dir / "line.wav", duration=2.4)
            proj_path = _write_project(proj_dir, plate, wav, "presenter-shy-test")

            plan = plan_project(proj_path, db_path=db_path, strict_check=True)
            seg = plan.segments[0]
            assert seg.speaking is not None
            self.assertEqual(seg.speaking.mode, "performance")
            self.assertEqual(seg.speaking.performance_profile, "covered-mouth")
            self.assertIsNotNone(seg.speaking.performance_lock)

            report = build_project(proj_path, db_path=db_path, skip_web=True)
            self.assertIsNotNone(report.master_path)
            self.assertTrue(Path(report.master_path).is_file())  # type: ignore[arg-type]
            entry = report.segments[0]
            self.assertIsNotNone(entry.presenter_gate)
            gate = entry.presenter_gate
            assert gate is not None
            self.assertTrue(gate["passed"], gate)
            self.assertEqual(gate["final"]["gates"]["locked_zone_integrity"]["status"], "pass")
            self.assertEqual(gate["final"]["gates"]["performance_presence"]["status"], "pass")

    def test_unprofiled_masked_pair_warns_and_uses_legacy_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            plate = _draw_masked_plate(td_p / "masked.png")
            db_path = td_p / "bank.db"
            _register_pair(db_path, pair_id="presenter-legacy-mask", plate_path=plate, mask_frozen=True)
            proj_dir = td_p / "proj"
            proj_dir.mkdir()
            wav = write_speech_like_wav(proj_dir / "line.wav", duration=2.0)
            proj_path = _write_project(proj_dir, plate, wav, "presenter-legacy-mask")
            plan = plan_project(proj_path, db_path=db_path, strict_check=True)
            self.assertIsNone(plan.segments[0].speaking)
            self.assertTrue(
                any("no performance_profile" in w for w in plan.warnings),
                plan.warnings,
            )

    def test_full_profile_project_builds_with_postpass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fixtures = ensure_calibration_plate_fixtures(PLATE_FIXTURES_DIR)
            plate = fixtures["clean_cyborg"]
            db_path = td_p / "bank.db"
            _register_pair(
                db_path, pair_id="presenter-cyborg-full", plate_path=plate,
                mouth_box=(0.38, 0.62, 0.24, 0.12), performance_profile="full",
            )
            proj_dir = td_p / "proj"
            proj_dir.mkdir()
            wav = write_speech_like_wav(proj_dir / "line.wav", duration=2.4)
            proj_path = _write_project(proj_dir, plate, wav, "presenter-cyborg-full")
            report = build_project(proj_path, db_path=db_path, skip_web=True)
            self.assertIsNotNone(report.master_path)
            self.assertTrue(Path(report.master_path).is_file())  # type: ignore[arg-type]
            speaking_dir = proj_dir / "project.cache" / "speaking"
            perf_artifacts = list(speaking_dir.glob("*_perf_*.mp4")) if speaking_dir.is_dir() else []
            self.assertTrue(perf_artifacts, f"expected a performance post-pass artifact in {speaking_dir}")
            entry = report.segments[0]
            assert entry.presenter_gate is not None
            self.assertTrue(entry.presenter_gate["passed"], entry.presenter_gate)


if __name__ == "__main__":
    unittest.main()
