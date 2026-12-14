"""CutForge v2.16 WS1 — measured geometry is the only geometry (enforcement).

Covers:
  - `resolve_speaking_registration`: a caller-supplied lip line that disagrees with the
    plate measurement beyond tolerance raises `RegistrationMismatch` carrying BOTH
    values (the CERN 2026-12-12 case: supplied ~8.5px below the real seam; the Shy Faux
    debut 2026-12-13 case: ~14.5px below). A supplied value inside tolerance resolves
    and the MEASURED geometry is what comes back.
  - A supplied mouth box that does not contain the measured seam raises as well.
  - `render_speaking_plate_video(supplied_lip_line_y=...)` refuses to render on a wrong
    registration and produces no output file; a correct one renders and records the
    supplied-vs-measured pair in `geometry_out`.
  - Project level: a segment asserting a wrong `speaking_lip_line_y` fails the build
    with the mismatch named; a correct assertion builds and the build report's speaking
    geometry carries the registration record.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from cutforge.pipeline import BuildError, build_project
from cutforge.speaking import (
    RegistrationMismatch,
    measure_plate_geometry,
    render_speaking_plate_video,
    resolve_speaking_registration,
)
from tests.test_v2_13_quality_gates import (
    _register_speaking_pair,
    ensure_calibration_plate_fixtures,
)
from tests.test_v2_7_speaking_shots import CALIBRATION_MOUTH_BOX, write_speech_like_wav
from tests.test_acceptance import REPO_ROOT

PLATE_FIXTURES_DIR = REPO_ROOT / "tests" / "plate_fixtures"


class TestWS1Registration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = ensure_calibration_plate_fixtures(PLATE_FIXTURES_DIR)
        cls.plate_path = cls.fixtures["clean_cyborg"]
        with Image.open(cls.plate_path) as im:
            cls.plate_im = im.convert("RGB")
        cls.W, cls.H = cls.plate_im.size
        cls.geom = measure_plate_geometry(cls.plate_im, CALIBRATION_MOUTH_BOX)
        cls.measured_rel = cls.geom.lip_line_y
        cls.measured_px = cls.geom.lip_line_y * cls.H

    def test_cern_style_supplied_line_raises_with_both_values(self) -> None:
        # CERN defect: build registered y=322 where the plate seam sat ~8.5px higher.
        supplied_rel = self.measured_rel + 8.5 / self.H
        with self.assertRaises(RegistrationMismatch) as ctx:
            resolve_speaking_registration(
                self.plate_im, CALIBRATION_MOUTH_BOX, supplied_lip_line_y=supplied_rel
            )
        exc = ctx.exception
        self.assertAlmostEqual(exc.measured_lip_line_y_px, self.measured_px, places=3)
        self.assertAlmostEqual(exc.supplied_lip_line_y_px, self.measured_px + 8.5, places=2)
        self.assertAlmostEqual(
            abs(exc.supplied_lip_line_y_px - exc.measured_lip_line_y_px), 8.5, places=2
        )
        d = exc.to_dict()
        self.assertEqual(d["error"], "RegistrationMismatch")
        self.assertEqual(d["plate_size"], [self.W, self.H])

    def test_debut_style_supplied_line_raises(self) -> None:
        # Shy Faux debut defect: build registered ~14.5px below the measured seam.
        supplied_rel = self.measured_rel + 14.5 / self.H
        with self.assertRaises(RegistrationMismatch):
            resolve_speaking_registration(
                self.plate_im, CALIBRATION_MOUTH_BOX, supplied_lip_line_y=supplied_rel
            )

    def test_supplied_line_within_tolerance_resolves_to_measured(self) -> None:
        supplied_rel = self.measured_rel + 1.5 / self.H  # inside the 2px tolerance
        res = resolve_speaking_registration(
            self.plate_im, CALIBRATION_MOUTH_BOX, supplied_lip_line_y=supplied_rel
        )
        # The MEASURED geometry is returned — never the supplied value.
        self.assertEqual(res.geometry.lip_line_y, self.geom.lip_line_y)
        self.assertAlmostEqual(res.measured_lip_line_y_px, self.measured_px, places=3)
        self.assertTrue(res.to_dict()["checked"])

    def test_no_supplied_value_is_unchecked_measurement(self) -> None:
        res = resolve_speaking_registration(self.plate_im, CALIBRATION_MOUTH_BOX)
        self.assertEqual(res.geometry.lip_line_y, self.geom.lip_line_y)
        self.assertFalse(res.to_dict()["checked"])

    def test_supplied_box_not_containing_seam_raises(self) -> None:
        # A mouth box placed well below the real mouth (e.g. on the chin) cannot contain
        # the measured seam — registration on a different feature.
        bad_box = (0.38, 0.80, 0.24, 0.10)
        with self.assertRaises(RegistrationMismatch):
            resolve_speaking_registration(
                self.plate_im, CALIBRATION_MOUTH_BOX, supplied_mouth_box=bad_box
            )

    def test_render_refuses_wrong_registration_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wav = write_speech_like_wav(td_path / "line.wav", duration=2.4)
            out_mp4 = td_path / "out.mp4"
            supplied_rel = self.measured_rel + 8.5 / self.H
            with self.assertRaises(RegistrationMismatch):
                render_speaking_plate_video(
                    self.plate_path,
                    wav,
                    CALIBRATION_MOUTH_BOX,
                    out_mp4,
                    width=self.W,
                    height=self.H,
                    fps=24,
                    supplied_lip_line_y=supplied_rel,
                )
            self.assertFalse(out_mp4.exists(), "no video may be produced on a refused registration")

    def test_render_with_correct_registration_records_both_values(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wav = write_speech_like_wav(td_path / "line.wav", duration=2.4)
            out_mp4 = td_path / "out.mp4"
            geom_out: dict = {}
            supplied_rel = self.measured_rel + 1.0 / self.H
            path, _info = render_speaking_plate_video(
                self.plate_path,
                wav,
                CALIBRATION_MOUTH_BOX,
                out_mp4,
                width=self.W,
                height=self.H,
                fps=24,
                supplied_lip_line_y=supplied_rel,
                geometry_out=geom_out,
            )
            self.assertTrue(path.is_file())
            reg = geom_out.get("registration")
            self.assertIsNotNone(reg)
            self.assertAlmostEqual(reg["measured_lip_line_y_px"], self.measured_px, delta=1.0)
            self.assertAlmostEqual(
                reg["supplied_lip_line_y_px"], self.measured_px + 1.0, delta=1.0
            )

    # ---- project level -------------------------------------------------

    def _write_project(self, proj_dir: Path, *, lip_line_y: float | None) -> Path:
        wav = write_speech_like_wav(proj_dir / "line.wav", duration=2.4)
        seg: dict[str, object] = {
            "id": "seg_01",
            "theme": "blue",
            "presenter_id": "presenter-cyborg-mark",
            "speaking": True,
            "visual": {"source": str(self.plate_path.resolve()), "mode": "still"},
            "narration_audio": str(wav.resolve()),
            "caption_text": "Registration enforcement test line.",
        }
        if lip_line_y is not None:
            seg["speaking_lip_line_y"] = lip_line_y
        payload = {
            "title": "WS1 Registration",
            "lane": "short",
            "presenter_id": "presenter-cyborg-mark",
            "width": 640,
            "height": 360,
            "fps": 24,
            "web_size_cap_mb": 20.0,
            "segments": [seg],
        }
        proj_path = proj_dir / "project.json"
        proj_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return proj_path

    def test_project_with_wrong_lip_line_fails_build(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "bank.db"
            _register_speaking_pair(
                db_path,
                pair_id="presenter-cyborg-mark",
                name="Cyborg Mark",
                plate_path=self.plate_path,
            )
            proj_dir = td_path / "proj_bad"
            proj_dir.mkdir()
            proj_path = self._write_project(
                proj_dir, lip_line_y=self.measured_rel + 8.5 / self.H
            )
            with self.assertRaises(BuildError) as ctx:
                build_project(proj_path, db_path=db_path, skip_web=True)
            self.assertIn("RegistrationMismatch", str(ctx.exception))

    def test_project_with_correct_lip_line_builds_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "bank.db"
            _register_speaking_pair(
                db_path,
                pair_id="presenter-cyborg-mark",
                name="Cyborg Mark",
                plate_path=self.plate_path,
            )
            proj_dir = td_path / "proj_good"
            proj_dir.mkdir()
            proj_path = self._write_project(
                proj_dir, lip_line_y=self.measured_rel + 1.0 / self.H
            )
            report = build_project(proj_path, db_path=db_path, skip_web=True)
            seg = report.segments[0]
            self.assertIsNotNone(seg.speaking_geometry)
            reg = (seg.speaking_geometry or {}).get("registration")
            self.assertIsNotNone(reg, "build report must carry the registration record")
            self.assertAlmostEqual(reg["measured_lip_line_y_px"], self.measured_px, delta=1.0)
            self.assertTrue(reg["checked"])


if __name__ == "__main__":
    unittest.main()
