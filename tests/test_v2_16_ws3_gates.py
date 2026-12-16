"""CutForge v2.16 WS3 — blocking segment gates with bounded auto-repair.

Covers:
  - `verify_darkening_profile`: a correct speaking render's speech-peak darkening DELTA
    (closed-mouth reference vs peak) peaks inside the measured seam band; the SAME render
    checked against a geometry whose lip line sits 25px lower FAILS (the Shy Faux debut
    failure mode — a gate is only worth anything if it can disagree with the build's
    assumed line); and a static dark hardware band below the mouth (the banked Cyborg
    plate's jaw hardware) does NOT move the delta argmax (v2.16.2 regression).
  - Face-motion SSIM gate: animated render passes; frozen (silent-narration) render fails.
  - Anchor drift: a static render measures ~0; a panning render is measured and would
    breach the 2px/4s budget.
  - The pipeline repair loop: a segment whose gate fails once is re-rendered with
    conservative parameters (painted cavity dropped) and passes; a segment that keeps
    failing stops the build with `SegmentGateFailure` after 1 + 2 attempts.
  - Integration: a good speaking project builds with a passing presenter_gate in the
    report; a silent-narration speaking project raises SegmentGateFailure and produces
    NO master (assembly never receives an unverified segment).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from PIL import Image

import cutforge.pipeline as pipeline
from cutforge.gates import check_face_motion_ssim, measure_anchor_drift, run_segment_gates
from cutforge.media import run_ffmpeg
from cutforge.pipeline import SegmentGateFailure, build_project, plan_project
from cutforge.speaking import (
    measure_plate_geometry,
    measured_geometry_from_dict,
    render_speaking_plate_video,
    verify_darkening_profile,
)
from tests.fixtures import generate_color_clip, generate_wav
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_13_quality_gates import (
    _register_speaking_pair,
    ensure_calibration_plate_fixtures,
)
from tests.test_v2_7_speaking_shots import CALIBRATION_MOUTH_BOX, write_speech_like_wav

PLATE_FIXTURES_DIR = REPO_ROOT / "tests" / "plate_fixtures"


class TestWS3GateUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = ensure_calibration_plate_fixtures(PLATE_FIXTURES_DIR)
        cls.plate_path = cls.fixtures["clean_cyborg"]
        cls._td = tempfile.TemporaryDirectory()
        td = Path(cls._td.name)
        cls.wav = write_speech_like_wav(td / "line.wav", duration=3.6)
        cls.render, _ = render_speaking_plate_video(
            cls.plate_path, cls.wav, CALIBRATION_MOUTH_BOX, td / "spk.mp4",
            width=640, height=360, fps=24,
        )
        with Image.open(cls.plate_path) as im:
            cls.geom = measure_plate_geometry(im.convert("RGB"), CALIBRATION_MOUTH_BOX)
        # Frozen render: silent narration -> jaw never moves.
        cls.silent_wav = generate_wav(td / "silent.wav", 2.4, amplitude=0.0)
        cls.frozen, _ = render_speaking_plate_video(
            cls.plate_path, cls.silent_wav, CALIBRATION_MOUTH_BOX, td / "frz.mp4",
            width=640, height=360, fps=24,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_darkening_profile_passes_on_measured_seam(self) -> None:
        res = verify_darkening_profile(self.render, self.wav, self.geom, duration=3.6)
        self.assertTrue(res.passed, res.reason)
        self.assertIsNotNone(res.argmax_y_px)
        self.assertLessEqual(res.band_lo_px, res.argmax_y_px)  # type: ignore[arg-type]
        self.assertLessEqual(res.argmax_y_px, res.band_hi_px)  # type: ignore[arg-type]

    def test_darkening_profile_fails_against_wrong_geometry(self) -> None:
        # The debut failure mode: gate geometry registered 25px below the real seam.
        wrong = replace(
            self.geom,
            lip_line_y=self.geom.lip_line_y + 25.0 / 360.0,
            lower_lip_y=self.geom.lower_lip_y + 25.0 / 360.0,
        )
        res = verify_darkening_profile(self.render, self.wav, wrong, duration=3.6)
        self.assertFalse(res.passed, "gate must fail when its seam band is off the real mouth")
        self.assertIsNotNone(res.argmax_y_px)
        self.assertLess(res.argmax_y_px, res.band_lo_px)  # type: ignore[arg-type]

    def test_darkening_profile_ignores_static_dark_hardware_below_mouth(self) -> None:
        # v2.16.2 regression (White House fence minis, 2026-12-15): the banked
        # Cyborg plate carries permanently dark jaw hardware BELOW the mouth.
        # An absolute-darkness profile argmaxes on that hardware (y=368px on
        # the 720p plate) and false-fails a CORRECT render; the gate profiles
        # the reference-vs-peak darkening DELTA, in which static features
        # cancel, and must still pass on the measured seam.
        td = Path(self._td.name)
        doctored = td / "spk_hardware.mp4"
        mb = self.geom.measured_mouth_box
        W, H = 640, 360
        x0 = int((mb[0] + mb[2] * 0.2) * W)
        x1 = int((mb[0] + mb[2] * 0.8) * W)
        y0 = int(self.geom.lower_lip_y * H) + 18
        y1 = min(H - 2, y0 + 44)
        run_ffmpeg(
            [
                "-i", str(self.render),
                "-vf", f"drawbox=x={x0}:y={y0}:w={x1 - x0}:h={y1 - y0}:color=black:t=fill",
                "-c:a", "copy", str(doctored),
            ],
            description="composite static dark hardware band below the mouth",
        )
        res = verify_darkening_profile(doctored, self.wav, self.geom, duration=3.6)
        self.assertTrue(res.passed, res.reason)
        self.assertIsNotNone(res.argmax_y_px)
        self.assertLess(res.argmax_y_px, y0)  # type: ignore[arg-type]

    def test_darkening_profile_roundtrip_geometry_dict(self) -> None:
        geom2 = measured_geometry_from_dict(self.geom.to_dict())
        self.assertEqual(geom2.lip_line_y, self.geom.lip_line_y)
        res = verify_darkening_profile(self.render, self.wav, geom2, duration=3.6)
        self.assertTrue(res.passed, res.reason)

    def test_face_ssim_gate_passes_animated_and_fails_frozen(self) -> None:
        good = check_face_motion_ssim(self.render, self.wav, CALIBRATION_MOUTH_BOX, duration=3.6)
        self.assertEqual(good["status"], "pass", good["reason"])
        bad = check_face_motion_ssim(self.frozen, self.silent_wav, CALIBRATION_MOUTH_BOX, duration=2.4)
        self.assertEqual(bad["status"], "fail", bad["reason"])

    def test_drift_zero_on_static_and_detected_on_pan(self) -> None:
        still = measure_anchor_drift(self.render, CALIBRATION_MOUTH_BOX, duration=3.6)
        self.assertLessEqual(still.shift_px, 1.0, still.reason)
        td = Path(self._td.name)
        wide = td / "wide.png"
        with Image.open(self.plate_path) as im:
            canvas = Image.new("RGB", (760, 360), (24, 34, 48))
            canvas.paste(im.convert("RGB"), (60, 0))
            canvas.save(wide)
        pan = td / "pan.mp4"
        run_ffmpeg(
            [
                "-loop", "1", "-i", str(wide),
                "-vf", "crop=w=640:h=360:x='60+1.5*t':y=0,format=yuv420p",
                "-t", "3.0", "-r", "24", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                str(pan),
            ],
            description="synthetic panning clip for drift gate calibration",
        )
        drift = measure_anchor_drift(pan, CALIBRATION_MOUTH_BOX, duration=3.0)
        # The crop window pans right, so frame content displaces left (negative dx);
        # what the gate budgets is the magnitude.
        self.assertGreaterEqual(abs(drift.shift_x_px), 2, drift.reason)
        self.assertGreater(drift.rate_px_per_4s, 2.0, drift.reason)

    def test_run_segment_gates_good_render_passes(self) -> None:
        report = run_segment_gates(
            segment_id="seg_01",
            render_path=self.render,
            audio_path=self.wav,
            canvas_mouth_box=CALIBRATION_MOUTH_BOX,
            geometry=self.geom,
            mode="plate",
            profile_name=None,
            duration=3.6,
        )
        self.assertTrue(report["passed"], report["reason"])
        for name in ("speaking_motion", "darkening_profile", "ssim_motion", "drift"):
            self.assertEqual(report["gates"][name]["status"], "pass", f"{name}: {report['gates'][name]}")

    def test_run_segment_gates_frozen_render_fails(self) -> None:
        report = run_segment_gates(
            segment_id="seg_01",
            render_path=self.frozen,
            audio_path=self.silent_wav,
            canvas_mouth_box=CALIBRATION_MOUTH_BOX,
            geometry=self.geom,
            mode="plate",
            profile_name=None,
            duration=2.4,
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["gates"]["speaking_motion"]["status"], "fail")


def _write_project(proj_dir: Path, plate_path: Path, wav_path: Path) -> Path:
    seg = {
        "id": "seg_01",
        "theme": "blue",
        "presenter_id": "presenter-cyborg-mark",
        "speaking": True,
        "visual": {"source": str(plate_path.resolve()), "mode": "still"},
        "narration_audio": str(wav_path.resolve()),
        "caption_text": "Gate integration test line.",
    }
    payload = {
        "title": "WS3 Gates",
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


class TestWS3RepairLoop(unittest.TestCase):
    """The bounded repair loop, driven with a stub gate + stub renderer over a real plan."""

    def _plan(self, td: Path):
        fixtures = ensure_calibration_plate_fixtures(PLATE_FIXTURES_DIR)
        plate = fixtures["clean_cyborg"]
        db_path = td / "bank.db"
        _register_speaking_pair(db_path, pair_id="presenter-cyborg-mark", name="Cyborg Mark", plate_path=plate)
        proj_dir = td / "proj"
        proj_dir.mkdir()
        wav = write_speech_like_wav(proj_dir / "line.wav", duration=2.4)
        proj_path = _write_project(proj_dir, plate, wav)
        plan = plan_project(proj_path, db_path=db_path, strict_check=True)
        return plan, plan.segments[0]

    def test_repair_rerenders_with_conservative_params_and_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            plan, seg = self._plan(Path(td))
            render_calls: list[object] = []

            def fake_render(plan_, seg_, *, fonts=None):
                render_calls.append(seg_.speaking)
                generate_color_clip(seg_.cached_render_path, duration_seconds=1.0, width=640, height=360, fps=24)
                return seg_.cached_render_path, False

            outcomes = iter([False, True])

            def fake_gates(**kwargs):
                ok = next(outcomes)
                return {
                    "segment_id": kwargs["segment_id"],
                    "mode": kwargs["mode"],
                    "profile": kwargs["profile_name"],
                    "passed": ok,
                    "gates": {},
                    "reason": "stub pass" if ok else "stub fail",
                }

            with mock.patch.object(pipeline, "render_segment", side_effect=fake_render), mock.patch.object(
                pipeline, "run_segment_gates", side_effect=fake_gates
            ):
                final_seg, report, _hit = pipeline._render_with_gates(plan, seg, fonts=None)
            self.assertTrue(report["passed"])
            self.assertTrue(report["repaired"])
            self.assertEqual(len(report["attempts"]), 2)
            self.assertEqual(len(render_calls), 2)
            # The repair attempt must render warp-only (painted cavity dropped).
            self.assertIs(render_calls[1].painted_cavity, False)  # type: ignore[attr-defined]

    def test_persistent_failure_raises_segment_gate_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            plan, seg = self._plan(Path(td))

            def fake_render(plan_, seg_, *, fonts=None):
                generate_color_clip(seg_.cached_render_path, duration_seconds=1.0, width=640, height=360, fps=24)
                return seg_.cached_render_path, False

            def fake_gates(**kwargs):
                return {
                    "segment_id": kwargs["segment_id"],
                    "mode": kwargs["mode"],
                    "profile": kwargs["profile_name"],
                    "passed": False,
                    "gates": {},
                    "reason": "stub always fails",
                }

            with mock.patch.object(pipeline, "render_segment", side_effect=fake_render), mock.patch.object(
                pipeline, "run_segment_gates", side_effect=fake_gates
            ):
                with self.assertRaises(SegmentGateFailure) as ctx:
                    pipeline._render_with_gates(plan, seg, fonts=None)
            self.assertEqual(len(ctx.exception.attempts), 3)  # 1 initial + 2 repairs


class TestWS3Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = ensure_calibration_plate_fixtures(PLATE_FIXTURES_DIR)
        cls.plate_path = cls.fixtures["clean_cyborg"]

    def test_good_project_builds_with_passing_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "bank.db"
            _register_speaking_pair(db_path, pair_id="presenter-cyborg-mark", name="Cyborg Mark", plate_path=self.plate_path)
            proj_dir = td_path / "proj"
            proj_dir.mkdir()
            wav = write_speech_like_wav(proj_dir / "line.wav", duration=3.6)
            proj_path = _write_project(proj_dir, self.plate_path, wav)
            report = build_project(proj_path, db_path=db_path, skip_web=True)
            gate = report.segments[0].presenter_gate
            self.assertIsNotNone(gate, "presenter segment must carry a gate report")
            self.assertTrue(gate["passed"], gate["final"]["reason"])  # type: ignore[index]
            self.assertEqual(len(gate["attempts"]), 1)  # type: ignore[arg-type]

    def test_silent_project_stops_before_assembly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "bank.db"
            _register_speaking_pair(db_path, pair_id="presenter-cyborg-mark", name="Cyborg Mark", plate_path=self.plate_path)
            proj_dir = td_path / "proj"
            proj_dir.mkdir()
            wav = generate_wav(proj_dir / "silent.wav", 2.4, amplitude=0.0)
            proj_path = _write_project(proj_dir, self.plate_path, wav)
            with self.assertRaises(SegmentGateFailure):
                build_project(proj_path, db_path=db_path, skip_web=True)
            masters = list(proj_dir.glob("*.master.mp4"))
            self.assertEqual(masters, [], "assembly must never run for an unverified segment")


if __name__ == "__main__":
    unittest.main()
