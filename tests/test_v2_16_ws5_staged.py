"""CutForge v2.16 WS5 — staged, resumable builds.

Covers:
  - A completed build leaves a manifest with all six stages complete and the
    presenter segment recorded as gate-verified.
  - Simulated kill mid-gates + `resume=True`: the verified segment's gate result is
    carried over (its cached render file is untouched, gates not re-run) while the
    unverified segment is gated fresh; the build completes.
  - Fingerprint mismatch on resume discards the manifest (full rebuild, gates re-run).
  - A build that dies at the gates leaves a manifest naming the failed stage and
    segment (the Ep. 12 recovery question: "what is actually on disk?").
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cutforge.pipeline import SegmentGateFailure, build_project
from cutforge.staged_build import load_manifest, manifest_path
from tests.fixtures import generate_wav
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_13_quality_gates import (
    _register_speaking_pair,
    ensure_calibration_plate_fixtures,
)
from tests.test_v2_7_speaking_shots import write_speech_like_wav

PLATE_FIXTURES_DIR = REPO_ROOT / "tests" / "plate_fixtures"


def _write_two_segment_project(proj_dir: Path, plate_path: Path, wav_a: Path, wav_b: Path) -> Path:
    segs = []
    for seg_id, wav in (("seg_01", wav_a), ("seg_02", wav_b)):
        segs.append(
            {
                "id": seg_id,
                "theme": "blue",
                "presenter_id": "presenter-cyborg-mark",
                "speaking": True,
                "visual": {"source": str(plate_path.resolve()), "mode": "still"},
                "narration_audio": str(wav.resolve()),
                "caption_text": f"Staged build line for {seg_id}.",
            }
        )
    payload = {
        "title": "WS5 Staged",
        "lane": "short",
        "presenter_id": "presenter-cyborg-mark",
        "width": 640,
        "height": 360,
        "fps": 24,
        "web_size_cap_mb": 20.0,
        "segments": segs,
    }
    proj_path = proj_dir / "project.json"
    proj_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return proj_path


def _setup(td: Path):
    fixtures = ensure_calibration_plate_fixtures(PLATE_FIXTURES_DIR)
    plate = fixtures["clean_cyborg"]
    db_path = td / "bank.db"
    _register_speaking_pair(db_path, pair_id="presenter-cyborg-mark", name="Cyborg Mark", plate_path=plate)
    proj_dir = td / "proj"
    proj_dir.mkdir()
    wav_a = write_speech_like_wav(proj_dir / "line_a.wav", duration=2.4)
    wav_b = write_speech_like_wav(proj_dir / "line_b.wav", duration=2.4)
    proj_path = _write_two_segment_project(proj_dir, plate, wav_a, wav_b)
    return proj_path, db_path, proj_dir


class TestWS5StagedBuilds(unittest.TestCase):
    def test_completed_build_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj_path, db_path, proj_dir = _setup(Path(td))
            report = build_project(proj_path, db_path=db_path, skip_web=True)
            self.assertIsNotNone(report.master_path)
            m = load_manifest(manifest_path(proj_dir / "project.cache"))
            assert m is not None
            self.assertEqual(m["status"], "complete")
            for stage in ("scan", "script", "voices", "shots", "gates", "assembly"):
                self.assertEqual(m["stages"][stage], "complete", f"stage {stage}")
            self.assertEqual(set(m["verified_segments"]), {"seg_01", "seg_02"})
            self.assertEqual(set(m["rendered_segments"]), {"seg_01", "seg_02"})

    def test_resume_carries_verified_segment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj_path, db_path, proj_dir = _setup(Path(td))
            build_project(proj_path, db_path=db_path, skip_web=True)
            mpath = manifest_path(proj_dir / "project.cache")
            m = load_manifest(mpath)
            assert m is not None
            seg01_render = next((proj_dir / "project.cache" / "segments").glob("seg_01_*.mp4"))
            before = (seg01_render.stat().st_mtime_ns, seg01_render.stat().st_size)

            # Simulate a kill after seg_01 was verified but before seg_02 finished.
            m["status"] = "failed"
            m["failed_stage"] = "gates"
            m["failed_segment"] = "seg_02"
            m["error"] = "simulated kill"
            m["verified_segments"] = ["seg_01"]
            m["rendered_segments"] = ["seg_01"]
            m["stages"]["gates"] = "failed"
            m["stages"]["assembly"] = "pending"
            mpath.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

            report = build_project(proj_path, db_path=db_path, skip_web=True, resume=True)
            gates = {e.id: e.presenter_gate for e in report.segments}
            g1 = gates["seg_01"]
            g2 = gates["seg_02"]
            assert g1 is not None and g2 is not None
            self.assertTrue(g1.get("resumed"), g1)
            self.assertFalse(g2.get("resumed"), g2)
            self.assertEqual(len(g2["attempts"]), 1)
            after = (seg01_render.stat().st_mtime_ns, seg01_render.stat().st_size)
            self.assertEqual(before, after, "resumed segment's cached render must be untouched")
            m2 = load_manifest(mpath)
            assert m2 is not None
            self.assertEqual(m2["status"], "complete")

    def test_resume_fingerprint_mismatch_rebuilds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj_path, db_path, proj_dir = _setup(Path(td))
            build_project(proj_path, db_path=db_path, skip_web=True)
            mpath = manifest_path(proj_dir / "project.cache")
            m = load_manifest(mpath)
            assert m is not None
            good_fp = m["fingerprint"]
            m["fingerprint"] = "0" * 64
            mpath.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

            report = build_project(proj_path, db_path=db_path, skip_web=True, resume=True)
            for entry in report.segments:
                assert entry.presenter_gate is not None
                self.assertFalse(entry.presenter_gate.get("resumed"), entry.presenter_gate)
            m2 = load_manifest(mpath)
            assert m2 is not None
            self.assertEqual(m2["fingerprint"], good_fp)
            self.assertEqual(m2["status"], "complete")

    def test_failed_build_manifest_names_stage_and_segment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fixtures = ensure_calibration_plate_fixtures(PLATE_FIXTURES_DIR)
            plate = fixtures["clean_cyborg"]
            db_path = td_p / "bank.db"
            _register_speaking_pair(db_path, pair_id="presenter-cyborg-mark", name="Cyborg Mark", plate_path=plate)
            proj_dir = td_p / "proj"
            proj_dir.mkdir()
            silent = generate_wav(proj_dir / "silent.wav", 2.4, amplitude=0.0)
            good = write_speech_like_wav(proj_dir / "line_b.wav", duration=2.4)
            proj_path = _write_two_segment_project(proj_dir, plate, silent, good)
            with self.assertRaises(SegmentGateFailure):
                build_project(proj_path, db_path=db_path, skip_web=True)
            m = load_manifest(manifest_path(proj_dir / "project.cache"))
            assert m is not None
            self.assertEqual(m["status"], "failed")
            self.assertEqual(m["failed_stage"], "gates")
            self.assertEqual(m["failed_segment"], "seg_01")
            self.assertTrue(m["error"])


if __name__ == "__main__":
    unittest.main()
