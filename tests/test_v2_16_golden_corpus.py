"""CutForge v2.16 WS4 — golden regression corpus.

The corpus (cutforge/golden.py) encodes the real failure cases as deterministic
synthetic fixtures run through the REAL production measurements. These tests assert
the corpus passes end-to-end and that each case's internal negative control actually
bites (a case that cannot fail is not a test).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cutforge.golden import (
    case_cern_registration,
    case_cyborg_loud_line,
    case_ep11_cache_keying,
    case_hinge_tuft_screening,
    case_shy_long_line,
    run_golden_corpus,
)


class TestGoldenCorpus(unittest.TestCase):
    def test_corpus_all_cases_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = run_golden_corpus(Path(td) / "golden")
        self.assertTrue(report["passed"], report)
        names = {c["case"] for c in report["cases"]}
        self.assertEqual(
            names,
            {"cern_registration", "shy_long_line", "cyborg_loud_line", "ep11_cache_keying", "hinge_tuft_screening", "sync_shape", "zoom_stability"},
        )

    def test_cern_case_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = case_cern_registration(Path(td))
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["details"]["wrong_line_raised"])
        self.assertTrue(res["details"]["measured_line_resolves"])
        self.assertAlmostEqual(res["details"]["mismatch_delta_px"], 8.5, delta=0.6)

    def test_shy_case_lock_and_presence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = case_shy_long_line(Path(td))
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["details"]["presence"]["status"], "pass")
        self.assertEqual(res["details"]["integrity"]["status"], "pass")
        self.assertLessEqual(res["details"]["integrity"]["zone_mad"], 1.0)

    def test_cyborg_case_darkening_in_band(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = case_cyborg_loud_line(Path(td))
        self.assertTrue(res["passed"], res)
        self.assertLessEqual(res["details"]["band_lo_px"], res["details"]["argmax_y_px"])
        self.assertLessEqual(res["details"]["argmax_y_px"], res["details"]["band_hi_px"])

    def test_cache_case_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = case_ep11_cache_keying(Path(td))
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["details"]["zoom_change_misses"])
        self.assertTrue(res["details"]["duration_change_misses"])
        self.assertTrue(res["details"]["identical_hits"])

    def test_screening_case_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = case_hinge_tuft_screening(Path(td))
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["details"]["clean"]["passed"])
        self.assertFalse(res["details"]["tuft"]["passed"])
        self.assertFalse(res["details"]["hinge"]["passed"])


if __name__ == "__main__":
    unittest.main()
