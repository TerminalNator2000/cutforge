"""CutForge regression test: project-level voice (v1.2 feature, restored in v2.2).

Guards the behaviour audited as missing in AUDIT-V2 Finding 1: a top-level
project "voice" is inherited by segments without an explicit voice, an
explicit segment voice overrides it, and `check` warns on mixed voices.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from cutforge.schema import get_project_paths

from tests.fixtures import generate_color_clip, generate_wav, write_mock_tts_script
from tests.test_acceptance import run_cli


class CutForgeProjectVoiceTests(unittest.TestCase):
    """Test 30: one project-level voice, inherited by every segment."""

    def _mock_tts_cmd(self, root: Path) -> str:
        mock_tts = write_mock_tts_script(root / "mock_tts.py")
        return f'"{sys.executable}" "{mock_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

    def _three_beat_project(self, root: Path, *, title: str, **extra: object) -> tuple[Path, dict]:
        proj: dict = {
            "title": title,
            "tts_cmd": self._mock_tts_cmd(root),
            "gap_seconds": 0.6,
            "loop_guard": {"enabled": False},
            "segments": [
                {
                    "id": "beat_one",
                    "narration_text": "First beat of the reel sets the hook and the pace for everything after it.",
                    "visual": {"source": "v1.mp4", "mode": "loop"},
                    "theme": "red",
                    "cards": [],
                },
                {
                    "id": "beat_two",
                    "narration_text": "Second beat keeps the same voice so the listener never notices a seam.",
                    "visual": {"source": "v2.mp4", "mode": "loop"},
                    "theme": "bluegreen",
                    "cards": [],
                },
                {
                    "id": "beat_three",
                    "narration_text": "Third beat lands the close in the very same voice it opened with.",
                    "visual": {"source": "v3.mp4", "mode": "loop"},
                    "theme": "amber",
                    "cards": [],
                },
            ],
        }
        proj.update(extra)
        p = root / f"{title.lower().replace(' ', '_')}.json"
        p.write_text(json.dumps(proj, indent=2), encoding="utf-8")
        return p, proj

    def test_30_project_level_voice(self) -> None:
        """Test 30: one project voice -> one voice in TTS calls, cache keys, report."""
        with tempfile.TemporaryDirectory(prefix="cutforge_voice_") as td:
            root = Path(td)
            generate_color_clip(root / "v1.mp4", duration_seconds=12.0, color="0x122030")
            generate_color_clip(root / "v2.mp4", duration_seconds=12.0, color="0x201830")
            generate_color_clip(root / "v3.mp4", duration_seconds=12.0, color="0x102828")
            generate_wav(root / "a1.wav", 8.0, freq_hz=220.0)

            tts_log = root / "tts_calls.log"
            tts_log.write_text("", encoding="utf-8")
            os.environ["CUTFORGE_MOCK_TTS_LOG"] = str(tts_log)
            try:
                p, proj = self._three_beat_project(
                    root,
                    title="Project Voice Reel",
                    voice={"name": "avocado_v2:chip", "speed": 112},
                )

                # check: OK, and no voice-mixing warning
                res_chk = run_cli(["check", str(p)])
                self.assertEqual(res_chk.returncode, 0, f"Check failed:\n{res_chk.stderr}")
                combined = res_chk.stdout + "\n" + res_chk.stderr
                self.assertNotIn("mix narration voices", combined)
                self.assertNotIn("mix narration sources", combined)

                # build: one voice across the whole report
                res = run_cli(["build", str(p), "--skip-web"])
                self.assertEqual(res.returncode, 0, f"Build failed:\n{res.stderr}")
                paths = get_project_paths(p, proj["title"])
                report = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
                self.assertEqual(report["project_voice"], "avocado_v2:chip@112")
                self.assertEqual(len(report["segments"]), 3)
                for entry in report["segments"]:
                    self.assertEqual(entry["voice"], "avocado_v2:chip@112")
                human = paths.report_txt_path.read_text(encoding="utf-8")
                self.assertIn("Project voice:   avocado_v2:chip@112", human)
                self.assertIn("voice=avocado_v2:chip@112", human)

                # TTS was invoked once per segment, every time with the project voice
                calls = [ln.strip() for ln in tts_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(calls), 3, f"Expected 3 TTS invocations, got: {calls}")
                for line in calls:
                    self.assertEqual(line, "avocado_v2:chip 112")

                # rebuild: full cache hit — cache keys are stable under one voice
                res2 = run_cli(["build", str(p), "--skip-web"])
                self.assertEqual(res2.returncode, 0, f"Rebuild failed:\n{res2.stderr}")
                report2 = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
                self.assertEqual(report2["cache_hits"], 3)
                self.assertEqual(report2["cache_misses"], 0)

                # --- a segment-level override warns (naming the segment) and shows in the report
                tts_log.write_text("", encoding="utf-8")
                proj_mixed = json.loads(json.dumps(proj))
                proj_mixed["title"] = "Project Voice With Override"
                proj_mixed["segments"][1]["voice"] = {"name": "avocado_v2:isabella", "speed": 100}
                p_mixed = root / "project_voice_with_override.json"
                p_mixed.write_text(json.dumps(proj_mixed, indent=2), encoding="utf-8")
                res_mchk = run_cli(["check", str(p_mixed)])
                self.assertEqual(res_mchk.returncode, 0, f"Override check failed:\n{res_mchk.stderr}")
                mcombined = res_mchk.stdout + "\n" + res_mchk.stderr
                self.assertIn("mix narration voices", mcombined.lower())
                self.assertIn("beat_two", mcombined)
                res_mb = run_cli(["build", str(p_mixed), "--skip-web"])
                self.assertEqual(res_mb.returncode, 0, f"Override build failed:\n{res_mb.stderr}")
                paths_m = get_project_paths(p_mixed, proj_mixed["title"])
                rep_m = json.loads(paths_m.report_json_path.read_text(encoding="utf-8"))
                self.assertEqual(rep_m["segments"][0]["voice"], "avocado_v2:chip@112")
                self.assertEqual(rep_m["segments"][1]["voice"], "avocado_v2:isabella@100")
                self.assertEqual(rep_m["segments"][2]["voice"], "avocado_v2:chip@112")
                mcalls = [ln.strip() for ln in tts_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(mcalls.count("avocado_v2:isabella 100"), 1)
                self.assertEqual(mcalls.count("avocado_v2:chip 112"), 2)

                # --- mixed narration sources warn (naming the segments)
                proj_src = {
                    "title": "Mixed Sources Reel",
                    "tts_cmd": self._mock_tts_cmd(root),
                    "gap_seconds": 0.6,
                    "loop_guard": {"enabled": False},
                    "segments": [
                        {
                            "id": "spoken",
                            "narration_text": "This segment is synthesized from text.",
                            "visual": {"source": "v1.mp4", "mode": "loop"},
                            "theme": "red",
                            "cards": [],
                        },
                        {
                            "id": "recorded",
                            "narration_audio": "a1.wav",
                            "caption_text": "This segment is pre-recorded audio with caption text.",
                            "visual": {"source": "v2.mp4", "mode": "loop"},
                            "theme": "blue",
                            "cards": [],
                        },
                    ],
                }
                p_src = root / "mixed_sources_reel.json"
                p_src.write_text(json.dumps(proj_src, indent=2), encoding="utf-8")
                res_schk = run_cli(["check", str(p_src)])
                self.assertEqual(res_schk.returncode, 0, f"Sources check failed:\n{res_schk.stderr}")
                scombined = res_schk.stdout + "\n" + res_schk.stderr
                self.assertIn("mix narration sources", scombined.lower())
                self.assertIn("spoken", scombined)
                self.assertIn("recorded", scombined)
            finally:
                os.environ.pop("CUTFORGE_MOCK_TTS_LOG", None)

    def test_30b_no_project_voice_unchanged(self) -> None:
        """Without a project voice, per-segment behaviour is unchanged (explicit or 'default')."""
        with tempfile.TemporaryDirectory(prefix="cutforge_voice_b_") as td:
            root = Path(td)
            generate_color_clip(root / "v1.mp4", duration_seconds=12.0, color="0x122030")
            generate_color_clip(root / "v2.mp4", duration_seconds=12.0, color="0x201830")

            # One explicit voice + one implicit default -> mixed-voice warning, report shows both
            proj = {
                "title": "No Project Voice Mixed",
                "tts_cmd": self._mock_tts_cmd(root),
                "gap_seconds": 0.6,
                "loop_guard": {"enabled": False},
                "segments": [
                    {
                        "id": "voiced",
                        "narration_text": "This segment names its voice explicitly.",
                        "voice": {"name": "avocado_v2:chip", "speed": 112},
                        "visual": {"source": "v1.mp4", "mode": "loop"},
                        "theme": "red",
                        "cards": [],
                    },
                    {
                        "id": "plain",
                        "narration_text": "This segment takes the historic default voice.",
                        "visual": {"source": "v2.mp4", "mode": "loop"},
                        "theme": "blue",
                        "cards": [],
                    },
                ],
            }
            p = root / "no_project_voice_mixed.json"
            p.write_text(json.dumps(proj, indent=2), encoding="utf-8")
            res_chk = run_cli(["check", str(p)])
            self.assertEqual(res_chk.returncode, 0, f"Check failed:\n{res_chk.stderr}")
            combined = res_chk.stdout + "\n" + res_chk.stderr
            self.assertIn("mix narration voices", combined.lower())
            self.assertIn("plain", combined)
            res = run_cli(["build", str(p), "--skip-web"])
            self.assertEqual(res.returncode, 0, f"Build failed:\n{res.stderr}")
            paths = get_project_paths(p, proj["title"])
            report = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertIsNone(report["project_voice"])
            self.assertEqual(report["segments"][0]["voice"], "avocado_v2:chip@112")
            self.assertEqual(report["segments"][1]["voice"], "default@100")

            # All-implicit project -> every segment default, no warning
            proj_all = json.loads(json.dumps(proj))
            proj_all["title"] = "No Project Voice All Default"
            del proj_all["segments"][0]["voice"]
            p_all = root / "no_project_voice_all_default.json"
            p_all.write_text(json.dumps(proj_all, indent=2), encoding="utf-8")
            res_achk = run_cli(["check", str(p_all)])
            self.assertEqual(res_achk.returncode, 0, f"Check failed:\n{res_achk.stderr}")
            acombined = res_achk.stdout + "\n" + res_achk.stderr
            self.assertNotIn("mix narration voices", acombined)
            res_a = run_cli(["build", str(p_all), "--skip-web"])
            self.assertEqual(res_a.returncode, 0, f"Build failed:\n{res_a.stderr}")
            paths_a = get_project_paths(p_all, proj_all["title"])
            report_a = json.loads(paths_a.report_json_path.read_text(encoding="utf-8"))
            for entry in report_a["segments"]:
                self.assertEqual(entry["voice"], "default@100")


if __name__ == "__main__":
    unittest.main(verbosity=2)
