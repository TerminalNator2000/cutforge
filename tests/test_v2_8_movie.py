"""CutForge v2.8.0 Prompt-to-Movie acceptance tests (Tests 77-83)."""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from cutforge.bank import import_registry, set_character_mouth_box, set_character_voice
from cutforge.gen.models import ApprovalError
from cutforge.gen.movie import (
    MoviePlanError,
    cast_movie_character,
    compile_movie,
    normalize_tier,
    plan_movie,
    validate_movie_plan,
)
from cutforge.gen.workflow import approve_draft
from cutforge.media import probe_media, run_ffmpeg
from cutforge.movie_verify import check_cycle_offset_ssim, check_scene_boundary_ssim
from cutforge.pipeline import BuildError, build_project, check_project
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_0_acceptance import run_cli_env


SEED_BANK_PATH = REPO_ROOT / "bank" / "bank.example.json"
CYBORG_PREMISE = "make a movie about AI-driven cyborgs taking over the world"


def _write_speech_tts_script(tmp_dir: Path) -> str:
    """Create a deterministic offline mock TTS CLI producing speech-rhythm WAVs with clear pauses."""
    script = tmp_dir / "mock_movie_tts.py"
    script.write_text(
        """import math, struct, sys, wave

out_path = sys.argv[1]
voice = sys.argv[2] if len(sys.argv) > 2 else "default"
text = sys.stdin.read().strip()
words = max(3, len(text.split()))
dur = max(3.2, min(4.8, 2.2 + words * 0.08))
sr = 16000
n = int(round(dur * sr))
# Deterministic pitch per voice + clear alternating speech bursts and silence pauses
base_hz = 175.0 + (sum(ord(c) for c in voice) % 75)
frames = bytearray()
for i in range(n):
    t = i / float(sr)
    cycle = t % 1.05
    if 0.15 <= cycle <= 0.72:
        env = 0.55 + 0.45 * abs(math.sin(2.0 * math.pi * 4.2 * t))
        amp = 16500.0 * env
        val = int(amp * (0.65 * math.sin(2.0 * math.pi * base_hz * t) + 0.35 * math.sin(2.0 * math.pi * base_hz * 2.05 * t)))
        val = max(-32767, min(32767, val))
    else:
        val = 0
    frames.extend(struct.pack("<h", val))

with wave.open(out_path, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(frames)
""",
        encoding="utf-8",
    )
    py_exe = str(Path(sys.executable)).replace("\\", "/")
    sc_path = str(script).replace("\\", "/")
    return f'"{py_exe}" "{sc_path}" "{{out}}" "{{voice}}"'


def _seed_temp_bank(tmp_dir: Path, tts_cmd: str) -> Path:
    db_path = tmp_dir / "bank" / "bank.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    import_registry(SEED_BANK_PATH, db_path=db_path)
    # Confirm voice on btm-female-defender and configure mouth_box for on-camera speaking pairs (v2.7)
    set_character_voice(
        "btm-female-defender",
        voice_id="avocado_v2:defender_f1",
        voice_name="Defender Female",
        voice_gender="female",
        db_path=db_path,
        tts_cmd=tts_cmd,
    )
    set_character_mouth_box("presenter-cyborg-mark", (0.38, 0.56, 0.24, 0.14), db_path=db_path)
    set_character_mouth_box("btm-female-defender", (0.38, 0.56, 0.24, 0.14), db_path=db_path)
    return db_path


class TestV28PromptToMovie(unittest.TestCase):
    """Acceptance tests for CutForge v2.8.0 Prompt-to-Movie (Tests 77-83)."""

    def test_77_end_to_end_prompt_to_movie_mock_llm(self) -> None:
        """Test 77: End-to-end 2-scene cyborg mini-movie (Mock LLM -> Approve -> Compile -> Build -> Check)."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t77_") as td:
            root = Path(td)
            tts_cmd = _write_speech_tts_script(root)
            db_path = _seed_temp_bank(root, tts_cmd)

            # Stage 1 + Stage 2: Premise -> Movie Plan (Mock LLM, 480x270 for fast deterministic render)
            draft_dir = plan_movie(
                CYBORG_PREMISE,
                tier="trailer",
                aspect="480x270",
                provider="mock",
                out_dir=root / "movie_draft",
                db_path=db_path,
            )
            plan_data = json.loads((draft_dir / "movie-plan.json").read_text(encoding="utf-8"))
            self.assertEqual(len(plan_data["scenes"]), 2)
            self.assertTrue((draft_dir / "movie-plan.md").is_file())
            self.assertEqual(
                json.loads((draft_dir / "status.json").read_text(encoding="utf-8"))["state"],
                "draft",
            )

            # Characters matching canonical 14-pair seed bank should be cast cleanly
            chars_by_id = {c["id"]: c for c in plan_data["characters"]}
            self.assertEqual(chars_by_id["char_cyborg_mark"]["bank_pair_id"], "presenter-cyborg-mark")
            self.assertEqual(chars_by_id["char_defender"]["bank_pair_id"], "btm-female-defender")
            self.assertEqual(chars_by_id["char_narrator"]["bank_pair_id"], "btm-masked-host")

            # Human approval gate
            approve_draft(draft_dir, approved_by="test-director")

            # Stages 3-5: Compile to standard CutForge project.json
            cres = compile_movie(
                draft_dir,
                tts_cmd=tts_cmd,
                db_path=db_path,
                fps=15,
            )
            self.assertTrue(cres.project_path.is_file())
            self.assertEqual(len(cres.still_fallbacks), 0)
            self.assertIn("char_cyborg_mark", cres.character_references)
            self.assertIn("char_defender", cres.character_references)

            # Build full movie (master + web + SRT + build report)
            report = build_project(cres.project_path, db_path=db_path)
            self.assertIsNotNone(report.master_path)
            self.assertIsNotNone(report.web_path)
            self.assertIsNotNone(report.srt_path)
            self.assertTrue(Path(report.master_path).is_file())
            self.assertTrue(Path(report.web_path).is_file())
            self.assertTrue(Path(report.srt_path).is_file())
            self.assertGreater(report.caption_cue_count, 0)

            # Verify title card + story shots + credits exist
            seg_ids = [s.id for s in report.segments]
            self.assertEqual(seg_ids[0], "seg_00_title")
            self.assertEqual(seg_ids[-1], "seg_99_credits")
            self.assertEqual(len(seg_ids), 6)  # title + 4 shots + credits

            # Verify movie_report in build report
            self.assertIsNotNone(report.movie_report)
            mrep = report.movie_report
            assert mrep is not None
            self.assertEqual(mrep["still_fallback_count"], 0)
            self.assertEqual(mrep["actuals"]["scene_count"], 2)
            self.assertEqual(mrep["actuals"]["shot_count"], 4)
            self.assertEqual(mrep["actuals"]["speaking_shot_count"], 2)
            self.assertEqual(mrep["stages"]["audio"], "ok_loudnorm_-16_lufs")
            self.assertEqual(mrep["stages"]["verification"], "ok")

            # Verify master probes cleanly with both video & audio streams
            m_info = probe_media(Path(report.master_path))
            self.assertTrue(m_info.has_video)
            self.assertTrue(m_info.has_audio)
            self.assertGreater(m_info.duration or 0.0, 10.0)

            # Verify `cutforge check` passes with 0 errors (speaking shots + cycle-offset SSIM + captions + fallback honesty)
            chk = check_project(cres.project_path, db_path=db_path)
            self.assertTrue(chk.ok, f"Expected check OK, got errors: {[e.format() for e in chk.errors]}")

    def test_78_unbypassable_approval_gate(self) -> None:
        """Test 78: Movie Plan cannot compile while status is draft — zero bypass via API or CLI."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t78_") as td:
            root = Path(td)
            tts_cmd = _write_speech_tts_script(root)
            db_path = _seed_temp_bank(root, tts_cmd)

            draft_dir = plan_movie(
                CYBORG_PREMISE,
                tier="trailer",
                aspect="480x270",
                provider="mock",
                out_dir=root / "unapproved_draft",
                db_path=db_path,
            )

            # Direct Python call must raise ApprovalError
            with self.assertRaises(ApprovalError):
                compile_movie(draft_dir, tts_cmd=tts_cmd, db_path=db_path)

            # CLI `movie compile` must refuse non-zero
            p1 = run_cli_env(["movie", "compile", str(draft_dir), "--db", str(db_path)])
            self.assertNotEqual(p1.returncode, 0)
            self.assertIn("unapproved", p1.stderr.lower())

            # CLI `compile` (auto-routed) must also refuse non-zero
            p2 = run_cli_env(["compile", str(draft_dir), "--db", str(db_path)])
            self.assertNotEqual(p2.returncode, 0)
            self.assertIn("unapproved", p2.stderr.lower())

            # Approving via CLI `approve` transitions state -> approved and unblocks compile
            p_app = run_cli_env(["approve", str(draft_dir), "--by", "owner"])
            self.assertEqual(p_app.returncode, 0, f"approve failed: {p_app.stderr}")
            self.assertIn("APPROVED", p_app.stdout)

            cres = compile_movie(draft_dir, tts_cmd=tts_cmd, db_path=db_path, fps=15)
            self.assertTrue(cres.project_path.is_file())

    def test_79_uncast_character_gate_and_voice_only_casting(self) -> None:
        """Test 79: Unmatched characters stay UNCAST (never improvised); compile refuses until cast or voice-only."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t79_") as td:
            root = Path(td)
            tts_cmd = _write_speech_tts_script(root)
            db_path = _seed_temp_bank(root, tts_cmd)

            draft_dir = plan_movie(
                "Detective Marlowe tracks an uncast rogue satellite signal across midnight rooftops",
                tier="trailer",
                aspect="480x270",
                provider="mock",
                out_dir=root / "uncast_draft",
                db_path=db_path,
            )
            plan_data = json.loads((draft_dir / "movie-plan.json").read_text(encoding="utf-8"))
            marlowe = next(c for c in plan_data["characters"] if c["id"] == "char_marlowe")
            self.assertEqual(marlowe["casting_status"], "uncast")
            self.assertIsNone(marlowe["voice_id"])
            self.assertIsNone(marlowe["bank_pair_id"])

            # Approve plan — uncast gate must STILL block compilation!
            approve_draft(draft_dir, approved_by="director")
            with self.assertRaises(MoviePlanError) as ctx:
                compile_movie(draft_dir, tts_cmd=tts_cmd, db_path=db_path, fps=15)
            self.assertIn("UNCAST", str(ctx.exception))
            self.assertIn("char_marlowe", str(ctx.exception))

            # Approving as --voice-only WITHOUT a banked pair must refuse (never guess a voice ID)
            with self.assertRaises(MoviePlanError):
                cast_movie_character(draft_dir, "char_marlowe", voice_only=True, db_path=db_path)

            # Approve as voice_only with a real banked voice pair -> unblocks compile cleanly!
            updated = cast_movie_character(
                draft_dir,
                "char_marlowe",
                pair_id="btm-masked-host",
                voice_only=True,
                db_path=db_path,
            )
            self.assertEqual(updated["casting_status"], "voice_only")
            self.assertFalse(updated["on_screen"])

            cres = compile_movie(draft_dir, tts_cmd=tts_cmd, db_path=db_path, fps=15)
            proj_data = json.loads(cres.project_path.read_text(encoding="utf-8"))
            self.assertEqual(len(proj_data["movie"]["uncast_or_voice_only"]), 1)
            self.assertEqual(proj_data["movie"]["uncast_or_voice_only"][0]["character_id"], "char_marlowe")

    def test_80_estimate_honesty_and_tier_bounds(self) -> None:
        """Test 80: Reject one-shot feature tier, validate generation_estimate honesty, and verify report actuals."""
        # Reject one-shot feature-length render requests
        with self.assertRaises(MoviePlanError) as ctx:
            normalize_tier("feature")
        self.assertIn("act-by-act", str(ctx.exception).lower())

        for valid_t in ("trailer", "short", "short_film", "short-film", "episode"):
            self.assertIn(normalize_tier(valid_t), ("trailer", "short", "short_film", "episode"))

        with tempfile.TemporaryDirectory(prefix="cutforge_t80_") as td:
            root = Path(td)
            tts_cmd = _write_speech_tts_script(root)
            db_path = _seed_temp_bank(root, tts_cmd)
            draft_dir = plan_movie(
                CYBORG_PREMISE,
                tier="trailer",
                aspect="480x270",
                provider="mock",
                out_dir=root / "est_draft",
                db_path=db_path,
            )
            plan_path = draft_dir / "movie-plan.json"
            plan_data = json.loads(plan_path.read_text(encoding="utf-8"))

            # Verify estimate matches actual plan counts
            val_ok = validate_movie_plan(plan_data)
            self.assertTrue(val_ok.ok)
            est = plan_data["generation_estimate"]
            self.assertEqual(est["scene_count"], 2)
            self.assertEqual(est["shot_count"], 4)
            self.assertEqual(est["motion_shot_count"], 4)
            self.assertEqual(est["still_shot_count"], 0)
            self.assertEqual(est["speaking_shot_count"], 2)
            self.assertGreaterEqual(len(est["render_stages"]), 5)

            # Tampering with estimate must fail validation & block approval!
            tampered = json.loads(json.dumps(plan_data))
            tampered["generation_estimate"]["shot_count"] = 99
            val_bad = validate_movie_plan(tampered)
            self.assertFalse(val_bad.ok)
            self.assertTrue(any("shot_count" in e for e in val_bad.errors))

            # Hand-typed duration anywhere in Movie Plan must also be rejected
            dur_bad = json.loads(json.dumps(plan_data))
            dur_bad["scenes"][0]["shots"][0]["duration"] = 5.0
            val_dur = validate_movie_plan(dur_bad)
            self.assertFalse(val_dur.ok)
            self.assertTrue(any("duration" in e.lower() for e in val_dur.errors))

    def test_81_still_fallback_disclosure_and_undisclosed_failure(self) -> None:
        """Test 81: Disclosed still fallbacks pass and appear in report; hiding a fallback FAILS cutforge check."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t81_") as td:
            root = Path(td)
            tts_cmd = _write_speech_tts_script(root)
            db_path = _seed_temp_bank(root, tts_cmd)

            draft_dir = plan_movie(
                CYBORG_PREMISE,
                tier="trailer",
                aspect="480x270",
                provider="mock",
                out_dir=root / "fb_draft",
                db_path=db_path,
            )
            approve_draft(draft_dir, approved_by="director")

            # Simulate motion generation failure on shot sc_01_sh_01 -> explicit still-with-drift fallback
            cres = compile_movie(
                draft_dir,
                tts_cmd=tts_cmd,
                db_path=db_path,
                fps=15,
                fail_motion_shots=["sc_01_sh_01"],
            )
            self.assertEqual(len(cres.still_fallbacks), 1)
            self.assertEqual(cres.still_fallbacks[0]["shot_id"], "sc_01_sh_01")

            # Build succeeds and report discloses the fallback by scene/shot
            report = build_project(cres.project_path, skip_web=True, db_path=db_path)
            assert report.movie_report is not None
            self.assertEqual(report.movie_report["still_fallback_count"], 1)
            self.assertEqual(report.movie_report["still_fallbacks"][0]["scene_id"], "sc_01")
            self.assertEqual(report.movie_report["still_fallbacks"][0]["shot_id"], "sc_01_sh_01")

            # Honest project passes check
            chk_ok = check_project(cres.project_path, db_path=db_path)
            self.assertTrue(chk_ok.ok, f"Expected disclosed fallback check OK, got: {[e.format() for e in chk_ok.errors]}")

            # Now tamper with project.json to suppress the still fallback disclosure -> MUST FAIL HARD!
            proj_data = json.loads(cres.project_path.read_text(encoding="utf-8"))
            proj_data["movie"]["still_fallbacks"] = []
            proj_data["movie"]["still_fallback_count"] = 0
            for seg in proj_data["segments"]:
                if seg["id"] == "seg_sc_01_sh_01":
                    seg["still_fallback"] = False
            cres.project_path.write_text(json.dumps(proj_data, indent=2), encoding="utf-8")

            chk_fail = check_project(cres.project_path, db_path=db_path)
            self.assertFalse(chk_fail.ok, "Undisclosed still fallback must fail check_project!")
            err_txt = "\n".join(e.format() for e in chk_fail.errors).lower()
            self.assertIn("undisclosed still fallback", err_txt)
            self.assertIn("seg_sc_01_sh_01", err_txt)

    def test_82_mid_scene_kill_and_cache_reuse_resume(self) -> None:
        """Test 82: Stopping mid-movie and resuming reuses cached segments without re-rendering them."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t82_") as td:
            root = Path(td)
            tts_cmd = _write_speech_tts_script(root)
            db_path = _seed_temp_bank(root, tts_cmd)

            draft_dir = plan_movie(
                CYBORG_PREMISE,
                tier="trailer",
                aspect="480x270",
                provider="mock",
                out_dir=root / "resume_draft",
                db_path=db_path,
            )
            approve_draft(draft_dir, approved_by="director")
            cres = compile_movie(draft_dir, tts_cmd=tts_cmd, db_path=db_path, fps=15)

            # Simulate partial progress (killed after title + first shot of Scene 1)
            part_rep = build_project(
                cres.project_path,
                only_segment_ids=["seg_00_title", "seg_sc_01_sh_01"],
                skip_web=True,
                db_path=db_path,
            )
            self.assertEqual(part_rep.cache_misses, 2)
            self.assertEqual(part_rep.cache_hits, 0)
            self.assertIsNone(part_rep.master_path)

            # Resume full build: first 2 segments MUST be cache hits, remaining 4 render fresh
            full_rep = build_project(cres.project_path, skip_web=True, db_path=db_path)
            self.assertEqual(full_rep.cache_hits, 2)
            self.assertEqual(full_rep.cache_misses, 4)
            self.assertIsNotNone(full_rep.master_path)
            self.assertTrue(Path(full_rep.master_path).is_file())

            # Second full run: 100% cache hits!
            rerun_rep = build_project(cres.project_path, skip_web=True, db_path=db_path)
            self.assertEqual(rerun_rep.cache_hits, 6)
            self.assertEqual(rerun_rep.cache_misses, 0)

    def test_83_cycle_offset_ssim_loop_detection_and_scene_boundary(self) -> None:
        """Test 83: Genuine motion passes cycle-offset SSIM; loop-territory clip (>=0.88) FAILS check_project."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t83_") as td:
            root = Path(td)
            tts_cmd = _write_speech_tts_script(root)
            db_path = _seed_temp_bank(root, tts_cmd)

            draft_dir = plan_movie(
                CYBORG_PREMISE,
                tier="trailer",
                aspect="480x270",
                provider="mock",
                out_dir=root / "ssim_draft",
                db_path=db_path,
            )
            approve_draft(draft_dir, approved_by="director")
            cres = compile_movie(draft_dir, tts_cmd=tts_cmd, db_path=db_path, fps=15)

            sc1_mp4 = cres.out_dir / "assets" / "shots" / "sc_01_sh_01.mp4"
            sc2_mp4 = cres.out_dir / "assets" / "shots" / "sc_02_sh_01.mp4"

            # Genuine motion clip passes cycle-offset SSIM (< 0.88)
            ssim_ok = check_cycle_offset_ssim(sc1_mp4)
            self.assertTrue(ssim_ok.passed, f"Expected genuine motion clip SSIM < 0.88, got {ssim_ok}")
            self.assertLess(ssim_ok.max_ssim, 0.88)

            # Distinct scenes pass across-scene boundary SSIM check
            bound_ok = check_scene_boundary_ssim(sc1_mp4, sc2_mp4, from_scene="sc_01", to_scene="sc_02")
            self.assertTrue(bound_ok.passed, f"Expected scene boundary change, got {bound_ok}")

            # Replace sc_01_sh_01.mp4 with a deliberately frozen/looping video (SSIM ~ 1.00 >= 0.88)
            loop_mp4 = cres.out_dir / "assets" / "shots" / "sc_01_sh_01.mp4"
            run_ffmpeg(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=#1b2b44:s=480x270:r=15:d=5.0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    str(loop_mp4),
                ],
                description="synthesize frozen loop-territory clip for SSIM test",
            )

            ssim_fail = check_cycle_offset_ssim(loop_mp4)
            self.assertFalse(ssim_fail.passed)
            self.assertGreaterEqual(ssim_fail.max_ssim, 0.88)

            # `cutforge check` must FAIL HARD when a motion shot sits in loop territory (>= 0.88)
            chk_fail = check_project(cres.project_path, db_path=db_path)
            self.assertFalse(chk_fail.ok, "Loop-territory motion clip must fail check_project!")
            err_txt = "\n".join(e.format() for e in chk_fail.errors).lower()
            self.assertIn("cycle-offset ssim", err_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
