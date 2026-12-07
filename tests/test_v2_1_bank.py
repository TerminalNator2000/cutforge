"""CutForge v2.1 Voice & Avatar Bank acceptance tests (tests 20-22)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from cutforge.bank import validate_registry_json
from tests.fixtures import generate_color_clip
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_0_acceptance import run_cli_env


def write_bank_stub_tts(path: Path) -> Path:
    """Write a deterministic stub TTS script that fails voices listed in CUTFORGE_STUB_FAIL_VOICES."""
    path.parent.mkdir(parents=True, exist_ok=True)
    script = """\
import argparse
import math
import os
import struct
import sys
import wave

p = argparse.ArgumentParser()
p.add_argument("--voice", default="default")
p.add_argument("--speed", type=int, default=100)
p.add_argument("--text-stdin", action="store_true")
p.add_argument("--output", required=True)
args = p.parse_args()

fail_set = {v.strip() for v in os.environ.get("CUTFORGE_STUB_FAIL_VOICES", "").split(",") if v.strip()}
if args.voice in fail_set:
    print(f"Stub TTS error: voice '{args.voice}' is unreachable/down.", file=sys.stderr)
    raise SystemExit(2)

text = sys.stdin.read().strip()
words = max(1, len(text.split()))
dur = max(2.5, (words * 0.40) * (100.0 / max(20, args.speed)))
sr = 16000
n = int(round(dur * sr))
period = 64
cycle = struct.pack(f"<{period}h", *[int(6000 * math.sin(2 * math.pi * i / period)) for i in range(period)])
full, rem = divmod(n, period)
with wave.open(args.output, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframesraw(cycle * full)
    if rem:
        wf.writeframesraw(cycle[:rem * 2])
"""
    path.write_text(script, encoding="utf-8")
    return path


class CutForgeV21BankAcceptanceTests(unittest.TestCase):
    """Acceptance tests 20-22 for the v2.1 Voice & Avatar Bank (backed by SQLite DB in v2.2)."""

    def test_20_bank_validation(self) -> None:
        """Acceptance Test 20: Seed registry validates; gender mismatch, missing asset, unapproved active fallback fail bank check."""
        seed_path = REPO_ROOT / "bank" / "bank.example.json"
        self.assertTrue(seed_path.is_file(), "Seed registry bank/bank.example.json missing")
        errs, _ = validate_registry_json(seed_path, require_assets=False)
        self.assertEqual(errs, [], f"Seed registry validation failed: {errs}")

        with tempfile.TemporaryDirectory(prefix="cutforge_t20_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip_ok = generate_color_clip(root / "bank" / "assets" / "ok.mp4", duration_seconds=3.0, color="0x112233")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            # 1. Gender-mismatched pair fails bank check --file with named error
            bad_gender = {
                "id": "bad-gender-pair",
                "name": "Bad Gender Pair",
                "lanes": ["training"],
                "gender": "female",
                "voice": {"primary": "avocado_v2:male_1", "primary_name": "Male", "gender": "male", "fallbacks": []},
                "avatar": {"kind": "presenter", "assets": {"front": str(clip_ok)}, "rules": []},
            }
            p_bg = root / "bad_gender.json"
            p_bg.write_text(json.dumps(bad_gender, indent=2), encoding="utf-8")
            r_bg = run_cli_env(["bank", "check", "--file", str(p_bg)])
            self.assertNotEqual(r_bg.returncode, 0)
            self.assertIn("gender mismatch", (r_bg.stdout + r_bg.stderr).lower())

            # 2. Missing asset fails bank check (both file check and DB check)
            missing_asset = {
                "id": "missing-asset-pair",
                "name": "Missing Asset Pair",
                "lanes": ["training"],
                "gender": "male",
                "voice": {"primary": "avocado_v2:m1", "primary_name": "M1", "gender": "male", "fallbacks": []},
                "avatar": {"kind": "presenter", "assets": {"front": "bank/assets/does_not_exist.mp4"}, "rules": []},
            }
            p_ma = root / "missing_asset.json"
            p_ma.write_text(json.dumps({"version": 1, "pairs": [missing_asset]}, indent=2), encoding="utf-8")
            r_ma_file = run_cli_env(["bank", "check", "--file", str(p_ma)])
            self.assertNotEqual(r_ma_file.returncode, 0)
            self.assertIn("not found", (r_ma_file.stdout + r_ma_file.stderr).lower())

            # Also import into DB and run `bank check` against DB -> fails with missing asset error
            r_imp = run_cli_env(["bank", "import", str(p_ma), "--db", str(db_path)])
            self.assertEqual(r_imp.returncode, 0, r_imp.stderr)
            r_ma_db = run_cli_env(["bank", "check", "--id", "missing-asset-pair", "--db", str(db_path), "--tts-cmd", tts_cmd])
            self.assertNotEqual(r_ma_db.returncode, 0)
            self.assertIn("not found", (r_ma_db.stdout + r_ma_db.stderr).lower())

            # 3. Fallback marked active without approval fails bank check with named error
            bad_fb = {
                "id": "bad-fb-pair",
                "name": "Bad Fallback Pair",
                "lanes": ["training"],
                "gender": "female",
                "voice": {
                    "primary": "avocado_v2:f1",
                    "primary_name": "F1",
                    "gender": "female",
                    "fallbacks": [
                        {
                            "voice": "avocado_v2:f_backup",
                            "scope": "all-lanes",
                            "approved_by": None,
                            "approved_on": None,
                            "active": True,
                        }
                    ],
                },
                "avatar": {"kind": "presenter", "assets": {"front": str(clip_ok)}, "rules": []},
            }
            p_fb = root / "bad_fb.json"
            p_fb.write_text(json.dumps(bad_fb, indent=2), encoding="utf-8")
            r_fb = run_cli_env(["bank", "check", "--file", str(p_fb)])
            self.assertNotEqual(r_fb.returncode, 0)
            self.assertIn("without human approval", (r_fb.stdout + r_fb.stderr).lower())

            # 4. Valid pair passes `bank add` + `bank check` and extracts verification frame
            good_pair = {
                "id": "good-presenter",
                "name": "Good Presenter",
                "lanes": ["training"],
                "gender": "female",
                "voice": {"primary": "avocado_v2:f_good", "primary_name": "F Good", "gender": "female", "fallbacks": []},
                "avatar": {"kind": "presenter", "assets": {"front": str(clip_ok)}, "rules": ["steady frame"]},
            }
            p_good = root / "good_pair.json"
            p_good.write_text(json.dumps(good_pair, indent=2), encoding="utf-8")
            r_add = run_cli_env(["bank", "add", str(p_good), "--db", str(db_path), "--tts-cmd", tts_cmd])
            self.assertEqual(r_add.returncode, 0, r_add.stderr)

            frames_dir = root / "bank" / "check-frames"
            r_chk = run_cli_env(
                ["bank", "check", "--id", "good-presenter", "--db", str(db_path), "--tts-cmd", tts_cmd, "--check-frames-dir", str(frames_dir)]
            )
            self.assertEqual(r_chk.returncode, 0, f"bank check failed:\n{r_chk.stdout}\n{r_chk.stderr}")
            self.assertTrue((frames_dir / "good-presenter" / "front.png").is_file())

    def test_21_fallback_discipline(self) -> None:
        """Acceptance Test 21: Primary voice down -> approved fallback proceeds & records; unapproved holds."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t21_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip = generate_color_clip(root / "bank" / "assets" / "host.mp4", duration_seconds=10.0, color="0x111a28")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            # Register two characters while all voices are healthy:
            # 1) approved_host: has an approved fallback
            # 2) unapproved_host: has ONLY an unapproved (inert) fallback
            approved_pair = {
                "id": "host-approved-fb",
                "name": "Host Approved FB",
                "lanes": ["training", "reel"],
                "gender": "male",
                "voice": {
                    "primary": "avocado_v2:primary_a",
                    "primary_name": "Primary A",
                    "gender": "male",
                    "accent": "American English",
                    "fallbacks": [
                        {
                            "voice": "avocado_v2:backup_a",
                            "voice_name": "Approved Backup A",
                            "scope": "all-lanes",
                            "approved_by": "Mark",
                            "approved_on": "2026-12-06",
                        }
                    ],
                },
                "avatar": {"kind": "presenter", "assets": {"front": str(clip)}, "rules": []},
            }
            unapproved_pair = {
                "id": "host-unapproved-fb",
                "name": "Host Unapproved FB",
                "lanes": ["training", "reel"],
                "gender": "male",
                "voice": {
                    "primary": "avocado_v2:primary_b",
                    "primary_name": "Primary B",
                    "gender": "male",
                    "accent": "American English",
                    "fallbacks": [
                        {
                            "voice": "avocado_v2:backup_b",
                            "voice_name": "Unapproved Backup B",
                            "scope": "all-lanes",
                            "approved_by": None,
                            "approved_on": None,
                            "note": "Pending Mark approval",
                        }
                    ],
                },
                "avatar": {"kind": "presenter", "assets": {"front": str(clip)}, "rules": []},
            }

            for fname, data in (("approved.json", approved_pair), ("unapproved.json", unapproved_pair)):
                p = root / fname
                p.write_text(json.dumps(data, indent=2), encoding="utf-8")
                r = run_cli_env(["bank", "add", str(p), "--db", str(db_path), "--tts-cmd", tts_cmd])
                self.assertEqual(r.returncode, 0, r.stderr)

            # Now take BOTH primary voices down!
            down_env = {"CUTFORGE_STUB_FAIL_VOICES": "avocado_v2:primary_a,avocado_v2:primary_b"}

            # Case A: Approved fallback -> bank check reports fallback active, generate proceeds & records it
            r_chk_ok = run_cli_env(
                ["bank", "check", "--id", "host-approved-fb", "--db", str(db_path), "--tts-cmd", tts_cmd],
                extra_env=down_env,
            )
            self.assertEqual(r_chk_ok.returncode, 0, r_chk_ok.stderr)
            self.assertIn("FALLBACK ACTIVE", r_chk_ok.stdout)
            self.assertIn("avocado_v2:backup_a", r_chk_ok.stdout)

            req_ok = {
                "template": "reel",
                "title": "Fallback Approved Reel",
                "prompt": "Verify approved fallback recording.",
                "presenter_id": "host-approved-fb",
                "canvas": {"width": 1080, "height": 1920},
            }
            req_ok_path = root / "req_ok.json"
            req_ok_path.write_text(json.dumps(req_ok, indent=2), encoding="utf-8")
            draft_ok = root / "draft_ok"
            r_gen_ok = run_cli_env(
                ["generate", str(req_ok_path), "--provider", "mock", "--out-dir", str(draft_ok), "--db", str(db_path), "--tts-cmd", tts_cmd],
                extra_env=down_env,
            )
            self.assertEqual(r_gen_ok.returncode, 0, f"Approved fallback generation failed:\n{r_gen_ok.stderr}")
            gen_rep = json.loads((draft_ok / "generation-report.json").read_text(encoding="utf-8"))
            self.assertEqual(gen_rep["bank"]["voice_used"], "avocado_v2:backup_a")
            self.assertEqual(gen_rep["bank"]["fallback_used"]["approved_by"], "Mark")

            # Case B: No approved fallback -> generation HOLDS, non-zero exit, writes NOTHING
            req_hold = {
                "template": "reel",
                "title": "Fallback Hold Reel",
                "prompt": "Must hold when no approved fallback exists.",
                "presenter_id": "host-unapproved-fb",
                "canvas": {"width": 1080, "height": 1920},
            }
            req_hold_path = root / "req_hold.json"
            req_hold_path.write_text(json.dumps(req_hold, indent=2), encoding="utf-8")
            draft_hold = root / "draft_hold"
            r_gen_hold = run_cli_env(
                ["generate", str(req_hold_path), "--provider", "mock", "--out-dir", str(draft_hold), "--db", str(db_path), "--tts-cmd", tts_cmd],
                extra_env=down_env,
            )
            self.assertNotEqual(r_gen_hold.returncode, 0)
            self.assertIn("PRODUCTION HOLD", r_gen_hold.stderr)
            self.assertFalse(draft_hold.exists(), "Held generation must write nothing")

    def test_22_pair_lock_and_db_only_lookup(self) -> None:
        """Acceptance Test 22: presenter_id + conflicting raw voice errors; presenter_id alone compiles with exact pair."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t22_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip = generate_color_clip(root / "bank" / "assets" / "presenter.mp4", duration_seconds=10.0, color="0x122230")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            # First verify DB-only rule: bank.json on disk without bank.db must fail loudly (never fallback to JSON)
            (root / "bank").mkdir(parents=True, exist_ok=True)
            (root / "bank" / "bank.json").write_text(
                (REPO_ROOT / "bank" / "bank.example.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            req_nodb = {
                "template": "reel",
                "title": "No DB Test",
                "prompt": "Must refuse JSON fallback.",
                "presenter_id": "btm-masked-host",
            }
            p_nodb = root / "nodb.json"
            p_nodb.write_text(json.dumps(req_nodb, indent=2), encoding="utf-8")
            r_nodb = run_cli_env(
                ["generate", str(p_nodb), "--provider", "mock", "--db", str(db_path), "--tts-cmd", tts_cmd]
            )
            self.assertNotEqual(r_nodb.returncode, 0)
            self.assertIn("import", r_nodb.stderr.lower())

            # Now register a character in DB
            pair = {
                "id": "locked-defender",
                "name": "Locked Defender",
                "lanes": ["reel", "short"],
                "gender": "female",
                "voice": {
                    "primary": "avocado_v2:female_locked_1",
                    "primary_name": "Clear Female",
                    "gender": "female",
                    "accent": "American English",
                    "fallbacks": [],
                },
                "avatar": {"kind": "female_defender", "assets": {"front": str(clip)}, "rules": ["steady"]},
            }
            p_pair = root / "locked.json"
            p_pair.write_text(json.dumps(pair, indent=2), encoding="utf-8")
            r_add = run_cli_env(["bank", "add", str(p_pair), "--db", str(db_path), "--tts-cmd", tts_cmd])
            self.assertEqual(r_add.returncode, 0, r_add.stderr)

            # 1. presenter_id + conflicting raw voice -> hard error
            req_conflict = {
                "template": "reel",
                "title": "Conflicting Raw Voice",
                "prompt": "Should fail pair lock.",
                "presenter_id": "locked-defender",
                "voice": {"name": "avocado_v2:some_other_voice", "gender": "female"},
            }
            p_conf = root / "conflict.json"
            p_conf.write_text(json.dumps(req_conflict, indent=2), encoding="utf-8")
            r_conf = run_cli_env(
                ["generate", str(p_conf), "--provider", "mock", "--db", str(db_path), "--tts-cmd", tts_cmd]
            )
            self.assertNotEqual(r_conf.returncode, 0)
            self.assertIn("pair lock", r_conf.stderr.lower())

            # 2. presenter_id alone -> generates, approves, and compiles with the pair's exact voice & asset
            req_clean = {
                "template": "reel",
                "title": "Locked Pair Reel",
                "prompt": "Pair lock clean compilation test.",
                "presenter_id": "locked-defender",
                "canvas": {"width": 1080, "height": 1920},
            }
            p_clean = root / "clean.json"
            p_clean.write_text(json.dumps(req_clean, indent=2), encoding="utf-8")
            draft_dir = root / "clean.draft"

            r_gen = run_cli_env(
                ["generate", str(p_clean), "--provider", "mock", "--out-dir", str(draft_dir), "--db", str(db_path), "--tts-cmd", tts_cmd]
            )
            self.assertEqual(r_gen.returncode, 0, r_gen.stderr)

            plan = json.loads((draft_dir / "script-plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["presenter_id"], "locked-defender")
            self.assertEqual(plan["voice"]["name"], "avocado_v2:female_locked_1")
            self.assertEqual(plan["voice"]["gender"], "female")

            r_app = run_cli_env(["approve", str(draft_dir), "--by", "tester"])
            self.assertEqual(r_app.returncode, 0, r_app.stderr)

            r_cmp = run_cli_env(["compile", str(draft_dir), "--db", str(db_path), "--tts-cmd", tts_cmd])
            self.assertEqual(r_cmp.returncode, 0, r_cmp.stderr)

            compiled = json.loads((draft_dir / "compiled" / "project.json").read_text(encoding="utf-8"))
            for seg in compiled["segments"]:
                self.assertEqual(seg["voice"]["name"], "avocado_v2:female_locked_1")
            cmp_rep = json.loads((draft_dir / "compiled" / "compile-report.json").read_text(encoding="utf-8"))
            self.assertEqual(cmp_rep["missing_asset_count"], 0)
            self.assertEqual(cmp_rep["bank"]["presenter_id"], "locked-defender")


if __name__ == "__main__":
    unittest.main(verbosity=2)
