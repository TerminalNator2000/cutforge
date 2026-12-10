"""CutForge v2.2 SQLite Character Registry acceptance tests (tests 23-29)."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from cutforge.bank import get_character, list_characters
from tests.fixtures import generate_color_clip
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_0_acceptance import run_cli_env
from tests.test_v2_1_bank import write_bank_stub_tts


def _count_rows(db_path: Path, table: str, char_id: str | None = None) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        if char_id is None:
            return int(conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0])
        col = "id" if table == "characters" else "character_id"
        return int(conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} = ?;", (char_id,)).fetchone()[0])
    finally:
        conn.close()


class CutForgeV22RegistryAcceptanceTests(unittest.TestCase):
    """Acceptance tests 23-29 for the SQLite Character Registry module."""

    def test_23_add_persist_restart_selectable(self) -> None:
        """Acceptance Test 23: add-character -> fresh process list -> generate/compile with exact voice & presenter."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t23_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip = generate_color_clip(root / "bank" / "assets" / "alex_front.mp4", duration_seconds=8.0, color="0x122230")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            # Register via CLI flags in process 1
            r_add = run_cli_env(
                [
                    "bank",
                    "add-character",
                    "--id",
                    "presenter-alex",
                    "--name",
                    "Alex Rivera",
                    "--gender",
                    "female",
                    "--avatar-kind",
                    "presenter",
                    "--lanes",
                    "training,reel",
                    "--voice",
                    "avocado_v2:alex_f1",
                    "--voice-name",
                    "Alex Studio",
                    "--voice-gender",
                    "female",
                    "--accent",
                    "slight British",
                    "--asset",
                    f"front={clip}",
                    "--rule",
                    "neutral studio framing",
                    "--db",
                    str(db_path),
                    "--tts-cmd",
                    tts_cmd,
                ]
            )
            self.assertEqual(r_add.returncode, 0, f"add-character failed:\n{r_add.stderr}")
            self.assertIn("en-gb-slight", r_add.stdout)

            # Fresh subprocess: `bank list` sees persisted record
            r_list = run_cli_env(["bank", "list", "--db", str(db_path)])
            self.assertEqual(r_list.returncode, 0, r_list.stderr)
            self.assertIn("presenter-alex", r_list.stdout)
            self.assertIn("Alex Rivera", r_list.stdout)

            # Generate -> approve -> compile naming presenter_id
            req = {
                "template": "reel",
                "title": "Alex Persisted Reel",
                "prompt": "Verify persisted DB character compiles cleanly.",
                "presenter_id": "presenter-alex",
                "canvas": {"width": 1080, "height": 1920},
            }
            req_path = root / "alex_req.json"
            req_path.write_text(json.dumps(req, indent=2), encoding="utf-8")
            draft_dir = root / "alex.draft"

            r_gen = run_cli_env(
                ["generate", str(req_path), "--provider", "mock", "--out-dir", str(draft_dir), "--db", str(db_path), "--tts-cmd", tts_cmd]
            )
            self.assertEqual(r_gen.returncode, 0, r_gen.stderr)
            r_app = run_cli_env(["approve", str(draft_dir), "--by", "tester"])
            self.assertEqual(r_app.returncode, 0, r_app.stderr)
            r_cmp = run_cli_env(["compile", str(draft_dir), "--db", str(db_path), "--tts-cmd", tts_cmd])
            self.assertEqual(r_cmp.returncode, 0, r_cmp.stderr)

            proj = json.loads((draft_dir / "compiled" / "project.json").read_text(encoding="utf-8"))
            self.assertTrue(proj["segments"])
            for seg in proj["segments"]:
                self.assertEqual(seg["voice"]["name"], "avocado_v2:alex_f1")

    def test_24_invalid_voice_rejected_cleanly(self) -> None:
        """Acceptance Test 24: Unreachable voice fails add-character with named error and ZERO DB trace."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t24_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip = generate_color_clip(root / "bank" / "assets" / "v.mp4", duration_seconds=4.0, color="0x112233")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            r_bad = run_cli_env(
                [
                    "bank",
                    "add-character",
                    "--id",
                    "ghost-voice-char",
                    "--name",
                    "Ghost Voice",
                    "--gender",
                    "male",
                    "--avatar-kind",
                    "presenter",
                    "--lanes",
                    "training",
                    "--voice",
                    "avocado_v2:broken_voice",
                    "--voice-gender",
                    "male",
                    "--asset",
                    f"front={clip}",
                    "--rule",
                    "rule one",
                    "--db",
                    str(db_path),
                    "--tts-cmd",
                    tts_cmd,
                ],
                extra_env={"CUTFORGE_STUB_FAIL_VOICES": "avocado_v2:broken_voice"},
            )
            self.assertNotEqual(r_bad.returncode, 0)
            self.assertIn("broken_voice", r_bad.stderr)
            self.assertIn("reachability", r_bad.stderr.lower())

            # Verify zero trace across ALL tables
            for tbl in ("characters", "character_assets", "character_lanes", "character_rules", "character_fallbacks"):
                self.assertEqual(_count_rows(db_path, tbl, "ghost-voice-char"), 0, f"Leaked row in {tbl}")

    def test_25_gender_mismatch_and_cross_record_conflict_rejected(self) -> None:
        """Acceptance Test 25: Character/voice gender mismatch AND cross-record voice-gender conflict rejected."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t25_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip = generate_color_clip(root / "bank" / "assets" / "c.mp4", duration_seconds=4.0, color="0x112233")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            # 1. Female character + male voice_gender -> rejected, nothing written
            r1 = run_cli_env(
                [
                    "bank",
                    "add-character",
                    "--id",
                    "mismatch-char",
                    "--name",
                    "Mismatch Char",
                    "--gender",
                    "female",
                    "--avatar-kind",
                    "presenter",
                    "--lanes",
                    "training",
                    "--voice",
                    "avocado_v2:male_only",
                    "--voice-gender",
                    "male",
                    "--asset",
                    f"front={clip}",
                    "--db",
                    str(db_path),
                    "--tts-cmd",
                    tts_cmd,
                ]
            )
            self.assertNotEqual(r1.returncode, 0)
            self.assertIn("gender mismatch", r1.stderr.lower())
            self.assertEqual(_count_rows(db_path, "characters", "mismatch-char"), 0)

            # 2. Register valid male character with shared_voice
            r2 = run_cli_env(
                [
                    "bank",
                    "add-character",
                    "--id",
                    "valid-male",
                    "--name",
                    "Valid Male",
                    "--gender",
                    "male",
                    "--avatar-kind",
                    "presenter",
                    "--lanes",
                    "training",
                    "--voice",
                    "avocado_v2:shared_voice",
                    "--voice-gender",
                    "male",
                    "--asset",
                    f"front={clip}",
                    "--db",
                    str(db_path),
                    "--tts-cmd",
                    tts_cmd,
                ]
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)

            # 3. Attempt to register a female character using the SAME voice_id as female -> rejected!
            r3 = run_cli_env(
                [
                    "bank",
                    "add-character",
                    "--id",
                    "conflict-female",
                    "--name",
                    "Conflict Female",
                    "--gender",
                    "female",
                    "--avatar-kind",
                    "presenter",
                    "--lanes",
                    "training",
                    "--voice",
                    "avocado_v2:shared_voice",
                    "--voice-gender",
                    "female",
                    "--asset",
                    f"front={clip}",
                    "--db",
                    str(db_path),
                    "--tts-cmd",
                    tts_cmd,
                ]
            )
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("voice gender conflict", r3.stderr.lower())
            self.assertEqual(_count_rows(db_path, "characters", "conflict-female"), 0)

    def test_26_duplicates_rejected_original_untouched(self) -> None:
        """Acceptance Test 26: Duplicate id and case-insensitive duplicate name rejected; original untouched."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t26_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip = generate_color_clip(root / "bank" / "assets" / "d.mp4", duration_seconds=4.0, color="0x112233")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            base_args = [
                "bank",
                "add-character",
                "--id",
                "presenter-sam",
                "--name",
                "Sam Taylor",
                "--gender",
                "male",
                "--avatar-kind",
                "presenter",
                "--lanes",
                "training",
                "--voice",
                "avocado_v2:sam_1",
                "--voice-name",
                "Original Sam",
                "--voice-gender",
                "male",
                "--asset",
                f"front={clip}",
                "--db",
                str(db_path),
                "--tts-cmd",
                tts_cmd,
            ]
            self.assertEqual(run_cli_env(base_args).returncode, 0)
            orig = get_character("presenter-sam", db_path=db_path)

            # 1. Duplicate id
            dup_id_args = [a if a != "Sam Taylor" else "Different Name" for a in base_args]
            r_id = run_cli_env(dup_id_args)
            self.assertNotEqual(r_id.returncode, 0)
            self.assertIn("duplicate character id", r_id.stderr.lower())

            # 2. Duplicate display name (different case, different id)
            dup_name_args = [
                "presenter-sam-2" if a == "presenter-sam" else ("sAm tAyLoR" if a == "Sam Taylor" else a)
                for a in base_args
            ]
            r_nm = run_cli_env(dup_name_args)
            self.assertNotEqual(r_nm.returncode, 0)
            self.assertIn("duplicate display name", r_nm.stderr.lower())

            # Original untouched
            after = get_character("presenter-sam", db_path=db_path)
            self.assertEqual(orig, after)
            self.assertEqual(_count_rows(db_path, "characters"), 1)

    def test_27_retire_lifecycle(self) -> None:
        """Acceptance Test 27: Retired character hidden from list (shown in --all), shown by show, refused by generate, in export."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t27_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip = generate_color_clip(root / "bank" / "assets" / "r.mp4", duration_seconds=6.0, color="0x112233")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            r_add = run_cli_env(
                [
                    "bank",
                    "add-character",
                    "--id",
                    "presenter-retire",
                    "--name",
                    "Retire Me",
                    "--gender",
                    "female",
                    "--avatar-kind",
                    "presenter",
                    "--lanes",
                    "reel",
                    "--voice",
                    "avocado_v2:retire_f1",
                    "--voice-gender",
                    "female",
                    "--asset",
                    f"front={clip}",
                    "--db",
                    str(db_path),
                    "--tts-cmd",
                    tts_cmd,
                ]
            )
            self.assertEqual(r_add.returncode, 0, r_add.stderr)

            r_ret = run_cli_env(["bank", "retire", "presenter-retire", "--db", str(db_path)])
            self.assertEqual(r_ret.returncode, 0, r_ret.stderr)

            # Hidden from `bank list`, present in `bank list --all`
            r_list = run_cli_env(["bank", "list", "--db", str(db_path)])
            self.assertNotIn("presenter-retire", r_list.stdout)

            r_list_all = run_cli_env(["bank", "list", "--all", "--db", str(db_path)])
            self.assertIn("presenter-retire", r_list_all.stdout)
            self.assertIn("retired", r_list_all.stdout)

            # `bank show` still returns the full record
            r_show = run_cli_env(["bank", "show", "presenter-retire", "--db", str(db_path)])
            self.assertEqual(r_show.returncode, 0, r_show.stderr)
            self.assertIn("Retire Me", r_show.stdout)
            self.assertIn("retired", r_show.stdout.lower())

            # Generation naming retired presenter_id refuses with "retired" message
            req = {
                "template": "reel",
                "title": "Retired Test",
                "prompt": "Should fail because character is retired.",
                "presenter_id": "presenter-retire",
            }
            p_req = root / "ret_req.json"
            p_req.write_text(json.dumps(req, indent=2), encoding="utf-8")
            draft_out = root / "ret.draft"
            r_gen = run_cli_env(
                ["generate", str(p_req), "--provider", "mock", "--out-dir", str(draft_out), "--db", str(db_path), "--tts-cmd", tts_cmd]
            )
            self.assertNotEqual(r_gen.returncode, 0)
            self.assertIn("retired", r_gen.stderr.lower())
            self.assertFalse(draft_out.exists())

            # Export includes retired record marked "status": "retired"
            exp_path = root / "exported.json"
            r_exp = run_cli_env(["bank", "export", "--out", str(exp_path), "--db", str(db_path)])
            self.assertEqual(r_exp.returncode, 0, r_exp.stderr)
            exp_data = json.loads(exp_path.read_text(encoding="utf-8"))
            self.assertEqual(len(exp_data["pairs"]), 1)
            self.assertEqual(exp_data["pairs"][0]["id"], "presenter-retire")
            self.assertEqual(exp_data["pairs"][0]["status"], "retired")

    def test_28_export_import_round_trip_and_seed_import(self) -> None:
        """Acceptance Test 28: Data-driven canonical seed import + export -> wipe -> import round-trip."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t28_") as td:
            root = Path(td)
            db1 = root / "bank1" / "bank.db"
            db2 = root / "bank2" / "bank.db"
            seed_json = REPO_ROOT / "bank" / "bank.example.json"
            seed_payload = json.loads(seed_json.read_text(encoding="utf-8"))
            seed_pairs = seed_payload["pairs"]
            expected_ids = sorted(p["id"] for p in seed_pairs)
            expected_canon_ids = sorted(p["id"] for p in seed_pairs if p.get("canon") is True)
            expected_uncast_ids = sorted(
                p["id"]
                for p in seed_pairs
                if not (isinstance((p.get("voice") or {}).get("primary"), str) and (p.get("voice") or {})["primary"].strip())
            )
            self.assertGreater(len(expected_ids), 0, "Canonical seed bank/bank.example.json must not be empty")

            clip = generate_color_clip(root / "bank1" / "assets" / "fix.mp4", duration_seconds=5.0, color="0x112233")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            # Part A: Seed import from canonical bank/bank.example.json (count and IDs derived from file)
            r_seed = run_cli_env(["bank", "import", str(seed_json), "--db", str(db1)])
            self.assertEqual(r_seed.returncode, 0, f"Seed import failed:\n{r_seed.stderr}")

            seeded = list_characters(db_path=db1, include_retired=True)
            seeded_ids = sorted(rec.id for rec, _ in seeded)
            self.assertEqual(
                len(seeded),
                len(expected_ids),
                f"Expected {len(expected_ids)} canonical seed pairs, got {len(seeded)}",
            )
            self.assertEqual(seeded_ids, expected_ids)

            # Canon matches exact canon flags from the canonical seed file
            canon_ids = sorted(rec.id for rec, _ in seeded if rec.canon)
            self.assertEqual(canon_ids, expected_canon_ids)

            # All TO CONFIRM / null voices imported as NULL (None), never a guessed id
            uncast_ids = sorted(rec.id for rec, _ in seeded if rec.voice_id is None)
            self.assertEqual(uncast_ids, expected_uncast_ids)
            for rec, _ in seeded:
                if rec.voice_name and "TO CONFIRM" in rec.voice_name:
                    self.assertIsNone(rec.voice_id, f"TO CONFIRM voice must be NULL for {rec.id}")

            # Part B: Add a custom fixture character + retire one record -> export -> wipe -> import
            custom_pair = {
                "id": "fixture-approved",
                "name": "Fixture Approved",
                "lanes": ["training", "reel"],
                "gender": "female",
                "canon": False,
                "voice": {
                    "primary": "avocado_v2:fix_f1",
                    "primary_name": "Fix Voice",
                    "gender": "female",
                    "accent": "slight British",
                    "accent_tag": "en-gb-slight",
                    "fallbacks": [
                        {
                            "voice": "avocado_v2:fix_f2",
                            "voice_name": "Fix Backup",
                            "scope": "training",
                            "approved_by": "Mark",
                            "approved_on": "2026-12-06",
                            "note": "Approved training backup",
                        }
                    ],
                },
                "avatar": {"kind": "presenter", "assets": {"front": str(clip)}, "rules": ["keep steady"]},
            }
            p_custom = root / "custom.json"
            p_custom.write_text(json.dumps(custom_pair, indent=2), encoding="utf-8")
            self.assertEqual(
                run_cli_env(["bank", "add-character", "--from", str(p_custom), "--db", str(db1), "--tts-cmd", tts_cmd]).returncode,
                0,
            )
            self.assertEqual(run_cli_env(["bank", "retire", "promo-di-host", "--db", str(db1)]).returncode, 0)

            exp_file = root / "roundtrip.json"
            r_exp = run_cli_env(["bank", "export", "--out", str(exp_file), "--db", str(db1)])
            self.assertEqual(r_exp.returncode, 0, r_exp.stderr)

            # Import exported snapshot into completely fresh DB (db2)
            r_reimp = run_cli_env(["bank", "import", str(exp_file), "--db", str(db2)])
            self.assertEqual(r_reimp.returncode, 0, r_reimp.stderr)

            recs1 = {rec.id: rec for rec, _ in list_characters(db_path=db1, include_retired=True)}
            recs2 = {rec.id: rec for rec, _ in list_characters(db_path=db2, include_retired=True)}
            self.assertEqual(set(recs1.keys()), set(recs2.keys()))

            for cid, r1 in recs1.items():
                r2 = recs2[cid]
                self.assertEqual(r1.name, r2.name)
                self.assertEqual(r1.gender, r2.gender)
                self.assertEqual(r1.avatar_kind, r2.avatar_kind)
                self.assertEqual(r1.voice_id, r2.voice_id)
                self.assertEqual(r1.voice_name, r2.voice_name)
                self.assertEqual(r1.voice_gender, r2.voice_gender)
                self.assertEqual(r1.accent_text, r2.accent_text)
                self.assertEqual(r1.accent_tag, r2.accent_tag)
                self.assertEqual(r1.canon, r2.canon)
                self.assertEqual(r1.status, r2.status)
                self.assertEqual(r1.assets, r2.assets)
                self.assertEqual(r1.lanes, r2.lanes)
                self.assertEqual(r1.rules, r2.rules)
                self.assertEqual(r1.fallbacks, r2.fallbacks)

    def test_29_canon_gate(self) -> None:
        """Acceptance Test 29: behind-the-mask lane without --canon rejected (nothing written); with --canon succeeds."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t29_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip = generate_color_clip(root / "bank" / "assets" / "btm_new.mp4", duration_seconds=6.0, color="0x111824")
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            common_args = [
                "bank",
                "add-character",
                "--id",
                "btm-guest-host",
                "--name",
                "BTM Guest Host",
                "--gender",
                "male",
                "--avatar-kind",
                "masked_host",
                "--lanes",
                "behind-the-mask,short",
                "--voice",
                "avocado_v2:guest_m1",
                "--voice-gender",
                "male",
                "--accent",
                "American English",
                "--asset",
                f"front={clip}",
                "--db",
                str(db_path),
                "--tts-cmd",
                tts_cmd,
            ]

            # Without --canon -> rejected, nothing written
            r_no_canon = run_cli_env(common_args)
            self.assertNotEqual(r_no_canon.returncode, 0)
            self.assertIn("canon", r_no_canon.stderr.lower())
            self.assertEqual(_count_rows(db_path, "characters", "btm-guest-host"), 0)

            # With --canon -> succeeds, canon = 1 visible in bank show
            r_with_canon = run_cli_env([*common_args, "--canon"])
            self.assertEqual(r_with_canon.returncode, 0, r_with_canon.stderr)

            r_show = run_cli_env(["bank", "show", "btm-guest-host", "--db", str(db_path)])
            self.assertEqual(r_show.returncode, 0, r_show.stderr)
            self.assertIn("YES (show canon)", r_show.stdout)
            rec = get_character("btm-guest-host", db_path=db_path)
            self.assertTrue(rec.canon)


if __name__ == "__main__":
    unittest.main(verbosity=2)
