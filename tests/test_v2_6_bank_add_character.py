"""CutForge v2.6.0 Bank Fix + Add Avatar/Character acceptance tests (Tests 64-70)."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from cutforge.bank import (
    BankValidationError,
    canonical_seed_path,
    get_character,
    list_characters,
    resolve_presenter_from_db,
    seed_registry_safe,
    upsert_character_from_ui,
)
from cutforge.capture import (
    CaptureProvenance,
    CaptureResult,
    TakeRegistry,
    capture_provenance_path,
    next_take_path,
)
from cutforge.capture_ui import CaptureUIController, create_capture_ui_server
from tests.fixtures import generate_color_clip
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_0_acceptance import run_cli_env
from tests.test_v2_1_bank import write_bank_stub_tts


def _http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw": body}
        return exc.code, parsed


def _http_raw(base_url: str, path: str) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(f"{base_url}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), {k.lower(): v for k, v in exc.headers.items()}


def _make_png_b64(color: tuple[int, int, int] = (40, 140, 190), size: tuple[int, int] = (96, 96)) -> str:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _load_stage_seed_module():
    mod_path = REPO_ROOT / "packaging" / "windows" / "stage_seed.py"
    spec = importlib.util.spec_from_file_location("stage_seed", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ServerCtx:
    def __init__(self, controller: CaptureUIController) -> None:
        self.controller = controller
        self.server = create_capture_ui_server(controller, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_ServerCtx":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5.0)


class TestV26BankFixAndAddCharacter(unittest.TestCase):
    """Acceptance tests 64-70 for v2.6.0 Bank Fix + Add Avatar/Character."""

    def test_64_single_canonical_14_pair_seed_and_packaging_identity(self) -> None:
        """Acceptance Test 64: Canonical seed has all 14 pairs, no duplicate hand-maintained copy, packaging copy byte-identical."""
        canon = canonical_seed_path()
        self.assertEqual(canon, (REPO_ROOT / "bank" / "bank.example.json").resolve())
        self.assertTrue(canon.is_file())

        # No divergent hand-maintained copy under packaging/windows/
        divergent = REPO_ROOT / "packaging" / "windows" / "bank.example.json"
        self.assertFalse(divergent.exists(), f"Divergent second seed copy must not exist: {divergent}")

        data = json.loads(canon.read_text(encoding="utf-8"))
        pairs = data["pairs"]
        self.assertEqual(len(pairs), 14, f"Expected 14 canonical pairs, got {len(pairs)}")
        by_id = {p["id"]: p for p in pairs}

        # Verify all 5 restored pairs exist with their live fields
        for required_id in (
            "presenter-cyborg-mark",
            "presenter-efficiency-female",
            "presenter-judge-female",
            "presenter-failed-report-female",
            "presenter-russian-male",
        ):
            self.assertIn(required_id, by_id, f"Missing restored pair: {required_id}")

        rus = by_id["presenter-russian-male"]
        self.assertIsNone(rus["voice"]["primary"])
        self.assertIn("IDEA archive 'Russia 2'", rus["voice"]["primary_name"])
        self.assertIn("TO CONFIRM", rus["voice"]["primary_name"])
        self.assertIn("avatar TO CAST", rus["status"])
        self.assertEqual(rus["voice"]["accent_tag"], "en-ru")

        # Packaging staging step produces a byte-identical copy from the canonical seed
        stage_mod = _load_stage_seed_module()
        with tempfile.TemporaryDirectory(prefix="cutforge_t64_") as td:
            staged = stage_mod.stage_canonical_seed(Path(td) / "CutForge")
            self.assertTrue(staged.is_file())
            self.assertEqual(staged.read_bytes(), canon.read_bytes())

    def test_65_seed_protection_empty_populated_and_upgrade(self) -> None:
        """Acceptance Test 65: Seeding populates empty DB, never overwrites/deletes existing pairs, adds only new IDs on upgrade."""
        canon = canonical_seed_path()
        canon_data = json.loads(canon.read_text(encoding="utf-8"))
        canon_ids = {p["id"] for p in canon_data["pairs"]}

        with tempfile.TemporaryDirectory(prefix="cutforge_t65_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"

            # 1. Empty registry -> all canonical seed pairs appear
            rep_empty = seed_registry_safe(db_path, canon)
            self.assertTrue(rep_empty.was_empty)
            self.assertEqual(set(rep_empty.added_ids), canon_ids)
            self.assertEqual(len(list_characters(db_path=db_path, include_retired=True)), len(canon_ids))

            # 2. Add a user pair absent from the seed AND edit an existing pair's notes
            upsert_character_from_ui(
                name="User Custom Host",
                gender="female",
                lanes=["training"],
                role_notes="Custom user addition — must never be deleted on upgrade",
                voice_mode="to_confirm",
                avatar_mode="to_cast",
                char_id="presenter-user-custom",
                db_path=db_path,
                seed_path=canon,
            )
            upsert_character_from_ui(
                name="Masked Host",
                gender="male",
                lanes=["behind-the-mask", "short"],
                canon=True,
                role_notes="User-edited note that upgrade seeding must preserve",
                voice_mode="keep",
                avatar_mode="keep",
                char_id="btm-masked-host",
                db_path=db_path,
                seed_path=canon,
            )
            before_map = {r.id: r for r, _ in list_characters(db_path=db_path, include_retired=True)}
            self.assertIn("presenter-user-custom", before_map)
            self.assertEqual(before_map["btm-masked-host"].role_notes, "User-edited note that upgrade seeding must preserve")

            # Run startup/upgrade seeding against populated registry -> ZERO existing pairs changed
            rep_pop = seed_registry_safe(db_path, canon)
            self.assertFalse(rep_pop.was_empty)
            self.assertEqual(rep_pop.added_ids, ())
            after_map = {r.id: r for r, _ in list_characters(db_path=db_path, include_retired=True)}
            self.assertEqual(before_map, after_map)

            # 3. Run upgrade with a newer seed containing ONE new ID -> ONLY that 1 ID added
            upgraded_seed = json.loads(json.dumps(canon_data))
            upgraded_seed["pairs"].append(
                {
                    "id": "presenter-upgrade-new",
                    "name": "Upgrade New Presenter",
                    "lanes": ["reel"],
                    "gender": "male",
                    "canon": False,
                    "voice": {
                        "primary": None,
                        "primary_name": "Upgrade New — TO CONFIRM",
                        "gender": None,
                        "provider": None,
                        "accent": "American English",
                        "accent_tag": "en-us",
                        "fallbacks": [],
                    },
                    "avatar": {"kind": "to_cast", "assets": {}, "rules": ["newly seeded"]},
                    "status": "seeded upgrade",
                }
            )
            new_seed_path = root / "upgraded_seed.json"
            new_seed_path.write_text(json.dumps(upgraded_seed, indent=2), encoding="utf-8")

            rep_upg = seed_registry_safe(db_path, new_seed_path)
            self.assertFalse(rep_upg.was_empty)
            self.assertEqual(rep_upg.added_ids, ("presenter-upgrade-new",))
            after_upg = {r.id: r for r, _ in list_characters(db_path=db_path, include_retired=True)}
            self.assertEqual(set(after_upg.keys()), set(before_map.keys()) | {"presenter-upgrade-new"})
            for cid, orig_rec in before_map.items():
                self.assertEqual(after_upg[cid], orig_rec, f"Existing pair '{cid}' was mutated during upgrade seeding")

    def test_66_add_character_ui_flow_completeness_bank_check_and_restart(self) -> None:
        """Acceptance Test 66: Add Character UI creates locked pair, names missing pieces in UI & bank check, flips COMPLETE on completion, persists across restart."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t66_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            # No project open! Bank must still work completely independently.
            ctrl = CaptureUIController(
                project_path=None,
                workspace_dir=root,
                bank_db_path=db_path,
                bank_tts_cmd=tts_cmd,
            )
            with _ServerCtx(ctrl) as srv:
                st_html, raw_html, _ = _http_raw(srv.base_url, "/")
                self.assertEqual(st_html, 200)
                html = raw_html.decode("utf-8")
                self.assertIn("tabBankBtn", html)
                self.assertIn("Add Avatar/Character", html)

                # Step 1: Save pair with voice TO CONFIRM and avatar TO CAST -> INCOMPLETE naming both
                st_add, res_add = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={
                        "name": "Briefing Anchor Elena",
                        "gender": "male",
                        "lanes": ["training", "reel"],
                        "role_notes": "Calm analytical pacing; steady tone",
                        "voice_mode": "to_confirm",
                        "avatar_mode": "to_cast",
                    },
                )
                self.assertEqual(st_add, 200, res_add)
                cid = res_add["pair"]["id"]
                self.assertEqual(res_add["pair"]["completeness"], "INCOMPLETE")
                self.assertIn("voice (TO CONFIRM)", res_add["pair"]["missing_pieces"])
                self.assertIn("avatar (TO CAST)", res_add["pair"]["missing_pieces"])

                # Verify `cutforge bank check --id <cid>` agrees and names the missing pieces
                r_chk1 = run_cli_env(["bank", "check", "--id", cid, "--db", str(db_path), "--tts-cmd", tts_cmd])
                combined1 = r_chk1.stdout + r_chk1.stderr
                self.assertIn("INCOMPLETE", combined1)
                self.assertIn("voice (TO CONFIRM)", combined1)
                self.assertIn("avatar (TO CAST)", combined1)

                # Production selection must refuse incomplete pair
                with self.assertRaises(BankValidationError):
                    resolve_presenter_from_db(cid, db_path=db_path, tts_cmd=tts_cmd)

                # Step 2: Upload avatar image & update pair -> still INCOMPLETE (voice TO CONFIRM)
                st_up, res_up = _http_json(
                    srv.base_url,
                    "/api/bank/avatar/upload",
                    method="POST",
                    payload={"target_id": cid, "filename": "elena.png", "data_b64": _make_png_b64()},
                )
                self.assertEqual(st_up, 200, res_up)
                st_ed1, res_ed1 = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={
                        "id": cid,
                        "name": "Briefing Anchor Elena",
                        "gender": "male",
                        "lanes": ["training", "reel"],
                        "role_notes": "Calm analytical pacing; steady tone",
                        "voice_mode": "to_confirm",
                        "avatar_mode": "upload",
                        "avatar_asset_path": res_up["relative_path"],
                    },
                )
                self.assertEqual(st_ed1, 200, res_ed1)
                self.assertEqual(res_ed1["pair"]["completeness"], "INCOMPLETE")
                self.assertEqual(res_ed1["pair"]["missing_pieces"], ["voice (TO CONFIRM)"])

                # Step 3: Pick known catalog voice -> flips to COMPLETE!
                st_ed2, res_ed2 = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={
                        "id": cid,
                        "name": "Briefing Anchor Elena",
                        "gender": "male",
                        "lanes": ["training", "reel"],
                        "role_notes": "Calm analytical pacing; steady tone",
                        "voice_mode": "catalog",
                        "voice_id": "avocado_v2:qvd_02331",
                        "avatar_mode": "keep",
                    },
                )
                self.assertEqual(st_ed2, 200, res_ed2)
                self.assertEqual(res_ed2["pair"]["completeness"], "COMPLETE")
                self.assertEqual(res_ed2["pair"]["missing_pieces"], [])

                # CLI `bank check` now reports COMPLETE + READY
                r_chk2 = run_cli_env(["bank", "check", "--id", cid, "--db", str(db_path), "--tts-cmd", tts_cmd])
                self.assertEqual(r_chk2.returncode, 0, r_chk2.stdout + r_chk2.stderr)
                self.assertIn("[COMPLETE]", r_chk2.stdout)

            # Restart simulation: fresh controller against same DB -> pair persists unchanged
            ctrl2 = CaptureUIController(project_path=None, workspace_dir=root, bank_db_path=db_path)
            with _ServerCtx(ctrl2) as srv2:
                st_b, bank_data = _http_json(srv2.base_url, "/api/bank")
                self.assertEqual(st_b, 200)
                found = [p for p in bank_data["pairs"] if p["id"] == cid]
                self.assertEqual(len(found), 1)
                self.assertEqual(found[0]["completeness"], "COMPLETE")
                self.assertEqual(found[0]["role_notes"], "Calm analytical pacing; steady tone")

    def test_67_webcam_record_inside_add_character_frame_grab_and_retake(self) -> None:
        """Acceptance Test 67: Add Character webcam Record invokes shared Capture engine, Retake supersedes without deleting, frame grab & take attach bind portable assets."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t67_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            engine_calls: list[dict[str, Any]] = []
            finalize_calls: list[str] = []

            class _FakeSession:
                def __init__(self, clips_dir: Path, base_dir: Path, retake_of: str | None) -> None:
                    self.clips_dir = clips_dir
                    self.base_dir = base_dir
                    self.final_path = next_take_path(clips_dir)
                    self.take_id = self.final_path.stem
                    self.relative_path = self.final_path.relative_to(base_dir).as_posix()
                    self.cam_label = "Mock Cam"
                    self.mic_label = "Mock Mic"
                    self.elapsed_seconds = 1.5
                    self.retake_of = retake_of

            def fake_start(**kwargs: Any) -> _FakeSession:
                engine_calls.append(dict(kwargs))
                return _FakeSession(kwargs["clips_dir"], kwargs["base_dir"], kwargs.get("retake_of"))

            def fake_finalize(session: _FakeSession, *, interrupted: bool = False) -> CaptureResult:
                finalize_calls.append(session.take_id)
                generate_color_clip(session.final_path, duration_seconds=2.0, width=320, height=180, color="0x1B6B93")
                prov = CaptureProvenance(
                    source=session.relative_path,
                    captured_at_utc="2026-12-08T12:00:00Z",
                    backend="mock",
                    camera="Mock Cam",
                    microphone="Mock Mic",
                    requested_width=320,
                    requested_height=180,
                    requested_fps=30,
                    actual_width=320,
                    actual_height=180,
                    actual_fps=30.0,
                    actual_duration=2.0,
                    fallback_applied=False,
                )
                prov_path = capture_provenance_path(session.final_path)
                prov_path.write_text(json.dumps(prov.to_dict()), encoding="utf-8")
                res = CaptureResult(
                    output_path=session.final_path,
                    relative_path=session.relative_path,
                    provenance_path=prov_path,
                    provenance=prov,
                    interrupted=interrupted,
                )
                TakeRegistry(clips_dir=session.clips_dir, base_dir=session.base_dir).register_take(
                    res, supersedes_id=session.retake_of
                )
                return res

            # No project open!
            ctrl = CaptureUIController(
                project_path=None,
                workspace_dir=root,
                start_session_fn=fake_start,
                finalize_session_fn=fake_finalize,
                bank_db_path=db_path,
            )
            with _ServerCtx(ctrl) as srv:
                draft_id = "_draft_webcam01"

                # 1. Start take-001 through shared Capture engine (project_path=None, clips_dir under bank/assets)
                st1, r1 = _http_json(
                    srv.base_url,
                    "/api/bank/capture/start",
                    method="POST",
                    payload={"target_id": draft_id, "camera": 1, "mic": 1, "width": 320, "height": 180, "fps": 30},
                )
                self.assertEqual(st1, 200, r1)
                self.assertEqual(len(engine_calls), 1)
                self.assertIsNone(engine_calls[0]["project_path"])
                self.assertIn("bank/assets", str(engine_calls[0]["clips_dir"]).replace("\\", "/"))

                # Stop take-001 -> finalized via shared finalize_session_fn
                st_stop1, r_stop1 = _http_json(srv.base_url, "/api/bank/capture/stop", method="POST", payload={})
                self.assertEqual(st_stop1, 200, r_stop1)
                self.assertEqual(finalize_calls, ["take-001"])

                # 2. Retake -> take-001 flagged superseded (file preserved!), take-002 kept
                st2, r2 = _http_json(
                    srv.base_url,
                    "/api/bank/capture/start",
                    method="POST",
                    payload={"target_id": draft_id, "retake_of": "take-001", "width": 320, "height": 180, "fps": 30},
                )
                self.assertEqual(st2, 200, r2)
                st_stop2, r_stop2 = _http_json(srv.base_url, "/api/bank/capture/stop", method="POST", payload={})
                self.assertEqual(st_stop2, 200, r_stop2)
                takes_by_id = {t["id"]: t for t in r_stop2["takes"]}
                self.assertEqual(takes_by_id["take-001"]["state"], "superseded")
                self.assertEqual(takes_by_id["take-002"]["state"], "kept")
                self.assertTrue((root / "bank" / "assets" / draft_id / "takes" / "take-001.mp4").is_file())

                # 3. Grab a frame from take-002 at 0.5s -> binds real PNG avatar to saved character
                st_grab, r_grab = _http_json(
                    srv.base_url,
                    "/api/bank/capture/grab-frame",
                    method="POST",
                    payload={"target_id": draft_id, "take_id": "take-002", "timestamp_seconds": 0.5},
                )
                self.assertEqual(st_grab, 200, r_grab)
                self.assertTrue(r_grab["relative_path"].endswith(".png"))

                st_save, r_save = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={
                        "draft_target_id": draft_id,
                        "name": "Webcam Presenter Marcus",
                        "gender": "male",
                        "lanes": ["training", "reel"],
                        "role_notes": "Recorded directly from workstation webcam",
                        "voice_mode": "catalog",
                        "voice_id": "avocado_v2:qvd_02331",
                        "avatar_mode": "webcam_frame",
                        "avatar_asset_path": r_grab["relative_path"],
                    },
                )
                self.assertEqual(st_save, 200, r_save)
                saved = r_save["pair"]
                self.assertEqual(saved["completeness"], "COMPLETE")
                front_rel = saved["assets"]["front"]
                self.assertTrue(front_rel.startswith(f"bank/assets/{saved['id']}/"))
                self.assertTrue((root / front_rel).is_file())
                # Asset served cleanly by /api/bank/asset
                st_img, img_bytes, hdrs = _http_raw(srv.base_url, saved["avatar_url"])
                self.assertEqual(st_img, 200)
                self.assertEqual(hdrs.get("content-type"), "image/png")
                self.assertGreater(len(img_bytes), 100)

                # 4. Also verify Use Take Video as Avatar path
                st_ut, r_ut = _http_json(
                    srv.base_url,
                    "/api/bank/capture/use-take",
                    method="POST",
                    payload={"target_id": saved["id"], "take_id": "take-002"},
                )
                self.assertEqual(st_ut, 200, r_ut)
                self.assertTrue(r_ut["is_video"])
                self.assertTrue(r_ut["relative_path"].endswith(".mp4"))

    def test_68_unverified_manual_voice_cannot_mark_complete_until_verified(self) -> None:
        """Acceptance Test 68: Manual voice ID stored UNVERIFIED (INCOMPLETE) until passing test synthesis or explicit UI confirm."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t68_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            stub_tts = write_bank_stub_tts(root / "stub_tts.py")
            tts_cmd = f'"{sys.executable}" "{stub_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            ctrl = CaptureUIController(
                project_path=None,
                workspace_dir=root,
                bank_db_path=db_path,
                bank_tts_cmd=tts_cmd,
            )
            with _ServerCtx(ctrl) as srv:
                # Upload verified avatar first
                st_up, res_up = _http_json(
                    srv.base_url,
                    "/api/bank/avatar/upload",
                    method="POST",
                    payload={"target_id": "_draft_man1", "filename": "a.png", "data_b64": _make_png_b64()},
                )
                self.assertEqual(st_up, 200)

                # Save with manual voice ID -> MUST be stored UNVERIFIED and INCOMPLETE
                st_sv, r_sv = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={
                        "draft_target_id": "_draft_man1",
                        "name": "Manual Voice Host",
                        "gender": "female",
                        "lanes": ["reel"],
                        "voice_mode": "manual",
                        "voice_id": "avocado_v2:manual_custom_f1",
                        "avatar_mode": "upload",
                        "avatar_asset_path": res_up["relative_path"],
                    },
                )
                self.assertEqual(st_sv, 200, r_sv)
                cid = r_sv["pair"]["id"]
                self.assertFalse(r_sv["pair"]["voice_verified"])
                self.assertEqual(r_sv["pair"]["completeness"], "INCOMPLETE")
                self.assertIn("voice (UNVERIFIED)", r_sv["pair"]["missing_pieces"])

                # `bank check` reports INCOMPLETE + UNVERIFIED
                r_chk = run_cli_env(["bank", "check", "--id", cid, "--db", str(db_path), "--tts-cmd", tts_cmd])
                self.assertIn("INCOMPLETE", r_chk.stdout)
                self.assertIn("UNVERIFIED", r_chk.stdout)

                # Production selection refuses UNVERIFIED voice
                with self.assertRaises(BankValidationError) as ctx_err:
                    resolve_presenter_from_db(cid, db_path=db_path, tts_cmd=tts_cmd)
                self.assertIn("UNVERIFIED", str(ctx_err.exception))

                # Failed test synthesis leaves it UNVERIFIED & INCOMPLETE
                prev_fail = os.environ.get("CUTFORGE_STUB_FAIL_VOICES")
                os.environ["CUTFORGE_STUB_FAIL_VOICES"] = "avocado_v2:manual_custom_f1"
                try:
                    st_fail, r_fail = _http_json(
                        srv.base_url,
                        f"/api/bank/characters/{cid}/verify-voice",
                        method="POST",
                        payload={"method": "test_tts"},
                    )
                    self.assertEqual(st_fail, 400)
                    self.assertIn("failed test synthesis", r_fail["error"].lower())
                finally:
                    if prev_fail is None:
                        os.environ.pop("CUTFORGE_STUB_FAIL_VOICES", None)
                    else:
                        os.environ["CUTFORGE_STUB_FAIL_VOICES"] = prev_fail

                self.assertFalse(get_character(cid, db_path=db_path).voice_verified)

                # Passing test synthesis flips to verified & COMPLETE!
                st_ok, r_ok = _http_json(
                    srv.base_url,
                    f"/api/bank/characters/{cid}/verify-voice",
                    method="POST",
                    payload={"method": "test_tts"},
                )
                self.assertEqual(st_ok, 200, r_ok)
                self.assertTrue(r_ok["pair"]["voice_verified"])
                self.assertEqual(r_ok["pair"]["completeness"], "COMPLETE")

                # Also verify explicit UI confirmation flips a second manual-voice pair to COMPLETE
                st_up2, res_up2 = _http_json(
                    srv.base_url,
                    "/api/bank/avatar/upload",
                    method="POST",
                    payload={"target_id": "_draft_man2", "filename": "b.png", "data_b64": _make_png_b64((90, 60, 140))},
                )
                self.assertEqual(st_up2, 200)
                st_sv2, r_sv2 = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={
                        "draft_target_id": "_draft_man2",
                        "name": "Explicit Confirm Host",
                        "gender": "male",
                        "lanes": ["training"],
                        "voice_mode": "manual",
                        "voice_id": "avocado_v2:manual_explicit_m1",
                        "avatar_mode": "upload",
                        "avatar_asset_path": res_up2["relative_path"],
                    },
                )
                self.assertEqual(st_sv2, 200)
                cid2 = r_sv2["pair"]["id"]
                self.assertEqual(r_sv2["pair"]["completeness"], "INCOMPLETE")

                st_cf, r_cf = _http_json(
                    srv.base_url,
                    f"/api/bank/characters/{cid2}/verify-voice",
                    method="POST",
                    payload={"method": "explicit_confirm"},
                )
                self.assertEqual(st_cf, 200, r_cf)
                self.assertTrue(r_cf["pair"]["voice_verified"])
                self.assertEqual(r_cf["pair"]["completeness"], "COMPLETE")

    def test_69_delete_requires_confirmation_and_refuses_project_referenced_pair(self) -> None:
        """Acceptance Test 69: Delete requires confirmation, refuses project-referenced pairs with reason, allows unreferenced delete."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t69_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            ctrl = CaptureUIController(project_path=None, workspace_dir=root, bank_db_path=db_path)

            with _ServerCtx(ctrl) as srv:
                # Create two pairs: one referenced by a project, one unreferenced
                _, r_ref = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={"name": "Referenced Presenter", "gender": "female", "lanes": ["training"], "voice_mode": "to_confirm", "avatar_mode": "to_cast"},
                )
                ref_id = r_ref["pair"]["id"]
                _, r_free = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={"name": "Unreferenced Presenter", "gender": "male", "lanes": ["reel"], "voice_mode": "to_confirm", "avatar_mode": "to_cast"},
                )
                free_id = r_free["pair"]["id"]

                # Write a CutForge project referencing ref_id
                proj_path = root / "active_episode.json"
                proj_path.write_text(
                    json.dumps(
                        {
                            "title": "Episode Using Ref",
                            "presenter_id": ref_id,
                            "segments": [],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                # 1. Unconfirmed delete -> refused
                st_no, r_no = _http_json(
                    srv.base_url,
                    f"/api/bank/characters/{free_id}/delete",
                    method="POST",
                    payload={"confirmed": False},
                )
                self.assertEqual(st_no, 400)
                self.assertIn("confirmation", r_no["error"].lower())

                # 2. Confirmed delete of project-referenced pair -> REFUSED naming the project!
                st_blk, r_blk = _http_json(
                    srv.base_url,
                    f"/api/bank/characters/{ref_id}/delete",
                    method="POST",
                    payload={"confirmed": True},
                )
                self.assertEqual(st_blk, 400)
                self.assertIn("active_episode.json", r_blk["error"])
                self.assertEqual(get_character(ref_id, db_path=db_path).id, ref_id)

                # 3. Confirmed delete of unreferenced pair -> succeeds
                st_del, r_del = _http_json(
                    srv.base_url,
                    f"/api/bank/characters/{free_id}/delete",
                    method="POST",
                    payload={"confirmed": True},
                )
                self.assertEqual(st_del, 200, r_del)
                self.assertTrue(r_del["deleted"])
                remaining_ids = {r.id for r, _ in list_characters(db_path=db_path, include_retired=True)}
                self.assertNotIn(free_id, remaining_ids)
                self.assertIn(ref_id, remaining_ids)

    def test_70_export_import_round_trip_preserves_ui_added_pairs(self) -> None:
        """Acceptance Test 70: Registry export/import round-trip includes user-added pairs (complete & incomplete) intact."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t70_") as td:
            root = Path(td)
            db1 = root / "bank1" / "bank.db"
            db2 = root / "bank2" / "bank.db"
            ctrl = CaptureUIController(project_path=None, workspace_dir=root, bank_db_path=db1)

            with _ServerCtx(ctrl) as srv:
                st_up, res_up = _http_json(
                    srv.base_url,
                    "/api/bank/avatar/upload",
                    method="POST",
                    payload={"target_id": "_draft_rt", "filename": "rt.png", "data_b64": _make_png_b64((20, 160, 120))},
                )
                self.assertEqual(st_up, 200)

                # Add 1 COMPLETE pair and 1 INCOMPLETE manual-unverified pair with role notes
                st1, r1 = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={
                        "draft_target_id": "_draft_rt",
                        "name": "Roundtrip Complete Host",
                        "gender": "male",
                        "lanes": ["training", "reel"],
                        "role_notes": "Signature steady briefing delivery",
                        "accent": "American English",
                        "voice_mode": "catalog",
                        "voice_id": "avocado_v2:qvd_02331",
                        "avatar_mode": "upload",
                        "avatar_asset_path": res_up["relative_path"],
                    },
                )
                self.assertEqual(st1, 200, r1)
                c1_id = r1["pair"]["id"]

                st2, r2 = _http_json(
                    srv.base_url,
                    "/api/bank/characters",
                    method="POST",
                    payload={
                        "name": "Roundtrip Pending Host",
                        "gender": "female",
                        "lanes": ["short"],
                        "role_notes": "Accent must never drift toward neutral",
                        "voice_mode": "manual",
                        "voice_id": "avocado_v2:pending_unverified_f9",
                        "avatar_mode": "to_cast",
                    },
                )
                self.assertEqual(st2, 200, r2)
                c2_id = r2["pair"]["id"]

            exp_json = root / "bank_export.json"
            r_exp = run_cli_env(["bank", "export", "--out", str(exp_json), "--db", str(db1)])
            self.assertEqual(r_exp.returncode, 0, r_exp.stderr)

            r_imp = run_cli_env(["bank", "import", str(exp_json), "--db", str(db2)])
            self.assertEqual(r_imp.returncode, 0, r_imp.stderr)

            recs1 = {r.id: r for r, _ in list_characters(db_path=db1, include_retired=True)}
            recs2 = {r.id: r for r, _ in list_characters(db_path=db2, include_retired=True)}
            self.assertEqual(set(recs1.keys()), set(recs2.keys()))
            self.assertIn(c1_id, recs2)
            self.assertIn(c2_id, recs2)

            for cid in (c1_id, c2_id, "presenter-russian-male"):
                a, b = recs1[cid], recs2[cid]
                self.assertEqual(a.name, b.name)
                self.assertEqual(a.gender, b.gender)
                self.assertEqual(a.avatar_kind, b.avatar_kind)
                self.assertEqual(a.assets, b.assets)
                self.assertEqual(a.voice_id, b.voice_id)
                self.assertEqual(a.voice_verified, b.voice_verified)
                self.assertEqual(a.role_notes, b.role_notes)
                self.assertEqual(a.lanes, b.lanes)
                self.assertEqual(a.rules, b.rules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
