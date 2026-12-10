"""CutForge v2.9.0 acceptance tests: Project Delete/Trash/Restore, Provider API Keys,
No-Silent-Fallback, Bank-from-Clip, Bank-Voice-from-Audio, and Bank Backup (Tests 84-90)."""

from __future__ import annotations

import base64
import http.server
import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from cutforge.bank import get_character, import_registry, list_characters
from cutforge.bank_clip import (
    ClipFaceNotFoundError,
    bank_from_video_clip,
    bank_voice_from_audio,
    export_bank_backup,
    import_bank_backup,
)
from cutforge.capture_ui import CaptureUIController, create_capture_ui_server
from cutforge.gen.movie import plan_movie
from cutforge.gen.providers import ProviderAuthError
from cutforge.gen.workflow import generate_draft
from cutforge.media import run_ffmpeg
from cutforge.project_ops import (
    ProjectDeleteRefusalError,
    get_ops_log_path,
    inspect_project_for_delete,
    list_trashed_projects,
    permanent_delete_trashed_project,
    restore_trashed_project,
    trash_project,
)
from cutforge.provider_config import (
    format_config_check,
    get_provider_keys_path,
    get_provider_public_status,
    mask_api_key,
    remove_provider_key,
    resolve_provider_key,
    set_provider_key,
    test_provider_connection,
)
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_0_acceptance import run_cli_env
from tests.test_v2_7_speaking_shots import write_portrait_plate, write_speech_like_wav


SEED_BANK_PATH = REPO_ROOT / "bank" / "bank.example.json"


def _http_json(url: str, *, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _make_face_clip(
    tmp_dir: Path,
    out_mp4: Path,
    *,
    with_speech: bool = True,
    with_face: bool = True,
    duration: float = 3.2,
) -> Path:
    """Create a deterministic short video clip (portrait face or faceless, speech or silent)."""
    plate = tmp_dir / f"{out_mp4.stem}_plate.png"
    if with_face:
        write_portrait_plate(plate, width=480, height=270)
    else:
        im = Image.new("RGB", (480, 270), (22, 48, 86))
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 180, 480, 270], fill=(16, 30, 52))
        im.save(plate, format="PNG")

    if with_speech:
        wav = tmp_dir / f"{out_mp4.stem}_speech.wav"
        write_speech_like_wav(wav, duration=duration)
        run_ffmpeg(
            [
                "-loop",
                "1",
                "-i",
                str(plate),
                "-i",
                str(wav),
                "-t",
                f"{duration:.2f}",
                "-r",
                "15",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(out_mp4),
            ],
            description="make face+speech fixture clip",
        )
    else:
        run_ffmpeg(
            [
                "-loop",
                "1",
                "-i",
                str(plate),
                "-t",
                f"{duration:.2f}",
                "-r",
                "15",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(out_mp4),
            ],
            description="make silent fixture clip",
        )
    return out_mp4


class _StubProviderHandler(http.server.BaseHTTPRequestHandler):
    valid_key: str = "valid-stub-key-9999"

    def do_GET(self) -> None:  # noqa: N802
        auth = self.headers.get("Authorization", "")
        goog = self.headers.get("x-goog-api-key", "")
        anth = self.headers.get("x-api-key", "")
        token = goog or anth or (auth[7:] if auth.startswith("Bearer ") else "")
        if token == self.valid_key:
            payload = json.dumps({"models": [{"id": "stub-model-1"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            payload = json.dumps({"error": {"message": "Invalid API key supplied"}}).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        plan = {
            "template": "short",
            "title": "Stubbed Gemini Draft",
            "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
            "government_warnings": "none_found",
            "chapters": [{"id": "ch_01", "title": "Opening", "segment_ids": ["seg_01"]}],
            "segments": [
                {
                    "id": "seg_01",
                    "chapter": "ch_01",
                    "theme": "blue",
                    "narration_text": "Stubbed live Gemini response verifying real provider stamping and zero fallback.",
                    "visual": {
                        "kind": "title_card",
                        "prompt": "Title card",
                        "source_name": "CutForge Verification Stub",
                        "source_url": "https://example.invalid/cutforge-stub",
                    },
                    "cards": [{"purpose": "title", "lines": ["Stubbed Gemini Draft"]}],
                }
            ],
            "asset_requests": [],
            "youtube": {"description_draft": "Test draft", "tags": ["cutforge"]},
        }
        body = json.dumps(
            {
                "candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}],
                "usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": 88, "totalTokenCount": 130},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class TestV29OpsKeysClip(unittest.TestCase):
    """Acceptance tests for CutForge v2.9.0 (Tests 84-90)."""

    def _clean_provider_env(self) -> dict[str, str | None]:
        keys = (
            "CUTFORGE_APP_DATA_DIR",
            "CUTFORGE_PROVIDER_KEYS_PATH",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GEMINI_ACCESS_TOKEN",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "MUSE_API_KEY",
            "MUSE_BASE_URL",
            "CUTFORGE_GEMINI_BASE_URL",
            "CUTFORGE_CLAUDE_BASE_URL",
            "CUTFORGE_OPENAI_BASE_URL",
            "CUTFORGE_MUSE_BASE_URL",
        )
        saved = {k: os.environ.get(k) for k in keys}
        for k in keys:
            os.environ.pop(k, None)
        return saved

    def _restore_env(self, saved: dict[str, str | None]) -> None:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_84_project_delete_trash_restore_purge_and_safeguards(self) -> None:
        """Test 84: Project delete two-step safeguard, cross-refs, active-build refusal, trash/restore/purge & log."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t84_") as td:
            ws = Path(td)
            alpha_dir = ws / "alpha_proj"
            alpha_dir.mkdir(parents=True)
            shared_asset = alpha_dir / "shared_plate.png"
            shared_asset.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            alpha_proj = alpha_dir / "project.json"
            alpha_bytes = json.dumps(
                {
                    "title": "Alpha Episode",
                    "segments": [
                        {
                            "id": "seg_01",
                            "theme": "blue",
                            "visual": {"source": "shared_plate.png", "mode": "still"},
                            "narration_text": "Alpha line.",
                        }
                    ],
                },
                indent=2,
            ).encode("utf-8")
            alpha_proj.write_bytes(alpha_bytes)
            from cutforge.schema import get_project_paths

            alpha_paths = get_project_paths(alpha_proj, "Alpha Episode")
            alpha_paths.cache_dir.mkdir(parents=True, exist_ok=True)
            (alpha_paths.cache_dir / "seg_01.mp4").write_bytes(b"fake-cache" * 100)
            alpha_paths.master_path.write_bytes(b"fake-master" * 200)

            # Second project referencing alpha_proj's shared_plate.png
            beta_dir = ws / "beta_proj"
            beta_dir.mkdir(parents=True)
            (beta_dir / "project.json").write_text(
                json.dumps(
                    {
                        "title": "Beta Episode",
                        "segments": [
                            {
                                "id": "seg_01",
                                "theme": "blue",
                                "visual": {"source": "../alpha_proj/shared_plate.png", "mode": "still"},
                                "narration_text": "Beta line.",
                            }
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Inspect reports files, cache, render, size, and cross-project reference
            info = inspect_project_for_delete(ws, "alpha_proj")
            self.assertEqual(info["name"], "alpha_proj")
            self.assertTrue(info["cache_exists"])
            self.assertGreater(info["total_bytes"], 0)
            self.assertEqual(len(info["renders"]), 1)
            self.assertEqual(len(info["cross_references"]), 1)
            self.assertEqual(info["cross_references"][0]["referencing_project"], "beta_proj")

            # Active build refusal
            with self.assertRaises(ProjectDeleteRefusalError):
                trash_project(
                    ws,
                    "alpha_proj",
                    confirm=True,
                    confirm_name="alpha_proj",
                    active_build_checker=lambda _p: True,
                )

            # Single-call delete without second confirmation MUST fail (API + CLI)
            with self.assertRaises(ProjectDeleteRefusalError):
                trash_project(ws, "alpha_proj", confirm=False, confirm_name="alpha_proj")
            with self.assertRaises(ProjectDeleteRefusalError):
                trash_project(ws, "alpha_proj", confirm=True, confirm_name="wrong_name")

            p_bad_cli = run_cli_env(["project", "delete", "alpha_proj", "--workspace", str(ws)])
            self.assertNotEqual(p_bad_cli.returncode, 0)

            # Start local HTTP UI server and verify UI HTTP routes enforce two-step safeguard
            ctrl = CaptureUIController(workspace_dir=ws, bank_auto_seed=False)
            srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                st_fail, _ = _http_json(f"{base}/api/projects/trash", method="POST", body={"project": "alpha_proj", "confirm": True, "confirm_name": ""})
                self.assertEqual(st_fail, 400)

                # Confirmed soft delete via UI endpoint -> moves into _trash
                st_ok, res_ok = _http_json(
                    f"{base}/api/projects/trash",
                    method="POST",
                    body={"project": "alpha_proj", "confirm": True, "confirm_name": "alpha_proj"},
                )
                self.assertEqual(st_ok, 200)
                trash_id = res_ok["trashed"]["trash_id"]
                self.assertFalse(alpha_dir.exists())
                self.assertTrue((ws / "_trash" / trash_id).is_dir())
                self.assertNotIn("alpha_proj", [p["name"] for p in res_ok["projects"]])

                # Restore brings alpha_proj back byte-identical!
                st_rest, _ = _http_json(f"{base}/api/projects/restore", method="POST", body={"trash_id": trash_id})
                self.assertEqual(st_rest, 200)
                self.assertTrue(alpha_proj.is_file())
                self.assertEqual(alpha_proj.read_bytes(), alpha_bytes)

                # Permanent delete refuses on active (non-trashed) project
                st_pfail, _ = _http_json(
                    f"{base}/api/projects/permanent-delete",
                    method="POST",
                    body={"trash_id": "alpha_proj", "confirm": True, "confirm_name": "alpha_proj"},
                )
                self.assertEqual(st_pfail, 400)

                # Trash again, then permanent delete requires its own second confirmation
                st_ok2, res_ok2 = _http_json(
                    f"{base}/api/projects/trash",
                    method="POST",
                    body={"project": "alpha_proj", "confirm": True, "confirm_name": "alpha_proj"},
                )
                self.assertEqual(st_ok2, 200)
                trash_id2 = res_ok2["trashed"]["trash_id"]

                st_pbad, _ = _http_json(
                    f"{base}/api/projects/permanent-delete",
                    method="POST",
                    body={"trash_id": trash_id2, "confirm": True, "confirm_name": "wrong"},
                )
                self.assertEqual(st_pbad, 400)

                st_pgood, _ = _http_json(
                    f"{base}/api/projects/permanent-delete",
                    method="POST",
                    body={"trash_id": trash_id2, "confirm": True, "confirm_name": "alpha_proj"},
                )
                self.assertEqual(st_pgood, 200)
                self.assertFalse((ws / "_trash" / trash_id2).exists())
            finally:
                srv.shutdown()
                srv.server_close()

            # Verify audit log recorded TRASH, RESTORE, PERMANENT_DELETE
            log_txt = get_ops_log_path(ws).read_text(encoding="utf-8")
            self.assertIn("TRASH", log_txt)
            self.assertIn("RESTORE", log_txt)
            self.assertIn("PERMANENT_DELETE", log_txt)
            self.assertIn("alpha_proj", log_txt)

    def test_85_provider_api_keys_masking_precedence_and_test_connection(self) -> None:
        """Test 85: Keys store masking (<=4 chars), env precedence, Muse Base URL, and stubbed 200/401 Test Connection."""
        saved_env = self._clean_provider_env()
        stub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubProviderHandler)
        stub_port = stub.server_address[1]
        stub_t = threading.Thread(target=stub.serve_forever, daemon=True)
        stub_t.start()
        try:
            with tempfile.TemporaryDirectory(prefix="cutforge_t85_") as td:
                os.environ["CUTFORGE_APP_DATA_DIR"] = td
                os.environ["CUTFORGE_GEMINI_BASE_URL"] = f"http://127.0.0.1:{stub_port}"
                os.environ["CUTFORGE_OPENAI_BASE_URL"] = f"http://127.0.0.1:{stub_port}"

                # Masking never shows more than last 4 chars
                self.assertEqual(mask_api_key("sk-supersecret-1234"), "••••••••1234")
                self.assertEqual(mask_api_key("abcd"), "••••")

                # Save keys for Gemini & Muse (with custom Base URL)
                st_g = set_provider_key("gemini", _StubProviderHandler.valid_key)
                self.assertEqual(st_g["source"], "from Settings")
                self.assertTrue(st_g["masked_key"].endswith("9999"))
                self.assertNotIn(_StubProviderHandler.valid_key, json.dumps(st_g))

                st_m = set_provider_key("muse", _StubProviderHandler.valid_key, base_url=f"http://127.0.0.1:{stub_port}")
                self.assertEqual(st_m["base_url"], f"http://127.0.0.1:{stub_port}")

                # Test Connection PASS on valid key (200)
                tr_ok = test_provider_connection("gemini")
                self.assertTrue(tr_ok.ok, tr_ok.message)
                self.assertEqual(tr_ok.status_code, 200)

                tr_muse = test_provider_connection("muse")
                self.assertTrue(tr_muse.ok, tr_muse.message)

                # Test Connection plain-language FAIL on 401 (no stack trace)
                set_provider_key("openai", "bad-openai-key-0000")
                tr_bad = test_provider_connection("openai")
                self.assertFalse(tr_bad.ok)
                self.assertEqual(tr_bad.status_code, 401)
                self.assertIn("401", tr_bad.message)
                self.assertNotIn("Traceback", tr_bad.message)
                self.assertNotIn("bad-openai-key-0000", tr_bad.message)

                # Env-var override wins over stored Settings key & reports source correctly
                os.environ["GEMINI_API_KEY"] = "env-override-key-7777"
                st_env = get_provider_public_status("gemini")
                self.assertEqual(st_env["source"], "from environment")
                self.assertTrue(st_env["masked_key"].endswith("7777"))
                self.assertEqual(resolve_provider_key("gemini").api_key, "env-override-key-7777")

                # `format_config_check` never reveals full key
                chk_txt = format_config_check()
                self.assertIn("CONFIGURED", chk_txt)
                self.assertIn("from environment", chk_txt)
                self.assertNotIn("env-override-key-7777", chk_txt)
                self.assertNotIn(_StubProviderHandler.valid_key, chk_txt)

                # Remove stored key
                os.environ.pop("GEMINI_API_KEY", None)
                rem = remove_provider_key("gemini")
                self.assertFalse(rem["configured"])
                self.assertEqual(rem["source"], "not configured")

                # Verify shared UI utilities load before inline script with zero undefined calls or missing DOM IDs
                from cutforge.capture_ui import CAPTURE_HTML
                from cutforge.ui_utils import audit_ui_script_scope

                audit = audit_ui_script_scope(CAPTURE_HTML)
                self.assertTrue(audit["ok"], f"UI scope audit failed: {audit}")
        finally:
            stub.shutdown()
            stub.server_close()
            self._restore_env(saved_env)

    def test_86_canary_key_leak_test(self) -> None:
        """Test 86: Canary API key stored in Settings never leaks into drafts, projects, reports, logs, or exports."""
        saved_env = self._clean_provider_env()
        canary = "CANARY_KEY_V29_NEVER_LEAK_847291"
        try:
            with tempfile.TemporaryDirectory(prefix="cutforge_t86_") as td:
                root = Path(td)
                app_data = root / "isolated_appdata"
                ws = root / "workspace"
                ws.mkdir(parents=True)
                os.environ["CUTFORGE_APP_DATA_DIR"] = str(app_data)

                set_provider_key("gemini", canary)
                set_provider_key("openai", canary)
                self.assertTrue(get_provider_keys_path().is_file())
                # Verify store is strictly outside workspace & repo
                with self.assertRaises(ValueError):
                    get_provider_keys_path().relative_to(ws)
                with self.assertRaises(ValueError):
                    get_provider_keys_path().relative_to(REPO_ROOT)

                # Exercise generation (explicit mock), project trash/restore ops log, and bank backup export
                # Place raw test input outside ws so ws contains ONLY CutForge-produced outputs
                req_path = root / "sample.request.json"
                req_path.write_text(
                    json.dumps(
                        {
                            "template": "short",
                            "title": "Canary Hygiene Check",
                            "prompt": f"Check redaction even if someone echoes {canary} in prompt.",
                            "provider": "mock",
                            "target_minutes": 0.5,
                            "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                draft_dir = generate_draft(req_path, out_dir=ws / "canary.draft")
                self.assertTrue(draft_dir.is_dir())

                # Create & trash a project so _cutforge_ops.log is written
                pdir = ws / "p_canary"
                pdir.mkdir()
                (pdir / "project.json").write_text(
                    json.dumps({"title": "P Canary", "segments": []}), encoding="utf-8"
                )
                meta = trash_project(ws, "p_canary", confirm=True, confirm_name="p_canary")
                restore_trashed_project(ws, meta["trash_id"])

                # Export bank backup
                db_p = ws / "bank" / "bank.db"
                import_registry(SEED_BANK_PATH, db_path=db_p)
                bkp_zip = ws / "bank_backup.zip"
                export_bank_backup(bkp_zip, db_path=db_p)

                # Assert canary string appears in ZERO files inside workspace (including ZIP contents!)
                for fp in ws.rglob("*"):
                    if not fp.is_file():
                        continue
                    if fp.suffix.lower() == ".zip":
                        with zipfile.ZipFile(fp, "r") as zf:
                            for member in zf.namelist():
                                content = zf.read(member).decode("utf-8", errors="ignore")
                                self.assertNotIn(canary, content, f"Canary leaked inside ZIP {fp}:{member}")
                    else:
                        content = fp.read_text(encoding="utf-8", errors="ignore")
                        self.assertNotIn(canary, content, f"Canary leaked into {fp}")
        finally:
            self._restore_env(saved_env)

    def test_87_no_silent_fallback_and_provider_stamping(self) -> None:
        """Test 87: Unconfigured real provider refuses with NO draft; explicit mock stamps MOCK; stubbed Gemini stamps Gemini."""
        saved_env = self._clean_provider_env()
        stub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubProviderHandler)
        stub_port = stub.server_address[1]
        stub_t = threading.Thread(target=stub.serve_forever, daemon=True)
        stub_t.start()
        try:
            with tempfile.TemporaryDirectory(prefix="cutforge_t87_") as td:
                root = Path(td)
                os.environ["CUTFORGE_APP_DATA_DIR"] = str(root / "appdata")
                ws = root / "ws"
                ws.mkdir()

                # 1. Gemini selected with NO key -> refuses with named error and creates NO draft!
                req_path = ws / "no_key.request.json"
                req_path.write_text(
                    json.dumps(
                        {
                            "template": "short",
                            "title": "Should Refuse",
                            "prompt": "Make a short explainer.",
                            "provider": "gemini",
                            "target_minutes": 0.5,
                            "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
                        }
                    ),
                    encoding="utf-8",
                )
                draft_target = ws / "no_key.draft"
                with self.assertRaises(ProviderAuthError) as ctx:
                    generate_draft(req_path, out_dir=draft_target)
                self.assertIn("Gemini", str(ctx.exception))
                self.assertIn("Settings", str(ctx.exception))
                self.assertFalse(draft_target.exists(), "Unconfigured provider must create NO draft folder!")

                # Movie planner also refuses with NO draft
                movie_target = ws / "movie_refused"
                with self.assertRaises(ProviderAuthError):
                    plan_movie("Cyborg takeover", provider="gemini", out_dir=movie_target)
                self.assertFalse(movie_target.exists())

                # Studio config NEVER silently defaults to mock
                ctrl = CaptureUIController(workspace_dir=ws, bank_auto_seed=False)
                cfg = ctrl.studio_gen.get_config()
                self.assertNotEqual(cfg["default_provider"], "mock")

                # 2. Explicit mock stamps MOCK in script.md and records mock provider/model
                mock_draft = generate_draft(req_path, provider_override="mock", out_dir=ws / "mock.draft")
                md_mock = (mock_draft / "script.md").read_text(encoding="utf-8")
                rep_mock = json.loads((mock_draft / "generation-report.json").read_text(encoding="utf-8"))
                self.assertIn("MOCK DRAFT", md_mock)
                self.assertIn("`mock`", md_mock)
                self.assertEqual(rep_mock["provider"], "mock")
                self.assertTrue(rep_mock["is_mock"])

                # 3. Stubbed real Gemini run names Gemini & model in draft header (NOT mock)
                set_provider_key("gemini", _StubProviderHandler.valid_key)
                os.environ["CUTFORGE_GEMINI_BASE_URL"] = f"http://127.0.0.1:{stub_port}"
                gem_draft = generate_draft(req_path, provider_override="gemini", out_dir=ws / "gem.draft")
                md_gem = (gem_draft / "script.md").read_text(encoding="utf-8")
                rep_gem = json.loads((gem_draft / "generation-report.json").read_text(encoding="utf-8"))
                self.assertNotIn("MOCK DRAFT", md_gem)
                self.assertIn("`gemini`", md_gem)
                self.assertEqual(rep_gem["provider"], "gemini")
                self.assertFalse(rep_gem["is_mock"])
        finally:
            stub.shutdown()
            stub.server_close()
            self._restore_env(saved_env)

    def test_88_bank_from_clip_complete_pair(self) -> None:
        """Test 88: Fixture clip (face + clean speech) banks COMPLETE pair with plate, mouth_box, voice ref & clip provenance."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t88_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            clip_mp4 = _make_face_clip(root, root / "correspondent.mp4", with_speech=True, with_face=True)

            res = bank_from_video_clip(
                clip_mp4,
                name="Field Correspondent",
                gender="female",
                db_path=db_path,
            )
            rec = res["character"]
            comp = res["completeness"]
            self.assertEqual(comp["status"], "COMPLETE")
            self.assertTrue(comp["complete"])
            self.assertFalse(res["voice_missing"])
            self.assertTrue(Path(res["plate_path"]).is_file())
            self.assertIsNotNone(rec.mouth_box)
            self.assertTrue(Path(res["voice_ref_path"]).is_file())
            self.assertGreater(res["voice_ref_duration"], 1.5)
            self.assertIsNotNone(res["voice_ref_loudness_lufs"])
            self.assertEqual(rec.source_kind, "clip")
            self.assertEqual(rec.source_clip_name, "correspondent.mp4")
            self.assertTrue(bool(rec.source_clip_sha256))

            # Reload from SQLite to confirm persistence
            reloaded = get_character(rec.id, db_path=db_path)
            self.assertEqual(reloaded.source_kind, "clip")
            self.assertEqual(reloaded.voice_ref_duration, rec.voice_ref_duration)
            self.assertIsNotNone(reloaded.mouth_box)

    def test_89_bank_from_clip_silent_faceless_and_audio_only(self) -> None:
        """Test 89: Silent clip -> face-only INCOMPLETE; faceless clip -> refuses; audio-only -> voice-only INCOMPLETE."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t89_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"

            # 1. Silent clip -> face-only INCOMPLETE naming voice missing
            silent_mp4 = _make_face_clip(root, root / "silent_anchor.mp4", with_speech=False, with_face=True)
            res_silent = bank_from_video_clip(silent_mp4, name="Silent Anchor", gender="male", db_path=db_path)
            self.assertTrue(res_silent["voice_missing"])
            self.assertEqual(res_silent["completeness"]["status"], "INCOMPLETE")
            self.assertTrue(any("voice" in m.lower() for m in res_silent["completeness"]["missing"]))
            self.assertIsNone(res_silent["voice_ref_path"])

            # 2. Faceless clip -> refuses cleanly and creates NO pair
            faceless_mp4 = _make_face_clip(root, root / "landscape_only.mp4", with_speech=True, with_face=False)
            before_ids = {c.id for c, _ in list_characters(db_path=db_path)}
            with self.assertRaises(ClipFaceNotFoundError):
                bank_from_video_clip(faceless_mp4, name="Faceless Ghost", gender="male", db_path=db_path)
            after_ids = {c.id for c, _ in list_characters(db_path=db_path)}
            self.assertEqual(before_ids, after_ids)

            # 3. Audio-only flow -> voice-only INCOMPLETE naming avatar/face missing
            wav = write_speech_like_wav(root / "radio_host.wav", duration=3.2)
            res_audio = bank_voice_from_audio(wav, name="Radio Host", gender="male", db_path=db_path)
            self.assertEqual(res_audio["completeness"]["status"], "INCOMPLETE")
            self.assertTrue(any("avatar" in m.lower() for m in res_audio["completeness"]["missing"]))
            self.assertEqual(res_audio["character"].source_kind, "audio")
            self.assertGreater(res_audio["voice_ref_duration"], 1.5)

    def test_90_bank_registry_backup_export_wipe_restore_and_adds_only(self) -> None:
        """Test 90: Bank export -> wipe -> import restores all pairs & assets; re-import is strictly adds-only."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t90_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            import_registry(SEED_BANK_PATH, db_path=db_path)

            # Add one clip-derived pair with real local plate + voice reference assets
            clip_mp4 = _make_face_clip(root, root / "backup_actor.mp4", with_speech=True, with_face=True)
            clip_res = bank_from_video_clip(clip_mp4, name="Backup Actor", gender="female", db_path=db_path)
            actor_id = clip_res["character"].id
            orig_plate_bytes = Path(clip_res["plate_path"]).read_bytes()

            orig_count = len(list_characters(db_path=db_path, include_retired=True))
            self.assertEqual(orig_count, 15)  # 14 seed + 1 clip-derived

            # Export portable ZIP backup
            bkp_zip = root / "portable_bank_backup.zip"
            exp = export_bank_backup(bkp_zip, db_path=db_path)
            self.assertEqual(exp["pair_count"], 15)
            self.assertGreaterEqual(exp["asset_count"], 2)  # front.png + voice_ref.wav

            # Wipe DB and bank assets completely
            shutil.rmtree(root / "bank")
            self.assertFalse(db_path.exists())

            # Import restores all 15 pairs + assets intact
            imp1 = import_bank_backup(bkp_zip, db_path=db_path)
            self.assertEqual(imp1["added_count"], 15)
            self.assertEqual(imp1["skipped_count"], 0)
            self.assertGreaterEqual(imp1["restored_assets"], 2)
            self.assertEqual(len(list_characters(db_path=db_path, include_retired=True)), 15)
            self.assertEqual(Path(clip_res["plate_path"]).read_bytes(), orig_plate_bytes)

            # Re-import over populated registry: strictly ADDS-ONLY (0 added, 15 skipped, nothing overwritten)
            imp2 = import_bank_backup(bkp_zip, db_path=db_path)
            self.assertEqual(imp2["added_count"], 0)
            self.assertEqual(imp2["skipped_count"], 15)
            self.assertEqual(len(list_characters(db_path=db_path, include_retired=True)), 15)
            self.assertEqual(get_character(actor_id, db_path=db_path).source_kind, "clip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
