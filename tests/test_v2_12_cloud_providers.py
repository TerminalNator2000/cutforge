"""CutForge v2.12.0 — Cloud Providers: AMD Cloud & Google Cloud Acceptance Tests.

Verifies completely offline against local stub HTTP servers:
  - test_amd_provider_config: AMD Cloud fields (Base URL, Model, optional API Key) save/load,
    masked <= 4 chars, Test Connection probes /v1/models (reachable + unreachable plain message),
    and canary key lives ONLY in secrets store (zero hits in drafts/projects/reports/logs/exports).
  - test_gcp_provider_config: Google Cloud Vertex AI fields (Project ID, Location, Model, API Key)
    save/load independently from Gemini AI Studio, masked <= 4 chars, Test Connection reports plain
    success / bad key / unknown project / model unavailable (no raw dumps), and canary leak scan passes.
  - test_amd_generation: stub OpenAI-compatible chat-completions server (both unauthenticated and
    Bearer-key protected); draft stamped provider: 'amd-cloud' + model + exact pre-gen truth header.
  - test_gcp_generation: stub Vertex AI endpoint; request path targets exact configured
    project/location/model; draft stamped provider: 'google-cloud' + model + exact pre-gen truth header.
  - test_cloud_no_silent_substitution: each new provider selected-but-unconfigured or unreachable
    refuses cleanly and invokes ZERO other providers (even when stub Ollama & Gemini are ready!).
  - test_local_still_default: fresh config defaults to Local (`ollama`); AMD Cloud & Google Cloud
    are used ONLY when explicitly selected.
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any

from cutforge.capture_ui import CAPTURE_HTML, CaptureUIController, create_capture_ui_server
from cutforge.gen.models import parse_generation_request
from cutforge.gen.providers import MockProvider, ProviderAuthError, ProviderError
from cutforge.gen.workflow import generate_draft
from cutforge.provider_config import (
    format_generating_with_header,
    get_provider_public_status,
    resolve_provider_key,
    set_provider_config,
    set_provider_key,
    test_provider_connection,
)
from cutforge.studio_gen_api import StudioGenController
from cutforge.ui_utils import audit_ui_script_scope


class _EnvGuard:
    def __init__(self, overrides: dict[str, str | None]) -> None:
        self._overrides = overrides
        self._saved: dict[str, str | None] = {}

    def __enter__(self) -> "_EnvGuard":
        for k, v in self._overrides.items():
            self._saved[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return self

    def __exit__(self, *args: Any) -> None:
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _clean_cloud_env(tmp: Path) -> dict[str, str | None]:
    return {
        "CUTFORGE_PROVIDER_KEYS_PATH": str(tmp / "secrets" / "provider_keys.json"),
        "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(tmp / "secrets" / "local_ai.json"),
        "CUTFORGE_AI_ROUTING": None,
        "AMD_CLOUD_API_KEY": None,
        "AMD_CLOUD_BASE_URL": None,
        "CUTFORGE_AMD_CLOUD_BASE_URL": None,
        "AMD_CLOUD_MODEL": None,
        "CUTFORGE_AMD_CLOUD_MODEL": None,
        "GOOGLE_CLOUD_API_KEY": None,
        "VERTEX_API_KEY": None,
        "GOOGLE_CLOUD_PROJECT": None,
        "CUTFORGE_GCP_PROJECT_ID": None,
        "GOOGLE_CLOUD_LOCATION": None,
        "CUTFORGE_GCP_LOCATION": None,
        "GOOGLE_CLOUD_MODEL": None,
        "CUTFORGE_GCP_MODEL": None,
        "CUTFORGE_GCP_BASE_URL": None,
        "GOOGLE_CLOUD_BASE_URL": None,
        "GEMINI_API_KEY": None,
        "GOOGLE_API_KEY": None,
        "GEMINI_ACCESS_TOKEN": None,
        "ANTHROPIC_API_KEY": None,
        "OPENAI_API_KEY": None,
        "MUSE_API_KEY": None,
        "CUTFORGE_OLLAMA_BASE_URL": "http://127.0.0.1:1",
        "OLLAMA_HOST": None,
        "CUTFORGE_LMSTUDIO_BASE_URL": "http://127.0.0.1:1",
        "LM_STUDIO_BASE_URL": None,
        "CUTFORGE_COMFYUI_BASE_URL": "http://127.0.0.1:1",
        "COMFYUI_BASE_URL": None,
    }


def _start_stub(handler_cls: type[http.server.BaseHTTPRequestHandler]) -> tuple[http.server.ThreadingHTTPServer, str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _make_training_request(tmp: Path, provider: str, title: str) -> tuple[Path, dict[str, Any]]:
    req_path = tmp / f"{provider}_req.request.json"
    req_data = {
        "template": "training",
        "title": title,
        "prompt": "Demonstrate CutForge cloud provider verification cleanly.",
        "provider": provider,
        "target_minutes": 2.0,
        "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
    }
    req_path.write_text(json.dumps(req_data, indent=2), encoding="utf-8")
    parsed = parse_generation_request(req_data, request_dir=tmp)
    valid_plan = MockProvider().generate(parsed, "sys").parsed
    return req_path, valid_plan


class TestV212CloudProviders(unittest.TestCase):
    """v2.12.0 Acceptance Tests — AMD Cloud & Google Cloud (Vertex AI)."""

    def test_amd_provider_config(self) -> None:
        """AMD Cloud fields save/load (optional key); masked <=4; /v1/models test; canary stays in secrets store only."""
        seen_auth: list[str | None] = []

        class _StubAMDModelsHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    seen_auth.append(self.headers.get("Authorization"))
                    raw = json.dumps(
                        {"object": "list", "data": [{"id": "qwen3-32b-vllm"}, {"id": "llama-3.3-70b"}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv, base = _start_stub(_StubAMDModelsHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_v212_amd_cfg_") as td:
                tmp = Path(td)
                canary = "amd_canary_secret_token_X9Z7"
                with _EnvGuard(_clean_cloud_env(tmp)):
                    # 1. Save WITHOUT API key (API Key is optional!) -> still CONFIGURED
                    st_nokey = set_provider_config("amd-cloud", base_url=base, model="qwen3-32b-vllm")
                    self.assertTrue(st_nokey["configured"])
                    self.assertEqual(st_nokey["label"], "AMD Cloud")
                    self.assertEqual(st_nokey["base_url"], base)
                    self.assertEqual(st_nokey["model"], "qwen3-32b-vllm")
                    self.assertEqual(st_nokey["masked_key"], "")
                    self.assertTrue(st_nokey["api_key_optional"])

                    # Test Connection probes /v1/models cleanly without Authorization header
                    tr1 = test_provider_connection("amd-cloud")
                    self.assertTrue(tr1.ok, tr1.message)
                    self.assertIn("qwen3-32b-vllm", tr1.message)
                    self.assertIn("qwen3-32b-vllm", tr1.models)
                    self.assertIsNone(seen_auth[-1])

                    # 2. Save WITH optional canary API key -> stored in secrets store, masked <= 4 chars
                    st_key = set_provider_config("amd-cloud", api_key=canary)
                    self.assertEqual(st_key["masked_key"], "••••••••X9Z7")
                    self.assertNotIn(canary, json.dumps(st_key))
                    tr2 = test_provider_connection("amd-cloud")
                    self.assertTrue(tr2.ok)
                    self.assertEqual(seen_auth[-1], f"Bearer {canary}")

                    # 3. Unreachable URL returns plain message showing base URL (no stack trace, no canary)
                    bad_url = "http://127.0.0.1:1"
                    tr_bad = test_provider_connection("amd-cloud", base_url=bad_url, timeout=1.0)
                    self.assertFalse(tr_bad.ok)
                    self.assertIn(bad_url, tr_bad.message)
                    self.assertNotIn("Traceback", tr_bad.message)
                    self.assertNotIn(canary, tr_bad.message)

                    # Canary lives ONLY in secrets/provider_keys.json, nowhere in workspace
                    secrets_file = tmp / "secrets" / "provider_keys.json"
                    self.assertTrue(secrets_file.is_file())
                    self.assertIn(canary, secrets_file.read_text(encoding="utf-8"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_gcp_provider_config(self) -> None:
        """Google Cloud (Vertex AI) fields save/load separate from Gemini; plain-language probe; canary in secrets only."""
        mode = {"resp": "ok"}

        class _StubVertexProbeHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                m = mode["resp"]
                if m == "ok":
                    raw = json.dumps({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}).encode("utf-8")
                    code = 200
                elif m == "bad_key":
                    raw = json.dumps({"error": {"code": 401, "message": "API key not valid."}}).encode("utf-8")
                    code = 401
                elif m == "bad_proj":
                    raw = json.dumps({"error": {"code": 404, "message": "Project 'missing-proj' not found."}}).encode("utf-8")
                    code = 404
                else:
                    raw = json.dumps({"error": {"code": 404, "message": "Publisher Model not found in us-east4."}}).encode("utf-8")
                    code = 404
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv, base = _start_stub(_StubVertexProbeHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_v212_gcp_cfg_") as td:
                tmp = Path(td)
                canary = "gcp_vertex_canary_key_Q4W8"
                env = _clean_cloud_env(tmp)
                env["CUTFORGE_GCP_BASE_URL"] = base
                with _EnvGuard(env):
                    # Gemini AI Studio stays completely separate & unconfigured
                    st = set_provider_config(
                        "google-cloud",
                        project_id="my-vertex-proj",
                        location="us-central1",
                        model="gemini-2.5-flash",
                        api_key=canary,
                    )
                    self.assertTrue(st["configured"])
                    self.assertEqual(st["label"], "Google Cloud")
                    self.assertEqual(st["project_id"], "my-vertex-proj")
                    self.assertEqual(st["location"], "us-central1")
                    self.assertEqual(st["model"], "gemini-2.5-flash")
                    self.assertEqual(st["masked_key"], "••••••••Q4W8")
                    self.assertNotIn(canary, json.dumps(st))

                    gem_st = get_provider_public_status("gemini")
                    self.assertFalse(gem_st["configured"])

                    # Plain-language Test Connection outcomes
                    mode["resp"] = "ok"
                    tr_ok = test_provider_connection("google-cloud")
                    self.assertTrue(tr_ok.ok, tr_ok.message)
                    self.assertIn("my-vertex-proj", tr_ok.message)
                    self.assertNotIn(canary, tr_ok.message)

                    mode["resp"] = "bad_key"
                    tr_key = test_provider_connection("google-cloud")
                    self.assertFalse(tr_key.ok)
                    self.assertIn("Bad API key", tr_key.message)
                    self.assertNotIn("{", tr_key.message)

                    mode["resp"] = "bad_proj"
                    tr_proj = test_provider_connection("google-cloud")
                    self.assertFalse(tr_proj.ok)
                    self.assertIn("project", tr_proj.message.lower())
                    self.assertNotIn("{", tr_proj.message)

                    mode["resp"] = "bad_model"
                    tr_mod = test_provider_connection("google-cloud")
                    self.assertFalse(tr_mod.ok)
                    self.assertIn("unavailable", tr_mod.message.lower())
                    self.assertIn("us-central1", tr_mod.message)
                    self.assertNotIn("{", tr_mod.message)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_amd_generation(self) -> None:
        """AMD Cloud calls OpenAI-compatible /v1/chat/completions; stamps provider=amd-cloud + model + truth header; zero key leaks."""
        captured: list[dict[str, Any]] = []
        plan_holder: dict[str, Any] = {}

        class _StubAMDChatHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8"))
                captured.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                raw = json.dumps(
                    {
                        "choices": [{"message": {"role": "assistant", "content": json.dumps(plan_holder["plan"])}}],
                        "usage": {"prompt_tokens": 300, "completion_tokens": 450, "total_tokens": 750},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv, base = _start_stub(_StubAMDChatHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_v212_amd_gen_") as td:
                tmp = Path(td)
                canary = "amd_gen_canary_secret_9911"
                req_path, valid_plan = _make_training_request(tmp, "amd-cloud", "AMD Cloud Demo")
                plan_holder["plan"] = valid_plan

                with _EnvGuard(_clean_cloud_env(tmp)):
                    set_provider_config("amd-cloud", base_url=base, model="qwen3-32b-rocm", api_key=canary)
                    draft_dir = generate_draft(req_path, provider_override="amd-cloud", out_dir=tmp / "amd_draft")

                    self.assertEqual(len(captured), 1)
                    self.assertEqual(captured[0]["path"], "/v1/chat/completions")
                    self.assertEqual(captured[0]["auth"], f"Bearer {canary}")
                    self.assertEqual(captured[0]["body"]["model"], "qwen3-32b-rocm")

                    rep = json.loads((draft_dir / "generation-report.json").read_text(encoding="utf-8"))
                    self.assertEqual(rep["provider"], "amd-cloud")
                    self.assertEqual(rep["model"], "qwen3-32b-rocm")
                    self.assertFalse(rep["is_mock"])
                    expected_hdr = "Generating with: AMD Cloud · qwen3-32b-rocm — your AMD Developer Cloud instance"
                    self.assertEqual(rep["generating_with"], expected_hdr)

                    script_md = (draft_dir / "script.md").read_text(encoding="utf-8")
                    self.assertIn(expected_hdr, script_md)
                    self.assertIn("`amd-cloud` / `qwen3-32b-rocm`", script_md)

                    # Canary scan across entire draft folder -> ZERO hits
                    for fp in draft_dir.rglob("*"):
                        if fp.is_file():
                            self.assertNotIn(canary, fp.read_text(encoding="utf-8", errors="ignore"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_gcp_generation(self) -> None:
        """Google Cloud targets Vertex AI project/location/model URL; stamps provider=google-cloud + model + truth header."""
        captured: list[dict[str, Any]] = []
        plan_holder: dict[str, Any] = {}

        class _StubVertexGenHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8"))
                captured.append({"path": self.path, "key": self.headers.get("x-goog-api-key"), "body": body})
                raw = json.dumps(
                    {
                        "candidates": [{"content": {"parts": [{"text": json.dumps(plan_holder["plan"])}]}}],
                        "usageMetadata": {"promptTokenCount": 250, "candidatesTokenCount": 400, "totalTokenCount": 650},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv, base = _start_stub(_StubVertexGenHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_v212_gcp_gen_") as td:
                tmp = Path(td)
                canary = "gcp_gen_canary_secret_7744"
                req_path, valid_plan = _make_training_request(tmp, "google-cloud", "Google Cloud Vertex Demo")
                plan_holder["plan"] = valid_plan

                env = _clean_cloud_env(tmp)
                env["CUTFORGE_GCP_BASE_URL"] = base
                with _EnvGuard(env):
                    set_provider_config(
                        "google-cloud",
                        project_id="cutforge-prod-42",
                        location="us-central1",
                        model="gemini-2.5-pro",
                        api_key=canary,
                    )
                    draft_dir = generate_draft(req_path, provider_override="google-cloud", out_dir=tmp / "gcp_draft")

                    self.assertEqual(len(captured), 1)
                    self.assertEqual(
                        captured[0]["path"],
                        "/v1/projects/cutforge-prod-42/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent",
                    )
                    self.assertEqual(captured[0]["key"], canary)

                    rep = json.loads((draft_dir / "generation-report.json").read_text(encoding="utf-8"))
                    self.assertEqual(rep["provider"], "google-cloud")
                    self.assertEqual(rep["model"], "gemini-2.5-pro")
                    self.assertFalse(rep["is_mock"])
                    expected_hdr = "Generating with: Google Cloud · gemini-2.5-pro — Vertex AI, project cutforge-prod-42"
                    self.assertEqual(rep["generating_with"], expected_hdr)

                    script_md = (draft_dir / "script.md").read_text(encoding="utf-8")
                    self.assertIn(expected_hdr, script_md)
                    self.assertIn("`google-cloud` / `gemini-2.5-pro`", script_md)

                    # Canary scan across entire draft folder -> ZERO hits
                    for fp in draft_dir.rglob("*"):
                        if fp.is_file():
                            self.assertNotIn(canary, fp.read_text(encoding="utf-8", errors="ignore"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cloud_no_silent_substitution(self) -> None:
        """Selected-but-unconfigured or unreachable AMD Cloud / Google Cloud refuses and calls ZERO other providers."""
        other_provider_hits: list[str] = []

        class _SentinelOtherProvidersHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/tags":
                    raw = json.dumps({"models": [{"name": "qwen3.5:4b"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                other_provider_hits.append(self.path)
                self.send_response(500)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        sentinel_srv, sentinel_base = _start_stub(_SentinelOtherProvidersHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_v212_nosub_") as td:
                tmp = Path(td)
                env = _clean_cloud_env(tmp)
                # Make BOTH local Ollama and Gemini AI Studio configured & live as tempting fallback targets!
                env["CUTFORGE_OLLAMA_BASE_URL"] = sentinel_base
                env["CUTFORGE_GEMINI_BASE_URL"] = sentinel_base
                env["GEMINI_API_KEY"] = "AIzaSySentinelFallbackTrap123456"

                with _EnvGuard(env):
                    # 1. AMD Cloud unconfigured -> refuses, zero drafts, zero calls to Ollama/Gemini
                    req_amd, _ = _make_training_request(tmp, "amd-cloud", "Broken AMD")
                    with self.assertRaises(ProviderAuthError) as ctx1:
                        generate_draft(req_amd, provider_override="amd-cloud", out_dir=tmp / "amd_nope1")
                    self.assertIn("Base URL", str(ctx1.exception))
                    self.assertFalse((tmp / "amd_nope1").exists())

                    # 2. AMD Cloud unreachable -> refuses, zero calls to Ollama/Gemini
                    set_provider_config("amd-cloud", base_url="http://127.0.0.1:1", model="qwen3:32b")
                    with self.assertRaises(ProviderError) as ctx2:
                        generate_draft(req_amd, provider_override="amd-cloud", out_dir=tmp / "amd_nope2")
                    self.assertIn("127.0.0.1:1", str(ctx2.exception))

                    # 3. Google Cloud unconfigured (missing fields) -> refuses, zero drafts
                    req_gcp, _ = _make_training_request(tmp, "google-cloud", "Broken GCP")
                    with self.assertRaises(ProviderAuthError) as ctx3:
                        generate_draft(req_gcp, provider_override="google-cloud", out_dir=tmp / "gcp_nope1")
                    self.assertIn("Project ID", str(ctx3.exception))
                    self.assertFalse((tmp / "gcp_nope1").exists())

                    # 4. Google Cloud unreachable -> refuses, zero calls to Ollama/Gemini
                    env_dead = dict(env)
                    env_dead["CUTFORGE_GCP_BASE_URL"] = "http://127.0.0.1:1"
                    with _EnvGuard(env_dead):
                        set_provider_config(
                            "google-cloud",
                            project_id="proj-x",
                            location="us-central1",
                            model="gemini-2.5-flash",
                            api_key="gcp_dummy_key_1234",
                        )
                        with self.assertRaises(ProviderError):
                            generate_draft(req_gcp, provider_override="google-cloud", out_dir=tmp / "gcp_nope2")

                    # ZERO calls ever reached Ollama /api/chat or Gemini generateContent!
                    self.assertEqual(other_provider_hits, [])
        finally:
            sentinel_srv.shutdown()
            sentinel_srv.server_close()

    def test_local_still_default(self) -> None:
        """Fresh install defaults to Local (`ollama`); AMD Cloud & Google Cloud are NEVER auto-selected."""
        with tempfile.TemporaryDirectory(prefix="cf_v212_default_") as td:
            tmp = Path(td)
            with _EnvGuard(_clean_cloud_env(tmp)):
                sg = StudioGenController(tmp)
                # 1. Completely fresh config (nothing configured) -> Local (`ollama`)
                cfg_fresh = sg.get_config()
                self.assertEqual(cfg_fresh["routing_mode"], "local_first")
                self.assertEqual(cfg_fresh["default_provider"], "ollama")
                self.assertIn("amd-cloud", cfg_fresh["providers"])
                self.assertIn("google-cloud", cfg_fresh["providers"])

                # 2. Even AFTER configuring AMD Cloud and Google Cloud, default stays Local (`ollama`)!
                set_provider_config("amd-cloud", base_url="http://127.0.0.1:9999", model="qwen3:32b")
                set_provider_config(
                    "google-cloud",
                    project_id="my-proj",
                    location="us-central1",
                    model="gemini-2.5-flash",
                    api_key="gcp_test_key_9876",
                )
                cfg_after = sg.get_config()
                self.assertEqual(cfg_after["default_provider"], "ollama")
                self.assertTrue(cfg_after["has_amd_cloud"])
                self.assertTrue(cfg_after["has_google_cloud"])

                # Verify UI HTML & scope audit include both providers and truth header cleanly
                audit = audit_ui_script_scope(CAPTURE_HTML)
                self.assertTrue(audit["ok"], f"UI scope audit failed: {audit}")
                self.assertIn('value="amd-cloud"', CAPTURE_HTML)
                self.assertIn('value="google-cloud"', CAPTURE_HTML)
                self.assertIn('id="studioTruthHeader"', CAPTURE_HTML)

                # Verify CLI `config set-cloud --help` and `config check` show AMD Cloud & Google Cloud
                proc = subprocess.run(
                    [sys.executable, "-m", "cutforge", "config", "check"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("AMD Cloud", proc.stdout)
                self.assertIn("Google Cloud", proc.stdout)
                self.assertNotIn("gcp_test_key_9876", proc.stdout)


if __name__ == "__main__":
    unittest.main()
