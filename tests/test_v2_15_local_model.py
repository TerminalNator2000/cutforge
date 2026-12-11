"""CutForge v2.14.1 tests — Reliable Local Ollama Qwen discovery, selection, `model check`,
no-silent-fallback, provider/model stamping, and unified `local` defaults.

All 8 tests run strictly against a local stubbed Ollama HTTP server (`ThreadingHTTPServer`)
with zero external network calls and zero real LLM invocations.
"""

from __future__ import annotations

import http.server
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cutforge.capture_ui import CAPTURE_HTML, CaptureUIController  # noqa: E402
from cutforge.cli import build_parser  # noqa: E402
from cutforge.gen.compile import compile_draft  # noqa: E402
from cutforge.gen.models import (  # noqa: E402
    ApprovalError,
    DEFAULT_PROVIDER,
    VALID_PROVIDERS,
    parse_generation_request,
)
from cutforge.gen.providers import (  # noqa: E402
    MockProvider,
    OllamaProvider,
    ProviderAuthError,
    get_provider,
)
from cutforge.gen.workflow import approve_draft, generate_draft  # noqa: E402
from cutforge.local_ai import (  # noqa: E402
    LocalModelSelectionError,
    discover_ollama_models,
    format_local_model_check,
    probe_ollama,
    run_local_model_check,
    select_local_ollama_model,
    update_local_backend_config,
)
from cutforge.studio_gen_api import StudioGenController  # noqa: E402
from cutforge.ui_utils import audit_ui_script_scope  # noqa: E402


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _valid_short_script_plan(title: str = "Local Qwen Test Video") -> dict[str, Any]:
    req = parse_generation_request(
        {
            "template": "short",
            "title": title,
            "prompt": "Explain local Ollama Qwen drafting in CutForge.",
            "provider": "mock",
            "target_minutes": 0.6,
            "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
        }
    )
    res = MockProvider().generate(req, "You are a CutForge planner.")
    assert isinstance(res.parsed, dict)
    return res.parsed


class _StubOllamaServer:
    """Thread-safe stubbed Ollama HTTP server implementing `/api/tags` and `/api/chat`."""

    def __init__(
        self,
        *,
        models: list[str],
        chat_plan: dict[str, Any] | None = None,
        fail_chat_status: int | None = None,
    ) -> None:
        self.models = list(models)
        self.chat_plan = chat_plan or _valid_short_script_plan()
        self.fail_chat_status = fail_chat_status
        self.tags_requests = 0
        self.chat_requests: list[dict[str, Any]] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_StubOllamaServer":
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: ARG002
                return

            def _send(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.split("?", 1)[0] == "/api/tags":
                    outer.tags_requests += 1
                    self._send(
                        200,
                        {"models": [{"name": m, "model": m} for m in outer.models]},
                    )
                    return
                self._send(404, {"error": f"Unknown GET {self.path}"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
                payload = json.loads(raw_body) if raw_body.strip() else {}
                if self.path.split("?", 1)[0] == "/api/chat":
                    outer.chat_requests.append(payload)
                    if outer.fail_chat_status is not None:
                        self._send(outer.fail_chat_status, {"error": "simulated chat failure"})
                        return
                    req_model = str(payload.get("model") or "")
                    # Detect smoke test vs full Script Plan draft prompt
                    msgs = payload.get("messages") or []
                    joined = " ".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict))
                    if '"ready": "yes"' in joined:
                        content = json.dumps({"ok": True, "ready": "yes", "model": req_model})
                    else:
                        content = json.dumps(outer.chat_plan)
                    self._send(
                        200,
                        {
                            "model": req_model,
                            "done": True,
                            "message": {"role": "assistant", "content": content},
                            "prompt_eval_count": 42,
                            "eval_count": 128,
                        },
                    )
                    return
                self._send(404, {"error": f"Unknown POST {self.path}"})

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class _CloudSentinelServer:
    """Stub cloud HTTP server that MUST NEVER be contacted when Local fails."""

    def __init__(self) -> None:
        self.hits = 0
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_CloudSentinelServer":
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: ARG002
                return

            def do_GET(self) -> None:
                outer.hits += 1
                self.send_response(500)
                self.end_headers()

            def do_POST(self) -> None:
                outer.hits += 1
                self.send_response(500)
                self.end_headers()

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class _EnvGuard:
    """Context manager to cleanly set/unset environment variables for isolated tests."""

    _CLEAR_KEYS = (
        "CUTFORGE_APP_DATA_DIR",
        "CUTFORGE_LOCAL_AI_CONFIG_PATH",
        "CUTFORGE_PROVIDER_KEYS_PATH",
        "CUTFORGE_LOCAL_BASE_URL",
        "CUTFORGE_OLLAMA_BASE_URL",
        "OLLAMA_HOST",
        "CUTFORGE_LOCAL_MODEL",
        "CUTFORGE_OLLAMA_MODEL",
        "CUTFORGE_AI_ROUTING",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "MUSE_API_KEY",
        "CUTFORGE_GEMINI_BASE_URL",
        "CUTFORGE_OPENAI_BASE_URL",
    )

    def __init__(self, tmp: Path, extra: dict[str, str] | None = None) -> None:
        self._tmp = tmp
        self._extra = dict(extra or {})
        self._saved: dict[str, str | None] = {}

    def __enter__(self) -> "_EnvGuard":
        all_keys = set(self._CLEAR_KEYS) | set(self._extra.keys())
        for k in all_keys:
            self._saved[k] = os.environ.get(k)
            os.environ.pop(k, None)
        os.environ["CUTFORGE_APP_DATA_DIR"] = str(self._tmp / "appdata")
        os.environ["CUTFORGE_LOCAL_AI_CONFIG_PATH"] = str(self._tmp / "appdata" / "local_ai.json")
        os.environ["CUTFORGE_PROVIDER_KEYS_PATH"] = str(self._tmp / "appdata" / "provider_keys.json")
        for k, v in self._extra.items():
            os.environ[k] = v
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for k, prev in self._saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


class CutForgeV214LocalModelTests(unittest.TestCase):
    """v2.14.1 acceptance tests for reliable Local Ollama Qwen access."""

    def test_tags_discovery_lists_installed_models(self) -> None:
        """Discovery queries GET /api/tags and returns the exact installed models."""
        installed = ["llama3.2:3b", "qwen2.5-coder:14b", "qwen3.5:9b"]
        with tempfile.TemporaryDirectory(prefix="cf_v2141_tags_") as td:
            tmp = Path(td)
            with _StubOllamaServer(models=installed) as stub:
                with _EnvGuard(tmp, {"CUTFORGE_OLLAMA_BASE_URL": stub.base_url}):
                    disc = discover_ollama_models()
                    self.assertTrue(disc["reachable"])
                    self.assertEqual(disc["models"], installed)
                    self.assertGreaterEqual(stub.tags_requests, 1)

                    probe = probe_ollama()
                    self.assertTrue(probe["reachable"])
                    self.assertTrue(probe["ready"])
                    self.assertEqual(probe["models"], installed)
                    self.assertEqual(probe["selected_model"], "qwen3.5:9b")

    def test_qwen_selection_prefers_configured_tag(self) -> None:
        """Configured tag (via CUTFORGE_LOCAL_MODEL or Settings) wins over higher installed Qwen."""
        installed = ["llama3.2:3b", "qwen2.5:7b", "qwen3.5:9b", "qwen3:32b"]
        with tempfile.TemporaryDirectory(prefix="cf_v2141_cfg_") as td:
            tmp = Path(td)
            with _StubOllamaServer(models=installed) as stub:
                # 1. Settings `local_model` pins qwen2.5:7b
                with _EnvGuard(tmp, {"CUTFORGE_OLLAMA_BASE_URL": stub.base_url}):
                    update_local_backend_config("ollama", local_model="qwen2.5:7b")
                    probe_settings = probe_ollama()
                    self.assertTrue(probe_settings["ready"])
                    self.assertEqual(probe_settings["selected_model"], "qwen2.5:7b")
                    self.assertEqual(probe_settings["selection_reason"], "configured")

                # 2. Env var CUTFORGE_LOCAL_MODEL overrides Settings and pins qwen3:32b
                with _EnvGuard(
                    tmp,
                    {
                        "CUTFORGE_OLLAMA_BASE_URL": stub.base_url,
                        "CUTFORGE_LOCAL_MODEL": "qwen3:32b",
                    },
                ):
                    probe_env = probe_ollama()
                    self.assertTrue(probe_env["ready"])
                    self.assertEqual(probe_env["selected_model"], "qwen3:32b")
                    self.assertEqual(probe_env["selection_reason"], "configured")
                    self.assertEqual(probe_env["model_source"], "env:CUTFORGE_LOCAL_MODEL")

    def test_qwen_selection_picks_highest_qwen_when_unconfigured(self) -> None:
        """Unconfigured selection picks the highest Qwen version/parameter tag, else first installed, else error."""
        # Higher version wins over larger older version (qwen3.5:9b > qwen3:32b > qwen2.5:14b > qwen2.5:7b)
        chosen, reason = select_local_ollama_model(
            ["llama3.2:3b", "qwen2.5:7b", "qwen2.5:14b", "qwen3:32b", "qwen3.5:9b", "mistral:7b"]
        )
        self.assertEqual(chosen, "qwen3.5:9b")
        self.assertEqual(reason, "highest_qwen")

        # Within the same Qwen version, larger parameter tag wins (14b > 7b)
        chosen2, reason2 = select_local_ollama_model(
            ["llama3.2:3b", "qwen2.5:7b", "qwen2.5-coder:14b"]
        )
        self.assertEqual(chosen2, "qwen2.5-coder:14b")
        self.assertEqual(reason2, "highest_qwen")

        # No Qwen installed -> first installed model
        chosen3, reason3 = select_local_ollama_model(["mistral:7b", "llama3.2:3b"])
        self.assertEqual(chosen3, "mistral:7b")
        self.assertEqual(reason3, "first_installed")

        # Empty install -> explicit LocalModelSelectionError naming none
        with self.assertRaises(LocalModelSelectionError) as ctx:
            select_local_ollama_model([])
        self.assertIn("none", str(ctx.exception).lower())

    def test_model_check_passes_with_stub_server(self) -> None:
        """`cutforge model check` pings /api/tags, lists models, confirms Qwen, and passes chat smoke test."""
        installed = ["llama3.2:3b", "qwen2.5:7b", "qwen3.5:9b"]
        with tempfile.TemporaryDirectory(prefix="cf_v2141_chk_ok_") as td:
            tmp = Path(td)
            with _StubOllamaServer(models=installed) as stub:
                with _EnvGuard(tmp, {"CUTFORGE_OLLAMA_BASE_URL": stub.base_url}):
                    res = run_local_model_check()
                    self.assertTrue(res["ok"], f"Expected model check PASS, got: {res}")
                    self.assertEqual(res["selected_model"], "qwen3.5:9b")
                    self.assertEqual(res["installed_models"], installed)
                    self.assertEqual(len(res["steps"]), 4)
                    self.assertTrue(all(s["passed"] for s in res["steps"]))
                    txt = format_local_model_check(res)
                    self.assertIn("[PASS] Ollama server reachable", txt)
                    self.assertIn("[PASS] Generation smoke test", txt)
                    self.assertIn("qwen3.5:9b", txt)

                    # CLI end-to-end check (`cutforge model check`)
                    env = os.environ.copy()
                    proc = subprocess.run(
                        [sys.executable, "-m", "cutforge", "model", "check"],
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, f"CLI model check failed:\n{proc.stdout}\n{proc.stderr}")
                    self.assertIn("RESULT: PASS", proc.stdout)
                    self.assertIn("qwen3.5:9b", proc.stdout)
                    self.assertIn("llama3.2:3b", proc.stdout)

    def test_model_check_fails_plainly_when_server_down(self) -> None:
        """`cutforge model check` prints plain FAIL with unreachable server reason and exits non-zero."""
        dead_port = _unused_port()
        dead_url = f"http://127.0.0.1:{dead_port}"
        with tempfile.TemporaryDirectory(prefix="cf_v2141_chk_down_") as td:
            tmp = Path(td)
            with _EnvGuard(tmp, {"CUTFORGE_OLLAMA_BASE_URL": dead_url}):
                res = run_local_model_check(timeout=1.5)
                self.assertFalse(res["ok"])
                self.assertFalse(res["steps"][0]["passed"])
                self.assertIn("unreachable", (res["error"] or "").lower())

                proc = subprocess.run(
                    [sys.executable, "-m", "cutforge", "model", "check"],
                    capture_output=True,
                    text=True,
                    env=os.environ.copy(),
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("[FAIL]", proc.stdout)
                self.assertIn("RESULT: FAIL", proc.stdout)
                self.assertIn("unreachable", proc.stdout.lower())
                self.assertNotIn("Traceback", proc.stdout + proc.stderr)

    def test_no_silent_fallback_when_model_missing(self) -> None:
        """Missing configured local model fails loudly naming installed models; mock & cloud NEVER invoked."""
        installed = ["qwen2.5:7b", "llama3.2:3b"]
        with tempfile.TemporaryDirectory(prefix="cf_v2141_nofb_") as td:
            tmp = Path(td)
            with _StubOllamaServer(models=installed) as stub, _CloudSentinelServer() as cloud_sentinel:
                with _EnvGuard(
                    tmp,
                    {
                        "CUTFORGE_OLLAMA_BASE_URL": stub.base_url,
                        "CUTFORGE_LOCAL_MODEL": "qwen99:missing",
                        "GEMINI_API_KEY": "fake_sentinel_key_1234",
                        "CUTFORGE_GEMINI_BASE_URL": cloud_sentinel.base_url,
                    },
                ):
                    req_path = tmp / "missing_model.request.json"
                    req_path.write_text(
                        json.dumps(
                            {
                                "template": "short",
                                "title": "Should Refuse",
                                "prompt": "Explain why silent fallbacks are banned.",
                                "provider": "local",
                                "target_minutes": 0.5,
                                "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    draft_out = tmp / "refused.draft"
                    with mock.patch.object(MockProvider, "generate", side_effect=AssertionError("MockProvider must NEVER run!")):
                        with self.assertRaises(ProviderAuthError) as ctx:
                            generate_draft(req_path, out_dir=draft_out)

                    err = str(ctx.exception)
                    self.assertIn("qwen99:missing", err)
                    self.assertIn("qwen2.5:7b", err)
                    self.assertIn("llama3.2:3b", err)
                    self.assertFalse(draft_out.exists(), "Refused generation must create NO draft folder.")
                    self.assertEqual(cloud_sentinel.hits, 0, "Cloud provider must NEVER be contacted on local failure.")
                    self.assertEqual(len(stub.chat_requests), 0, "Chat API must not be called when model tag is missing.")

                    # Studio controller refuses identically through the unified Local path
                    studio = StudioGenController(tmp)
                    with self.assertRaises(ProviderAuthError) as sctx:
                        studio.generate_from_prompt(
                            title="Studio Refuse",
                            prompt="Test missing model",
                            provider="local",
                        )
                    self.assertIn("qwen99:missing", str(sctx.exception))
                    self.assertEqual(cloud_sentinel.hits, 0)

    def test_draft_stamped_with_provider_and_model_tag(self) -> None:
        """Draft generated via Local Ollama POST /api/chat stamps exact provider & model tag and preserves approval gate."""
        installed = ["llama3.2:3b", "qwen2.5:7b", "qwen3.5:9b"]
        with tempfile.TemporaryDirectory(prefix="cf_v2141_stamp_") as td:
            tmp = Path(td)
            plan_json = _valid_short_script_plan("Local Qwen Draft Stamp")
            with _StubOllamaServer(models=installed, chat_plan=plan_json) as stub:
                with _EnvGuard(tmp, {"CUTFORGE_OLLAMA_BASE_URL": stub.base_url}):
                    req_path = tmp / "stamp.request.json"
                    req_path.write_text(
                        json.dumps(
                            {
                                "template": "short",
                                "title": "Local Qwen Draft Stamp",
                                "prompt": "Explain local Ollama Qwen drafting in CutForge.",
                                "target_minutes": 0.6,
                                "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    # Note: provider omitted from request -> uses DEFAULT_PROVIDER ("local")!
                    draft_dir = generate_draft(req_path, out_dir=tmp / "stamp.draft")
                    self.assertTrue(draft_dir.is_dir())

                    # Verify Ollama /api/chat received structured JSON request with discovered Qwen model
                    self.assertGreaterEqual(len(stub.chat_requests), 1)
                    chat_req = stub.chat_requests[0]
                    self.assertEqual(chat_req.get("model"), "qwen3.5:9b")
                    self.assertEqual(chat_req.get("format"), "json")
                    self.assertIs(chat_req.get("stream"), False)

                    # Verify generation-report.json and script.md stamp exact provider + model tag
                    report = json.loads((draft_dir / "generation-report.json").read_text(encoding="utf-8"))
                    self.assertEqual(report["provider"], "local")
                    self.assertEqual(report["model"], "qwen3.5:9b")
                    self.assertFalse(report["is_mock"])

                    script_md = (draft_dir / "script.md").read_text(encoding="utf-8")
                    self.assertIn("qwen3.5:9b", script_md)
                    self.assertIn("local", script_md.lower())

                    # Approval gate remains strictly enforced
                    with self.assertRaises(ApprovalError):
                        compile_draft(draft_dir, out_dir=tmp / "blocked_compile")
                    st = approve_draft(draft_dir, approved_by="tester")
                    self.assertEqual(st["state"], "approved")

                    # Verify Studio config exposes friendly label for Step 1 and keeps raw tag for Advanced
                    ctrl = CaptureUIController(workspace_dir=tmp, bank_auto_seed=False)
                    scfg = ctrl.studio_gen.get_config()
                    self.assertTrue(scfg["local_model_ready"])
                    self.assertEqual(scfg["local_model"], "qwen3.5:9b")
                    self.assertIn("Qwen", scfg["local_model_friendly"])
                    self.assertNotIn("qwen3.5:9b", scfg["local_model_friendly"])

                    # Verify Simple Studio UI script scope remains completely clean
                    audit = audit_ui_script_scope(CAPTURE_HTML)
                    self.assertTrue(audit["ok"], f"UI scope audit failed: {audit}")

    def test_default_provider_is_local(self) -> None:
        """models.py DEFAULT_PROVIDER and CLI `movie plan --provider` both default to 'local', sharing one unified path."""
        self.assertEqual(DEFAULT_PROVIDER, "local")
        self.assertIn("local", VALID_PROVIDERS)

        # GenerationRequest without provider defaults to "local"
        parsed = parse_generation_request(
            {
                "template": "short",
                "title": "Default Provider Check",
                "prompt": "Verify default provider is local.",
                "target_minutes": 0.5,
                "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
            }
        )
        self.assertEqual(parsed.provider, "local")

        # CLI `movie plan` default --provider is "local"
        parser = build_parser()
        args = parser.parse_args(["movie", "plan", "A story about AI cyborgs"])
        self.assertEqual(args.provider, "local")

        # Unified single Local/Ollama code path for both "local" and "ollama"
        p_local = get_provider("local")
        p_ollama = get_provider("ollama")
        self.assertIsInstance(p_local, OllamaProvider)
        self.assertIsInstance(p_ollama, OllamaProvider)
        self.assertIs(type(p_local), type(p_ollama))


if __name__ == "__main__":
    unittest.main()
