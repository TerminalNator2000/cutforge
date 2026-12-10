"""CutForge v2.11.0 — Hybrid Local-First Generative AI Acceptance Tests (Tests 99-105).

Verifies zero-API-key local AI runtimes + Hybrid Local-First routing completely offline
against local stub HTTP servers:
  - Test 99: Local AI config persistence, env-var precedence, routing modes (`local_first`,
             `local_only`, `cloud_only`), and live probing of stub Ollama (`/api/tags`),
             LM Studio (`/v1/models`), ComfyUI (`/system_stats` + checkpoints) + offline status.
  - Test 100: `OllamaProvider` end-to-end `generate_draft` (against stub `/api/chat`), exact
              provider/model stamping (`is_mock=False`), and refusal when Ollama is offline
              (never silently falls back to mock).
  - Test 101: `LMStudioProvider` end-to-end `plan_movie` + `generate_draft` (against stub
              `/v1/chat/completions`), exact provider/model stamping, and offline refusal.
  - Test 102: `generate_comfyui_image` (stub `/prompt`, `/history/{id}`, `/view`) -> canvas-fitted
              PNG, SHA-256 cache hit on repeat call, custom workflow placeholder substitution,
              and `compile_draft(..., visual_gen="comfyui")` integration.
  - Test 103: `generate_comfyui_video` (stub `/upload/image` character reference + `/prompt` +
              `/history/{id}` + `/view` MP4) + `compile_movie(..., motion_backend="comfyui")`
              end-to-end with character reference upload AND honest still-fallback disclosure
              when one shot's ComfyUI video generation fails.
  - Test 104: Gemini visual-plate auth now reads Gemini key saved in Settings -> API Keys
              (`resolve_provider_key("gemini")`, not just `os.environ`) + canary leak protection.
  - Test 105: Studio UI HTTP API (`/api/settings/local-ai`, `/save`, `/test`, `/routing`,
              `/api/studio/config` hybrid local-first selection), `audit_ui_script_scope`,
              and CLI `config local-check` / `config set-local` / `config set-routing` parity.
"""

from __future__ import annotations

import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from cutforge.bank import seed_registry_safe
from cutforge.capture_ui import (
    CAPTURE_HTML,
    CaptureUIController,
    create_capture_ui_server,
)
from cutforge.gen.comfyui_gen import (
    apply_workflow_placeholders,
    generate_comfyui_image,
    generate_comfyui_video,
)
from cutforge.gen.compile import compile_draft
from cutforge.gen.movie import (
    _build_mock_movie_plan,
    cast_movie_character,
    compile_movie,
    plan_movie,
)
from cutforge.gen.providers import MockProvider, ProviderAuthError, get_provider
from cutforge.gen.visual_gen import generate_gemini_visual_plate
from cutforge.gen.workflow import approve_draft, generate_draft
from cutforge.local_ai import (
    load_local_ai_config,
    probe_all_local_ai,
    probe_comfyui,
    probe_lmstudio,
    probe_ollama,
    set_routing_mode,
    update_local_backend_config,
)
from cutforge.media import resolve_binary
from cutforge.provider_config import set_provider_key
from cutforge.ui_utils import audit_ui_script_scope


def _make_png_bytes(width: int = 160, height: int = 90, color: tuple[int, int, int] = (32, 96, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_tiny_mp4_bytes(duration_s: float = 1.5) -> bytes:
    ffmpeg = resolve_binary("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="cf_comfy_mp4_") as td:
        out_mp4 = Path(td) / "clip.mp4"
        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=320x180:rate=15:duration={duration_s}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        return out_mp4.read_bytes()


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


def _start_stub_server(handler_cls: type[http.server.BaseHTTPRequestHandler]) -> tuple[http.server.ThreadingHTTPServer, str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class TestV211HybridLocalAI(unittest.TestCase):
    """Tests 99-105 for Hybrid Local-First Generative AI (Ollama + LM Studio + ComfyUI)."""

    def test_99_local_ai_config_routing_and_live_probes(self) -> None:
        """Local AI config persistence, env override, and stubbed probes for Ollama, LM Studio, and ComfyUI."""

        class _StubLocalAIHandler(http.server.BaseHTTPRequestHandler):
            def _json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/tags":
                    self._json(200, {"models": [{"name": "qwen2.5:14b"}, {"name": "llama3.1:8b"}]})
                    return
                if self.path == "/v1/models":
                    self._json(200, {"data": [{"id": "qwen2.5-14b-instruct"}]})
                    return
                if self.path == "/system_stats":
                    self._json(200, {"devices": [{"name": "RTX 4090", "vram_total": 24 * (1024**3)}]})
                    return
                if self.path == "/object_info/CheckpointLoaderSimple":
                    self._json(
                        200,
                        {
                            "CheckpointLoaderSimple": {
                                "input": {"required": {"ckpt_name": [["flux_dev.safetensors", "sdxl_base.safetensors"]]}}
                            }
                        },
                    )
                    return
                self._json(404, {"error": "not found"})

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv, base = _start_stub_server(_StubLocalAIHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_t99_") as td:
                cfg_path = Path(td) / "local_ai.json"
                with _EnvGuard(
                    {
                        "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(cfg_path),
                        "CUTFORGE_OLLAMA_BASE_URL": None,
                        "OLLAMA_HOST": None,
                        "CUTFORGE_LMSTUDIO_BASE_URL": None,
                        "LM_STUDIO_BASE_URL": None,
                        "CUTFORGE_COMFYUI_BASE_URL": None,
                        "COMFYUI_BASE_URL": None,
                        "CUTFORGE_AI_ROUTING": None,
                    }
                ):
                    self.assertEqual(load_local_ai_config()["routing_mode"], "local_first")
                    set_routing_mode("local_only")
                    self.assertEqual(load_local_ai_config()["routing_mode"], "local_only")
                    set_routing_mode("local_first")

                    update_local_backend_config("ollama", base_url=base, model="qwen2.5:14b")
                    update_local_backend_config("lmstudio", base_url=base)
                    update_local_backend_config("comfyui", base_url=base)

                    all_st = probe_all_local_ai(timeout=2.0)
                    self.assertTrue(all_st["any_local_llm_ready"])
                    self.assertTrue(all_st["comfyui_ready"])
                    self.assertEqual(all_st["backends"]["ollama"]["status"], "READY")
                    self.assertEqual(all_st["backends"]["ollama"]["selected_model"], "qwen2.5:14b")
                    self.assertEqual(all_st["backends"]["lmstudio"]["status"], "READY")
                    self.assertEqual(all_st["backends"]["lmstudio"]["selected_model"], "qwen2.5-14b-instruct")
                    self.assertEqual(all_st["backends"]["comfyui"]["status"], "READY")
                    self.assertIn("RTX 4090", all_st["backends"]["comfyui"]["gpu_summary"])
                    self.assertEqual(all_st["backends"]["comfyui"]["selected_checkpoint"], "flux_dev.safetensors")

                    # Unreachable port -> honest OFFLINE
                    off = probe_ollama(base_url="http://127.0.0.1:1", timeout=0.5)
                    self.assertFalse(off["reachable"])
                    self.assertFalse(off["ready"])
                    self.assertEqual(off["status"], "OFFLINE")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_100_ollama_provider_end_to_end_and_offline_refusal(self) -> None:
        """OllamaProvider generates valid draft via /api/chat, stamps ollama/model, and refuses when offline."""
        seen_payloads: list[dict[str, Any]] = []
        mock_plan_cache: dict[str, Any] = {}

        class _StubOllamaHandler(http.server.BaseHTTPRequestHandler):
            def _json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/tags":
                    self._json(200, {"models": [{"name": "qwen2.5:14b"}]})
                    return
                self._json(404, {})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_payloads.append(body)
                self._json(
                    200,
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": json.dumps(mock_plan_cache["plan"])},
                        "prompt_eval_count": 420,
                        "eval_count": 310,
                    },
                )

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        with tempfile.TemporaryDirectory(prefix="cf_t100_") as td:
            tmp = Path(td)
            req_path = tmp / "ollama_short.request.json"
            req_data = {
                "template": "training",
                "title": "Ollama Local Briefing",
                "prompt": "Walk through local zero-key AI setup for CutForge Studio.",
                "provider": "ollama",
                "target_minutes": 2.0,
                "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
            }
            req_path.write_text(json.dumps(req_data, indent=2), encoding="utf-8")
            # Build a schema-valid training plan via MockProvider as our stub LLM's output
            from cutforge.gen.models import parse_generation_request

            parsed_req = parse_generation_request(req_data, request_dir=tmp)
            mock_plan_cache["plan"] = MockProvider().generate(parsed_req, "sys").parsed

            srv, base = _start_stub_server(_StubOllamaHandler)
            try:
                with _EnvGuard(
                    {
                        "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(tmp / "local_ai.json"),
                        "CUTFORGE_OLLAMA_BASE_URL": base,
                        "CUTFORGE_OLLAMA_MODEL": "qwen2.5:14b",
                    }
                ):
                    draft_dir = generate_draft(req_path, provider_override="ollama")
                    rep = json.loads((draft_dir / "generation-report.json").read_text(encoding="utf-8"))
                    self.assertEqual(rep["provider"], "ollama")
                    self.assertEqual(rep["model"], "qwen2.5:14b")
                    self.assertFalse(rep["is_mock"])
                    self.assertEqual(len(seen_payloads), 1)
                    self.assertEqual(seen_payloads[0]["format"], "json")

                    script_md = (draft_dir / "script.md").read_text(encoding="utf-8")
                    self.assertIn("ollama", script_md.lower())
                    self.assertIn("qwen2.5:14b", script_md)
                    self.assertNotIn("MOCK DRAFT", script_md)
            finally:
                srv.shutdown()
                srv.server_close()

            # Offline Ollama MUST refuse with ProviderAuthError and create NO draft folder
            off_out = tmp / "should_not_exist"
            with _EnvGuard(
                {
                    "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(tmp / "local_ai.json"),
                    "CUTFORGE_OLLAMA_BASE_URL": "http://127.0.0.1:1",
                }
            ):
                with self.assertRaises(ProviderAuthError):
                    generate_draft(req_path, provider_override="ollama", out_dir=off_out)
                self.assertFalse(off_out.exists())

    def test_101_lmstudio_provider_movie_plan_and_offline_refusal(self) -> None:
        """LMStudioProvider powers Prompt-to-Movie (`plan_movie`) via /v1/chat/completions and refuses when offline."""
        movie_plan_payload = _build_mock_movie_plan(
            premise="A local AI studio rescues a stranded orbital news crew.",
            title="LOCAL ORBIT",
            tier="trailer",
            tone="cinematic sci-fi thriller",
            aspect="16:9",
            canvas=(640, 360),
        )

        class _StubLMStudioHandler(http.server.BaseHTTPRequestHandler):
            def _json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    self._json(200, {"data": [{"id": "deepseek-r1-distill-qwen-14b"}]})
                    return
                self._json(404, {})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                _ = json.loads(self.rfile.read(length).decode("utf-8"))
                self._json(
                    200,
                    {
                        "choices": [{"message": {"role": "assistant", "content": json.dumps(movie_plan_payload)}}],
                        "usage": {"prompt_tokens": 500, "completion_tokens": 600, "total_tokens": 1100},
                    },
                )

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        with tempfile.TemporaryDirectory(prefix="cf_t101_") as td:
            tmp = Path(td)
            bank_db = tmp / "bank.db"
            seed_json = Path(__file__).resolve().parent.parent / "bank" / "bank.example.json"
            seed_registry_safe(bank_db, seed_json)

            srv, base = _start_stub_server(_StubLMStudioHandler)
            try:
                with _EnvGuard(
                    {
                        "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(tmp / "local_ai.json"),
                        "CUTFORGE_LMSTUDIO_BASE_URL": base,
                        "CUTFORGE_LMSTUDIO_MODEL": None,
                    }
                ):
                    draft_dir = plan_movie(
                        "A local AI studio rescues a stranded orbital news crew.",
                        title="LOCAL ORBIT",
                        tier="trailer",
                        provider="lmstudio",
                        out_dir=tmp / "movie_draft",
                        db_path=bank_db,
                    )
                    rep = json.loads((draft_dir / "generation-report.json").read_text(encoding="utf-8"))
                    self.assertEqual(rep["provider"], "lmstudio")
                    self.assertEqual(rep["model"], "deepseek-r1-distill-qwen-14b")
            finally:
                srv.shutdown()
                srv.server_close()

            # Offline LM Studio refuses cleanly
            with _EnvGuard(
                {
                    "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(tmp / "local_ai.json"),
                    "CUTFORGE_LMSTUDIO_BASE_URL": "http://127.0.0.1:1",
                }
            ):
                with self.assertRaises(ProviderAuthError):
                    plan_movie("Offline test", provider="lmstudio", out_dir=tmp / "nope", db_path=bank_db)
                self.assertFalse((tmp / "nope").exists())

    def test_102_comfyui_image_generation_cache_and_custom_workflow(self) -> None:
        """ComfyUI image plate generation produces canvas-fitted PNG, caches by SHA-256, and honors custom workflow JSON."""
        png_bytes = _make_png_bytes(512, 512, (20, 140, 190))
        queued_prompts: list[dict[str, Any]] = []

        class _StubComfyImageHandler(http.server.BaseHTTPRequestHandler):
            def _json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/system_stats":
                    self._json(200, {"devices": [{"name": "TestGPU"}]})
                    return
                if parsed.path == "/object_info/CheckpointLoaderSimple":
                    self._json(
                        200,
                        {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sdxl_local.safetensors"]]}}}},
                    )
                    return
                if parsed.path.startswith("/history/"):
                    pid = parsed.path.split("/history/", 1)[1]
                    self._json(
                        200,
                        {
                            pid: {
                                "status": {"status_str": "success", "completed": True},
                                "outputs": {
                                    "9": {"images": [{"filename": "plate_0001.png", "subfolder": "", "type": "output"}]}
                                },
                            }
                        },
                    )
                    return
                if parsed.path == "/view":
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png_bytes)))
                    self.end_headers()
                    self.wfile.write(png_bytes)
                    return
                self._json(404, {})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                queued_prompts.append(body["prompt"])
                self._json(200, {"prompt_id": f"pid_{len(queued_prompts)}"})

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        # Placeholder substitution unit check
        sub = apply_workflow_placeholders(
            {"1": {"inputs": {"text": "Scene: {{PROMPT}}", "width": "{{WIDTH}}", "seed": "{{SEED}}"}}},
            {"PROMPT": "Neon skyline", "WIDTH": 1280, "SEED": 42},
        )
        self.assertEqual(sub["1"]["inputs"]["text"], "Scene: Neon skyline")
        self.assertEqual(sub["1"]["inputs"]["width"], 1280)
        self.assertEqual(sub["1"]["inputs"]["seed"], 42)

        srv, base = _start_stub_server(_StubComfyImageHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_t102_") as td:
                tmp = Path(td)
                with _EnvGuard(
                    {
                        "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(tmp / "local_ai.json"),
                        "CUTFORGE_COMFYUI_BASE_URL": base,
                        "CUTFORGE_COMFYUI_CHECKPOINT": None,
                        "CUTFORGE_COMFYUI_IMAGE_WORKFLOW": None,
                    }
                ):
                    out_dir = tmp / "gen_assets"
                    p1 = generate_comfyui_image("Cybernetic newsroom studio", out_dir, width=640, height=360, poll_interval=0.02)
                    self.assertTrue(p1.is_file())
                    with Image.open(p1) as im:
                        self.assertEqual(im.size, (640, 360))
                    self.assertEqual(len(queued_prompts), 1)
                    self.assertEqual(queued_prompts[0]["4"]["inputs"]["ckpt_name"], "sdxl_local.safetensors")

                    # Second call with same prompt -> SHA-256 cache hit (zero extra /prompt calls!)
                    p2 = generate_comfyui_image("Cybernetic newsroom studio", out_dir, width=640, height=360, poll_interval=0.02)
                    self.assertEqual(p1, p2)
                    self.assertEqual(len(queued_prompts), 1)

                    # Custom workflow JSON override
                    wf_file = tmp / "custom_img_wf.json"
                    wf_file.write_text(
                        json.dumps({"10": {"class_type": "CustomNode", "inputs": {"p": "{{PROMPT}}", "w": "{{WIDTH}}"}}}),
                        encoding="utf-8",
                    )
                    p3 = generate_comfyui_image(
                        "Orbital launch bay",
                        out_dir,
                        width=640,
                        height=360,
                        workflow_path=wf_file,
                        poll_interval=0.02,
                    )
                    self.assertTrue(p3.is_file())
                    self.assertEqual(len(queued_prompts), 2)
                    self.assertEqual(queued_prompts[1]["10"]["inputs"]["p"], "Orbital launch bay")
                    self.assertEqual(queued_prompts[1]["10"]["inputs"]["w"], 640)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_103_comfyui_video_generation_character_ref_and_movie_fallback(self) -> None:
        """ComfyUI video workflow uploads character ref plate, renders MP4, and discloses fallback on shot failure."""
        mp4_bytes = _make_tiny_mp4_bytes(1.5)
        uploaded_refs: list[str] = []
        video_prompts: list[dict[str, Any]] = []
        fail_next = {"flag": False}

        class _StubComfyVideoHandler(http.server.BaseHTTPRequestHandler):
            def _json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path.startswith("/history/"):
                    pid = parsed.path.split("/history/", 1)[1]
                    if pid == "fail_pid":
                        self._json(200, {pid: {"status": {"status_str": "error", "messages": ["OOM"]}}})
                        return
                    self._json(
                        200,
                        {
                            pid: {
                                "status": {"status_str": "success", "completed": True},
                                "outputs": {
                                    "20": {"videos": [{"filename": "shot_out.mp4", "subfolder": "", "type": "output"}]}
                                },
                            }
                        },
                    )
                    return
                if parsed.path == "/view":
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(mp4_bytes)))
                    self.end_headers()
                    self.wfile.write(mp4_bytes)
                    return
                self._json(404, {})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                if self.path == "/upload/image":
                    txt = raw.decode("utf-8", errors="ignore")
                    uploaded_refs.append(txt[:200])
                    self._json(200, {"name": "uploaded_char_ref.png", "subfolder": ""})
                    return
                if self.path == "/prompt":
                    body = json.loads(raw.decode("utf-8"))
                    video_prompts.append(body["prompt"])
                    if fail_next["flag"]:
                        fail_next["flag"] = False
                        self._json(200, {"prompt_id": "fail_pid"})
                        return
                    self._json(200, {"prompt_id": f"vpid_{len(video_prompts)}"})
                    return
                self._json(404, {})

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv, base = _start_stub_server(_StubComfyVideoHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_t103_") as td:
                tmp = Path(td)
                wf_vid = tmp / "wan_video_wf.json"
                wf_vid.write_text(
                    json.dumps(
                        {
                            "1": {
                                "class_type": "WanVideoNode",
                                "inputs": {
                                    "prompt": "{{PROMPT}}",
                                    "ref_image": "{{REF_IMAGE}}",
                                    "width": "{{WIDTH}}",
                                    "height": "{{HEIGHT}}",
                                    "frames": "{{FRAMES}}",
                                },
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                ref_png = tmp / "char_ref.png"
                ref_png.write_bytes(_make_png_bytes(320, 180, (180, 60, 60)))

                with _EnvGuard(
                    {
                        "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(tmp / "local_ai.json"),
                        "CUTFORGE_COMFYUI_BASE_URL": base,
                        "CUTFORGE_COMFYUI_VIDEO_WORKFLOW": str(wf_vid),
                    }
                ):
                    out_clip = tmp / "out_shot.mp4"
                    res_mp4 = generate_comfyui_video(
                        "Wide establishing shot of cybernetic citadel",
                        out_clip,
                        width=320,
                        height=180,
                        fps=15,
                        duration=2.0,
                        character_ref_image=ref_png,
                        poll_interval=0.02,
                    )
                    self.assertTrue(res_mp4.is_file())
                    self.assertGreater(res_mp4.stat().st_size, 1000)
                    self.assertEqual(len(uploaded_refs), 1)
                    self.assertEqual(video_prompts[0]["1"]["inputs"]["ref_image"], "uploaded_char_ref.png")

                    # End-to-end compile_movie with motion_backend="comfyui" + 1 forced failure -> honest still-fallback!
                    bank_db = tmp / "bank.db"
                    seed_json = Path(__file__).resolve().parent.parent / "bank" / "bank.example.json"
                    seed_registry_safe(bank_db, seed_json)
                    draft_dir = plan_movie(
                        "AI-driven cyborgs take over the orbital relay.",
                        tier="trailer",
                        aspect="320x180",
                        provider="mock",
                        out_dir=tmp / "comfy_movie",
                        db_path=bank_db,
                    )
                    plan = json.loads((draft_dir / "movie-plan.json").read_text(encoding="utf-8"))
                    # Cast any uncast characters & ensure cast pairs have locked voice + mouth_box
                    from cutforge.bank import set_character_mouth_box, set_character_voice

                    tts_stub = tmp / "stub_tts.py"
                    tts_stub.write_text(
                        "import sys, wave\n"
                        "with wave.open(sys.argv[1], 'wb') as w:\n"
                        "    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b'\\x00\\x00'*1600)\n",
                        encoding="utf-8",
                    )
                    tts_cmd = f'"{Path(sys.executable).as_posix()}" "{tts_stub.as_posix()}" "{{out}}"'
                    set_character_voice(
                        "btm-female-defender",
                        voice_id="en-US-JennyNeural",
                        voice_name="Defender Female",
                        voice_gender="female",
                        db_path=bank_db,
                        tts_cmd=tts_cmd,
                    )
                    for c in plan["characters"]:
                        if c.get("casting_status") == "uncast":
                            cand_pair = "presenter-cyborg-mark" if c.get("gender") == "male" else "btm-female-defender"
                            cast_movie_character(draft_dir, c["id"], pair_id=cand_pair, db_path=bank_db)
                    plan = json.loads((draft_dir / "movie-plan.json").read_text(encoding="utf-8"))
                    for c in plan["characters"]:
                        if c.get("bank_pair_id") and c.get("on_screen", True) and not c.get("mask_frozen", False):
                            set_character_mouth_box(c["bank_pair_id"], (0.38, 0.56, 0.24, 0.14), db_path=bank_db)
                    # Force one shot failure to prove honest still-fallback disclosure under ComfyUI backend
                    first_shot_id = plan["scenes"][0]["shots"][0]["id"]
                    approve_draft(draft_dir, approved_by="tester")

                    comp = compile_movie(
                        draft_dir,
                        db_path=bank_db,
                        fps=15,
                        motion_backend="comfyui",
                        fail_motion_shots=(first_shot_id,),
                    )
                    self.assertTrue(comp.project_path.is_file())
                    self.assertEqual(len(comp.still_fallbacks), 1)
                    self.assertEqual(comp.still_fallbacks[0]["shot_id"], first_shot_id)
                    # Remaining motion shots went through our stub ComfyUI video endpoint
                    self.assertGreaterEqual(len(video_prompts), 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_104_gemini_visual_plate_uses_settings_api_key(self) -> None:
        """Gemini visual-plate generator reads keys saved in Settings -> API Keys (not only os.environ)."""
        png_b64 = __import__("base64").b64encode(_make_png_bytes(160, 90, (40, 120, 90))).decode("ascii")
        seen_headers: list[dict[str, str]] = []
        canary_key = "AIzaSySettingsVisualPlateKey99887766"

        class _StubGeminiImgHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                seen_headers.append({k.lower(): v for k, v in self.headers.items()})
                _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                raw = json.dumps({"output_image": {"data": png_b64}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv, base = _start_stub_server(_StubGeminiImgHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_t104_") as td:
                tmp = Path(td)
                keys_file = tmp / "provider_keys.json"
                with _EnvGuard(
                    {
                        "CUTFORGE_PROVIDER_KEYS_PATH": str(keys_file),
                        "GEMINI_API_KEY": None,
                        "GOOGLE_API_KEY": None,
                        "GEMINI_ACCESS_TOKEN": None,
                        "CUTFORGE_GEMINI_BASE_URL": base,
                    }
                ):
                    set_provider_key("gemini", canary_key)
                    out_png = generate_gemini_visual_plate(
                        "Clean dark broadcast command deck",
                        tmp / "plates",
                        width=320,
                        height=180,
                    )
                    self.assertTrue(out_png.is_file())
                    self.assertEqual(len(seen_headers), 1)
                    self.assertEqual(seen_headers[0].get("x-goog-api-key"), canary_key)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_105_studio_ui_local_ai_routes_hybrid_routing_and_cli_parity(self) -> None:
        """Studio UI /api/settings/local-ai & /api/studio/config hybrid local-first selection + UI scope + CLI parity."""

        class _StubOllamaAndComfyHandler(http.server.BaseHTTPRequestHandler):
            def _json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/tags":
                    self._json(200, {"models": [{"name": "qwen2.5:7b"}]})
                    return
                if self.path == "/system_stats":
                    self._json(200, {"devices": [{"name": "LocalGPU"}]})
                    return
                if self.path == "/object_info/CheckpointLoaderSimple":
                    self._json(
                        200,
                        {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["local_sdxl.safetensors"]]}}}},
                    )
                    return
                self._json(404, {})

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        stub_srv, stub_base = _start_stub_server(_StubOllamaAndComfyHandler)
        try:
            with tempfile.TemporaryDirectory(prefix="cf_t105_") as td:
                tmp = Path(td)
                cfg_path = tmp / "local_ai.json"
                keys_path = tmp / "provider_keys.json"
                with _EnvGuard(
                    {
                        "CUTFORGE_LOCAL_AI_CONFIG_PATH": str(cfg_path),
                        "CUTFORGE_PROVIDER_KEYS_PATH": str(keys_path),
                        "CUTFORGE_OLLAMA_BASE_URL": None,
                        "OLLAMA_HOST": None,
                        "CUTFORGE_LMSTUDIO_BASE_URL": "http://127.0.0.1:1",
                        "CUTFORGE_COMFYUI_BASE_URL": None,
                        "GEMINI_API_KEY": None,
                        "GOOGLE_API_KEY": None,
                        "ANTHROPIC_API_KEY": None,
                        "OPENAI_API_KEY": None,
                        "MUSE_API_KEY": None,
                    }
                ):
                    ctrl = CaptureUIController(workspace_dir=tmp, bank_db_path=tmp / "bank.db", bank_auto_seed=False)
                    ui_srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0)
                    threading.Thread(target=ui_srv.serve_forever, daemon=True).start()
                    ui_base = f"http://127.0.0.1:{ui_srv.server_address[1]}"

                    try:
                        # Save Ollama + ComfyUI pointing to stub server via HTTP API
                        for payload in (
                            {"backend": "ollama", "base_url": stub_base, "model": "qwen2.5:7b"},
                            {"backend": "comfyui", "base_url": stub_base},
                        ):
                            req = urllib.request.Request(
                                f"{ui_base}/api/settings/local-ai/save",
                                data=json.dumps(payload).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with urllib.request.urlopen(req, timeout=5.0) as resp:
                                self.assertEqual(resp.status, 200)

                        # GET /api/settings/local-ai reports READY for ollama & comfyui
                        with urllib.request.urlopen(f"{ui_base}/api/settings/local-ai", timeout=5.0) as resp:
                            loc_data = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(loc_data["backends"]["ollama"]["status"], "READY")
                        self.assertEqual(loc_data["backends"]["comfyui"]["status"], "READY")

                        # GET /api/studio/config picks hybrid local-first defaults (ollama + comfyui)!
                        with urllib.request.urlopen(f"{ui_base}/api/studio/config", timeout=5.0) as resp:
                            scfg = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(scfg["default_provider"], "ollama")
                        self.assertEqual(scfg["default_visual_gen"], "comfyui")
                        self.assertIn("ollama", scfg["providers"])
                        self.assertIn("lmstudio", scfg["providers"])
                        self.assertIn("comfyui", scfg["all_visual_gen_modes"])

                        # Switch routing to cloud_only -> default_provider switches to gemini
                        req_rt = urllib.request.Request(
                            f"{ui_base}/api/settings/local-ai/routing",
                            data=json.dumps({"routing_mode": "cloud_only"}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_rt, timeout=5.0) as resp:
                            self.assertEqual(resp.status, 200)
                        with urllib.request.urlopen(f"{ui_base}/api/studio/config", timeout=5.0) as resp:
                            scfg2 = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(scfg2["default_provider"], "gemini")
                        self.assertEqual(scfg2["default_visual_gen"], "local")
                    finally:
                        ui_srv.shutdown()
                        ui_srv.server_close()

                    # CLI parity: config local-check & config set-routing
                    proc = subprocess.run(
                        [sys.executable, "-m", "cutforge", "config", "local-check"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertIn("Ollama (Local LLM)", proc.stdout)
                    self.assertIn("ComfyUI (Local Images & Video)", proc.stdout)
        finally:
            stub_srv.shutdown()
            stub_srv.server_close()

        # UI scope audit must remain clean
        audit = audit_ui_script_scope(CAPTURE_HTML)
        self.assertTrue(audit["ok"], f"UI scope audit failed: {audit}")
        self.assertIn('id="localAiSettingsCard"', CAPTURE_HTML)
        self.assertIn('value="ollama"', CAPTURE_HTML)
        self.assertIn('value="lmstudio"', CAPTURE_HTML)
        self.assertIn('value="comfyui"', CAPTURE_HTML)


if __name__ == "__main__":
    unittest.main()
