"""CutForge v2.5.0 Long-Form Prompt-to-Video & Webcam Studio acceptance tests (Tests 50-56).

Covers:
  Test 50: 15-minute webcam-incorporated prompt video (generate -> approve -> compile -> zero loop-guard warnings)
  Test 51: 30-minute pure prompt-to-video + strict <= 30 min validation cap
  Test 52: End-to-end CLI webcam + prompt video build (master MP4, SRT, chapters.txt, capture provenance)
  Test 53: Opt-in Gemini visual-plate generator (POST /v1beta/interactions, SHA-256 caching, secret hygiene, auth error)
  Test 54: 2-stage chunked multi-chapter LLM generation for 15-min longform via stub Gemini HTTP server
  Test 55: CutForge Studio web UI Prompt Studio tab & guarded /api/studio/* workflow (approval gate enforced)
  Test 56: Built-in zero-install Windows SAPI TTS helper (`cutforge tts-speak`)
"""

from __future__ import annotations

import base64
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cutforge.capture import record_capture
from cutforge.capture_ui import CaptureUIController, create_capture_ui_server
from cutforge.cli import main as cli_main
from cutforge.gen.compile import compile_draft
from cutforge.gen.models import RequestValidationError, parse_generation_request
from cutforge.gen.providers import ProviderAuthError
from cutforge.gen.workflow import approve_draft, generate_draft
from cutforge.media import probe_duration, probe_media
from cutforge.pipeline import build_project, check_project
from cutforge.tts_local import synthesize_wav


def _write_fast_stub_tts(path: Path, seconds_per_clip: float = 1.8) -> str:
    """Write a fast deterministic stub TTS script that generates a valid PCM WAV."""
    script = f"""
import math, struct, sys, wave
from pathlib import Path
args = sys.argv[1:]
out_idx = args.index('--output') + 1
out_path = Path(args[out_idx])
_ = sys.stdin.read()
out_path.parent.mkdir(parents=True, exist_ok=True)
sr = 16000
n = int(sr * {seconds_per_clip})
period = 64
cyc = [int(6000 * math.sin(2 * math.pi * i / period)) for i in range(period)]
buf = struct.pack(f'<{{period}}h', *cyc) * (n // period)
with wave.open(str(out_path), 'wb') as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(buf)
"""
    path.write_text(script.strip() + "\n", encoding="utf-8")
    return f'"{sys.executable}" "{path}" --voice {{voice}} --speed {{speed}} --output {{out}}'


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class TestV25LongformWebcam(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cutforge_v25_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # Test 50 — 15-minute webcam-incorporated prompt video
    # ------------------------------------------------------------------
    def test_50_longform_15min_webcam_incorporated_generation_and_compile(self) -> None:
        # Record a real synthetic webcam take (6s) via CutForge Capture engine
        seed_proj = self.root / "studio.json"
        seed_proj.write_text(json.dumps({"title": "Studio", "segments": []}), encoding="utf-8")
        cap = record_capture(
            project_path=seed_proj,
            test_source=True,
            duration=6.0,
            width=640,
            height=360,
            fps=30,
        )
        take_rel = cap.relative_path
        self.assertEqual(take_rel, "clips/take-001.mp4")

        req_path = self.root / "briefing_15m.request.json"
        req_path.write_text(
            json.dumps(
                {
                    "template": "longform",
                    "title": "15 Minute Workstation Security Briefing",
                    "prompt": "Explain workstation hardening, backup verification, incident response drills, and recovery playbooks.",
                    "provider": "mock",
                    "target_minutes": 15.0,
                    "visual_gen": "local",
                    "webcam_clips": [take_rel],
                    "voice": {"name": "default", "speed": 100},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        draft_dir = generate_draft(req_path, provider_override="mock")
        plan = json.loads((draft_dir / "script-plan.json").read_text(encoding="utf-8"))
        report = json.loads((draft_dir / "generation-report.json").read_text(encoding="utf-8"))

        # ~15 minutes at 140 wpm ≈ 2100 words across 6 chapters
        self.assertGreaterEqual(report["total_words"], 1800)
        self.assertLessEqual(report["total_words"], 2400)
        self.assertGreaterEqual(len(plan["chapters"]), 5)

        webcam_segs = [s for s in plan["segments"] if s["visual"]["kind"] == "webcam_clip"]
        self.assertGreaterEqual(len(webcam_segs), 8, "15-min webcam video must weave recurring webcam presenter beats")
        for ws in webcam_segs:
            self.assertEqual(ws["visual"]["source"], take_rel)

        approve_draft(draft_dir, approved_by="tester")
        tts_cmd = _write_fast_stub_tts(self.root / "stub_tts.py", seconds_per_clip=1.6)
        comp = compile_draft(draft_dir, tts_cmd_override=tts_cmd)

        self.assertEqual(comp.missing_assets, ())
        self.assertIsNotNone(comp.chapters_txt_path)
        assert comp.chapters_txt_path is not None
        ch_lines = [ln for ln in comp.chapters_txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(ch_lines), len(plan["chapters"]))
        self.assertTrue(ch_lines[0].startswith("00:00 "))

        # Check compiled project: must pass cleanly with ZERO loop-guard warnings
        chk = check_project(comp.project_path, tts_cmd_override=tts_cmd)
        self.assertTrue(chk.ok, "\n".join(i.format() for i in chk.issues))
        lg_warnings = [w for w in chk.warnings if "loop" in w.message.lower() or "repeat" in w.message.lower()]
        self.assertEqual(lg_warnings, [], f"Unexpected loop-guard warnings: {lg_warnings}")

    # ------------------------------------------------------------------
    # Test 51 — 30-minute baseline + 2-hour (120 min) multi-hour prompt video
    # ------------------------------------------------------------------
    def test_51_longform_30min_baseline_and_2hour_multihour_support(self) -> None:
        # 2-hour (120.0 min) request validates cleanly and auto-scales default web size_cap_mb
        req_2h = parse_generation_request(
            {
                "template": "longform",
                "title": "Two Hour Masterclass",
                "prompt": "Comprehensive end-to-end systems engineering and deterministic video architecture.",
                "provider": "mock",
                "target_minutes": 120.0,
            }
        )
        self.assertEqual(req_2h.target_minutes, 120.0)
        self.assertGreaterEqual(req_2h.size_cap_mb, 900.0)

        # Generate a complete 2-hour (120 min) script plan (~16,800 words across 24 chapters)
        req_2h_path = self.root / "feature_120m.request.json"
        req_2h_path.write_text(
            json.dumps(
                {
                    "template": "longform",
                    "title": "Two Hour Masterclass",
                    "prompt": "Comprehensive systems engineering, security architecture, observability, and operations.",
                    "provider": "mock",
                    "target_minutes": 120.0,
                    "visual_gen": "local",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        draft_2h = generate_draft(req_2h_path, provider_override="mock")
        plan_2h = json.loads((draft_2h / "script-plan.json").read_text(encoding="utf-8"))
        rep_2h = json.loads((draft_2h / "generation-report.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(rep_2h["total_words"], 15000)
        self.assertLessEqual(rep_2h["total_words"], 18500)
        self.assertGreaterEqual(len(plan_2h["chapters"]), 20)
        self.assertGreaterEqual(len(plan_2h["segments"]), 250)

        # 30.0 minutes baseline pure prompt-to-video compiles with 0 missing assets & zero warnings
        req_path = self.root / "feature_30m.request.json"
        req_path.write_text(
            json.dumps(
                {
                    "template": "longform",
                    "title": "Complete Systems Reliability Guide",
                    "prompt": "Cover deterministic pipelines, observability, chaos testing, zero-downtime releases, and postmortems.",
                    "provider": "mock",
                    "target_minutes": 30.0,
                    "visual_gen": "local",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        draft_dir = generate_draft(req_path, provider_override="mock")
        plan = json.loads((draft_dir / "script-plan.json").read_text(encoding="utf-8"))
        report = json.loads((draft_dir / "generation-report.json").read_text(encoding="utf-8"))

        self.assertGreaterEqual(report["total_words"], 3700)
        self.assertLessEqual(report["total_words"], 4700)
        self.assertEqual(len(plan["chapters"]), 10)
        self.assertGreaterEqual(len(plan["segments"]), 80)

        approve_draft(draft_dir, approved_by="tester")
        tts_cmd = _write_fast_stub_tts(self.root / "stub_tts.py", seconds_per_clip=1.2)
        comp = compile_draft(draft_dir, tts_cmd_override=tts_cmd)
        self.assertEqual(comp.missing_assets, ())
        self.assertIsNotNone(comp.chapters_txt_path)

        chk = check_project(comp.project_path, tts_cmd_override=tts_cmd)
        self.assertTrue(chk.ok, "\n".join(i.format() for i in chk.issues))
        self.assertEqual(chk.warnings, [])

    # ------------------------------------------------------------------
    # Test 52 — End-to-end CLI webcam + prompt video build & provenance
    # ------------------------------------------------------------------
    def test_52_end_to_end_webcam_prompt_video_build_and_provenance(self) -> None:
        seed_proj = self.root / "cap.json"
        seed_proj.write_text(json.dumps({"title": "Cap", "segments": []}), encoding="utf-8")
        cap = record_capture(
            project_path=seed_proj,
            test_source=True,
            duration=3.0,
            width=640,
            height=360,
            fps=30,
        )
        draft_dir = self.root / "cli_feature.draft"
        tts_cmd = _write_fast_stub_tts(self.root / "stub_tts.py", seconds_per_clip=1.5)

        rc_gen = cli_main(
            [
                "generate",
                "--prompt",
                "Walk through quick workstation backup checks.",
                "--title",
                "CLI Webcam Feature",
                "--minutes",
                "1.0",
                "--webcam",
                str(cap.output_path),
                "--provider",
                "mock",
                "--out-dir",
                str(draft_dir),
            ]
        )
        self.assertEqual(rc_gen, 0)
        self.assertEqual(cli_main(["approve", str(draft_dir), "--by", "tester"]), 0)
        self.assertEqual(cli_main(["compile", str(draft_dir), "--tts-cmd", tts_cmd]), 0)

        proj_json = draft_dir / "compiled" / "project.json"
        rep = build_project(proj_json, skip_web=True, tts_cmd_override=tts_cmd)
        self.assertIsNotNone(rep.master_path)
        master_info = probe_media(Path(rep.master_path))
        self.assertTrue(master_info.has_video and master_info.has_audio)
        self.assertGreater(master_info.duration or 0.0, 3.0)
        self.assertTrue((draft_dir / "compiled" / "chapters.txt").is_file())
        self.assertTrue(len(rep.frame_check_paths) >= 2)

        # At least one webcam presenter segment must carry capture provenance
        rep_json = json.loads((draft_dir / "compiled" / "CLI Webcam Feature.report.json").read_text(encoding="utf-8"))
        with_prov = [s for s in rep_json["segments"] if s.get("capture_provenance")]
        self.assertGreaterEqual(len(with_prov), 1)

    # ------------------------------------------------------------------
    # Test 53 — Opt-in Gemini visual-plate generator & SHA-256 caching
    # ------------------------------------------------------------------
    def test_53_opt_in_gemini_visual_plate_generator_and_caching(self) -> None:
        # Prepare tiny valid PNG returned by the local stub server
        im = Image.new("RGB", (320, 180), (42, 118, 188))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        calls: list[dict] = []

        class _StubHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                calls.append(
                    {
                        "path": self.path,
                        "api_key": self.headers.get("x-goog-api-key"),
                        "api_rev": self.headers.get("Api-Revision"),
                        "body": body,
                    }
                )
                resp = json.dumps({"output_image": {"data": b64_png}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        req_path = self.root / "gem_plates.request.json"
        req_path.write_text(
            json.dumps(
                {
                    "template": "longform",
                    "title": "Gemini Plate Test",
                    "prompt": "Visualize modern clean studio telemetry.",
                    "provider": "mock",
                    "target_minutes": 1.0,
                    "visual_gen": "gemini",
                }
            ),
            encoding="utf-8",
        )
        draft_dir = generate_draft(req_path, provider_override="mock")
        approve_draft(draft_dir, approved_by="tester")
        tts_cmd = _write_fast_stub_tts(self.root / "stub_tts.py", seconds_per_clip=1.2)

        saved_env = {k: os.environ.get(k) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_ACCESS_TOKEN", "CUTFORGE_GEMINI_BASE_URL")}
        try:
            # Missing key must fail loudly with ProviderAuthError
            for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_ACCESS_TOKEN"):
                os.environ.pop(k, None)
            with self.assertRaises(ProviderAuthError):
                compile_draft(draft_dir, tts_cmd_override=tts_cmd)

            # With key + stub base URL, Gemini plates render and cache by SHA-256
            secret_key = "DUMMY-PLATE-SECRET-KEY-98765"
            os.environ["GEMINI_API_KEY"] = secret_key
            os.environ["CUTFORGE_GEMINI_BASE_URL"] = f"http://127.0.0.1:{port}"

            comp1 = compile_draft(draft_dir, tts_cmd_override=tts_cmd)
            self.assertGreaterEqual(len(calls), 1)
            self.assertEqual(calls[0]["path"], "/v1beta/interactions")
            self.assertEqual(calls[0]["api_key"], secret_key)
            self.assertEqual(calls[0]["api_rev"], "2026-05-20")
            self.assertEqual(calls[0]["body"]["model"], "gemini-nano-banana-2.1")

            # Verify fitted 1280x720 PNG plate exists & secret is redacted everywhere
            plate_files = list((comp1.out_dir / "generated_assets").glob("gemini_plate_*.png"))
            self.assertGreaterEqual(len(plate_files), 1)
            with Image.open(plate_files[0]) as pim:
                self.assertEqual(pim.size, (1280, 720))

            for check_f in (comp1.project_path, comp1.compile_report_path):
                self.assertNotIn(secret_key, check_f.read_text(encoding="utf-8"))

            # Re-compile to same out_dir must hit SHA-256 cache with 0 extra HTTP calls
            count_before = len(calls)
            compile_draft(draft_dir, out_dir=comp1.out_dir, tts_cmd_override=tts_cmd)
            self.assertEqual(len(calls), count_before)
        finally:
            srv.shutdown()
            srv.server_close()
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    # ------------------------------------------------------------------
    # Test 54 — 2-stage chunked multi-chapter LLM generation (15 min)
    # ------------------------------------------------------------------
    def test_54_chunked_multi_chapter_llm_generation_for_15min(self) -> None:
        seen_payloads: list[dict] = []

        class _ChunkedStub(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_payloads.append(body)
                idx = len(seen_payloads)

                if idx == 1:
                    # Stage 1: Outline with 3 chapters
                    reply_obj = {
                        "chapters": [
                            {"id": "ch_01", "title": "Opening Context", "focus": "Introduce workflow", "target_words": 700, "include_webcam": True},
                            {"id": "ch_02", "title": "Deep Dive Execution", "focus": "Core practice", "target_words": 700, "include_webcam": True},
                            {"id": "ch_03", "title": "Summary & Action Plan", "focus": "Next steps", "target_words": 700, "include_webcam": True},
                        ],
                        "youtube": {"description_draft": "Chunked 15-min briefing.", "tags": ["cutforge", "briefing"]},
                    }
                else:
                    ch_num = idx - 1
                    ch_id = f"ch_{ch_num:02d}"
                    reply_obj = {
                        "segments": [
                            {
                                "id": f"{ch_id}_s01",
                                "chapter": ch_id,
                                "narration_text": " ".join(["Verified"] * 45) + ".",
                                "visual": {
                                    "kind": "title_card" if ch_num == 1 else "slide_card",
                                    "source": None,
                                    "prompt": f"Chapter {ch_num} studio slide.",
                                    "source_name": None,
                                    "source_url": None,
                                    "treatment_hint": "push_in",
                                },
                                "cards": [{"lines": [f"CHAPTER {ch_num}", "Key studio overview"], "purpose": "title" if ch_num == 1 else "slide"}],
                                "on_screen_text": f"Chapter {ch_num}",
                                "severity": None,
                                "globe_marker": None,
                            },
                            {
                                "id": f"{ch_id}_s02",
                                "chapter": ch_id,
                                "narration_text": " ".join(["Presenter"] * 45) + ".",
                                "visual": {
                                    "kind": "webcam_clip",
                                    "source": "clips/take-001.mp4",
                                    "prompt": f"Presenter webcam beat {ch_num}.",
                                    "source_name": None,
                                    "source_url": None,
                                    "treatment_hint": ["tight_center push_in", "tight_left pull_out", "tight_right push_in"][(ch_num - 1) % 3],
                                },
                                "cards": [{"lines": [f"PRESENTER NOTE {ch_num}"], "purpose": "presenter"}],
                                "on_screen_text": f"Presenter {ch_num}",
                                "severity": None,
                                "globe_marker": None,
                            },
                        ]
                    }

                resp = json.dumps(
                    {
                        "candidates": [{"content": {"parts": [{"text": json.dumps(reply_obj)}]}}],
                        "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 80, "totalTokenCount": 130},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ChunkedStub)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        req_path = self.root / "chunked_15m.request.json"
        req_path.write_text(
            json.dumps(
                {
                    "template": "longform",
                    "title": "Chunked 15 Minute Briefing",
                    "prompt": "Cover operational checklists with presenter beats.",
                    "provider": "gemini",
                    "target_minutes": 15.0,
                    "webcam_clips": ["clips/take-001.mp4"],
                }
            ),
            encoding="utf-8",
        )

        saved_env = {k: os.environ.get(k) for k in ("GEMINI_API_KEY", "CUTFORGE_GEMINI_BASE_URL")}
        try:
            os.environ["GEMINI_API_KEY"] = "DUMMY-CHUNKED-KEY-1234"
            os.environ["CUTFORGE_GEMINI_BASE_URL"] = f"http://127.0.0.1:{port}"

            draft_dir = generate_draft(req_path, provider_override="gemini")
            self.assertEqual(len(seen_payloads), 4, "Expected 1 outline call + 3 chapter calls")
            self.assertEqual(seen_payloads[0]["generationConfig"].get("maxOutputTokens"), 32768)

            plan = json.loads((draft_dir / "script-plan.json").read_text(encoding="utf-8"))
            self.assertEqual(len(plan["chapters"]), 3)
            self.assertEqual(len(plan["segments"]), 6)
            wc_segs = [s for s in plan["segments"] if s["visual"]["kind"] == "webcam_clip"]
            self.assertEqual(len(wc_segs), 3)
        finally:
            srv.shutdown()
            srv.server_close()
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    # ------------------------------------------------------------------
    # Test 55 — CutForge Studio Web UI Prompt Studio tab & guarded API
    # ------------------------------------------------------------------
    def test_55_studio_web_ui_prompt_tab_and_guarded_api_workflow(self) -> None:
        ctrl = CaptureUIController(workspace_dir=self.root)
        srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"{base}/", timeout=10) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("Prompt Studio", html)
            self.assertIn('id="studioMinutes"', html)
            self.assertIn('data-mins="120"', html)
            self.assertIn('id="studioWebcam"', html)
            self.assertIn('id="studioVisualGen"', html)

            code, cfg = _http_json(f"{base}/api/studio/config")
            self.assertEqual(code, 200)
            self.assertEqual(cfg["baseline_minutes"], 30.0)
            self.assertIn(120, cfg["presets_minutes"])
            self.assertEqual(cfg["visual_gen_modes"], ["local", "gemini"])

            # Non-positive minutes rejected, while 120 minutes (2 hours) is accepted cleanly
            code_bad, _ = _http_json(
                f"{base}/api/studio/generate",
                method="POST",
                body={"title": "Zero Min", "prompt": "Test", "target_minutes": 0, "provider": "mock"},
            )
            self.assertEqual(code_bad, 400)

            code_2h, gen_2h = _http_json(
                f"{base}/api/studio/generate",
                method="POST",
                body={"title": "Two Hour UI Draft", "prompt": "Full two hour course.", "target_minutes": 120, "provider": "mock"},
            )
            self.assertEqual(code_2h, 200, gen_2h)
            self.assertGreaterEqual(gen_2h["total_words"], 15000)

            # Valid generate -> draft
            code_g, gen = _http_json(
                f"{base}/api/studio/generate",
                method="POST",
                body={
                    "title": "UI Prompt Feature",
                    "prompt": "Build a quick studio walkthrough from prompt.",
                    "target_minutes": 1.0,
                    "provider": "mock",
                    "visual_gen": "local",
                },
            )
            self.assertEqual(code_g, 200, gen)
            self.assertEqual(gen["status"], "draft")
            draft_dir = gen["draft_dir"]

            # Build BEFORE approval MUST fail with HTTP 400
            tts_cmd = _write_fast_stub_tts(self.root / "stub_tts.py", seconds_per_clip=1.2)
            code_unapp, err_unapp = _http_json(
                f"{base}/api/studio/build",
                method="POST",
                body={"draft_dir": draft_dir, "tts_cmd": tts_cmd, "skip_web": True, "sync": True},
            )
            self.assertEqual(code_unapp, 400)
            self.assertIn("unapproved", err_unapp["error"].lower())

            # Approve -> build succeeds cleanly
            code_app, app_res = _http_json(
                f"{base}/api/studio/approve",
                method="POST",
                body={"draft_dir": draft_dir, "approved_by": "ui-tester"},
            )
            self.assertEqual(code_app, 200)
            self.assertEqual(app_res["state"], "approved")

            code_b, b_res = _http_json(
                f"{base}/api/studio/build",
                method="POST",
                body={"draft_dir": draft_dir, "tts_cmd": tts_cmd, "skip_web": True, "sync": True},
            )
            self.assertEqual(code_b, 200, b_res)
            self.assertEqual(b_res["state"], "done", b_res)
            self.assertTrue(Path(b_res["master_path"]).is_file())
            self.assertGreater(probe_duration(Path(b_res["master_path"])), 3.0)
        finally:
            srv.shutdown()
            srv.server_close()

    # ------------------------------------------------------------------
    # Test 56 — Built-in Windows SAPI TTS helper
    # ------------------------------------------------------------------
    @unittest.skipUnless(sys.platform == "win32", "Windows SAPI TTS test runs on Windows")
    def test_56_local_windows_sapi_tts_helper(self) -> None:
        out_wav = self.root / "sapi_hello.wav"
        synthesize_wav("CutForge workstation speech synthesis check.", out_wav, speed=105)
        self.assertTrue(out_wav.is_file())
        dur = probe_duration(out_wav)
        self.assertGreater(dur, 0.3, f"Expected audible WAV > 0.3s, got {dur:.3f}s")

        # CLI `tts-speak --text ...` check
        out_wav2 = self.root / "sapi_cli.wav"
        rc = cli_main(["tts-speak", "--text", "Ready to build.", "--output", str(out_wav2)])
        self.assertEqual(rc, 0)
        self.assertGreater(probe_duration(out_wav2), 0.3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
