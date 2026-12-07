"""CutForge v2.0 Generative Studio acceptance tests (tests 13-18; test 19 is full suite regression)."""

from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from cutforge.gen.models import (
    PlanValidationError,
    RequestValidationError,
    parse_generation_request,
    validate_script_plan,
)
from cutforge.gen.providers import BaseProvider, MockProvider, ProviderResult
from cutforge.gen.workflow import generate_draft
from cutforge.media import probe_duration
from cutforge.schema import get_project_paths

from tests.fixtures import generate_color_clip, generate_still_image, write_mock_tts_script
from tests.test_acceptance import REPO_ROOT


def run_cli_env(
    args: list[str],
    *,
    cwd: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "cutforge", *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _parse_youtube_chapters(chapters_text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for raw_line in chapters_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^(?:(\d+):)?(\d{2}):(\d{2})\s+(.+)$", line)
        assert m, f"Invalid YouTube chapter line: {line!r}"
        hrs = int(m.group(1) or 0)
        mins = int(m.group(2))
        secs = int(m.group(3))
        title = m.group(4).strip()
        out.append((hrs * 3600 + mins * 60 + secs, title))
    return out


class _StubLLMServer:
    """Local offline HTTP server mimicking Gemini generateContent and Claude Messages APIs."""

    def __init__(self, handler_fn: Any) -> None:
        self._handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body_bytes = self.rfile.read(length)
                body_json = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                rec = {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body_json,
                }
                parent.requests.append(rec)
                status, resp_obj = parent._handler_fn(len(parent.requests), rec)
                resp_bytes = json.dumps(resp_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_StubLLMServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


class CutForgeV20AcceptanceTests(unittest.TestCase):
    """Acceptance tests 13-18 for CutForge v2.0 Generative Studio."""

    def test_13_training_end_to_end_and_chapters(self) -> None:
        """Acceptance Test 13: Training generate -> approve -> compile -> check -> build + chapters.txt."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t13_") as td:
            root = Path(td)
            req_src = REPO_ROOT / "templates" / "training_example.request.json"
            req_dst = root / "training_example.request.json"
            shutil.copy2(req_src, req_dst)

            # Synthetic visual fixtures matching the worked training example sources
            assets = root / "assets"
            generate_color_clip(assets / "setup_walkthrough.mp4", duration_seconds=4.0, color="0x122230")
            generate_still_image(assets / "permissions_panel.png", bg_rgb=(20, 28, 42))
            generate_color_clip(assets / "verify_run.mp4", duration_seconds=4.0, color="0x102820")

            mock_tts = write_mock_tts_script(root / "mock_tts.py")
            tts_cmd = f'"{sys.executable}" "{mock_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            # 1. Generate draft with mock provider
            res_gen = run_cli_env(["generate", str(req_dst), "--provider", "mock"])
            self.assertEqual(res_gen.returncode, 0, f"generate failed:\n{res_gen.stderr}")

            draft_dir = root / "training_example.request.draft"
            for fname in (
                "request.json",
                "script-plan.json",
                "script.md",
                "asset-plan.md",
                "generation-report.json",
                "status.json",
            ):
                self.assertTrue((draft_dir / fname).is_file(), f"Missing draft artifact: {fname}")

            status_before = json.loads((draft_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status_before["state"], "draft")

            # 2. Approve draft
            res_app = run_cli_env(["approve", str(draft_dir), "--by", "qa-reviewer"])
            self.assertEqual(res_app.returncode, 0, f"approve failed:\n{res_app.stderr}")
            status_after = json.loads((draft_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status_after["state"], "approved")
            self.assertEqual(status_after["approved_by"], "qa-reviewer")
            self.assertTrue(status_after["approved_at"])

            # 3. Compile draft (synthesizes + probes narration to finalize chapters.txt)
            res_cmp = run_cli_env(["compile", str(draft_dir), "--tts-cmd", tts_cmd])
            self.assertEqual(res_cmp.returncode, 0, f"compile failed:\n{res_cmp.stderr}")

            compiled_dir = draft_dir / "compiled"
            project_json = compiled_dir / "project.json"
            chapters_txt = compiled_dir / "chapters.txt"
            compile_report_path = compiled_dir / "compile-report.json"

            self.assertTrue(project_json.is_file())
            self.assertTrue(chapters_txt.is_file())
            self.assertTrue(compile_report_path.is_file())

            cmp_report = json.loads(compile_report_path.read_text(encoding="utf-8"))
            self.assertEqual(cmp_report["missing_asset_count"], 0)

            # Verify training themes & step numbering
            proj_data = json.loads(project_json.read_text(encoding="utf-8"))
            seg_map = {s["id"]: s for s in proj_data["segments"]}
            self.assertEqual(seg_map["task1_step_configure"]["theme"], "red")  # warning -> red
            self.assertEqual(seg_map["task1_checkpoint"]["theme"], "green")    # checkpoint -> green
            self.assertEqual(seg_map["task2_summary"]["theme"], "green")       # summary -> green
            self.assertTrue(seg_map["task1_step_open"]["cards"][0]["lines"][0].startswith("STEP 1"))
            self.assertTrue(seg_map["task2_step_verify"]["cards"][0]["lines"][0].startswith("STEP 1"))

            # 4. Check & build compiled project end-to-end
            res_chk = run_cli_env(["check", str(project_json), "--tts-cmd", tts_cmd])
            self.assertEqual(res_chk.returncode, 0, f"check failed:\n{res_chk.stdout}\n{res_chk.stderr}")

            res_bld = run_cli_env(["build", str(project_json), "--skip-web", "--tts-cmd", tts_cmd])
            self.assertEqual(res_bld.returncode, 0, f"build failed:\n{res_bld.stderr}")

            paths = get_project_paths(project_json, proj_data["title"])
            build_rep = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(
                probe_duration(paths.master_path),
                build_rep["planned_duration_seconds"],
                delta=0.5,
            )

            # 5. Verify chapters.txt starts with 00:00, offsets monotonic, within ±0.5s of probed starts
            ch_lines = _parse_youtube_chapters(chapters_txt.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(ch_lines), 4)
            self.assertEqual(ch_lines[0][0], 0, "chapters.txt must start at 00:00")
            for prev_t, next_t in zip(ch_lines, ch_lines[1:]):
                self.assertGreaterEqual(next_t[0], prev_t[0], "Chapter timestamps must be monotonic")

            plan_data = json.loads((draft_dir / "script-plan.json").read_text(encoding="utf-8"))
            built_offsets = {s["id"]: s["offset_seconds"] for s in build_rep["segments"]}
            for (ch_sec, ch_title), ch_obj in zip(ch_lines, plan_data["chapters"]):
                self.assertEqual(ch_title, ch_obj["title"])
                expected_offset = built_offsets[ch_obj["segment_ids"][0]]
                self.assertAlmostEqual(ch_sec, expected_offset, delta=0.55)

            # 6. Missing visual files must be flagged asset_missing=True and surfaced by check
            shutil.rmtree(assets)
            missing_out = root / "compiled_missing"
            res_cmp2 = run_cli_env(["compile", str(draft_dir), "--out", str(missing_out), "--tts-cmd", tts_cmd])
            self.assertEqual(res_cmp2.returncode, 0, f"compile with missing assets failed:\n{res_cmp2.stderr}")
            rep_missing = json.loads((missing_out / "compile-report.json").read_text(encoding="utf-8"))
            self.assertGreater(rep_missing["missing_asset_count"], 0)
            self.assertTrue(any(s["asset_missing"] for s in rep_missing["segments"]))
            res_chk_missing = run_cli_env(["check", str(missing_out / "project.json"), "--tts-cmd", tts_cmd])
            self.assertNotEqual(res_chk_missing.returncode, 0)

    def test_14_behind_the_mask_rules_and_loop_guard(self) -> None:
        """Acceptance Test 14: BTM 5 locked chapters, severity>=3 headline cards, anti-loop, zero loop-guard warnings."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t14_") as td:
            root = Path(td)
            req_src = REPO_ROOT / "templates" / "behind_the_mask_example.request.json"
            req_dst = root / "behind_the_mask_example.request.json"
            shutil.copy2(req_src, req_dst)

            # 10s synthetic clips matching real generator clip length
            assets = root / "assets"
            generate_color_clip(assets / "host_studio.mp4", duration_seconds=10.0, color="0x111a28")
            generate_color_clip(assets / "editorial_globe.mp4", duration_seconds=10.0, color="0x181426")

            mock_tts = write_mock_tts_script(root / "mock_tts.py")
            tts_cmd = f'"{sys.executable}" "{mock_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            res_gen = run_cli_env(["generate", str(req_dst), "--provider", "mock"])
            self.assertEqual(res_gen.returncode, 0, f"BTM generate failed:\n{res_gen.stderr}")

            draft_dir = root / "behind_the_mask_example.request.draft"
            plan = json.loads((draft_dir / "script-plan.json").read_text(encoding="utf-8"))

            # Locked 5 chapters in exact order
            self.assertEqual(
                [c["title"] for c in plan["chapters"]],
                [
                    "Cyber Threats & Attacks",
                    "Government Warnings",
                    "War Reports",
                    "Earthquakes",
                    "Positive / Good Vibes",
                ],
            )

            # Severity >= 3 => headline_card + source_name + source_url; < 3 => globe/host_clip <= 22 words
            for seg in plan["segments"]:
                sev = seg["severity"]
                self.assertIn(sev, (1, 2, 3, 4, 5))
                vis = seg["visual"]
                if sev >= 3:
                    self.assertEqual(vis["kind"], "headline_card")
                    self.assertTrue(vis["source_name"])
                    self.assertTrue(str(vis["source_url"]).startswith("https://"))
                else:
                    self.assertIn(vis["kind"], ("globe", "host_clip"))
                    self.assertLessEqual(len(seg["narration_text"].split()), 22)
                self.assertIsNotNone(seg["globe_marker"])

            # Approve & compile
            res_app = run_cli_env(["approve", str(draft_dir)])
            self.assertEqual(res_app.returncode, 0, f"BTM approve failed:\n{res_app.stderr}")

            res_cmp = run_cli_env(["compile", str(draft_dir), "--tts-cmd", tts_cmd])
            self.assertEqual(res_cmp.returncode, 0, f"BTM compile failed:\n{res_cmp.stderr}")

            compiled_proj = draft_dir / "compiled" / "project.json"
            res_chk = run_cli_env(["check", str(compiled_proj), "--tts-cmd", tts_cmd])
            self.assertEqual(res_chk.returncode, 0, f"BTM check failed:\n{res_chk.stdout}\n{res_chk.stderr}")
            combined = (res_chk.stdout + "\n" + res_chk.stderr).lower()
            self.assertNotIn("loop-guard", combined, f"Expected zero loop-guard warnings:\n{combined}")
            self.assertNotIn("max_unique_motion_seconds", combined, f"Expected zero Detector B warnings:\n{combined}")

            # Verify BTM lane-purity rule rejects marketing copy in YouTube metadata
            req_obj = parse_generation_request(json.loads(req_dst.read_text(encoding="utf-8")))
            polluted = json.loads(json.dumps(plan))
            polluted["youtube"]["description_draft"] += " Book a demo and get a free trial today!"
            val_polluted = validate_script_plan(polluted, req_obj)
            self.assertFalse(val_polluted.ok)
            self.assertTrue(any("lane purity" in e.lower() for e in val_polluted.errors))

    def test_15_approval_gate_strict(self) -> None:
        """Acceptance Test 15: compile refuses unapproved draft (non-zero, writes nothing); succeeds after approve."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t15_") as td:
            root = Path(td)
            req_dst = root / "btm.request.json"
            shutil.copy2(REPO_ROOT / "templates" / "behind_the_mask_example.request.json", req_dst)

            res_gen = run_cli_env(["generate", str(req_dst), "--provider", "mock"])
            self.assertEqual(res_gen.returncode, 0, f"generate failed:\n{res_gen.stderr}")

            draft_dir = root / "btm.request.draft"
            explicit_out = root / "should_not_exist"

            # Unapproved compile must fail non-zero and write NOTHING
            res_unapp = run_cli_env(["compile", str(draft_dir), "--out", str(explicit_out)])
            self.assertNotEqual(res_unapp.returncode, 0)
            self.assertFalse(explicit_out.exists(), "Unapproved compile must write nothing")
            self.assertFalse((draft_dir / "compiled").exists(), "Unapproved compile must not create default compiled dir")

            # After approve, compile succeeds
            res_app = run_cli_env(["approve", str(draft_dir), "--by", "gate-tester"])
            self.assertEqual(res_app.returncode, 0, f"approve failed:\n{res_app.stderr}")

            res_ok = run_cli_env(["compile", str(draft_dir), "--out", str(explicit_out)])
            self.assertEqual(res_ok.returncode, 0, f"compile after approve failed:\n{res_ok.stderr}")
            self.assertTrue((explicit_out / "project.json").is_file())

    def test_16_provider_parity_and_repair_retry(self) -> None:
        """Acceptance Test 16: Gemini & Claude stub HTTP contract tests + exact single repair retry."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t16_") as td:
            root = Path(td)
            req_dst = root / "btm.request.json"
            shutil.copy2(REPO_ROOT / "templates" / "behind_the_mask_example.request.json", req_dst)
            req_obj = parse_generation_request(json.loads(req_dst.read_text(encoding="utf-8")), provider_override="mock")
            valid_plan = MockProvider().generate(req_obj, "system").parsed
            assert isinstance(valid_plan, dict)

            # --- 16A. Gemini contract + 5xx single retry + validation repair retry (recovers on attempt 2) ---
            malformed_plan = json.loads(json.dumps(valid_plan))
            malformed_plan["segments"][0]["visual"]["source_url"] = None  # violates severity>=3 rule

            def gemini_handler(call_num: int, rec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                # Call 1: transient 503 (tests HTTP 5xx single retry inside attempt 1)
                if call_num == 1:
                    return 503, {"error": {"message": "temporary overload"}}
                # Call 2: returns malformed plan (triggers 1 validation repair retry)
                if call_num == 2:
                    return 200, {
                        "candidates": [{"content": {"parts": [{"text": json.dumps(malformed_plan)}]}}],
                        "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 300, "totalTokenCount": 420},
                    }
                # Call 3: repair attempt returns valid plan
                return 200, {
                    "candidates": [{"content": {"parts": [{"text": json.dumps(valid_plan)}]}}],
                    "usageMetadata": {"promptTokenCount": 180, "candidatesTokenCount": 310, "totalTokenCount": 490},
                }

            with _StubLLMServer(gemini_handler) as srv:
                draft_gem = root / "gem.draft"
                res = run_cli_env(
                    ["generate", str(req_dst), "--provider", "gemini", "--out-dir", str(draft_gem)],
                    extra_env={
                        "GEMINI_API_KEY": "STUB_GEMINI_CONTRACT_KEY",
                        "CUTFORGE_GEMINI_MODEL": "gemini-4-hydrogen",
                        "CUTFORGE_GEMINI_BASE_URL": srv.base_url,
                        "CUTFORGE_HTTP_RETRY_DELAY": "0.01",
                    },
                )
                self.assertEqual(res.returncode, 0, f"Gemini contract test failed:\n{res.stderr}")
                # 1 (503) + 1 (malformed) + 1 (repair) = 3 HTTP calls
                self.assertEqual(len(srv.requests), 3)
                first_req = srv.requests[0]
                self.assertEqual(first_req["path"], "/v1beta/models/gemini-4-hydrogen:generateContent")
                self.assertEqual(first_req["headers"].get("x-goog-api-key"), "STUB_GEMINI_CONTRACT_KEY")
                self.assertNotIn("STUB_GEMINI_CONTRACT_KEY", first_req["path"])
                self.assertEqual(
                    first_req["body"]["generationConfig"]["responseMimeType"],
                    "application/json",
                )
                # Repair call must include the validation error from attempt 1
                repair_prompt = srv.requests[2]["body"]["contents"][0]["parts"][0]["text"]
                self.assertIn("source_url", repair_prompt)

                gen_rep = json.loads((draft_gem / "generation-report.json").read_text(encoding="utf-8"))
                self.assertEqual(gen_rep["provider"], "gemini")
                self.assertEqual(gen_rep["model"], "gemini-4-hydrogen")
                self.assertEqual(gen_rep["attempts"], 2)
                self.assertEqual(gen_rep["usage"]["total_tokens"], 910)

            # --- 16B. Claude contract + persistent failure saves errors after exactly ONE repair retry ---
            def claude_fail_handler(call_num: int, rec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                # Always return broken JSON/invalid plan to verify exact 1 repair retry -> loud failure
                return 200, {
                    "content": [{"type": "text", "text": json.dumps(malformed_plan)}],
                    "usage": {"input_tokens": 100, "output_tokens": 200},
                }

            with _StubLLMServer(claude_fail_handler) as srv:
                draft_fail = root / "claude_fail.draft"
                res_fail = run_cli_env(
                    ["generate", str(req_dst), "--provider", "claude", "--out-dir", str(draft_fail)],
                    extra_env={
                        "ANTHROPIC_API_KEY": "STUB_CLAUDE_CONTRACT_KEY",
                        "CUTFORGE_CLAUDE_MODEL": "claude-sonnet-4-6",
                        "CUTFORGE_CLAUDE_BASE_URL": srv.base_url,
                    },
                )
                self.assertNotEqual(res_fail.returncode, 0)
                # Exactly 2 calls: 1 initial + 1 repair retry
                self.assertEqual(len(srv.requests), 2)
                self.assertEqual(srv.requests[0]["path"], "/v1/messages")
                self.assertEqual(srv.requests[0]["headers"].get("x-api-key"), "STUB_CLAUDE_CONTRACT_KEY")
                self.assertTrue((draft_fail / "validation-errors.json").is_file())
                err_doc = json.loads((draft_fail / "validation-errors.json").read_text(encoding="utf-8"))
                self.assertEqual(err_doc["attempts"], 2)
                self.assertTrue(err_doc["errors"])

            # --- 16C. Claude happy-path contract ---
            def claude_ok_handler(call_num: int, rec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                return 200, {
                    "content": [{"type": "text", "text": json.dumps(valid_plan)}],
                    "usage": {"input_tokens": 111, "output_tokens": 222},
                }

            with _StubLLMServer(claude_ok_handler) as srv:
                draft_ok = root / "claude_ok.draft"
                res_ok = run_cli_env(
                    ["generate", str(req_dst), "--provider", "claude", "--out-dir", str(draft_ok)],
                    extra_env={
                        "ANTHROPIC_API_KEY": "STUB_CLAUDE_OK_KEY",
                        "CUTFORGE_CLAUDE_MODEL": "claude-sonnet-4-6",
                        "CUTFORGE_CLAUDE_BASE_URL": srv.base_url,
                    },
                )
                self.assertEqual(res_ok.returncode, 0, f"Claude contract test failed:\n{res_ok.stderr}")
                self.assertEqual(len(srv.requests), 1)
                rep_ok = json.loads((draft_ok / "generation-report.json").read_text(encoding="utf-8"))
                self.assertEqual(rep_ok["provider"], "claude")
                self.assertEqual(rep_ok["usage"]["input_tokens"], 111)
                self.assertEqual(rep_ok["usage"]["output_tokens"], 222)

    def test_17_gender_voice_guard(self) -> None:
        """Acceptance Test 17: Female presenter + male voice errors BEFORE any provider call; matching pair passes."""
        class _SpyProvider(BaseProvider):
            name = "mock"
            model = "spy-v2"

            def __init__(self) -> None:
                self.calls = 0

            def generate(self, request, system_template, *, repair_errors=None, previous_raw=None) -> ProviderResult:
                self.calls += 1
                return MockProvider().generate(request, system_template)

        with tempfile.TemporaryDirectory(prefix="cutforge_t17_") as td:
            root = Path(td)
            base_req = json.loads((REPO_ROOT / "templates" / "training_example.request.json").read_text(encoding="utf-8"))

            # Mismatch 1: female_defender presenter + male voice
            mismatch_req = json.loads(json.dumps(base_req))
            mismatch_req["presenter"] = {"kind": "female_defender", "gender": "female"}
            mismatch_req["voice"] = {"name": "deep_male_v1", "gender": "male", "speed": 100}
            p_bad = root / "mismatch.request.json"
            p_bad.write_text(json.dumps(mismatch_req, indent=2), encoding="utf-8")

            spy = _SpyProvider()
            with self.assertRaises(RequestValidationError) as ctx:
                generate_draft(p_bad, provider_impl=spy)
            self.assertEqual(spy.calls, 0, "Provider must NEVER be called when gender/voice guard fails")
            self.assertIn("gender", str(ctx.exception).lower())

            # Mismatch 2: male presenter + female voice
            mismatch2 = json.loads(json.dumps(base_req))
            mismatch2["presenter"] = {"kind": "masked_host", "gender": "male"}
            mismatch2["voice"] = {"name": "female_voice_v1", "gender": "female", "speed": 100}
            p_bad2 = root / "mismatch2.request.json"
            p_bad2.write_text(json.dumps(mismatch2, indent=2), encoding="utf-8")

            spy2 = _SpyProvider()
            with self.assertRaises(RequestValidationError):
                generate_draft(p_bad2, provider_impl=spy2)
            self.assertEqual(spy2.calls, 0)

            # Matching pair passes and calls provider
            p_ok = root / "matching.request.json"
            p_ok.write_text(json.dumps(base_req, indent=2), encoding="utf-8")
            spy3 = _SpyProvider()
            draft = generate_draft(p_ok, provider_impl=spy3)
            self.assertEqual(spy3.calls, 1)
            self.assertTrue((draft / "script-plan.json").is_file())

    def test_18_secrets_hygiene(self) -> None:
        """Acceptance Test 18: Dummy API keys appear nowhere in draft folder, compiled folder, or CLI logs."""
        secret_gemini = "SUPER_SECRET_GEMINI_SENTINEL_987654321"
        secret_google = "SUPER_SECRET_GOOGLE_SENTINEL_123456789"
        secret_claude = "SUPER_SECRET_CLAUDE_SENTINEL_555444333"
        all_secrets = (secret_gemini, secret_google, secret_claude)
        secret_env = {
            "GEMINI_API_KEY": secret_gemini,
            "GOOGLE_API_KEY": secret_google,
            "ANTHROPIC_API_KEY": secret_claude,
        }

        with tempfile.TemporaryDirectory(prefix="cutforge_t18_") as td:
            root = Path(td)
            req_dst = root / "btm.request.json"
            shutil.copy2(REPO_ROOT / "templates" / "behind_the_mask_example.request.json", req_dst)
            draft_dir = root / "btm.request.draft"

            logs: list[str] = []

            # 1. Run full generate -> approve -> compile with dummy keys set
            r1 = run_cli_env(["generate", str(req_dst), "--provider", "mock"], extra_env=secret_env)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            logs.extend([r1.stdout, r1.stderr])

            r2 = run_cli_env(["approve", str(draft_dir), "--by", "sec-check"], extra_env=secret_env)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            logs.extend([r2.stdout, r2.stderr])

            r3 = run_cli_env(["compile", str(draft_dir)], extra_env=secret_env)
            self.assertEqual(r3.returncode, 0, r3.stderr)
            logs.extend([r3.stdout, r3.stderr])

            # 2. Also test error-redaction path: stub server echoes the secret inside an HTTP 401 body!
            def leaky_error_handler(call_num: int, rec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                return 401, {"error": f"Invalid key {secret_gemini} rejected by upstream"}

            with _StubLLMServer(leaky_error_handler) as srv:
                r4 = run_cli_env(
                    ["generate", str(req_dst), "--provider", "gemini", "--out-dir", str(root / "err.draft")],
                    extra_env={**secret_env, "CUTFORGE_GEMINI_BASE_URL": srv.base_url},
                )
                self.assertNotEqual(r4.returncode, 0)
                logs.extend([r4.stdout, r4.stderr])
                self.assertIn("[REDACTED]", r4.stderr)

            # Grep EVERY log string and EVERY text file under root
            for idx, log_text in enumerate(logs):
                for sec in all_secrets:
                    self.assertNotIn(sec, log_text, f"Secret leaked in CLI output #{idx}")

            for file_path in root.rglob("*"):
                if not file_path.is_file():
                    continue
                if file_path.suffix.lower() in (".png", ".mp4", ".wav"):
                    continue
                content = file_path.read_text(encoding="utf-8", errors="replace")
                for sec in all_secrets:
                    self.assertNotIn(sec, content, f"Secret leaked in file {file_path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
