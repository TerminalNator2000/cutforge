"""CutForge v2.3.1 Capture UI (the Record Button) acceptance tests (tests 37-41)."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from cutforge.capture import (
    CaptureDevice,
    CaptureError,
    CaptureProvenance,
    CaptureResult,
    DeviceInventory,
    capture_provenance_path,
)
from cutforge.capture_ui import CaptureUIController, NO_PROJECT_MESSAGE, create_capture_ui_server
from cutforge.media import probe_media


class _RunningUIServer:
    """Context manager running the local Capture UI HTTP server on an ephemeral 127.0.0.1 port."""

    def __init__(self, controller: CaptureUIController) -> None:
        self.controller = controller
        self._server = create_capture_ui_server(controller, host="127.0.0.1", port=0)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_RunningUIServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def get_json(self, path: str) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))


class _FakeSession:
    def __init__(self, take_id: str, rel_path: str, project_path: Path) -> None:
        self.take_id = take_id
        self.relative_path = rel_path
        self.project_path = project_path
        self.cam_label = "Fixture Cam"
        self.mic_label = "Fixture Mic"
        self.elapsed_seconds = 1.5


def _fake_result(project_path: Path, take_id: str, interrupted: bool = False) -> CaptureResult:
    out = project_path.parent / "clips" / f"{take_id}.mp4"
    prov = CaptureProvenance(
        source=f"clips/{take_id}.mp4",
        captured_at_utc="2026-12-07T00:00:00Z",
        backend="dshow",
        camera="Fixture Cam",
        microphone="Fixture Mic",
        requested_width=1280,
        requested_height=720,
        requested_fps=60,
        actual_width=1280,
        actual_height=720,
        actual_fps=60.0,
        actual_duration=2.0,
        fallback_applied=False,
    )
    return CaptureResult(
        output_path=out,
        relative_path=f"clips/{take_id}.mp4",
        provenance_path=capture_provenance_path(out),
        provenance=prov,
        interrupted=interrupted,
    )


class CutForgeV231CaptureUIAcceptanceTests(unittest.TestCase):
    """Acceptance tests 37-41 for the v2.3.1 Capture Studio UI."""

    def test_37_ui_backend_device_contract(self) -> None:
        """Acceptance Test 37: UI device API returns exact fixture devices from engine enumeration."""
        fixture_inv = DeviceInventory(
            platform="windows",
            backend="dshow",
            cameras=(
                CaptureDevice(1, "video", "Logitech Brio 101", "Logitech Brio 101"),
                CaptureDevice(2, "video", "Sony Cam Link 4K", "Sony Cam Link 4K"),
            ),
            microphones=(
                CaptureDevice(1, "audio", "Shure MV7 USB", "Shure MV7 USB"),
                CaptureDevice(2, "audio", "Blue Yeti", "Blue Yeti"),
            ),
        )
        enum_calls = 0

        def fake_discover() -> DeviceInventory:
            nonlocal enum_calls
            enum_calls += 1
            return fixture_inv

        ctrl = CaptureUIController(project_path=None, discover_devices_fn=fake_discover)
        data = ctrl.get_devices()
        self.assertEqual(enum_calls, 1)
        self.assertEqual(data["platform"], "windows")
        self.assertEqual(data["backend"], "dshow")
        self.assertEqual([c["name"] for c in data["cameras"]], ["Logitech Brio 101", "Sony Cam Link 4K"])
        self.assertEqual([c["index"] for c in data["cameras"]], [1, 2])
        self.assertEqual([m["name"] for m in data["microphones"]], ["Shure MV7 USB", "Blue Yeti"])
        self.assertEqual([m["index"] for m in data["microphones"]], [1, 2])

        # Also verify via live HTTP GET /api/devices and GET / HTML page
        with _RunningUIServer(ctrl) as srv:
            code, http_devs = srv.get_json("/api/devices")
            self.assertEqual(code, 200)
            self.assertEqual(http_devs["cameras"], data["cameras"])
            self.assertEqual(http_devs["microphones"], data["microphones"])
            self.assertEqual(enum_calls, 2)

            with urllib.request.urlopen(f"{srv.base_url}/", timeout=10) as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("CutForge", html)
                self.assertIn("getUserMedia", html)
                self.assertIn("never leaves it", html)

    def test_38_record_action_wiring(self) -> None:
        """Acceptance Test 38: UI Record/Stop actions call engine start/finalize with selected devices & resolution."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t38_") as td:
            proj = Path(td) / "demo.json"
            proj.write_text('{"title": "UI Wiring Demo", "segments": []}\n', encoding="utf-8")

            start_calls: list[dict[str, Any]] = []
            finalize_calls: list[tuple[Any, bool]] = []

            def fake_start(**kwargs: Any) -> _FakeSession:
                start_calls.append(kwargs)
                return _FakeSession("take-001", "clips/take-001.mp4", kwargs["project_path"])

            def fake_finalize(session: Any, *, interrupted: bool = False) -> CaptureResult:
                finalize_calls.append((session, interrupted))
                return _fake_result(session.project_path, session.take_id, interrupted=interrupted)

            ctrl = CaptureUIController(
                project_path=proj,
                start_session_fn=fake_start,
                finalize_session_fn=fake_finalize,
            )

            with _RunningUIServer(ctrl) as srv:
                code_start, body_start = srv.post_json(
                    "/api/capture/start",
                    {"camera": "2", "mic": "1", "resolution": "1280x720", "fps": 60, "test_source": False},
                )
                self.assertEqual(code_start, 200, body_start)
                self.assertTrue(body_start["recording"])
                self.assertEqual(len(start_calls), 1)
                self.assertEqual(start_calls[0]["project_path"], proj.resolve())
                self.assertEqual(start_calls[0]["camera_selector"], "2")
                self.assertEqual(start_calls[0]["mic_selector"], "1")
                self.assertEqual(start_calls[0]["width"], 1280)
                self.assertEqual(start_calls[0]["height"], 720)
                self.assertEqual(start_calls[0]["fps"], 60)

                code_stop, body_stop = srv.post_json("/api/capture/stop", {})
                self.assertEqual(code_stop, 200, body_stop)
                self.assertFalse(body_stop["recording"])
                self.assertEqual(len(finalize_calls), 1)
                self.assertEqual(finalize_calls[0][0].take_id, "take-001")
                self.assertFalse(finalize_calls[0][1])

    def test_39_take_registry_keep_retake_delete_and_non_reuse(self) -> None:
        """Acceptance Test 39: Keep, Retake-supersede (preserves old file), Delete confirmation, and non-reusable numbering."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t39_") as td:
            root = Path(td)
            proj = root / "takes_demo.json"
            proj.write_text('{"title": "Takes Registry Demo", "segments": []}\n', encoding="utf-8")

            # Use REAL CaptureSession with --test-source so format parity, thumbnails, and TakeRegistry all run!
            ctrl = CaptureUIController(project_path=proj)

            # 1. Record take-001
            ctrl.start_recording(width=320, height=180, fps=30, test_source=True)
            time.sleep(1.3)
            res1 = ctrl.stop_recording()
            self.assertEqual(res1["take_id"], "take-001")
            take1_mp4 = root / "clips" / "take-001.mp4"
            self.assertTrue(take1_mp4.is_file())
            # Format-identical to CLI capture: H.264 video + AAC audio
            info1 = probe_media(take1_mp4)
            self.assertTrue(info1.has_video and info1.has_audio)
            self.assertEqual(info1.video_codec, "h264")
            self.assertEqual(info1.audio_codec, "aac")
            self.assertIsNotNone(ctrl.get_thumbnail_path("take-001"))

            takes = ctrl.list_takes()
            self.assertEqual(len(takes), 1)
            self.assertEqual(takes[0]["state"], "kept")

            # 2. Retake take-001 -> old take-001 marked superseded (file STILL on disk!), new take-002 recorded
            ctrl.retake("take-001", width=320, height=180, fps=30, test_source=True)
            time.sleep(1.3)
            res2 = ctrl.stop_recording()
            self.assertEqual(res2["take_id"], "take-002")
            self.assertTrue(take1_mp4.is_file(), "Superseded take-001.mp4 must NEVER be silently deleted")
            self.assertTrue((root / "clips" / "take-002.mp4").is_file())

            by_id = {t["id"]: t for t in ctrl.list_takes()}
            self.assertEqual(by_id["take-001"]["state"], "superseded")
            self.assertEqual(by_id["take-001"]["superseded_by"], "take-002")
            self.assertEqual(by_id["take-002"]["state"], "kept")

            # 3. Keep restores superseded take to kept
            ctrl.keep_take("take-001")
            by_id = {t["id"]: t for t in ctrl.list_takes()}
            self.assertEqual(by_id["take-001"]["state"], "kept")

            # 4. Delete WITHOUT confirmation must fail and leave file untouched
            with self.assertRaises(CaptureError):
                ctrl.delete_take("take-002", confirmed=False)
            self.assertTrue((root / "clips" / "take-002.mp4").is_file())

            # 5. Delete WITH confirmation removes file + registry entry
            ctrl.delete_take("take-002", confirmed=True)
            self.assertFalse((root / "clips" / "take-002.mp4").exists())
            self.assertEqual([t["id"] for t in ctrl.list_takes()], ["take-001"])

            # 6. Next take after deleting take-002 MUST be take-003 (never reusing deleted take-002!)
            ctrl.start_recording(width=320, height=180, fps=30, test_source=True)
            time.sleep(1.3)
            res3 = ctrl.stop_recording()
            self.assertEqual(res3["take_id"], "take-003")
            self.assertEqual([t["id"] for t in ctrl.list_takes()], ["take-001", "take-003"])

            # 7. Presenter-take segment helper wires visual.source + narration_audio cleanly
            seg_res = ctrl.add_take_as_segment("take-003", caption_text="Recorded via Capture UI.")
            self.assertEqual(seg_res["segment"]["visual"]["source"], "clips/take-003.mp4")
            self.assertEqual(seg_res["segment"]["narration_audio"], "clips/take-003.mp4")

    def test_40_no_project_state_blocks_record(self) -> None:
        """Acceptance Test 40: No project open -> record unavailable, explanatory state returned, engine never called."""
        start_calls = 0

        def spy_start(**kwargs: Any) -> Any:
            nonlocal start_calls
            start_calls += 1
            return _FakeSession("take-001", "clips/take-001.mp4", kwargs["project_path"])

        ctrl = CaptureUIController(project_path=None, start_session_fn=spy_start)
        st = ctrl.get_state()
        self.assertFalse(st["project_open"])
        self.assertFalse(st["record_enabled"])
        self.assertEqual(st["no_project_message"], NO_PROJECT_MESSAGE)

        with self.assertRaises(CaptureError) as ctx:
            ctrl.start_recording(test_source=True)
        self.assertIn("No project", str(ctx.exception))
        self.assertEqual(start_calls, 0)

        with _RunningUIServer(ctrl) as srv:
            code_st, body_st = srv.get_json("/api/state")
            self.assertEqual(code_st, 200)
            self.assertFalse(body_st["record_enabled"])
            self.assertTrue(body_st["no_project_message"])

            code_rec, body_rec = srv.post_json("/api/capture/start", {"test_source": True})
            self.assertEqual(code_rec, 400)
            self.assertIn("No project", body_rec["error"])
            self.assertEqual(start_calls, 0)

    def test_41_mid_take_view_exit_finalizes_through_engine(self) -> None:
        """Acceptance Test 41: Leaving Capture view mid-take finalizes via the same engine finalize function."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t41_") as td:
            proj = Path(td) / "exit_demo.json"
            proj.write_text('{"title": "Exit Finalize Demo", "segments": []}\n', encoding="utf-8")

            finalize_calls: list[tuple[Any, bool]] = []

            def fake_start(**kwargs: Any) -> _FakeSession:
                return _FakeSession("take-001", "clips/take-001.mp4", kwargs["project_path"])

            def spy_finalize(session: Any, *, interrupted: bool = False) -> CaptureResult:
                finalize_calls.append((session, interrupted))
                return _fake_result(session.project_path, session.take_id, interrupted=interrupted)

            ctrl = CaptureUIController(
                project_path=proj,
                start_session_fn=fake_start,
                finalize_session_fn=spy_finalize,
            )

            with _RunningUIServer(ctrl) as srv:
                code_s, _ = srv.post_json("/api/capture/start", {"test_source": True})
                self.assertEqual(code_s, 200)
                self.assertTrue(ctrl.get_state()["recording"])

                # Simulate leaving the Capture view mid-take (sendBeacon -> POST /api/capture/exit)
                code_ex, body_ex = srv.post_json("/api/capture/exit", {})
                self.assertEqual(code_ex, 200, body_ex)
                self.assertTrue(body_ex["finalized"])
                self.assertFalse(ctrl.get_state()["recording"])
                self.assertEqual(len(finalize_calls), 1)
                self.assertEqual(finalize_calls[0][0].take_id, "take-001")
                self.assertTrue(finalize_calls[0][1])

                # Exiting again when idle is a clean no-op
                code_ex2, body_ex2 = srv.post_json("/api/capture/exit", {})
                self.assertEqual(code_ex2, 200)
                self.assertFalse(body_ex2["finalized"])
                self.assertEqual(len(finalize_calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
