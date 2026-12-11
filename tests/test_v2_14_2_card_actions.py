"""CutForge v2.14.2 — Simple Studio Home Video Card Actions (Delete / Undo / Recently Deleted / Play)."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from cutforge.capture_ui import CAPTURE_HTML, CaptureUIController, create_capture_ui_server
from cutforge.project_ops import get_trash_dir
from cutforge.schema import get_project_paths
from cutforge.ui_utils import audit_ui_script_scope
from tests.test_v2_14_live_edit import _make_simple_project
from tests.test_v2_14_simple_studio import BANNED_WORDS, _strip_to_visible_text


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _create_finished_video(proj_dir: Path, *, title: str = "Backyard Demo") -> tuple[Path, Path]:
    """Create a project folder with a real synthetic MP4 finished web encode on disk."""
    proj_path, clip_path = _make_simple_project(proj_dir, title=title, duration=2.5)
    paths = get_project_paths(proj_path, title)
    shutil.copy2(clip_path, paths.web_path)
    return proj_path, paths.web_path


def _create_draft_video(proj_dir: Path, *, title: str = "Unopened Draft") -> Path:
    """Create a pure draft project JSON (no segments, no finished file, never opened in editor)."""
    proj_dir.mkdir(parents=True, exist_ok=True)
    proj_path = proj_dir / "project.json"
    proj_path.write_text(
        json.dumps(
            {
                "title": title,
                "canvas": [1280, 720],
                "fps": 30,
                "segments": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return proj_path


class TestV2142CardActions(unittest.TestCase):
    """v2.14.2 acceptance tests for home video card Delete, Undo, Recently Deleted, and Play."""

    def _start_studio(
        self,
        workspace: Path,
        *,
        project_path: Path | None = None,
    ) -> tuple[Any, str, CaptureUIController]:
        ctrl = CaptureUIController(
            project_path=project_path,
            workspace_dir=workspace,
            bank_auto_seed=False,
        )
        srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{port}", ctrl

    def test_delete_removes_card_from_home(self) -> None:
        """Confirming Delete removes the card immediately, stays gone after Studio restart, and leaves no ghost entries."""
        with tempfile.TemporaryDirectory(prefix="cf_v2142_del_") as td:
            ws = Path(td)
            p_keep, _ = _create_finished_video(ws / "keep_me", title="Keep This Video")
            p_del, _ = _create_finished_video(ws / "delete_me", title="Delete This Video")

            srv, base, ctrl = self._start_studio(ws, project_path=p_del)
            try:
                # Unconfirmed delete must be refused
                c_ref, _, _ = _http_req(
                    f"{base}/api/videos/delete",
                    method="POST",
                    body={"path": str(p_del), "confirm": False},
                )
                self.assertEqual(c_ref, 400)

                # Confirm delete -> removes card immediately
                code, _, raw = _http_req(
                    f"{base}/api/videos/delete",
                    method="POST",
                    body={"path": str(p_del), "confirm": True},
                )
                self.assertEqual(code, 200, raw.decode("utf-8", errors="replace"))
                res = json.loads(raw.decode("utf-8"))
                self.assertTrue(res["ok"])
                remaining_titles = [v["title"] for v in res["videos"]]
                self.assertEqual(remaining_titles, ["Keep This Video"])
                self.assertEqual(len(res["trashed_videos"]), 1)
                self.assertEqual(res["trashed_videos"][0]["title"], "Delete This Video")

                # Active project pointer cleared cleanly (no orphan errors on /api/state or /api/projects)
                self.assertIsNone(ctrl.current_project)
                sc, _, _ = _http_req(f"{base}/api/state")
                self.assertEqual(sc, 200)
                pc, _, praw = _http_req(f"{base}/api/projects")
                self.assertEqual(pc, 200)
                pdata = json.loads(praw.decode("utf-8"))
                self.assertEqual([p["title"] for p in pdata["projects"]], ["Keep This Video"])
                self.assertEqual(len(pdata["trashed"]), 1)
            finally:
                srv.shutdown()
                srv.server_close()

            # Simulate Studio restart: fresh controller + server against the same workspace
            srv2, base2, _ = self._start_studio(ws)
            try:
                vc, _, vraw = _http_req(f"{base2}/api/videos")
                self.assertEqual(vc, 200)
                vdata = json.loads(vraw.decode("utf-8"))
                self.assertEqual([v["title"] for v in vdata["videos"]], ["Keep This Video"])
                self.assertEqual(len(vdata["trashed"]), 1)
                self.assertEqual(vdata["trashed"][0]["title"], "Delete This Video")
            finally:
                srv2.shutdown()
                srv2.server_close()
            self.assertTrue(p_keep.is_file())

    def test_delete_moves_files_to_recently_deleted(self) -> None:
        """Delete moves all files into the workspace trash folder and removes them from the live folder."""
        with tempfile.TemporaryDirectory(prefix="cf_v2142_move_") as td:
            ws = Path(td)
            live_dir = ws / "family_trip"
            proj_path, web_mp4 = _create_finished_video(live_dir, title="Family Trip")
            orig_mp4_bytes = web_mp4.read_bytes()

            srv, base, _ = self._start_studio(ws)
            try:
                code, _, raw = _http_req(
                    f"{base}/api/videos/delete",
                    method="POST",
                    body={"path": str(proj_path), "confirm": True},
                )
                self.assertEqual(code, 200)
                res = json.loads(raw.decode("utf-8"))
                trash_id = res["trashed"]["trash_id"]

                # Gone from live folder
                self.assertFalse(live_dir.exists(), "Live video folder must be moved out of workspace")
                self.assertFalse(proj_path.exists())
                self.assertFalse(web_mp4.exists())

                # Present in workspace _trash/<trash_id>/payload/
                trash_entry = get_trash_dir(ws) / trash_id
                self.assertTrue(trash_entry.is_dir())
                self.assertTrue((trash_entry / "_trash_meta.json").is_file())
                moved_mp4s = list((trash_entry / "payload").rglob("*.web.mp4"))
                self.assertEqual(len(moved_mp4s), 1, "Finished MP4 must be preserved inside trash payload")
                self.assertEqual(moved_mp4s[0].read_bytes(), orig_mp4_bytes)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_undo_restores_video_intact(self) -> None:
        """Undo / Put Back restores the card, project JSON, scenes, and finished MP4 intact."""
        with tempfile.TemporaryDirectory(prefix="cf_v2142_undo_") as td:
            ws = Path(td)
            live_dir = ws / "restore_demo"
            proj_path, web_mp4 = _create_finished_video(live_dir, title="Restore Demo")
            orig_json = proj_path.read_bytes()
            orig_mp4 = web_mp4.read_bytes()

            srv, base, _ = self._start_studio(ws)
            try:
                dc, _, draw = _http_req(
                    f"{base}/api/videos/delete",
                    method="POST",
                    body={"path": str(proj_path), "confirm": True},
                )
                self.assertEqual(dc, 200)
                trash_id = json.loads(draw.decode("utf-8"))["trashed"]["trash_id"]
                self.assertFalse(proj_path.exists())

                # Undo / Put Back
                rc, _, rraw = _http_req(
                    f"{base}/api/videos/restore",
                    method="POST",
                    body={"trash_id": trash_id},
                )
                self.assertEqual(rc, 200, rraw.decode("utf-8", errors="replace"))
                rdata = json.loads(rraw.decode("utf-8"))
                self.assertTrue(rdata["ok"])
                self.assertEqual(len(rdata["trashed_videos"]), 0)
                self.assertEqual(len(rdata["videos"]), 1)
                self.assertEqual(rdata["videos"][0]["title"], "Restore Demo")
                self.assertTrue(rdata["videos"][0]["has_output"])

                # Exact files back on disk
                self.assertTrue(proj_path.is_file())
                self.assertEqual(proj_path.read_bytes(), orig_json)
                self.assertTrue(web_mp4.is_file())
                self.assertEqual(web_mp4.read_bytes(), orig_mp4)

                # Project opens cleanly and scenes load with zero error
                sc, _, sraw = _http_req(
                    f"{base}/api/videos/scenes?path=" + urllib.parse.quote(str(proj_path), safe="")
                )
                self.assertEqual(sc, 200)
                sdata = json.loads(sraw.decode("utf-8"))
                self.assertEqual(sdata["title"], "Restore Demo")
                self.assertGreaterEqual(len(sdata["scenes"]), 1)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_delete_forever_removes_files(self) -> None:
        """Delete Forever asks for confirmation and permanently removes the files from Recently Deleted."""
        with tempfile.TemporaryDirectory(prefix="cf_v2142_forever_") as td:
            ws = Path(td)
            live_dir = ws / "gone_forever"
            proj_path, _ = _create_finished_video(live_dir, title="Gone Forever")

            srv, base, _ = self._start_studio(ws)
            try:
                dc, _, draw = _http_req(
                    f"{base}/api/videos/delete",
                    method="POST",
                    body={"path": str(proj_path), "confirm": True},
                )
                self.assertEqual(dc, 200)
                trash_id = json.loads(draw.decode("utf-8"))["trashed"]["trash_id"]
                trash_entry = get_trash_dir(ws) / trash_id
                self.assertTrue(trash_entry.is_dir())

                # Unconfirmed delete-forever must be refused
                fc0, _, _ = _http_req(
                    f"{base}/api/videos/delete-forever",
                    method="POST",
                    body={"trash_id": trash_id, "confirm": False},
                )
                self.assertEqual(fc0, 400)
                self.assertTrue(trash_entry.is_dir())

                # Confirmed delete-forever permanently deletes files
                fc, _, fraw = _http_req(
                    f"{base}/api/videos/delete-forever",
                    method="POST",
                    body={"trash_id": trash_id, "confirm": True},
                )
                self.assertEqual(fc, 200)
                fdata = json.loads(fraw.decode("utf-8"))
                self.assertTrue(fdata["ok"])
                self.assertEqual(fdata["videos"], [])
                self.assertEqual(fdata["trashed_videos"], [])
                self.assertFalse(trash_entry.exists(), "Trash entry must be permanently removed")
                self.assertFalse(live_dir.exists())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_delete_draft_without_finished_file(self) -> None:
        """Deleting works cleanly for a draft with no finished file that was never opened in the editor."""
        with tempfile.TemporaryDirectory(prefix="cf_v2142_draft_") as td:
            ws = Path(td)
            draft_dir = ws / "never_opened_draft"
            draft_path = _create_draft_video(draft_dir, title="Never Opened Draft")

            srv, base, _ = self._start_studio(ws)
            try:
                vc, _, vraw = _http_req(f"{base}/api/videos")
                self.assertEqual(vc, 200)
                vdata = json.loads(vraw.decode("utf-8"))
                self.assertEqual(len(vdata["videos"]), 1)
                self.assertEqual(vdata["videos"][0]["status"], "Draft")
                self.assertFalse(vdata["videos"][0]["has_output"])

                # Delete directly from home without ever opening in editor
                dc, _, draw = _http_req(
                    f"{base}/api/videos/delete",
                    method="POST",
                    body={"path": str(draft_path), "confirm": True},
                )
                self.assertEqual(dc, 200)
                ddata = json.loads(draw.decode("utf-8"))
                self.assertEqual(ddata["videos"], [])
                self.assertEqual(len(ddata["trashed_videos"]), 1)
                self.assertFalse(draft_dir.exists())
                trash_id = ddata["trashed"]["trash_id"]
                self.assertTrue((get_trash_dir(ws) / trash_id).is_dir())

                # Restore brings the draft right back
                rc, _, rraw = _http_req(
                    f"{base}/api/videos/restore",
                    method="POST",
                    body={"trash_id": trash_id},
                )
                self.assertEqual(rc, 200)
                self.assertTrue(draft_path.is_file())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_play_button_present_when_finished_file_exists(self) -> None:
        """Finished video card exposes play_url & has_output=True and renders Play button + same-screen overlay."""
        with tempfile.TemporaryDirectory(prefix="cf_v2142_play_ok_") as td:
            ws = Path(td)
            proj_path, _ = _create_finished_video(ws / "finished_vid", title="Finished Video")
            srv, base, _ = self._start_studio(ws)
            try:
                vc, _, vraw = _http_req(f"{base}/api/videos")
                self.assertEqual(vc, 200)
                cards = json.loads(vraw.decode("utf-8"))["videos"]
                self.assertEqual(len(cards), 1)
                card = cards[0]
                self.assertEqual(card["status"], "Done")
                self.assertTrue(card["has_output"])
                self.assertIsNotNone(card["play_url"])
                self.assertTrue(card["play_url"].startswith("/api/videos/play?path="))

                # UI serves same-screen Play overlay + Play button rendering logic
                hc, _, hraw = _http_req(f"{base}/")
                self.assertEqual(hc, 200)
                html = hraw.decode("utf-8")
                self.assertIn('id="homePlayOverlay"', html)
                self.assertIn('id="homePlayVideo"', html)
                self.assertIn('id="homePlayDoneBtn"', html)
                self.assertIn("play-video-btn", html)
                self.assertIn("v.has_output && v.play_url", html)
            finally:
                srv.shutdown()
                srv.server_close()
            self.assertTrue(proj_path.is_file())

    def test_play_button_absent_for_draft(self) -> None:
        """Draft video without a finished file sets has_output=False, play_url=None, and /api/videos/play returns 404."""
        with tempfile.TemporaryDirectory(prefix="cf_v2142_play_no_") as td:
            ws = Path(td)
            draft_path = _create_draft_video(ws / "draft_only", title="Draft Only")
            srv, base, _ = self._start_studio(ws)
            try:
                vc, _, vraw = _http_req(f"{base}/api/videos")
                self.assertEqual(vc, 200)
                cards = json.loads(vraw.decode("utf-8"))["videos"]
                self.assertEqual(len(cards), 1)
                card = cards[0]
                self.assertEqual(card["status"], "Draft")
                self.assertFalse(card["has_output"])
                self.assertIsNone(card["play_url"])

                # Play endpoint returns 404 for a draft with no finished file
                pc, _, _ = _http_req(
                    f"{base}/api/videos/play?path=" + urllib.parse.quote(str(draft_path), safe="")
                )
                self.assertEqual(pc, 404)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_play_route_streams_video(self) -> None:
        """GET /api/videos/play supports HTTP Range requests returning 206 with exact bytes and refuses escapes."""
        with tempfile.TemporaryDirectory(prefix="cf_v2142_stream_") as td:
            ws = Path(td)
            proj_path, web_mp4 = _create_finished_video(ws / "stream_vid", title="Stream Test")
            file_bytes = web_mp4.read_bytes()
            total_size = len(file_bytes)
            self.assertGreater(total_size, 2048)

            srv, base, _ = self._start_studio(ws)
            try:
                play_url = f"{base}/api/videos/play?path=" + urllib.parse.quote(str(proj_path), safe="")

                # 1. Range request: first 1024 bytes -> 206 Partial Content
                c1, h1, b1 = _http_req(play_url, headers={"Range": "bytes=0-1023"})
                self.assertEqual(c1, 206)
                self.assertEqual(h1.get("accept-ranges"), "bytes")
                self.assertEqual(h1.get("content-range"), f"bytes 0-1023/{total_size}")
                self.assertIn("video/mp4", h1.get("content-type", ""))
                self.assertEqual(b1, file_bytes[0:1024])

                # 2. Mid-file range request (scrubbing) -> exact slice
                c2, h2, b2 = _http_req(play_url, headers={"Range": "bytes=1024-2047"})
                self.assertEqual(c2, 206)
                self.assertEqual(h2.get("content-range"), f"bytes 1024-2047/{total_size}")
                self.assertEqual(b2, file_bytes[1024:2048])

                # 3. HEAD request advertises Accept-Ranges & exact Content-Length
                ch, hh, _ = _http_req(play_url, method="HEAD")
                self.assertEqual(ch, 200)
                self.assertEqual(hh.get("accept-ranges"), "bytes")
                self.assertEqual(hh.get("content-length"), str(total_size))

                # 4. Path traversal outside workspace is refused with 403
                outside_url = f"{base}/api/videos/play?path=" + urllib.parse.quote(str(ws.parent / "secret.json"), safe="")
                ce, _, _ = _http_req(outside_url)
                self.assertEqual(ce, 403)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_no_banned_words_on_card_actions(self) -> None:
        """Card actions, Delete confirm, Undo slot, Recently Deleted, and Play overlay carry ZERO banned words."""
        audit = audit_ui_script_scope(CAPTURE_HTML)
        self.assertTrue(audit["ok"], f"UI scope audit failed: {audit}")

        # Verify all required plain user-facing phrases exist in CAPTURE_HTML
        for expected in (
            "Delete this video? You can undo this.",
            "Delete forever? This can't be undone.",
            "Recently Deleted",
            "Put Back",
            "Delete Forever",
            "Keep",
            "Undo",
            "Play",
            "Done",
        ):
            self.assertIn(expected, CAPTURE_HTML, f"Expected plain label missing: {expected!r}")

        # Scan full visible HTML text + card/confirm/recently-deleted copy for Family Standard banned words
        visible = _strip_to_visible_text(CAPTURE_HTML)
        dynamic_card_copy = " ".join(
            [
                "Continue Play Delete",
                "Delete this video? You can undo this. Delete Keep",
                "Deleted Family Trip Undo Dismiss",
                "Recently Deleted Back to Videos Put Back Delete Forever",
                "Delete forever? This can't be undone. Delete Forever Keep",
                "Nothing in Recently Deleted.",
                "Playing Video Done",
            ]
        )
        combined = (visible + " " + dynamic_card_copy).lower()
        for word in BANNED_WORDS:
            hits = re.findall(rf"\b{re.escape(word)}\b", combined)
            self.assertEqual(
                hits,
                [],
                f"Banned Family Standard word {word!r} appeared in card actions / Recently Deleted UI!",
            )


if __name__ == "__main__":
    unittest.main()
