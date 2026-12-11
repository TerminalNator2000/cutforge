"""CutForge v2.14.3 — Unified finished-video finder (Play + Download parity across legacy & current layouts)
and `cutforge videos check` diagnostics.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from cutforge.capture_ui import CaptureUIController, create_capture_ui_server
from cutforge.preview_export import (
    discover_project_outputs,
    find_finished_video,
    find_finished_video_details,
    resolve_export_download_path,
)
from cutforge.schema import get_project_paths
from tests.test_v2_14_live_edit import _make_simple_project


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


def _make_legacy_v213_fixture(proj_dir: Path) -> tuple[Path, Path]:
    """Fixture matching an older v2.13.x video whose title changed / used legacy filename."""
    proj_path, clip_path = _make_simple_project(proj_dir, title="Behind the Mask Ep 8 (Revised)", duration=2.0)
    # In v2.13.x, the built output was written under the original pre-rename filename
    legacy_out = proj_dir / "Behind the Mask Ep 8.web.mp4"
    shutil.copy2(clip_path, legacy_out)
    return proj_path, legacy_out


def _make_exports_subfolder_fixture(proj_dir: Path) -> tuple[Path, Path]:
    """Fixture with source clip in clips/ and finished video inside an exports/ subfolder."""
    proj_path, clip_path = _make_simple_project(proj_dir, title="Field Skills Demo", duration=2.0)
    exports_dir = proj_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    exported_mp4 = exports_dir / "field_skills_final.mp4"
    shutil.copy2(clip_path, exported_mp4)
    return proj_path, exported_mp4


def _make_current_layout_fixture(proj_dir: Path) -> tuple[Path, Path]:
    """Fixture in the current v2.14.x canonical `<Title>.web.mp4` layout."""
    proj_path, clip_path = _make_simple_project(proj_dir, title="Current Layout Video", duration=2.0)
    paths = get_project_paths(proj_path, "Current Layout Video")
    shutil.copy2(clip_path, paths.web_path)
    return proj_path, paths.web_path


def _make_clips_only_fixture(proj_dir: Path) -> Path:
    """Fixture with source clips, takes.json, webcam_clips, and cache segment — NO finished render."""
    proj_path, clip_path = _make_simple_project(proj_dir, title="Raw Takes Only", duration=2.0)

    # Place a raw source clip right in the project folder AND reference it in project.json
    root_source = proj_dir / "interview_source.mp4"
    shutil.copy2(clip_path, root_source)
    webcam_source = proj_dir / "webcam_take.mp4"
    shutil.copy2(clip_path, webcam_source)

    # Place a take file in clips/ registered in clips/takes.json
    clips_dir = proj_dir / "clips"
    clips_dir.mkdir(exist_ok=True)
    take_mp4 = clips_dir / "take-001.mp4"
    shutil.copy2(clip_path, take_mp4)
    (clips_dir / "takes.json").write_text(
        json.dumps({"takes": [{"take_id": "take-001", "relative_path": "clips/take-001.mp4"}]}),
        encoding="utf-8",
    )

    # Place a rendered segment cache file inside project.cache/segments/
    seg_dir = proj_dir / "project.cache" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clip_path, seg_dir / "seg_01_deadbeef.mp4")

    data = json.loads(proj_path.read_text(encoding="utf-8"))
    data["segments"][0]["visual"]["source"] = "interview_source.mp4"
    data["webcam_clips"] = ["webcam_take.mp4"]
    proj_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return proj_path


class TestV2143PlayFinder(unittest.TestCase):
    """v2.14.3 acceptance tests for legacy/current unified Play+Download finder and `cutforge videos check`."""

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

    def test_play_for_legacy_layout_video(self) -> None:
        """Project data and finished output exactly as v2.13.x wrote them -> Play present on the served card."""
        with tempfile.TemporaryDirectory(prefix="cf_v2143_legacy_") as td:
            ws = Path(td)
            proj_path, legacy_mp4 = _make_legacy_v213_fixture(ws / "btm_ep8")

            match = find_finished_video_details(proj_path)
            self.assertEqual(match.primary, legacy_mp4.resolve())
            self.assertEqual(match.source, "legacy_name")

            srv, base, _ = self._start_studio(ws)
            try:
                code, _, raw = _http_req(f"{base}/api/videos")
                self.assertEqual(code, 200)
                cards = json.loads(raw.decode("utf-8"))["videos"]
                self.assertEqual(len(cards), 1)
                card = cards[0]
                self.assertEqual(card["status"], "Done")
                self.assertTrue(card["has_output"], "Play must appear for legacy v2.13.x layout video")
                self.assertIsNotNone(card["play_url"])
                self.assertEqual(Path(card["playable_path"]).resolve(), legacy_mp4.resolve())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_play_for_exports_subfolder_video(self) -> None:
        """Finished file inside an `exports/` subfolder -> Play present on the served card."""
        with tempfile.TemporaryDirectory(prefix="cf_v2143_exports_") as td:
            ws = Path(td)
            proj_path, exported_mp4 = _make_exports_subfolder_fixture(ws / "field_skills")

            match = find_finished_video_details(proj_path)
            self.assertEqual(match.primary, exported_mp4.resolve())
            self.assertEqual(match.source, "exports_subfolder")

            srv, base, _ = self._start_studio(ws)
            try:
                code, _, raw = _http_req(f"{base}/api/videos")
                self.assertEqual(code, 200)
                cards = json.loads(raw.decode("utf-8"))["videos"]
                self.assertEqual(len(cards), 1)
                card = cards[0]
                self.assertEqual(card["status"], "Done")
                self.assertTrue(card["has_output"], "Play must appear for exports/ subfolder video")
                self.assertIsNotNone(card["play_url"])
                self.assertEqual(Path(card["playable_path"]).resolve(), exported_mp4.resolve())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_play_download_finder_parity(self) -> None:
        """For every fixture layout, Play is present iff Download resolves a file, and both serve the exact same file."""
        with tempfile.TemporaryDirectory(prefix="cf_v2143_parity_") as td:
            ws = Path(td)
            p_legacy, f_legacy = _make_legacy_v213_fixture(ws / "01_legacy")
            p_exports, f_exports = _make_exports_subfolder_fixture(ws / "02_exports")
            p_current, f_current = _make_current_layout_fixture(ws / "03_current")
            p_clips = _make_clips_only_fixture(ws / "04_clips_only")

            # Also verify fallback ranking (larger finished .webm beats smaller preview_rough.mp4)
            p_fb, fb_clip = _make_simple_project(ws / "05_fallback", title="Fallback Winner", duration=2.0)
            preview_small = (ws / "05_fallback") / "preview_rough.mp4"
            preview_small.write_bytes(b"SMALL_PREVIEW" * 10)
            final_webm = (ws / "05_fallback") / "director_cut.webm"
            final_webm.write_bytes(fb_clip.read_bytes() + b"\x00" * 4096)

            expected = {
                str(p_legacy.resolve()): f_legacy.resolve(),
                str(p_exports.resolve()): f_exports.resolve(),
                str(p_current.resolve()): f_current.resolve(),
                str(p_clips.resolve()): None,
                str(p_fb.resolve()): final_webm.resolve(),
            }

            srv, base, _ = self._start_studio(ws)
            try:
                vc, _, vraw = _http_req(f"{base}/api/videos")
                self.assertEqual(vc, 200)
                cards_by_path = {str(Path(c["path"]).resolve()): c for c in json.loads(vraw.decode("utf-8"))["videos"]}
                self.assertEqual(set(cards_by_path.keys()), set(expected.keys()))

                for proj_str, exp_file in expected.items():
                    proj_p = Path(proj_str)
                    card = cards_by_path[proj_str]
                    found = find_finished_video(proj_p)
                    self.assertEqual(found, exp_file)

                    # Open project in Studio to check /api/preview/outputs and /api/export/download
                    oc, _, _ = _http_req(f"{base}/api/project", method="POST", body={"project_path": proj_str})
                    self.assertEqual(oc, 200)
                    out_info = discover_project_outputs(proj_p)

                    # Exact parity: Play present iff Download enabled
                    self.assertEqual(card["has_output"], out_info["export_enabled"])
                    self.assertEqual(card["has_output"], exp_file is not None)

                    play_url = f"{base}/api/videos/play?path=" + urllib.parse.quote(proj_str, safe="")
                    dl_url = f"{base}/api/export/download?kind=default"

                    if exp_file is not None:
                        self.assertEqual(resolve_export_download_path(proj_p, "default"), exp_file)
                        pc, _, pbytes = _http_req(play_url)
                        dc, dh, dbytes = _http_req(dl_url)
                        self.assertEqual(pc, 200)
                        self.assertEqual(dc, 200)
                        self.assertIn("attachment", dh.get("content-disposition", "").lower())
                        self.assertEqual(pbytes, exp_file.read_bytes())
                        self.assertEqual(dbytes, exp_file.read_bytes())
                    else:
                        pc, _, _ = _http_req(play_url)
                        dc, _, _ = _http_req(dl_url)
                        self.assertEqual(pc, 404)
                        self.assertEqual(dc, 404)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_no_play_when_only_source_clips(self) -> None:
        """A folder with source clips, takes, webcam clips, and cache segments — but no finished render — shows NO Play."""
        with tempfile.TemporaryDirectory(prefix="cf_v2143_clips_") as td:
            ws = Path(td)
            proj_path = _make_clips_only_fixture(ws / "takes_only")

            self.assertIsNone(find_finished_video(proj_path))
            self.assertFalse(discover_project_outputs(proj_path)["export_enabled"])

            srv, base, _ = self._start_studio(ws)
            try:
                vc, _, vraw = _http_req(f"{base}/api/videos")
                self.assertEqual(vc, 200)
                cards = json.loads(vraw.decode("utf-8"))["videos"]
                self.assertEqual(len(cards), 1)
                card = cards[0]
                self.assertEqual(card["status"], "Ready")
                self.assertFalse(card["has_output"], "Source clips & takes must NEVER trigger Play")
                self.assertIsNone(card["play_url"])

                pc, _, _ = _http_req(
                    f"{base}/api/videos/play?path=" + urllib.parse.quote(str(proj_path), safe="")
                )
                self.assertEqual(pc, 404)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_videos_check_reports_each_video(self) -> None:
        """`cutforge videos check` prints one plain line per video with status, found/none, and exact path."""
        with tempfile.TemporaryDirectory(prefix="cf_v2143_vchk_") as td:
            ws = Path(td)
            _, f_legacy = _make_legacy_v213_fixture(ws / "01_legacy")
            _, f_exports = _make_exports_subfolder_fixture(ws / "02_exports")
            _, f_current = _make_current_layout_fixture(ws / "03_current")
            _make_clips_only_fixture(ws / "04_clips_only")

            proc = subprocess.run(
                [sys.executable, "-m", "cutforge", "videos", "check", "--workspace", str(ws)],
                capture_output=True,
                text=True,
                env=os.environ.copy(),
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"videos check failed:\n{proc.stdout}\n{proc.stderr}")
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 4, f"Expected 1 line per video (4), got:\n{proc.stdout}")

            by_title = {ln.split("|", 1)[0].strip(): ln for ln in lines}
            self.assertIn("status=Done", by_title["Behind the Mask Ep 8 (Revised)"])
            self.assertIn("playable=found", by_title["Behind the Mask Ep 8 (Revised)"])
            self.assertIn(f_legacy.name, by_title["Behind the Mask Ep 8 (Revised)"])

            self.assertIn("status=Done", by_title["Field Skills Demo"])
            self.assertIn("playable=found", by_title["Field Skills Demo"])
            self.assertIn(f_exports.name, by_title["Field Skills Demo"])

            self.assertIn("status=Done", by_title["Current Layout Video"])
            self.assertIn("playable=found", by_title["Current Layout Video"])
            self.assertIn(f_current.name, by_title["Current Layout Video"])

            self.assertIn("status=Ready", by_title["Raw Takes Only"])
            self.assertIn("playable=none", by_title["Raw Takes Only"])
            self.assertIn("path=none", by_title["Raw Takes Only"])

    def test_play_streams_the_found_legacy_file(self) -> None:
        """HTTP Range request against the found legacy v2.13.x file returns 206 with exact bytes."""
        with tempfile.TemporaryDirectory(prefix="cf_v2143_stream_") as td:
            ws = Path(td)
            proj_path, legacy_mp4 = _make_legacy_v213_fixture(ws / "btm_legacy_stream")
            file_bytes = legacy_mp4.read_bytes()
            total = len(file_bytes)
            self.assertGreater(total, 2048)

            srv, base, _ = self._start_studio(ws)
            try:
                play_url = f"{base}/api/videos/play?path=" + urllib.parse.quote(str(proj_path), safe="")
                c1, h1, b1 = _http_req(play_url, headers={"Range": "bytes=0-1023"})
                self.assertEqual(c1, 206)
                self.assertEqual(h1.get("accept-ranges"), "bytes")
                self.assertEqual(h1.get("content-range"), f"bytes 0-1023/{total}")
                self.assertIn("video/mp4", h1.get("content-type", ""))
                self.assertEqual(b1, file_bytes[0:1024])

                c2, h2, b2 = _http_req(play_url, headers={"Range": "bytes=1024-2047"})
                self.assertEqual(c2, 206)
                self.assertEqual(h2.get("content-range"), f"bytes 1024-2047/{total}")
                self.assertEqual(b2, file_bytes[1024:2048])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
