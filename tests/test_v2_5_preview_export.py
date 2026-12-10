"""CutForge v2.5.0 Preview Player + Export Dropdown + YouTube Upload acceptance tests (Tests 57-63).

Covers:
  Test 57: Preview HTTP Range serving (206 byte ranges, 200 full, 403 traversal refusal, 404 missing, read-only)
  Test 58: Single Preview player contract reused across master, web encode, and rendered segment files
  Test 59: Export dropdown state (disabled with no outputs, enabled with exact items + attachment downloads)
  Test 60: YouTube API mapping (mocked client, Unlisted default never remembered as Public, SRT captions attached, web->master fallback)
  Test 61: Confirmation gate enforcement (unconfirmed call errors), live cancel abort, and plain-language quota/auth/network failure states
  Test 62: Token locality (stored strictly in local app data, excluded from project archive export and build reports/logs)
  Test 63: Not-connected YouTube state returns Connect state and performs ZERO API calls
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cutforge.capture_ui import CaptureUIController, create_capture_ui_server
from cutforge.media import run_ffmpeg
from cutforge.pipeline import build_project
from cutforge.preview_export import export_project_archive
from cutforge.youtube_upload import (
    YouTubeAPIClient,
    YouTubeAuthExpiredError,
    YouTubeConfirmationError,
    YouTubeNetworkError,
    YouTubeQuotaError,
    YouTubeTokenStore,
    YouTubeUploadCancelledError,
    YouTubeUploadManager,
)
from examples.make_fixtures import generate_wav


class _MockYouTubeAPIClient(YouTubeAPIClient):
    """Fully offline mock YouTube Data API v3 client recording every call."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.playlists: list[dict[str, str]] = [
            {"id": "PL_BRIEFINGS", "title": "Daily Briefings"},
            {"id": "PL_TRAINING", "title": "Training Series"},
        ]
        self.fail_with: Exception | None = None
        self.slow_chunks: bool = False
        self.aborted: bool = False

    def get_channel_info(self, access_token: str) -> dict[str, str]:
        self.calls.append(("channels.list", {"access_token": access_token}))
        return {"channel_id": "UC_MOCK_001", "channel_title": "DDSLV Studio"}

    def list_playlists(self, access_token: str) -> list[dict[str, str]]:
        self.calls.append(("playlists.list", {"access_token": access_token}))
        return list(self.playlists)

    def upload_video_resumable(
        self,
        *,
        access_token: str,
        file_path: Path,
        metadata: dict[str, Any],
        on_progress: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "videos.insert",
                {
                    "file_path": str(file_path),
                    "filename": file_path.name,
                    "size_bytes": file_path.stat().st_size,
                    "metadata": metadata,
                },
            )
        )
        if self.fail_with is not None:
            raise self.fail_with

        total = file_path.stat().st_size
        steps = 6 if self.slow_chunks else 2
        for i in range(1, steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                self.aborted = True
                raise YouTubeUploadCancelledError("Upload cancelled by user. No video was published.")
            if self.slow_chunks:
                time.sleep(0.08)
            if on_progress:
                on_progress(int(total * i / steps), total)

        return {"id": "ytVid123456"}

    def add_video_to_playlist(self, *, access_token: str, playlist_id: str, video_id: str) -> dict[str, Any]:
        self.calls.append(("playlistItems.insert", {"playlist_id": playlist_id, "video_id": video_id}))
        return {"id": "pli_001"}

    def upload_captions_srt(
        self,
        *,
        access_token: str,
        video_id: str,
        srt_path: Path,
        language: str = "en",
        name: str = "English",
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "captions.insert",
                {
                    "video_id": video_id,
                    "language": language,
                    "name": name,
                    "srt_text": srt_path.read_text(encoding="utf-8"),
                },
            )
        )
        return {"id": "cap_001"}


def _raw_http(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


def _json_http(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if body is not None else {}
    code, _, raw = _raw_http(url, method=method, headers=hdrs, body=body)
    return code, json.loads(raw.decode("utf-8"))


class TestV25PreviewExportYouTube(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cutforge_v25_pe_")
        self.root = Path(self._tmp.name)
        self.proj_dir = self.root / "project_workspace"
        self.proj_dir.mkdir(parents=True, exist_ok=True)
        self.app_data = self.root / "local_app_data"
        self.app_data.mkdir(parents=True, exist_ok=True)

        self.proj_path = self.proj_dir / "episode.json"
        self.proj_path.write_text(
            json.dumps(
                {
                    "title": "Demo Episode",
                    "description": "Verified CutForge demo episode description.",
                    "tags": ["cutforge", "demo"],
                    "segments": [],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _start_server(
        self,
        *,
        project_path: Path | None = None,
        mock_api: _MockYouTubeAPIClient | None = None,
        connected: bool = False,
        token_secret: str = "ACCESS-TOKEN-SECRET-XYZ987",
    ) -> tuple[Any, str, YouTubeTokenStore, _MockYouTubeAPIClient]:
        store = YouTubeTokenStore(app_data_dir=self.app_data)
        api = mock_api or _MockYouTubeAPIClient()
        if connected:
            store.save_oauth_client("mock-client-id.apps.googleusercontent.com", "CLIENT-SECRET-ABC777")
            store.save_token(
                {
                    "access_token": token_secret,
                    "refresh_token": "REFRESH-TOKEN-SECRET-555",
                    "expires_at": time.time() + 3600,
                    "channel_id": "UC_MOCK_001",
                    "channel_title": "DDSLV Studio",
                }
            )
        yt_mgr = YouTubeUploadManager(token_store=store, api_client=api)
        ctrl = CaptureUIController(
            project_path=project_path if project_path is not None else self.proj_path,
            workspace_dir=self.proj_dir,
            youtube_manager=yt_mgr,
        )
        srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, base, store, api

    def _create_fixture_outputs(self, *, with_web: bool = True, with_master: bool = True, with_srt: bool = True) -> dict[str, Path]:
        out: dict[str, Path] = {}
        if with_web:
            web_p = self.proj_dir / "Demo Episode.web.mp4"
            # Distinct deterministic 4096-byte payload
            web_p.write_bytes(b"WEB_MP4_HEAD" + bytes(range(256)) * 16)
            out["web"] = web_p
        if with_master:
            mst_p = self.proj_dir / "Demo Episode.master.mp4"
            mst_p.write_bytes(b"MASTER_MP4_HEAD" + bytes(reversed(range(256))) * 16)
            out["master"] = mst_p
        if with_srt:
            srt_p = self.proj_dir / "Demo Episode.srt"
            srt_p.write_text("1\n00:00:00,000 --> 00:00:02,500\nVerified CutForge caption line.\n", encoding="utf-8")
            out["srt"] = srt_p
        seg_dir = self.proj_dir / "episode.cache" / "segments"
        seg_dir.mkdir(parents=True, exist_ok=True)
        seg_p = seg_dir / "intro_abc123def456.mp4"
        seg_p.write_bytes(b"SEG_MP4_HEAD" + b"\xAB" * 2048)
        out["segment"] = seg_p
        return out

    # ------------------------------------------------------------------
    # Test 57 — Preview HTTP Range serving, security & missing file state
    # ------------------------------------------------------------------
    def test_57_preview_range_serving_security_and_not_found(self) -> None:
        files = self._create_fixture_outputs()
        web_bytes = files["web"].read_bytes()
        sha_before = hashlib.sha256(web_bytes).hexdigest()

        # Create a secret file OUTSIDE the project directory to prove traversal refusal
        outside_mp4 = self.root / "outside_secret.mp4"
        outside_mp4.write_bytes(b"SHOULD_NEVER_BE_SERVED")

        srv, base, _, _ = self._start_server()
        try:
            rel_q = urllib.parse.quote("Demo Episode.web.mp4")

            # 1. Full request -> 200 OK with video/mp4 & Accept-Ranges: bytes
            code, hdrs, body = _raw_http(f"{base}/api/preview/file?path={rel_q}")
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("Content-Type"), "video/mp4")
            self.assertEqual(hdrs.get("Accept-Ranges"), "bytes")
            self.assertEqual(body, web_bytes)

            # 2. Byte-range request (start of file) -> 206 Partial Content with exact Content-Range
            code, hdrs, body = _raw_http(
                f"{base}/api/preview/file?path={rel_q}",
                headers={"Range": "bytes=0-1023"},
            )
            self.assertEqual(code, 206)
            self.assertEqual(hdrs.get("Content-Type"), "video/mp4")
            self.assertEqual(hdrs.get("Content-Range"), f"bytes 0-1023/{len(web_bytes)}")
            self.assertEqual(int(hdrs.get("Content-Length", "0")), 1024)
            self.assertEqual(body, web_bytes[0:1024])

            # 3. Byte-range seek (mid-file) -> 206 Partial Content
            code, hdrs, body = _raw_http(
                f"{base}/api/preview/file?path={rel_q}",
                headers={"Range": "bytes=1024-2047"},
            )
            self.assertEqual(code, 206)
            self.assertEqual(hdrs.get("Content-Range"), f"bytes 1024-2047/{len(web_bytes)}")
            self.assertEqual(body, web_bytes[1024:2048])

            # 4. Path traversal outside project -> 403 refused
            trav_q = urllib.parse.quote("../outside_secret.mp4")
            code, _, raw = _raw_http(f"{base}/api/preview/file?path={trav_q}")
            self.assertEqual(code, 403)
            self.assertIn("outside", raw.decode("utf-8").lower())

            abs_q = urllib.parse.quote(str(outside_mp4))
            code, _, _ = _raw_http(f"{base}/api/preview/file?path={abs_q}")
            self.assertEqual(code, 403)

            # 5. Missing file inside project -> 404 plain error JSON
            miss_q = urllib.parse.quote("does_not_exist.mp4")
            code, _, raw = _raw_http(f"{base}/api/preview/file?path={miss_q}")
            self.assertEqual(code, 404)
            self.assertIn("not found", json.loads(raw.decode("utf-8"))["error"].lower())

            # Preview never modifies or re-encodes the file
            self.assertEqual(hashlib.sha256(files["web"].read_bytes()).hexdigest(), sha_before)
        finally:
            srv.shutdown()
            srv.server_close()

    # ------------------------------------------------------------------
    # Test 58 — Single player contract for master, web encode, and segment
    # ------------------------------------------------------------------
    def test_58_player_contract_reuses_single_endpoint_for_master_web_and_segment(self) -> None:
        files = self._create_fixture_outputs()
        srv, base, _, _ = self._start_server()
        try:
            # Verify UI hosts exactly ONE shared native <video id="previewPlayer" controls> element
            code, _, html_raw = _raw_http(f"{base}/")
            self.assertEqual(code, 200)
            html = html_raw.decode("utf-8")
            self.assertEqual(html.count('id="previewPlayer"'), 1)
            self.assertIn('<video id="previewPlayer" controls', html)

            code, data = _json_http(f"{base}/api/preview/outputs")
            self.assertEqual(code, 200)

            web_url = data["outputs"]["web"]["preview_url"]
            master_url = data["outputs"]["master"]["preview_url"]
            seg_url = data["segments"][0]["preview_url"]

            # All three outputs reuse the exact same `/api/preview/file?path=...` player endpoint
            for u, expected_file in (
                (web_url, files["web"]),
                (master_url, files["master"]),
                (seg_url, files["segment"]),
            ):
                self.assertTrue(u.startswith("/api/preview/file?path="), u)
                r_code, _, r_body = _raw_http(f"{base}{u}", headers={"Range": "bytes=0-31"})
                self.assertEqual(r_code, 206)
                self.assertEqual(r_body, expected_file.read_bytes()[:32])
        finally:
            srv.shutdown()
            srv.server_close()

    # ------------------------------------------------------------------
    # Test 59 — Export dropdown state & exact attachment downloads
    # ------------------------------------------------------------------
    def test_59_export_dropdown_state_and_attachment_downloads(self) -> None:
        srv, base, _, _ = self._start_server()
        try:
            # Before any build outputs exist: Export disabled with explanatory tooltip
            code, data = _json_http(f"{base}/api/preview/outputs")
            self.assertEqual(code, 200)
            self.assertFalse(data["export_enabled"])
            self.assertTrue(data["export_disabled_reason"])

            dl_miss, _, _ = _raw_http(f"{base}/api/export/download?kind=web")
            self.assertEqual(dl_miss, 404)

            # Once outputs exist: Export enabled with exact 3 dropdown items
            files = self._create_fixture_outputs()
            code, data = _json_http(f"{base}/api/preview/outputs")
            self.assertEqual(code, 200)
            self.assertTrue(data["export_enabled"])
            labels = [it["label"] for it in data["export_items"]]
            self.assertEqual(
                labels,
                ["Download — Web encode", "Download — Master", "Upload to YouTube…"],
            )
            self.assertTrue(data["export_items"][0]["default"])

            # Each Download item serves exact file as attachment with real filename
            for kind, expected_file in (("web", files["web"]), ("master", files["master"])):
                code, hdrs, body = _raw_http(f"{base}/api/export/download?kind={kind}")
                self.assertEqual(code, 200)
                disp = hdrs.get("Content-Disposition") or ""
                self.assertIn("attachment", disp.lower())
                self.assertIn(expected_file.name, disp)
                self.assertEqual(body, expected_file.read_bytes())
        finally:
            srv.shutdown()
            srv.server_close()

    # ------------------------------------------------------------------
    # Test 60 — YouTube API mapping, Unlisted default & SRT captions
    # ------------------------------------------------------------------
    def test_60_youtube_mapping_unlisted_default_and_srt_captions(self) -> None:
        files = self._create_fixture_outputs(with_web=True, with_master=True, with_srt=True)
        srv, base, _, mock_api = self._start_server(connected=True)
        try:
            # Form defaults to Unlisted, web encode, and checked SRT captions
            code, form_res = _json_http(f"{base}/api/youtube/form")
            self.assertEqual(code, 200, form_res)
            self.assertTrue(form_res["connected"])
            f = form_res["form"]
            self.assertEqual(f["visibility"], "unlisted")
            self.assertEqual(f["upload_file_kind"], "web")
            self.assertTrue(f["attach_captions"])
            self.assertEqual(f["title"], "Demo Episode")
            self.assertEqual(f["description"], "Verified CutForge demo episode description.")

            # Prepare confirmation -> Confirm -> Upload (explicitly keeping default unlisted + playlist + SRT)
            code, prep = _json_http(
                f"{base}/api/youtube/prepare",
                method="POST",
                payload={
                    "title": "Final CutForge Episode",
                    "description": "Episode notes and links.",
                    "tags": "cutforge, briefing, demo",
                    "playlist_id": "PL_BRIEFINGS",
                    "visibility": "unlisted",
                    "attach_captions": True,
                },
            )
            self.assertEqual(code, 200, prep)
            tok = prep["confirmation"]["confirmation_token"]

            code, up = _json_http(
                f"{base}/api/youtube/upload",
                method="POST",
                payload={"confirmed": True, "confirmation_token": tok, "sync": True},
            )
            self.assertEqual(code, 200, up)
            self.assertEqual(up["state"], "done")
            self.assertEqual(up["watch_url"], "https://www.youtube.com/watch?v=ytVid123456")
            self.assertEqual(up["visibility"], "unlisted")
            self.assertTrue(up["captions_attached"])
            self.assertTrue(up["playlist_added"])

            # Verify exact mapped API calls
            vid_call = next(c[1] for c in mock_api.calls if c[0] == "videos.insert")
            self.assertEqual(vid_call["filename"], files["web"].name)
            self.assertEqual(vid_call["metadata"]["snippet"]["title"], "Final CutForge Episode")
            self.assertEqual(vid_call["metadata"]["snippet"]["description"], "Episode notes and links.")
            self.assertEqual(vid_call["metadata"]["snippet"]["tags"], ["cutforge", "briefing", "demo"])
            self.assertEqual(vid_call["metadata"]["status"]["privacyStatus"], "unlisted")

            pl_call = next(c[1] for c in mock_api.calls if c[0] == "playlistItems.insert")
            self.assertEqual(pl_call["playlist_id"], "PL_BRIEFINGS")

            cap_call = next(c[1] for c in mock_api.calls if c[0] == "captions.insert")
            self.assertEqual(cap_call["language"], "en")
            self.assertIn("Verified CutForge caption line.", cap_call["srt_text"])

            # Even after an explicit Public upload, the next form MUST still default to Unlisted
            _, prep_pub = _json_http(
                f"{base}/api/youtube/prepare",
                method="POST",
                payload={"title": "Public Test", "visibility": "public", "attach_captions": False},
            )
            _json_http(
                f"{base}/api/youtube/upload",
                method="POST",
                payload={"confirmed": True, "confirmation_token": prep_pub["confirmation"]["confirmation_token"], "sync": True},
            )
            _, form_next = _json_http(f"{base}/api/youtube/form")
            self.assertEqual(form_next["form"]["visibility"], "unlisted")

            # Master fallback when web encode does not exist
            files["web"].unlink()
            _, form_master = _json_http(f"{base}/api/youtube/form")
            self.assertEqual(form_master["form"]["upload_file_kind"], "master")
            self.assertIn("master", form_master["form"]["file_note"].lower())
        finally:
            srv.shutdown()
            srv.server_close()

    # ------------------------------------------------------------------
    # Test 61 — Confirmation gate, live cancel abort & failure states
    # ------------------------------------------------------------------
    def test_61_youtube_confirmation_gate_cancel_and_error_states(self) -> None:
        self._create_fixture_outputs()
        srv, base, _, mock_api = self._start_server(connected=True)
        try:
            # 1. Direct upload without confirmation MUST error and perform ZERO API calls
            code, err = _json_http(
                f"{base}/api/youtube/upload",
                method="POST",
                payload={"confirmed": False, "confirmation_token": None, "sync": True},
            )
            self.assertEqual(code, 400)
            self.assertIn("confirmation", err["error"].lower())
            self.assertEqual([c for c in mock_api.calls if c[0] == "videos.insert"], [])

            # Direct upload with bogus token MUST also error
            code, _ = _json_http(
                f"{base}/api/youtube/upload",
                method="POST",
                payload={"confirmed": True, "confirmation_token": "forged-token", "sync": True},
            )
            self.assertEqual(code, 400)

            # 2. Live cancel aborts session and NEVER reports success or watch_url
            mock_api.slow_chunks = True
            _, prep = _json_http(
                f"{base}/api/youtube/prepare",
                method="POST",
                payload={"title": "Cancel Me", "visibility": "unlisted"},
            )
            code, job = _json_http(
                f"{base}/api/youtube/upload",
                method="POST",
                payload={"confirmed": True, "confirmation_token": prep["confirmation"]["confirmation_token"], "sync": False},
            )
            self.assertEqual(code, 200)
            time.sleep(0.05)
            _json_http(f"{base}/api/youtube/jobs/{job['job_id']}/cancel", method="POST", payload={})
            for _ in range(40):
                _, st = _json_http(f"{base}/api/youtube/jobs/{job['job_id']}")
                if st["state"] != "uploading":
                    break
                time.sleep(0.05)
            self.assertEqual(st["state"], "cancelled")
            self.assertIsNone(st["watch_url"])
            self.assertTrue(mock_api.aborted)

            # 3. Plain-language failure states (quota exceeded, auth expired, network loss)
            mock_api.slow_chunks = False
            for exc_obj, expected_code in (
                (YouTubeQuotaError("YouTube API daily quota exceeded."), "quota_exceeded"),
                (YouTubeAuthExpiredError("YouTube authentication expired. Reconnect YouTube."), "auth_expired"),
                (YouTubeNetworkError("Network connection lost during upload."), "network_error"),
            ):
                mock_api.fail_with = exc_obj
                _, prep_f = _json_http(
                    f"{base}/api/youtube/prepare",
                    method="POST",
                    payload={"title": "Fail Case", "visibility": "unlisted"},
                )
                _, res_f = _json_http(
                    f"{base}/api/youtube/upload",
                    method="POST",
                    payload={"confirmed": True, "confirmation_token": prep_f["confirmation"]["confirmation_token"], "sync": True},
                )
                self.assertEqual(res_f["state"], "error")
                self.assertEqual(res_f["error_code"], expected_code)
                self.assertIsNone(res_f["watch_url"])
        finally:
            srv.shutdown()
            srv.server_close()

    # ------------------------------------------------------------------
    # Test 62 — Token locality: excluded from project export & build reports
    # ------------------------------------------------------------------
    def test_62_token_locality_excluded_from_export_and_reports(self) -> None:
        secret_tok = "SUPER-SECRET-YT-OAUTH-TOKEN-99999"
        # Build a real tiny CutForge project inside self.proj_dir
        clip = self.proj_dir / "clips" / "bg.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        run_ffmpeg(
            [
                "-f", "lavfi", "-i", "color=c=0x182838:s=320x180:r=24:d=1.5",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-f", "mp4", str(clip),
            ],
            description="make test clip for token locality test",
        )
        wav = generate_wav(self.proj_dir / "audio" / "narr.wav", 1.5)
        self.proj_path.write_text(
            json.dumps(
                {
                    "title": "Token Locality Build",
                    "width": 320,
                    "height": 180,
                    "fps": 24,
                    "segments": [
                        {
                            "id": "s1",
                            "narration_audio": "audio/narr.wav",
                            "caption_text": "Token locality verification.",
                            "visual": {"source": "clips/bg.mp4", "mode": "loop"},
                            "theme": "blue",
                        }
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        srv, base, store, _ = self._start_server(connected=True, token_secret=secret_tok)
        try:
            # Verify token file lives strictly outside project_dir (in local app-data dir)
            self.assertTrue(store.token_path.is_file())
            self.assertFalse(store.token_path.resolve().is_relative_to(self.proj_dir.resolve()))

            build_project(self.proj_path, skip_web=True)

            # Perform an upload so upload log is written
            _, prep = _json_http(
                f"{base}/api/youtube/prepare",
                method="POST",
                payload={"title": "Locality Upload", "visibility": "unlisted"},
            )
            _json_http(
                f"{base}/api/youtube/upload",
                method="POST",
                payload={"confirmed": True, "confirmation_token": prep["confirmation"]["confirmation_token"], "sync": True},
            )

            # Export project archive for sharing -> must contain ZERO token files or token strings
            archive_zip = self.root / "shared_project.zip"
            export_project_archive(self.proj_path, archive_zip)
            with zipfile.ZipFile(archive_zip) as zf:
                names = zf.namelist()
                self.assertNotIn("youtube_token.json", [Path(n).name.lower() for n in names])
                self.assertNotIn("youtube_oauth_client.json", [Path(n).name.lower() for n in names])
                for n in names:
                    raw = zf.read(n)
                    self.assertNotIn(secret_tok.encode("utf-8"), raw)

            # Build reports & upload log must NEVER contain token or client secret
            for check_p in (
                self.proj_dir / "Token Locality Build.report.json",
                self.proj_dir / "Token Locality Build.report.txt",
                store.upload_log_path,
            ):
                txt = check_p.read_text(encoding="utf-8")
                self.assertNotIn(secret_tok, txt)
                self.assertNotIn("REFRESH-TOKEN-SECRET-555", txt)
                self.assertNotIn("CLIENT-SECRET-ABC777", txt)
        finally:
            srv.shutdown()
            srv.server_close()

    # ------------------------------------------------------------------
    # Test 63 — Not-connected state performs ZERO YouTube API calls
    # ------------------------------------------------------------------
    def test_63_youtube_not_connected_state_zero_api_calls(self) -> None:
        self._create_fixture_outputs()
        srv, base, _, mock_api = self._start_server(connected=False)
        try:
            code, st = _json_http(f"{base}/api/youtube/status")
            self.assertEqual(code, 200)
            self.assertFalse(st["connected"])
            self.assertEqual(st["state"], "connect_required")

            code, form = _json_http(f"{base}/api/youtube/form")
            self.assertEqual(code, 200)
            self.assertFalse(form["connected"])
            self.assertEqual(form["state"], "connect_required")

            code, prep = _json_http(
                f"{base}/api/youtube/prepare",
                method="POST",
                payload={"title": "Should Not Upload", "visibility": "unlisted"},
            )
            self.assertEqual(code, 200)
            self.assertFalse(prep["connected"])
            self.assertEqual(prep["state"], "connect_required")

            # ZERO calls to YouTube Data API v3
            self.assertEqual(mock_api.calls, [])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
