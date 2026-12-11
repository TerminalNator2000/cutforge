"""CutForge v2.14.0 Part B — Simple Studio & Family Standard acceptance tests."""

from __future__ import annotations

import json
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from cutforge.capture_ui import CAPTURE_HTML, CaptureUIController, create_capture_ui_server
from cutforge.gen.compile import compile_draft
from cutforge.gen.models import ApprovalError
from cutforge.gen.workflow import generate_draft
from cutforge.live_edit import friendly_error_message
from cutforge.ui_utils import audit_ui_script_scope
from tests.test_v2_14_live_edit import _make_simple_project


BANNED_WORDS: tuple[str, ...] = (
    "render",
    "compile",
    "encode",
    "segment",
    "project",
    "json",
    "provider",
    "model",
    "token",
    "preset",
    "export",
    "bank",
    "parameter",
    "configure",
)


def _strip_to_visible_text(html: str) -> str:
    no_script = re.sub(r"<script\b[^>]*>.*?</script>", " ", html, flags=re.DOTALL | re.IGNORECASE)
    no_style = re.sub(r"<style\b[^>]*>.*?</style>", " ", no_script, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r"<[^>]+>", " ", no_style)


def _http_bytes(url: str, *, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, str, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read()


class TestV214SimpleStudio(unittest.TestCase):
    """Part B — Simple Studio, Family Standard, banned-words audit, step bar, and approval gate."""

    def _start_studio(self, workspace: Path, *, project_path: Path | None = None) -> tuple[Any, str, CaptureUIController]:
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

    def test_home_serves_project_cards(self) -> None:
        """Home serves video cards grid + Start a New Video + Record a Take + thumbnails + human durations."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_home_") as td:
            root = Path(td)
            proj_dir = root / "family_camping"
            proj_path, _ = _make_simple_project(proj_dir, title="Family Camping Trip", duration=3.0)
            srv, base, _ = self._start_studio(root, project_path=proj_path)
            try:
                code, _, raw = _http_bytes(f"{base}/")
                self.assertEqual(code, 200)
                html = raw.decode("utf-8")
                self.assertIn('id="videosCardGrid"', html)
                self.assertIn("Start a New Video", html)
                self.assertIn("Record a Take", html)
                self.assertIn("Your Videos", html)

                vcode, _, vraw = _http_bytes(f"{base}/api/videos")
                self.assertEqual(vcode, 200)
                payload = json.loads(vraw.decode("utf-8"))
                self.assertEqual(len(payload["videos"]), 1)
                card = payload["videos"][0]
                self.assertEqual(card["title"], "Family Camping Trip")
                self.assertIn(card["status"], ("Draft", "Ready", "Done"))
                self.assertIn("about", card["duration_human"].lower())

                # First-frame thumbnail serves a real PNG
                tcode, ttype, traw = _http_bytes(
                    f"{base}/api/videos/thumb?path=" + urllib.request.quote(card["path"], safe="")
                )
                self.assertEqual(tcode, 200)
                self.assertIn("image/png", ttype)
                self.assertTrue(traw.startswith(b"\x89PNG"), "Thumbnail must be a valid PNG")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_nav_plain_labels(self) -> None:
        """Left navigation shows exactly the four plain items: Videos, Record, Presenters & Voices, Settings."""
        m_nav = re.search(r'<nav\b[^>]*>(.*?)</nav>', CAPTURE_HTML, flags=re.DOTALL | re.IGNORECASE)
        self.assertIsNotNone(m_nav)
        assert m_nav is not None
        buttons = re.findall(r"<button\b[^>]*>(.*?)</button>", m_nav.group(1), flags=re.DOTALL | re.IGNORECASE)
        labels = [re.sub(r"\s+", " ", b.replace("&amp;", "&")).strip() for b in buttons]
        self.assertEqual(labels, ["Videos", "Record", "Presenters & Voices", "Settings"])

    def test_no_banned_words_in_ui(self) -> None:
        """No banned technical word appears anywhere in visible UI text across served golden-path pages."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_banned_") as td:
            root = Path(td)
            srv, base, _ = self._start_studio(root)
            try:
                for route in ("/", "/editor"):
                    code, _, raw = _http_bytes(f"{base}{route}")
                    self.assertEqual(code, 200)
                    visible = _strip_to_visible_text(raw.decode("utf-8"))
                    hits: list[tuple[str, list[str]]] = []
                    for word in BANNED_WORDS:
                        found = re.findall(r"\b" + word + r"[a-z]*\b", visible, flags=re.IGNORECASE)
                        if found:
                            hits.append((word, found))
                    self.assertEqual(hits, [], f"Banned technical word(s) found on {route}: {hits}")
            finally:
                srv.shutdown()
                srv.server_close()

        # Also prove friendly_error_message strips raw jargon & codes
        for raw_err in (
            "FFmpegError: failed to encode segment 'seg_01' with JSON parameter error (HTTP 500)",
            "FileNotFoundError: project.json not found in bank",
            "ProviderAuthError: token expired for model provider",
        ):
            friendly = friendly_error_message(raw_err)
            for word in BANNED_WORDS:
                self.assertIsNone(
                    re.search(r"\b" + word + r"[a-z]*\b", friendly, flags=re.IGNORECASE),
                    f"Friendly error leaked banned word {word!r}: {friendly}",
                )

        # Scope audit must stay 100% green
        audit = audit_ui_script_scope(CAPTURE_HTML)
        self.assertTrue(audit["ok"], f"UI scope audit failed: {audit}")

    def test_new_video_step_bar(self) -> None:
        """New Video flow shows the numbered 3-step bar (1 Write it -> 2 Check it -> 3 Make it) and plain actions."""
        m_bar = re.search(
            r'<div id="newVideoStepBar"[^>]*>(.*?)</div>\s*\n\s*<!-- Step 1',
            CAPTURE_HTML,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m_bar)
        assert m_bar is not None
        bar_text = _strip_to_visible_text(m_bar.group(1))
        self.assertIn("1 Write it", bar_text)
        self.assertIn("2 Check it", bar_text)
        self.assertIn("3 Make it", bar_text)
        self.assertIn("Looks Good — Continue", CAPTURE_HTML)
        self.assertIn("Make Video", CAPTURE_HTML)

    def test_approval_gate_still_required(self) -> None:
        """The mandatory draft -> approve gate survives the Step 2 relabel and still refuses unapproved drafts."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_gate_") as td:
            root = Path(td)
            req_path = root / "req.json"
            req_path.write_text(
                json.dumps(
                    {
                        "template": "longform",
                        "title": "Backyard Garden Basics",
                        "prompt": "Simple steps for starting a backyard vegetable bed.",
                        "target_minutes": 1.0,
                        "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            draft_dir = generate_draft(req_path, provider_override="mock", out_dir=root / "draft_01")

            # Direct compile MUST refuse unapproved draft
            with self.assertRaises(ApprovalError):
                compile_draft(draft_dir)

            # Studio HTTP build endpoint MUST refuse unapproved draft
            srv, base, _ = self._start_studio(root)
            try:
                code_unapp, _, raw_unapp = _http_bytes(
                    f"{base}/api/studio/build",
                    method="POST",
                    body={"draft_dir": str(draft_dir)},
                )
                self.assertEqual(code_unapp, 400, f"Unapproved build must be refused: {raw_unapp!r}")
                body_unapp = json.loads(raw_unapp.decode("utf-8"))
                self.assertIn("Looks Good — Continue", body_unapp.get("friendly_error", ""))

                # Explicit approval via Step 2 ("Looks Good — Continue") flips status to approved
                code_app, _, raw_app = _http_bytes(
                    f"{base}/api/studio/approve",
                    method="POST",
                    body={"draft_dir": str(draft_dir)},
                )
                self.assertEqual(code_app, 200, f"Approve failed: {raw_app!r}")
                status_data = json.loads((draft_dir / "status.json").read_text(encoding="utf-8"))
                self.assertEqual(status_data["state"], "approved")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_advanced_collapsed_by_default(self) -> None:
        """Every Advanced expander (<details class='advanced-expander'>) is closed by default (no open attribute)."""
        expanders = re.findall(r"<details\b[^>]*class=\"advanced-expander\"[^>]*>", CAPTURE_HTML, flags=re.IGNORECASE)
        self.assertGreaterEqual(len(expanders), 2, "Expected Advanced expanders in New Video and Settings")
        for tag in expanders:
            self.assertNotRegex(tag, r"\bopen\b", f"Advanced expander must be collapsed by default: {tag}")

    def test_presenter_picker_uses_pictures(self) -> None:
        """Presenters & Voices renders photo cards + friendly names + Play voice preview, with ZERO voice IDs or pair keys."""
        self.assertIn("Pick who's on screen", CAPTURE_HTML)
        self.assertIn("Pick the voice", CAPTURE_HTML)
        self.assertIn('class="photo-card', CAPTURE_HTML)
        self.assertIn('class="avatar-pic', CAPTURE_HTML)
        self.assertIn("&#9654; Play", CAPTURE_HTML)

        # Ensure presenter/voice card rendering JS NEVER displays p.id or p.voice_id
        m_pres = re.search(r"function renderPresenterCards.*?^}", CAPTURE_HTML, flags=re.DOTALL | re.MULTILINE)
        m_voice = re.search(r"function renderVoiceCards.*?^}", CAPTURE_HTML, flags=re.DOTALL | re.MULTILINE)
        self.assertIsNotNone(m_pres)
        self.assertIsNotNone(m_voice)
        assert m_pres and m_voice
        self.assertNotIn("p.id", m_pres.group(0))
        self.assertNotIn("voice_id", m_pres.group(0))
        self.assertNotIn("voice_id", m_voice.group(0))
        self.assertNotIn("p.id", m_voice.group(0))

        # Voice sample preview endpoint returns playable WAV bytes
        with tempfile.TemporaryDirectory(prefix="cf_v214_voice_") as td:
            srv, base, _ = self._start_studio(Path(td))
            try:
                code, ctype, wav_bytes = _http_bytes(f"{base}/api/voices/preview?name=Warm+Narrator")
                self.assertEqual(code, 200)
                self.assertIn("audio/wav", ctype)
                self.assertTrue(wav_bytes.startswith(b"RIFF"), "Voice preview must return valid WAV audio")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_editor_autosaves(self) -> None:
        """Live Edit panel shows a quiet Saved indicator with no Save button, and POST /api/editor/update saves immediately."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_auto_") as td:
            root = Path(td)
            proj_path, _ = _make_simple_project(root, duration=4.0)
            srv, base, _ = self._start_studio(root, project_path=proj_path)
            try:
                code, _, raw = _http_bytes(f"{base}/editor")
                self.assertEqual(code, 200)
                html = raw.decode("utf-8")
                self.assertIn('id="liveSavedBadge"', html)
                self.assertIn("Saved &#10003;", html)
                self.assertIsNone(re.search(r"<button[^>]*>\s*Save\s*</button>", html, flags=re.IGNORECASE))

                ucode, _, uraw = _http_bytes(
                    f"{base}/api/editor/update",
                    method="POST",
                    body={"segment_id": "seg_01", "trim_in": 0.7, "trim_out": 2.9, "speed": 1.1, "volume": 1.2},
                )
                self.assertEqual(ucode, 200, uraw.decode("utf-8"))
                up = json.loads(uraw.decode("utf-8"))
                self.assertTrue(up["saved"])

                # Verify disk file updated immediately (true autosave)
                disk = json.loads(proj_path.read_text(encoding="utf-8"))
                seg = disk["segments"][0]
                self.assertAlmostEqual(seg["trim_in"], 0.7, places=3)
                self.assertAlmostEqual(seg["trim_out"], 2.9, places=3)
                self.assertAlmostEqual(seg["speed"], 1.1, places=3)
                self.assertAlmostEqual(seg["volume"], 1.2, places=3)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
