"""CutForge v2.9.1 UI Smoke & XSS Escaping Tests (Tests 91-92).

Executes the real CutForge Studio front-end (`SHARED_UI_UTILS_JS` + `CAPTURE_HTML`) in a
headless Chromium/Edge DOM against stubbed local HTTP responses to prove:
  - Test 91: Zero ReferenceError / runtime JS errors across Settings -> API Keys (4 provider rows),
    Bank view (pair list + Bank from Video Clip action), and Projects list (Delete/Trash/Restore),
    plus automated full-UI scope audit (`audit_ui_script_scope`).
  - Test 92: Hostile provider status/error strings containing `<script>alert(1)</script>` and
    `"quoted" & <angled>` render escaped in the live DOM with zero injected `<script>` node.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from cutforge.capture_ui import CAPTURE_HTML
from cutforge.ui_utils import SHARED_UI_UTILS_JS, SHARED_UI_UTILS_URL, audit_ui_script_scope


def _find_headless_browser() -> str | None:
    candidates = [
        shutil.which("chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def _run_headless_dom_smoke(
    *,
    keys_payload: dict[str, Any],
    bank_payload: dict[str, Any],
    projects_payload: dict[str, Any],
) -> tuple[str, list[str]]:
    """Serve CAPTURE_HTML + /static/ui-utils.js + stub APIs and dump rendered DOM after v2.9 views run."""
    browser = _find_headless_browser()
    if browser is None:
        raise unittest.SkipTest("No headless Chromium/Edge binary available on this platform.")

    # Inject a tiny read-only test harness ONLY inside this test's stub server response
    harness = """
<div id="__smoke_errors"></div>
<div id="__smoke_xss_flag">false</div>
<div id="__smoke_done">pending</div>
<script>
window.__smokeErrors = [];
window.__xssFired = false;
window.addEventListener("error", (ev) => {
  window.__smokeErrors.push(String(ev.message || ev.error || "window.error"));
});
window.addEventListener("unhandledrejection", (ev) => {
  window.__smokeErrors.push(String(ev.reason || "unhandledrejection"));
});
(async () => {
  try {
    await loadSettingsKeys();
    await loadBankView();
    await refreshProjectsModal();
    // Exercise fmtClock (caught in v2.9.1 sweep)
    if (fmtClock(65) !== "01:05") window.__smokeErrors.push("fmtClock mismatch: " + fmtClock(65));
  } catch (err) {
    window.__smokeErrors.push(String(err && err.stack ? err.stack : err));
  } finally {
    document.getElementById("__smoke_errors").textContent = JSON.stringify(window.__smokeErrors);
    document.getElementById("__smoke_xss_flag").textContent = String(Boolean(window.__xssFired));
    document.getElementById("__smoke_done").textContent = "done";
  }
})();
</script>
"""
    served_html = CAPTURE_HTML.replace("</body>", harness + "\n</body>")

    class _StubHandler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, "text/html; charset=utf-8", served_html.encode("utf-8"))
                return
            if path == SHARED_UI_UTILS_URL:
                self._send(200, "application/javascript; charset=utf-8", SHARED_UI_UTILS_JS.encode("utf-8"))
                return
            if path == "/api/settings/keys":
                self._send(200, "application/json", json.dumps(keys_payload).encode("utf-8"))
                return
            if path == "/api/bank":
                self._send(200, "application/json", json.dumps(bank_payload).encode("utf-8"))
                return
            if path == "/api/projects":
                self._send(200, "application/json", json.dumps(projects_payload).encode("utf-8"))
                return
            if path == "/api/state":
                self._send(
                    200,
                    "application/json",
                    json.dumps({"project_path": None, "project_title": None, "recording": False, "takes": []}).encode("utf-8"),
                )
                return
            if path == "/api/devices":
                self._send(200, "application/json", json.dumps({"cameras": [], "microphones": []}).encode("utf-8"))
                return
            if path == "/api/studio/config":
                self._send(
                    200,
                    "application/json",
                    json.dumps(
                        {
                            "default_provider": "gemini",
                            "provider_statuses": keys_payload.get("providers", []),
                            "local_voices": [],
                        }
                    ).encode("utf-8"),
                )
                return
            if path == "/api/preview/outputs":
                self._send(200, "application/json", json.dumps({"has_outputs": False, "outputs": [], "segments": []}).encode("utf-8"))
                return
            self._send(200, "application/json", b"{}")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        with tempfile.TemporaryDirectory(prefix="cutforge_dom_") as profile_dir:
            cmd = [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-extensions",
                f"--user-data-dir={profile_dir}",
                "--virtual-time-budget=4000",
                "--dump-dom",
                f"http://127.0.0.1:{port}/",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            dom = proc.stdout
    finally:
        srv.shutdown()
        srv.server_close()

    m_err = re.search(r'<div id="__smoke_errors">(.*?)</div>', dom, flags=re.DOTALL)
    raw_errs = m_err.group(1).strip() if m_err else "[]"
    # Unescape basic HTML entities from JSON inside textContent
    raw_errs = raw_errs.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    try:
        errs = json.loads(raw_errs) if raw_errs else []
    except json.JSONDecodeError:
        errs = [f"Failed parsing __smoke_errors: {raw_errs}"]
    return dom, errs


def _stub_providers(last_test_msg: str | None = None) -> dict[str, Any]:
    return {
        "store_path": "/local/provider_keys.json",
        "providers": [
            {
                "provider": "gemini",
                "label": "Gemini",
                "configured": True,
                "status": "CONFIGURED",
                "source": "from Settings",
                "masked_key": "••••••••1234",
                "has_stored_key": True,
                "supports_base_url": False,
                "base_url": None,
                "stored_base_url": None,
                "last_test_ok": True,
                "last_test_message": last_test_msg or "Connected to Gemini successfully (HTTP 200).",
            },
            {
                "provider": "claude",
                "label": "Claude (Anthropic)",
                "configured": False,
                "status": "NOT CONFIGURED",
                "source": "not configured",
                "masked_key": "",
                "has_stored_key": False,
                "supports_base_url": False,
                "base_url": None,
                "stored_base_url": None,
                "last_test_ok": None,
                "last_test_message": None,
            },
            {
                "provider": "openai",
                "label": "ChatGPT (OpenAI)",
                "configured": False,
                "status": "NOT CONFIGURED",
                "source": "not configured",
                "masked_key": "",
                "has_stored_key": False,
                "supports_base_url": False,
                "base_url": None,
                "stored_base_url": None,
                "last_test_ok": None,
                "last_test_message": None,
            },
            {
                "provider": "muse",
                "label": "Muse",
                "configured": True,
                "status": "CONFIGURED",
                "source": "from Settings",
                "masked_key": "••••••••9999",
                "has_stored_key": True,
                "supports_base_url": True,
                "base_url": "https://muse.example.invalid",
                "stored_base_url": "https://muse.example.invalid",
                "last_test_ok": True,
                "last_test_message": None,
            },
        ],
    }


def _stub_bank() -> dict[str, Any]:
    return {
        "pair_count": 1,
        "complete_count": 1,
        "incomplete_count": 0,
        "db_path": "/local/bank/bank.db",
        "pairs": [
            {
                "id": "presenter-cyborg-mark",
                "name": "Cyborg Mark",
                "gender": "male",
                "lanes": ["short", "reel"],
                "canon": False,
                "status": "active",
                "readiness": "complete",
                "completeness": "COMPLETE",
                "complete": True,
                "missing_pieces": [],
                "voice_state": "confirmed",
                "avatar_state": "verified",
                "voice_id": "avocado_v2:chip",
                "voice_name": "Chip",
                "avatar_kind": "cyborg_presenter",
                "mouth_box": {"x": 0.38, "y": 0.56, "w": 0.24, "h": 0.14},
                "mask_frozen": False,
                "assets": {},
                "avatar_url": None,
                "avatar_is_video": False,
                "rules": [],
                "fallbacks": [],
            }
        ],
        "voice_catalog": [],
    }


def _stub_projects() -> dict[str, Any]:
    return {
        "projects": [
            {"name": "alpha_ep", "title": "Alpha Episode", "path": "/ws/alpha_ep/project.json", "rel": "alpha_ep/project.json"}
        ],
        "trashed": [
            {
                "trash_id": "old_ep-20261208-000001-000",
                "name": "old_ep",
                "title": "Old Episode",
                "trashed_at_utc": "2026-12-08T00:00:01Z",
                "total_bytes": 4096,
            }
        ],
    }


class TestV291UISmokeAndEscaping(unittest.TestCase):
    """Hotfix v2.9.1 UI smoke, scope sweep, and XSS escaping acceptance tests (Tests 91-92)."""

    def test_91_v29_ui_smoke_no_reference_error_and_core_elements(self) -> None:
        """Test 91: Scope audit + headless DOM render of API Keys (4 rows), Bank (+ Bank from Clip), and Projects (+ Delete)."""
        audit = audit_ui_script_scope(CAPTURE_HTML)
        self.assertTrue(audit["shared_loaded_before"], "Shared /static/ui-utils.js must load before page <script>")
        self.assertEqual(audit["duplicate_helpers"], [], f"Duplicate helpers found: {audit['duplicate_helpers']}")
        self.assertEqual(audit["unresolved_calls"], [], f"Unresolved JS calls found: {audit['unresolved_calls']}")
        self.assertEqual(audit["missing_dom_ids"], [], f"Missing DOM IDs: {audit['missing_dom_ids']}")
        self.assertTrue(audit["ok"])

        dom, errs = _run_headless_dom_smoke(
            keys_payload=_stub_providers(),
            bank_payload=_stub_bank(),
            projects_payload=_stub_projects(),
        )
        self.assertIn('<div id="__smoke_done">done</div>', dom, "Smoke harness did not finish running.")
        self.assertEqual(errs, [], f"JavaScript runtime error(s) in Studio UI: {errs}")
        self.assertNotIn("escapeHtml is not defined", dom)

        # Settings -> API Keys: all 4 provider cards rendered, no error banner shown
        m_keys = re.search(r'<div id="settingsKeysGrid"[^>]*>(.*?)</div>\s*</div>\s*</section>', dom, flags=re.DOTALL)
        self.assertIsNotNone(m_keys, "settingsKeysGrid not found in DOM")
        keys_html = m_keys.group(1) if m_keys else ""
        for label in ("Gemini", "Claude (Anthropic)", "ChatGPT (OpenAI)", "Muse"):
            self.assertIn(label, keys_html, f"Provider row missing in Settings -> API Keys: {label}")
        self.assertIn("key-baseurl-input", keys_html, "Muse Base URL input missing in Settings -> API Keys")
        self.assertIn('id="settingsStatusBanner" class="banner info hidden"', dom)

        # Bank view: pair list rendered + Bank from Video Clip action present
        self.assertIn("Cyborg Mark", dom)
        self.assertIn('id="bankFromClipBtn"', dom)

        # Projects modal: active project + Delete action + trashed project + Restore / Permanent Delete
        self.assertIn("alpha_ep", dom)
        self.assertIn("proj-del-btn", dom)
        self.assertIn("proj-restore-btn", dom)
        self.assertIn("proj-purge-btn", dom)

    def test_92_api_keys_xss_escaping_in_live_dom(self) -> None:
        """Test 92: Hostile `<script>` and quoted/angled strings render escaped with zero live `<script>` node."""
        hostile = '<script>window.__xssFired=true;alert(1)</script> "quoted" & <angled>'
        dom, errs = _run_headless_dom_smoke(
            keys_payload=_stub_providers(last_test_msg=hostile),
            bank_payload=_stub_bank(),
            projects_payload=_stub_projects(),
        )
        self.assertIn('<div id="__smoke_done">done</div>', dom)
        self.assertEqual(errs, [], f"Unexpected JS errors: {errs}")
        self.assertIn('<div id="__smoke_xss_flag">false</div>', dom, "XSS payload executed in DOM!")

        # Extract rendered settingsKeysGrid and assert escaped text & zero live <script> element inside it
        m_keys = re.search(r'<div id="settingsKeysGrid"[^>]*>(.*?)</div>\s*</div>\s*</section>', dom, flags=re.DOTALL)
        self.assertIsNotNone(m_keys)
        keys_html = m_keys.group(1) if m_keys else ""
        self.assertNotIn("<script>", keys_html.lower(), "Live <script> tag was injected into settingsKeysGrid!")
        self.assertIn("&lt;script&gt;window.__xssFired=true;alert(1)&lt;/script&gt;", keys_html)
        self.assertIn("&amp; &lt;angled&gt;", keys_html)
        self.assertIn('"quoted"', keys_html.replace("&quot;", '"'))


if __name__ == "__main__":
    unittest.main(verbosity=2)
