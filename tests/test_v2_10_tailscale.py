"""CutForge v2.10.0 — Tailscale Access for the Studio Acceptance Tests (Tests 93-98).

Verifies:
  - Test 93: Default state OFF (localhost 127.0.0.1 only; no tailnet listener) and hard refusal of 0.0.0.0 / LAN binds.
  - Test 94: Enabled + stubbed 100.x tailnet IP binds strictly 127.0.0.1 + 100.x (and nothing else);
             enabled + missing tailnet IP stays localhost-only with honest NO_TAILSCALE_IP_MESSAGE.
  - Test 95: Token gate — unauthenticated tailnet requests get 401 (and HTML token form at /);
             authenticated tailnet session gets 200 across Studio APIs; localhost never needs a token;
             every remote session start is logged with timestamp + source IP (never token).
  - Test 96: Token-at-rest stored salted PBKDF2-hashed only (shown once); canary scan of token string
             across config, logs, project files, and exported ZIPs returns zero hits.
  - Test 97: Regenerate immediately invalidates old token & sessions; Revoke clears token, disables access,
             and closes the tailnet listener.
  - Test 98: Remote session refused (403) on all /api/settings/tailscale* endpoints; full UI scope audit
             passes cleanly; CLI `ui --tailscale` and `capture --tailscale` parity present.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from cutforge.bank import seed_registry_safe
from cutforge.bank_clip import export_bank_backup
from cutforge.capture_ui import (
    CAPTURE_HTML,
    CaptureUIController,
    StudioServerCluster,
    create_capture_ui_server,
)
from cutforge.project_ops import OPS_LOG_FILENAME
from cutforge.provider_config import set_provider_key
from cutforge.tailscale_access import (
    NO_TAILSCALE_IP_MESSAGE,
    SESSION_COOKIE_NAME,
    TAILSCALE_AUTH_HTML,
    TailscaleAccessManager,
    TailscaleConfigError,
    assert_bind_host_allowed,
    is_tailscale_ipv4,
)
from cutforge.ui_utils import audit_ui_script_scope


class _RecordingFakeServer:
    """In-memory stub server for proving exact bound addresses without needing a physical 100.x NIC."""

    def __init__(self, host: str, port: int, is_tailnet_listener: bool) -> None:
        self.host = host
        self.port = port if port != 0 else 18765
        self.server_address = (self.host, self.port)
        self.is_tailnet_listener = is_tailnet_listener
        self.closed = False
        self.shutdown_called = False
        self._stop_evt = threading.Event()

    def serve_forever(self) -> None:
        self._stop_evt.wait(timeout=30.0)

    def shutdown(self) -> None:
        self.shutdown_called = True
        self._stop_evt.set()

    def server_close(self) -> None:
        self.closed = True
        self._stop_evt.set()


def _http_req(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    cookie: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = None
    headers: dict[str, str] = {}
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, hdrs, exc.read()


def _extract_session_cookie(set_cookie_header: str | None) -> str:
    assert set_cookie_header, "Expected Set-Cookie header"
    first = set_cookie_header.split(";", 1)[0].strip()
    assert first.startswith(f"{SESSION_COOKIE_NAME}="), f"Unexpected Set-Cookie: {set_cookie_header}"
    return first


class TestV210TailscaleAccess(unittest.TestCase):
    """Tests 93-98 for CutForge v2.10.0 Tailscale Access for the Studio."""

    def _make_controller(
        self,
        tmp_root: Path,
        *,
        detect_ip_fn: Any = lambda: None,
        session_enable: bool = False,
    ) -> tuple[CaptureUIController, Path, Path]:
        ws = tmp_root / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        app_data = tmp_root / "app_data"
        app_data.mkdir(parents=True, exist_ok=True)
        ts_cfg = app_data / "tailscale_access.json"
        bank_db = tmp_root / "bank.db"

        # Create a small dummy project inside workspace for realistic Studio endpoints
        proj_dir = ws / "demo_proj"
        proj_dir.mkdir(parents=True, exist_ok=True)
        (proj_dir / "project.json").write_text(
            json.dumps({"title": "Tailscale Demo", "segments": []}) + "\n",
            encoding="utf-8",
        )

        ts_mgr = TailscaleAccessManager(
            workspace_dir=ws,
            config_path=ts_cfg,
            detect_ip_fn=detect_ip_fn,
            session_override_enable=session_enable,
            port=8765,
        )
        ctrl = CaptureUIController(
            workspace_dir=ws,
            bank_db_path=bank_db,
            bank_auto_seed=False,
            tailscale_manager=ts_mgr,
        )
        return ctrl, ws, app_data

    def test_93_default_off_localhost_only_and_never_0000(self) -> None:
        """Default state: Studio binds 127.0.0.1 only; 0.0.0.0 and LAN addresses are forbidden."""
        # Range validation
        self.assertTrue(is_tailscale_ipv4("100.64.0.1"))
        self.assertTrue(is_tailscale_ipv4("100.101.42.9"))
        self.assertTrue(is_tailscale_ipv4("100.127.255.254"))
        self.assertFalse(is_tailscale_ipv4("100.63.255.255"))
        self.assertFalse(is_tailscale_ipv4("100.128.0.0"))
        self.assertFalse(is_tailscale_ipv4("0.0.0.0"))
        self.assertFalse(is_tailscale_ipv4("127.0.0.1"))
        self.assertFalse(is_tailscale_ipv4("192.168.1.10"))

        # Hard bind policy checks — NEVER 0.0.0.0 or LAN
        assert_bind_host_allowed("127.0.0.1", allow_tailnet=False)
        assert_bind_host_allowed("100.88.12.34", allow_tailnet=True)
        for bad_host in ("0.0.0.0", "", "*", "192.168.1.50", "10.0.0.5", "172.16.0.1", "::"):
            with self.assertRaises(TailscaleConfigError, msg=f"Should refuse {bad_host!r}"):
                assert_bind_host_allowed(bad_host, allow_tailnet=True)

        with tempfile.TemporaryDirectory(prefix="cf_t93_") as td:
            ctrl, _, _ = self._make_controller(Path(td), detect_ip_fn=lambda: "100.88.12.34")
            bound: list[tuple[str, int, bool]] = []

            def fake_factory(_c: Any, *, host: str, port: int, is_tailnet_listener: bool) -> _RecordingFakeServer:
                assert_bind_host_allowed(host, allow_tailnet=is_tailnet_listener)
                srv = _RecordingFakeServer(host, port, is_tailnet_listener)
                bound.append((host, srv.port, is_tailnet_listener))
                return srv

            cluster = StudioServerCluster(ctrl, port=8765, server_factory=fake_factory)
            try:
                # OFF by default even when a 100.x IP is present on the host
                self.assertFalse(ctrl.tailscale.is_enabled())
                self.assertIsNone(cluster.tailnet_server)
                self.assertEqual(bound, [("127.0.0.1", 8765, False)])
                st = ctrl.tailscale.get_status()
                self.assertEqual(st["state"], "off")
                self.assertFalse(st["live"])
                self.assertIsNone(st["url"])

                # Direct server creation with 0.0.0.0 must raise TailscaleConfigError
                with self.assertRaises(TailscaleConfigError):
                    create_capture_ui_server(ctrl, host="0.0.0.0", port=0, is_tailnet_listener=True)
            finally:
                cluster.close()

    def test_94_enabled_dual_bind_and_missing_ip_honest_status(self) -> None:
        """Enabled + stubbed 100.x binds 127.0.0.1 + 100.x only; missing IP stays localhost-only honestly."""
        with tempfile.TemporaryDirectory(prefix="cf_t94a_") as td:
            ctrl, _, _ = self._make_controller(Path(td), detect_ip_fn=lambda: "100.99.42.7")
            bound: list[tuple[str, int, bool]] = []

            def fake_factory(_c: Any, *, host: str, port: int, is_tailnet_listener: bool) -> _RecordingFakeServer:
                assert_bind_host_allowed(host, allow_tailnet=is_tailnet_listener)
                srv = _RecordingFakeServer(host, port, is_tailnet_listener)
                bound.append((host, srv.port, is_tailnet_listener))
                return srv

            cluster = StudioServerCluster(ctrl, port=8765, server_factory=fake_factory)
            try:
                res = ctrl.tailscale.set_enabled(True)
                self.assertTrue(res["enabled"])
                self.assertTrue(res["live"])
                self.assertEqual(res["state"], "live")
                self.assertEqual(res["url"], "http://100.99.42.7:8765")
                self.assertIn("one_time_token", res)
                self.assertGreaterEqual(len(res["one_time_token"]), 32)
                self.assertIsNotNone(cluster.tailnet_server)
                self.assertEqual(
                    bound,
                    [("127.0.0.1", 8765, False), ("100.99.42.7", 8765, True)],
                )
                self.assertNotIn("0.0.0.0", [h for h, _, _ in bound])
            finally:
                cluster.close()

        # Enabled + NO tailnet address found -> localhost only + honest message
        with tempfile.TemporaryDirectory(prefix="cf_t94b_") as td:
            ctrl2, _, _ = self._make_controller(Path(td), detect_ip_fn=lambda: None)
            bound2: list[tuple[str, int, bool]] = []

            def fake_factory2(_c: Any, *, host: str, port: int, is_tailnet_listener: bool) -> _RecordingFakeServer:
                srv = _RecordingFakeServer(host, port, is_tailnet_listener)
                bound2.append((host, srv.port, is_tailnet_listener))
                return srv

            cluster2 = StudioServerCluster(ctrl2, port=8765, server_factory=fake_factory2)
            try:
                res2 = ctrl2.tailscale.set_enabled(True)
                self.assertTrue(res2["enabled"])
                self.assertFalse(res2["live"])
                self.assertEqual(res2["state"], "no_tailscale_ip")
                self.assertEqual(res2["message"], NO_TAILSCALE_IP_MESSAGE)
                self.assertIsNone(res2["url"])
                self.assertIsNone(cluster2.tailnet_server)
                self.assertEqual(bound2, [("127.0.0.1", 8765, False)])
            finally:
                cluster2.close()

    def test_95_tailnet_token_gate_vs_localhost_and_session_log(self) -> None:
        """Tailnet listener enforces token session (401 -> 200); localhost never needs a token; log records IP only."""
        with tempfile.TemporaryDirectory(prefix="cf_t95_") as td:
            tmp = Path(td)
            ctrl, ws, app_data = self._make_controller(tmp, detect_ip_fn=lambda: "100.77.88.99")

            # Also store a provider key in isolated env path to verify remote API keys stay masked
            keys_file = app_data / "provider_keys.json"
            import os

            saved_env = {
                k: os.environ.get(k)
                for k in ("CUTFORGE_PROVIDER_KEYS_PATH", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_ACCESS_TOKEN")
            }
            os.environ["CUTFORGE_PROVIDER_KEYS_PATH"] = str(keys_file)
            for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_ACCESS_TOKEN"):
                os.environ.pop(k, None)
            try:
                set_provider_key("gemini", "AIzaSyTailscaleMaskCheck9876543210")

                en = ctrl.tailscale.set_enabled(True)
                token = en["one_time_token"]

                local_srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0, is_tailnet_listener=False)
                tailnet_srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0, is_tailnet_listener=True)
                t_loc = threading.Thread(target=local_srv.serve_forever, daemon=True)
                t_ts = threading.Thread(target=tailnet_srv.serve_forever, daemon=True)
                t_loc.start()
                t_ts.start()
                loc_url = f"http://127.0.0.1:{local_srv.server_address[1]}"
                ts_url = f"http://127.0.0.1:{tailnet_srv.server_address[1]}"

                try:
                    # 1. Localhost never needs a token
                    code, _, _ = _http_req(loc_url, "/api/state")
                    self.assertEqual(code, 200)
                    code, _, _ = _http_req(loc_url, "/api/projects")
                    self.assertEqual(code, 200)

                    # 2. Tailnet API without session -> 401
                    for api_path in ("/api/state", "/api/projects", "/api/bank", "/api/settings/keys"):
                        code, _, body = _http_req(ts_url, api_path)
                        self.assertEqual(code, 401, f"Expected 401 on tailnet {api_path}, got {code}")
                        self.assertIn("token", body.decode("utf-8").lower())

                    # 3. Tailnet GET / without session -> token-entry HTML (NOT Studio)
                    code, _, root_body = _http_req(ts_url, "/")
                    self.assertEqual(code, 200)
                    root_txt = root_body.decode("utf-8")
                    self.assertIn('id="tsAuthForm"', root_txt)
                    self.assertNotIn('id="settingsView"', root_txt)

                    # 4. Wrong token -> 401
                    code, _, _ = _http_req(ts_url, "/api/tailscale/auth", method="POST", json_body={"token": "wrong-token"})
                    self.assertEqual(code, 401)

                    # 5. Valid token -> 200 + HttpOnly SameSite=Lax cookie
                    code, hdrs, _ = _http_req(ts_url, "/api/tailscale/auth", method="POST", json_body={"token": token})
                    self.assertEqual(code, 200)
                    set_cookie = hdrs.get("set-cookie", "")
                    self.assertIn("httponly", set_cookie.lower())
                    self.assertIn("samesite=lax", set_cookie.lower())
                    cookie = _extract_session_cookie(set_cookie)

                    # 6. Authenticated tailnet session gets full Studio (and API keys remain masked)
                    code, _, _ = _http_req(ts_url, "/api/state", cookie=cookie)
                    self.assertEqual(code, 200)
                    code, _, _ = _http_req(ts_url, "/api/projects", cookie=cookie)
                    self.assertEqual(code, 200)
                    code, _, _ = _http_req(ts_url, "/api/bank", cookie=cookie)
                    self.assertEqual(code, 200)
                    code, _, root_auth = _http_req(ts_url, "/", cookie=cookie)
                    self.assertEqual(code, 200)
                    self.assertIn('id="settingsView"', root_auth.decode("utf-8"))

                    code, _, keys_raw = _http_req(ts_url, "/api/settings/keys", cookie=cookie)
                    self.assertEqual(code, 200)
                    self.assertNotIn("AIzaSyTailscaleMaskCheck9876543210", keys_raw.decode("utf-8"))
                    self.assertIn("3210", keys_raw.decode("utf-8"))

                    # 7. App log records REMOTE_SESSION_START with source_ip and NEVER token
                    ops_log = ws / OPS_LOG_FILENAME
                    self.assertTrue(ops_log.is_file())
                    log_txt = ops_log.read_text(encoding="utf-8")
                    self.assertIn("REMOTE_SESSION_START", log_txt)
                    self.assertIn("source_ip=127.0.0.1", log_txt)
                    self.assertNotIn(token, log_txt)
                finally:
                    local_srv.shutdown()
                    local_srv.server_close()
                    tailnet_srv.shutdown()
                    tailnet_srv.server_close()
            finally:
                for k, v in saved_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_96_token_at_rest_hashed_and_canary_scan(self) -> None:
        """Token is stored hashed only, shown once, and zero-hit across config, logs, projects, and exports."""
        with tempfile.TemporaryDirectory(prefix="cf_t96_") as td:
            tmp = Path(td)
            ctrl, ws, app_data = self._make_controller(tmp, detect_ip_fn=lambda: "100.100.1.2")

            en = ctrl.tailscale.set_enabled(True)
            canary_token = en["one_time_token"]
            self.assertGreaterEqual(len(canary_token), 32)

            # Subsequent status calls NEVER expose the token again
            st = ctrl.tailscale.get_status()
            self.assertNotIn("one_time_token", st)
            self.assertNotIn(canary_token, json.dumps(st))

            # Config at rest has salt + PBKDF2 hash, NEVER plaintext token
            cfg_file = app_data / "tailscale_access.json"
            self.assertTrue(cfg_file.is_file())
            cfg_raw = cfg_file.read_text(encoding="utf-8")
            cfg_obj = json.loads(cfg_raw)
            self.assertTrue(cfg_obj.get("token_salt"))
            self.assertTrue(cfg_obj.get("token_hash"))
            self.assertEqual(len(cfg_obj["token_hash"]), 64)
            self.assertNotIn(canary_token, cfg_raw)

            # Exercise remote auth, ops log, and bank export ZIP
            sid = ctrl.tailscale.authenticate_remote(canary_token, source_ip="100.64.10.20")
            self.assertIsNotNone(sid)
            seed_json = Path(__file__).resolve().parent.parent / "bank" / "bank.example.json"
            seed_registry_safe(tmp / "bank.db", seed_json)
            backup_zip = tmp / "bank_backup.zip"
            export_bank_backup(backup_zip, db_path=tmp / "bank.db")

            # Canary scan every single file produced anywhere under tmp (config, logs, projects, bank, ZIP)
            scanned_count = 0
            for fp in tmp.rglob("*"):
                if not fp.is_file():
                    continue
                scanned_count += 1
                raw = fp.read_bytes()
                self.assertNotIn(canary_token.encode("utf-8"), raw, f"Canary token leaked in {fp}")
                if fp.suffix.lower() == ".zip":
                    with zipfile.ZipFile(fp, "r") as zf:
                        for name in zf.namelist():
                            self.assertNotIn(
                                canary_token.encode("utf-8"),
                                zf.read(name),
                                f"Canary token leaked inside ZIP entry {fp}:{name}",
                            )
            self.assertGreaterEqual(scanned_count, 4)

    def test_97_regenerate_invalidates_sessions_and_revoke_closes_tailnet(self) -> None:
        """Regenerate kills existing remote sessions; Revoke disables access, clears token, and closes tailnet listener."""
        with tempfile.TemporaryDirectory(prefix="cf_t97_") as td:
            tmp = Path(td)
            ctrl, _, _ = self._make_controller(tmp, detect_ip_fn=lambda: "100.88.1.9")

            created_tailnet_servers: list[_RecordingFakeServer] = []

            def fake_factory(_c: Any, *, host: str, port: int, is_tailnet_listener: bool) -> _RecordingFakeServer:
                srv = _RecordingFakeServer(host, port, is_tailnet_listener)
                if is_tailnet_listener:
                    created_tailnet_servers.append(srv)
                return srv

            cluster = StudioServerCluster(ctrl, port=8765, server_factory=fake_factory)
            # Also spin up real HTTP localhost + tailnet servers sharing the same controller for live session checks
            loc_http = create_capture_ui_server(ctrl, host="127.0.0.1", port=0, is_tailnet_listener=False)
            ts_http = create_capture_ui_server(ctrl, host="127.0.0.1", port=0, is_tailnet_listener=True)
            threading.Thread(target=loc_http.serve_forever, daemon=True).start()
            threading.Thread(target=ts_http.serve_forever, daemon=True).start()
            loc_url = f"http://127.0.0.1:{loc_http.server_address[1]}"
            ts_url = f"http://127.0.0.1:{ts_http.server_address[1]}"

            try:
                # Enable via localhost API -> starts tailnet listener in cluster & returns token1
                code, _, raw = _http_req(loc_url, "/api/settings/tailscale/toggle", method="POST", json_body={"enabled": True})
                self.assertEqual(code, 200)
                d1 = json.loads(raw.decode("utf-8"))
                tok1 = d1["one_time_token"]
                self.assertIsNotNone(cluster.tailnet_server)
                self.assertEqual(len(created_tailnet_servers), 1)

                # Remote client authenticates with token1
                code, hdrs, _ = _http_req(ts_url, "/api/tailscale/auth", method="POST", json_body={"token": tok1})
                self.assertEqual(code, 200)
                cookie1 = _extract_session_cookie(hdrs.get("set-cookie"))
                code, _, _ = _http_req(ts_url, "/api/state", cookie=cookie1)
                self.assertEqual(code, 200)

                # Localhost regenerates token -> invalidates cookie1 AND rejects tok1
                code, _, raw2 = _http_req(loc_url, "/api/settings/tailscale/regenerate", method="POST", json_body={})
                self.assertEqual(code, 200)
                d2 = json.loads(raw2.decode("utf-8"))
                tok2 = d2["one_time_token"]
                self.assertNotEqual(tok1, tok2)
                self.assertEqual(d2["invalidated_sessions"], 1)

                # Old session cookie is dead immediately
                code, _, _ = _http_req(ts_url, "/api/state", cookie=cookie1)
                self.assertEqual(code, 401)
                # Old token1 is rejected
                code, _, _ = _http_req(ts_url, "/api/tailscale/auth", method="POST", json_body={"token": tok1})
                self.assertEqual(code, 401)
                # New token2 works
                code, hdrs2, _ = _http_req(ts_url, "/api/tailscale/auth", method="POST", json_body={"token": tok2})
                self.assertEqual(code, 200)
                cookie2 = _extract_session_cookie(hdrs2.get("set-cookie"))
                code, _, _ = _http_req(ts_url, "/api/state", cookie=cookie2)
                self.assertEqual(code, 200)

                # Localhost revokes -> closes tailnet listener, clears token, kills cookie2
                code, _, raw3 = _http_req(loc_url, "/api/settings/tailscale/revoke", method="POST", json_body={})
                self.assertEqual(code, 200)
                d3 = json.loads(raw3.decode("utf-8"))
                self.assertFalse(d3["enabled"])
                self.assertFalse(d3["has_token"])
                self.assertFalse(d3["live"])
                self.assertIsNone(cluster.tailnet_server)
                self.assertTrue(created_tailnet_servers[0].shutdown_called)
                self.assertTrue(created_tailnet_servers[0].closed)

                # Cookie2 and token2 are now rejected
                code, _, _ = _http_req(ts_url, "/api/state", cookie=cookie2)
                self.assertEqual(code, 401)
                code, _, _ = _http_req(ts_url, "/api/tailscale/auth", method="POST", json_body={"token": tok2})
                self.assertEqual(code, 401)
            finally:
                loc_http.shutdown()
                loc_http.server_close()
                ts_http.shutdown()
                ts_http.server_close()
                cluster.close()

    def test_98_remote_session_refused_tailscale_settings_and_cli_parity(self) -> None:
        """Remote sessions get 403 on all /api/settings/tailscale* routes; UI scope audit & CLI --tailscale pass."""
        with tempfile.TemporaryDirectory(prefix="cf_t98_") as td:
            ctrl, _, _ = self._make_controller(Path(td), detect_ip_fn=lambda: "100.70.10.5")
            tok = ctrl.tailscale.set_enabled(True)["one_time_token"]

            loc_srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0, is_tailnet_listener=False)
            ts_srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0, is_tailnet_listener=True)
            threading.Thread(target=loc_srv.serve_forever, daemon=True).start()
            threading.Thread(target=ts_srv.serve_forever, daemon=True).start()
            loc_url = f"http://127.0.0.1:{loc_srv.server_address[1]}"
            ts_url = f"http://127.0.0.1:{ts_srv.server_address[1]}"

            try:
                # Authenticate remote session
                code, hdrs, _ = _http_req(ts_url, "/api/tailscale/auth", method="POST", json_body={"token": tok})
                self.assertEqual(code, 200)
                cookie = _extract_session_cookie(hdrs.get("set-cookie"))

                # Remote session CANNOT view or change remote-access settings -> 403
                code, _, _ = _http_req(ts_url, "/api/settings/tailscale", cookie=cookie)
                self.assertEqual(code, 403)
                for ep, body in (
                    ("/api/settings/tailscale/toggle", {"enabled": False}),
                    ("/api/settings/tailscale/regenerate", {}),
                    ("/api/settings/tailscale/revoke", {}),
                ):
                    code, _, _ = _http_req(ts_url, ep, method="POST", json_body=body, cookie=cookie)
                    self.assertEqual(code, 403, f"Remote session should get 403 on {ep}, got {code}")

                # Localhost CAN view remote-access settings -> 200
                code, _, loc_raw = _http_req(loc_url, "/api/settings/tailscale")
                self.assertEqual(code, 200)
                loc_data = json.loads(loc_raw.decode("utf-8"))
                self.assertTrue(loc_data["enabled"])
                self.assertNotIn("one_time_token", loc_data)
            finally:
                loc_srv.shutdown()
                loc_srv.server_close()
                ts_srv.shutdown()
                ts_srv.server_close()

        # UI scope audit must remain spotless
        audit = audit_ui_script_scope(CAPTURE_HTML)
        self.assertTrue(audit["ok"], f"UI scope audit failed: {audit}")
        self.assertIn('id="tailscaleSettingsCard"', CAPTURE_HTML)
        self.assertIn('id="tsEnableCheck"', CAPTURE_HTML)

        # CLI parity: `cutforge ui --help` and `cutforge capture --help` expose --tailscale
        for subcmd in ("ui", "capture"):
            proc = subprocess.run(
                [sys.executable, "-m", "cutforge", subcmd, "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("--tailscale", proc.stdout, f"--tailscale missing from `cutforge {subcmd} --help`")


if __name__ == "__main__":
    unittest.main()
