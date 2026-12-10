"""Opt-in Tailscale network access & per-install hashed remote-access token (CutForge v2.10.0).

Security guarantees:
- OFF by default; localhost (127.0.0.1) behavior is unchanged in every respect.
- NEVER binds 0.0.0.0 or any LAN/public interface — strictly 127.0.0.1 + detected
  Tailscale IPv4 address in 100.64.0.0/10 (RFC 6598 CGNAT range).
- Per-install remote-access token (>= 32 cryptographically random chars), shown ONCE
  on localhost when generated/regenerated, stored ONLY as salted PBKDF2-HMAC-SHA256
  hash in the local app-data directory (`0o600` on POSIX) — NEVER in plaintext config,
  project files, bank DB, build reports, logs, or exports.
- Tailnet listener requires valid session cookie (or token header) for every API call
  (HTTP 401 without valid session); localhost never requires a token.
- Remote sessions CANNOT read or modify Tailscale remote-access settings (HTTP 403).
- Every remote session start logs timestamp + source tailnet IP (NEVER token material).
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import stat
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .project_ops import append_ops_log
from .youtube_upload import get_local_app_data_dir


TAILSCALE_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
SESSION_COOKIE_NAME = "cutforge_ts_session"
PBKDF2_ITERATIONS = 120_000
NO_TAILSCALE_IP_MESSAGE = (
    "Tailscale access is on, but no Tailscale address was found on this machine — is Tailscale running?"
)

_IPV4_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")


class TailscaleConfigError(RuntimeError):
    """Raised when Tailscale configuration or bind invariants are violated."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_tailscale_ipv4(addr: str | None) -> bool:
    """Return True iff `addr` is a valid IPv4 address strictly inside 100.64.0.0/10."""
    if not addr or not isinstance(addr, str):
        return False
    clean = addr.strip()
    if not clean or clean in ("0.0.0.0", "127.0.0.1", "localhost", "::"):
        return False
    try:
        ip = ipaddress.IPv4Address(clean)
    except ValueError:
        return False
    return ip in TAILSCALE_CGNAT_NET


def assert_bind_host_allowed(host: str, *, allow_tailnet: bool = True) -> None:
    """Hard bind-address invariant: ONLY 127.0.0.1 or a valid 100.64.0.0/10 IPv4 may ever bind."""
    clean = (host or "").strip()
    if clean == "127.0.0.1":
        return
    if allow_tailnet and is_tailscale_ipv4(clean):
        return
    raise TailscaleConfigError(
        f"Refusing to bind forbidden address {host!r}. CutForge Studio only ever binds "
        "127.0.0.1 and (when enabled) the host's Tailscale 100.64.0.0/10 address — never 0.0.0.0 or LAN."
    )


def _extract_first_tailnet_ipv4(text: str) -> str | None:
    for m in _IPV4_RE.finditer(text or ""):
        cand = m.group(1)
        if is_tailscale_ipv4(cand):
            return cand
    return None


def detect_tailscale_ipv4() -> str | None:
    """Detect this host's active Tailscale IPv4 address (100.64.0.0/10), or None if absent."""
    # 1. Try `tailscale ip -4` CLI when available
    ts_bins = ["tailscale"]
    if sys.platform == "win32":
        for prog in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
            if prog:
                cand = Path(prog) / "Tailscale" / "tailscale.exe"
                if cand.is_file():
                    ts_bins.append(str(cand))
    for bin_path in ts_bins:
        try:
            proc = subprocess.run(
                [bin_path, "ip", "-4"],
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
            if proc.returncode == 0:
                ip = _extract_first_tailnet_ipv4(proc.stdout)
                if ip:
                    return ip
        except (OSError, subprocess.SubprocessError):
            pass

    # 2. Parse OS network interface addresses (stdlib subprocess, zero external packages)
    iface_cmds: list[list[str]] = (
        [["ipconfig"]]
        if sys.platform == "win32"
        else [["ip", "-4", "addr", "show"], ["ifconfig"]]
    )
    for cmd in iface_cmds:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0, check=False)
            if proc.returncode == 0:
                ip = _extract_first_tailnet_ipv4(proc.stdout)
                if ip:
                    return ip
        except (OSError, subprocess.SubprocessError):
            pass

    # 3. Last-resort stdlib hostname lookup
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            cand = str(info[4][0])
            if is_tailscale_ipv4(cand):
                return cand
    except OSError:
        pass

    return None


def get_tailscale_config_path() -> Path:
    """Return path to the local-only Tailscale access config (strictly outside projects & repo)."""
    override = os.environ.get("CUTFORGE_TAILSCALE_CONFIG_PATH")
    if override and override.strip():
        return Path(override).expanduser().resolve()
    return (get_local_app_data_dir() / "tailscale_access.json").resolve()


def _hash_token(token: str, salt_hex: str) -> str:
    salt_bytes = bytes.fromhex(salt_hex)
    dk = hashlib.pbkdf2_hmac("sha256", token.encode("utf-8"), salt_bytes, PBKDF2_ITERATIONS)
    return dk.hex()


def generate_remote_token() -> str:
    """Generate a cryptographically random remote-access token (>= 32 characters)."""
    return secrets.token_urlsafe(32)  # 43 URL-safe chars


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    os.replace(tmp, path)
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def parse_cookie_header(raw_cookie: str | None) -> dict[str, str]:
    cookies: dict[str, str] = {}
    if not raw_cookie:
        return cookies
    for part in raw_cookie.split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        if k:
            cookies[k] = v.strip()
    return cookies


class TailscaleAccessManager:
    """Manages opt-in Tailscale setting, hashed token, remote sessions, and live listener state."""

    def __init__(
        self,
        *,
        workspace_dir: Path,
        config_path: Path | None = None,
        detect_ip_fn: Callable[[], str | None] = detect_tailscale_ipv4,
        session_override_enable: bool = False,
        port: int = 8765,
    ) -> None:
        self._lock = threading.RLock()
        self.workspace_dir = workspace_dir.resolve()
        self._config_path_override = config_path.resolve() if config_path is not None else None
        self._detect_ip = detect_ip_fn
        self._session_override_enable = bool(session_override_enable)
        self.port = int(port)

        # In-memory remote sessions: session_id -> {source_ip, created_at, generation}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._token_generation: int = 1
        # Live runtime state updated by StudioServerCluster
        self.tailnet_bound_ip: str | None = None
        self.tailnet_bound_port: int | None = None
        self.tailnet_bind_error: str | None = None
        self._on_state_change: Callable[[], None] | None = None

        # If CLI `--tailscale` was explicitly passed, ensure a token exists for this session
        # without silently mutating persisted `enabled` unless user toggles it in Settings.
        if self._session_override_enable:
            data = self._load_config()
            if not data.get("token_hash"):
                self._bootstrap_session_token()

    @property
    def config_path(self) -> Path:
        if self._config_path_override is not None:
            return self._config_path_override
        return get_tailscale_config_path()

    def set_on_state_change(self, callback: Callable[[], None] | None) -> None:
        with self._lock:
            self._on_state_change = callback

    def _notify_state_change(self) -> None:
        cb = self._on_state_change
        if cb is not None:
            cb()

    def _load_config(self) -> dict[str, Any]:
        p = self.config_path
        if not p.is_file():
            return {
                "version": 1,
                "enabled": False,
                "token_salt": None,
                "token_hash": None,
                "token_created_at": None,
                "updated_at": None,
            }
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {
                    "version": 1,
                    "enabled": bool(raw.get("enabled", False)),
                    "token_salt": raw.get("token_salt"),
                    "token_hash": raw.get("token_hash"),
                    "token_created_at": raw.get("token_created_at"),
                    "updated_at": raw.get("updated_at"),
                }
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "version": 1,
            "enabled": False,
            "token_salt": None,
            "token_hash": None,
            "token_created_at": None,
            "updated_at": None,
        }

    def _save_config(self, cfg: dict[str, Any]) -> None:
        # Never persist any plaintext token field
        safe = {
            "version": 1,
            "enabled": bool(cfg.get("enabled", False)),
            "token_salt": cfg.get("token_salt"),
            "token_hash": cfg.get("token_hash"),
            "token_created_at": cfg.get("token_created_at"),
            "updated_at": _utc_now_iso(),
        }
        _write_private_json(self.config_path, safe)

    def _bootstrap_session_token(self) -> str:
        """Create and persist a hashed token when --tailscale is passed before first UI enable."""
        token = generate_remote_token()
        salt = secrets.token_hex(16)
        cfg = self._load_config()
        cfg["token_salt"] = salt
        cfg["token_hash"] = _hash_token(token, salt)
        cfg["token_created_at"] = _utc_now_iso()
        self._save_config(cfg)
        self._last_cli_bootstrap_token: str | None = token
        return token

    def consume_cli_bootstrap_token(self) -> str | None:
        """Return the newly generated CLI bootstrap token once (for printing to local stdout only)."""
        tok = getattr(self, "_last_cli_bootstrap_token", None)
        self._last_cli_bootstrap_token = None
        return tok

    def is_enabled(self) -> bool:
        with self._lock:
            if self._session_override_enable:
                return True
            return bool(self._load_config().get("enabled", False))

    def detect_tailnet_ip(self) -> str | None:
        ip = self._detect_ip()
        return ip if is_tailscale_ipv4(ip) else None

    def get_status(self) -> dict[str, Any]:
        """Return safe local status (NEVER returns any plaintext token)."""
        with self._lock:
            cfg = self._load_config()
            enabled = bool(cfg.get("enabled", False)) or self._session_override_enable
            has_token = bool(cfg.get("token_hash") and cfg.get("token_salt"))
            detected_ip = self.detect_tailnet_ip()
            live = bool(enabled and self.tailnet_bound_ip and is_tailscale_ipv4(self.tailnet_bound_ip))
            eff_port = self.tailnet_bound_port or self.port
            url = f"http://{self.tailnet_bound_ip}:{eff_port}" if live else None

            if not enabled:
                state = "off"
                message = "Tailscale access is off. CutForge Studio is listening on localhost (127.0.0.1) only."
            elif live:
                state = "live"
                message = f"Tailscale access is live at {url} (token required for remote clients)."
            elif not detected_ip:
                state = "no_tailscale_ip"
                message = NO_TAILSCALE_IP_MESSAGE
            elif self.tailnet_bind_error:
                state = "bind_error"
                message = f"Tailscale address {detected_ip} detected, but binding failed: {self.tailnet_bind_error}"
            else:
                state = "pending"
                message = f"Tailscale address {detected_ip} detected; starting listener on port {eff_port}."

            return {
                "enabled": enabled,
                "persisted_enabled": bool(cfg.get("enabled", False)),
                "session_flag": self._session_override_enable,
                "state": state,
                "live": live,
                "has_token": has_token,
                "token_created_at": cfg.get("token_created_at"),
                "detected_tailnet_ip": detected_ip,
                "tailnet_ip": self.tailnet_bound_ip,
                "port": eff_port,
                "url": url,
                "active_remote_sessions": len(self._sessions),
                "message": message,
                "config_path": str(self.config_path),
            }

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable persisted Tailscale access. Generates token ONCE on first enable."""
        with self._lock:
            cfg = self._load_config()
            new_token: str | None = None
            cfg["enabled"] = bool(enabled)
            if not enabled:
                self._session_override_enable = False
                self._sessions.clear()
            else:
                if not cfg.get("token_hash") or not cfg.get("token_salt"):
                    new_token = generate_remote_token()
                    salt = secrets.token_hex(16)
                    cfg["token_salt"] = salt
                    cfg["token_hash"] = _hash_token(new_token, salt)
                    cfg["token_created_at"] = _utc_now_iso()
            self._save_config(cfg)
            append_ops_log(
                self.workspace_dir,
                action="TAILSCALE_ENABLED" if enabled else "TAILSCALE_DISABLED",
                project_name="studio",
                path=self.config_path,
                detail="token_generated=true" if new_token else "token_generated=false",
            )
        self._notify_state_change()
        status = self.get_status()
        if new_token is not None:
            status["one_time_token"] = new_token
        return status

    def regenerate_token(self) -> dict[str, Any]:
        """Replace the hashed remote token and immediately invalidate all existing remote sessions."""
        with self._lock:
            cfg = self._load_config()
            new_token = generate_remote_token()
            salt = secrets.token_hex(16)
            cfg["token_salt"] = salt
            cfg["token_hash"] = _hash_token(new_token, salt)
            cfg["token_created_at"] = _utc_now_iso()
            self._save_config(cfg)
            killed = len(self._sessions)
            self._sessions.clear()
            self._token_generation += 1
            append_ops_log(
                self.workspace_dir,
                action="TAILSCALE_TOKEN_REGENERATED",
                project_name="studio",
                path=self.config_path,
                detail=f"invalidated_sessions={killed}",
            )
        status = self.get_status()
        status["one_time_token"] = new_token
        status["invalidated_sessions"] = killed
        return status

    def revoke(self) -> dict[str, Any]:
        """Turn remote access OFF, clear token hash, kill all sessions, and close tailnet listener."""
        with self._lock:
            self._session_override_enable = False
            killed = len(self._sessions)
            self._sessions.clear()
            self._token_generation += 1
            self._save_config(
                {
                    "version": 1,
                    "enabled": False,
                    "token_salt": None,
                    "token_hash": None,
                    "token_created_at": None,
                }
            )
            append_ops_log(
                self.workspace_dir,
                action="TAILSCALE_REVOKED",
                project_name="studio",
                path=self.config_path,
                detail=f"invalidated_sessions={killed}",
            )
        self._notify_state_change()
        return self.get_status()

    def verify_token(self, candidate: str | None) -> bool:
        if not candidate or not isinstance(candidate, str):
            return False
        clean = candidate.strip()
        if not clean:
            return False
        with self._lock:
            cfg = self._load_config()
            salt = cfg.get("token_salt")
            stored_hash = cfg.get("token_hash")
            if not salt or not stored_hash:
                return False
            cand_hash = _hash_token(clean, str(salt))
            return hmac.compare_digest(cand_hash, str(stored_hash))

    def authenticate_remote(self, candidate_token: str | None, *, source_ip: str) -> str | None:
        """Verify token and issue a new remote session ID; log session start (never token)."""
        if not self.verify_token(candidate_token):
            return None
        with self._lock:
            sid = secrets.token_urlsafe(32)
            self._sessions[sid] = {
                "source_ip": source_ip,
                "created_at": _utc_now_iso(),
                "generation": self._token_generation,
            }
            append_ops_log(
                self.workspace_dir,
                action="REMOTE_SESSION_START",
                project_name="studio",
                path=f"tailscale://{self.tailnet_bound_ip or 'tailnet'}:{self.tailnet_bound_port or self.port}",
                detail=f"source_ip={source_ip}",
            )
            return sid

    def is_valid_session(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        with self._lock:
            rec = self._sessions.get(session_id)
            if rec is None:
                return False
            return rec.get("generation") == self._token_generation


TAILSCALE_AUTH_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CutForge Studio — Tailscale Access</title>
<style>
  body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:#0e1218; color:#e9eef5; display:flex; align-items:center; justify-content:center; min-height:100vh; padding:20px; }
  .card { width:100%; max-width:440px; background:#161c26; border:1px solid #2b3648; border-radius:12px; padding:24px; box-shadow:0 16px 40px rgba(0,0,0,0.45); }
  h1 { margin:0 0 8px; font-size:20px; }
  p { margin:0 0 16px; color:#95a3b8; font-size:13px; line-height:1.45; }
  label { display:block; font-size:12px; color:#95a3b8; margin-bottom:6px; }
  input { width:100%; box-sizing:border-box; padding:10px 12px; border-radius:7px; border:1px solid #2b3648; background:#0e1218; color:#e9eef5; font-size:14px; font-family:monospace; }
  button { margin-top:14px; width:100%; padding:10px 14px; border-radius:7px; border:0; background:#37e0c8; color:#081217; font-weight:700; font-size:14px; cursor:pointer; }
  .err { margin-top:12px; padding:10px 12px; border-radius:7px; background:rgba(255,90,95,0.14); border:1px solid #ff5a5f; color:#ffb3b5; font-size:13px; display:none; }
</style>
</head>
<body>
  <div class="card">
    <h1>CutForge Studio &mdash; Remote Access</h1>
    <p>You are connecting over Tailscale. Enter the remote-access token provided by the workstation owner to unlock the Studio.</p>
    <form id="tsAuthForm">
      <label for="tsTokenInput">Remote-Access Token</label>
      <input id="tsTokenInput" type="password" autocomplete="off" placeholder="Paste remote-access token..." required>
      <button type="submit">Unlock CutForge Studio</button>
    </form>
    <div id="tsAuthErr" class="err"></div>
  </div>
<script>
document.getElementById("tsAuthForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const errEl = document.getElementById("tsAuthErr");
  errEl.style.display = "none";
  const token = document.getElementById("tsTokenInput").value.trim();
  try {
    const resp = await fetch("/api/tailscale/auth", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
    });
    const data = await resp.json().catch(() => ({ error: "Authentication failed" }));
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    window.location.reload();
  } catch (err) {
    errEl.textContent = err.message;
    errEl.style.display = "block";
  }
});
</script>
</body>
</html>
"""
