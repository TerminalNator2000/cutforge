"""YouTube Data API v3 OAuth, local-only token storage, and resumable upload with guardrails (v2.5).

Design guarantees:
- Pure Python stdlib (`urllib`, `json`, `threading`) — zero external SDK dependencies.
- OAuth credentials & tokens live ONLY in the OS local app-data area (NEVER in project
  folders, NEVER in the repo, NEVER in build reports or upload logs).
- Visibility ALWAYS defaults to "unlisted" on every upload (never remembered from prior uploads).
- Explicit confirmation gate required before any upload fires (direct unconfirmed call raises).
- Real resumable upload session with byte-accurate progress, live cancel abort, and plain-language
  error states (quota exceeded, auth expired -> reconnect, network loss).
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .preview_export import discover_project_outputs

DEFAULT_YOUTUBE_VISIBILITY = "unlisted"
VALID_YOUTUBE_VISIBILITIES: tuple[str, ...] = ("unlisted", "private", "public")

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
YOUTUBE_UPLOAD_BASE = "https://www.googleapis.com/upload/youtube/v3"
YOUTUBE_SCOPES = (
    "https://www.googleapis.com/auth/youtube.upload "
    "https://www.googleapis.com/auth/youtube.force-ssl"
)
UPLOAD_CHUNK_BYTES = 2 * 1024 * 1024  # 2 MiB (multiple of 256 KiB per Google resumable spec)


class YouTubeError(RuntimeError):
    """Base error for YouTube integration."""


class YouTubeNotConnectedError(YouTubeError):
    """Raised when an upload/API operation is attempted with no connected YouTube channel."""


class YouTubeConfirmationError(YouTubeError):
    """Raised when attempting to execute an upload without explicit confirmation."""


class YouTubeAuthExpiredError(YouTubeError):
    """Raised when the OAuth token has expired or been revoked and the user must reconnect."""


class YouTubeQuotaError(YouTubeError):
    """Raised when the YouTube Data API v3 returns a quota/limit exceeded error."""


class YouTubeNetworkError(YouTubeError):
    """Raised on network failure during upload."""


class YouTubeUploadCancelledError(YouTubeError):
    """Raised when the user cancels an active resumable upload session."""


def get_local_app_data_dir() -> Path:
    """Return the OS-local CutForge app data directory (NEVER inside a project folder or repo)."""
    override = os.environ.get("CUTFORGE_APP_DATA_DIR")
    if override and override.strip():
        return Path(override).expanduser().resolve()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return (Path(base) / "CutForge").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "CutForge").resolve()
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return (Path(xdg) / "cutforge").resolve()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


class YouTubeTokenStore:
    """Local-only storage for user OAuth client config, access/refresh tokens, and sanitized upload log."""

    def __init__(self, app_data_dir: Path | None = None) -> None:
        self.app_data_dir = (app_data_dir or get_local_app_data_dir()).resolve()
        self.cred_dir = self.app_data_dir / "credentials"
        self.client_path = self.cred_dir / "youtube_oauth_client.json"
        self.token_path = self.cred_dir / "youtube_token.json"
        self.upload_log_path = self.app_data_dir / "youtube_uploads.log.jsonl"

    # --- User-configured OAuth Client (never hardcoded) ---

    def save_oauth_client(self, client_id: str, client_secret: str) -> dict[str, Any]:
        cid = (client_id or "").strip()
        csec = (client_secret or "").strip()
        if not cid or not csec:
            raise YouTubeError("Both Google Cloud OAuth Client ID and Client Secret are required.")
        _write_private_json(
            self.client_path,
            {"client_id": cid, "client_secret": csec, "updated_at_utc": _utc_now_iso()},
        )
        return {"configured": True, "client_id_hint": f"...{cid[-8:]}" if len(cid) > 10 else "configured"}

    def load_oauth_client(self) -> dict[str, str] | None:
        if not self.client_path.is_file():
            return None
        try:
            data = json.loads(self.client_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("client_id") and data.get("client_secret"):
                return {"client_id": str(data["client_id"]), "client_secret": str(data["client_secret"])}
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def has_oauth_client(self) -> bool:
        return self.load_oauth_client() is not None

    # --- OAuth Token ---

    def save_token(self, token_data: dict[str, Any]) -> None:
        _write_private_json(self.token_path, token_data)

    def load_token(self) -> dict[str, Any] | None:
        if not self.token_path.is_file():
            return None
        try:
            data = json.loads(self.token_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("access_token"):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def clear_token(self) -> None:
        self.token_path.unlink(missing_ok=True)

    def secret_values(self) -> list[str]:
        """Return sensitive credential strings for redaction checks."""
        vals: list[str] = []
        tok = self.load_token()
        if tok:
            for k in ("access_token", "refresh_token"):
                v = tok.get(k)
                if isinstance(v, str) and len(v) >= 4:
                    vals.append(v)
        cli = self.load_oauth_client()
        if cli and len(cli.get("client_secret", "")) >= 4:
            vals.append(cli["client_secret"])
        return vals

    def redact(self, text: str) -> str:
        out = text
        for s in sorted(set(self.secret_values()), key=len, reverse=True):
            out = out.replace(s, "[REDACTED]")
        return out

    def append_upload_log(self, *, title: str, video_id: str, visibility: str, channel_title: str) -> None:
        """Record the fact of a completed upload locally — NEVER logs any token or secret."""
        self.upload_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "uploaded_at_utc": _utc_now_iso(),
            "title": title,
            "video_id": video_id,
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "visibility": visibility,
            "channel": channel_title,
        }
        with self.upload_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def _classify_http_error(code: int, body: str, *, redact_fn: Callable[[str], str] = lambda s: s) -> YouTubeError:
    low = body.lower()
    if code == 401 or "invalid_grant" in low or "unauthorized" in low or "autherror" in low:
        return YouTubeAuthExpiredError(
            "YouTube authentication expired or was revoked. Click 'Reconnect YouTube' to sign in again."
        )
    if code == 403 and ("quotaexceeded" in low or "uploadlimitexceeded" in low or "dailylimitexceeded" in low):
        return YouTubeQuotaError(
            "YouTube API daily quota exceeded. Wait for your Google Cloud project's quota to reset and try again."
        )
    safe_excerpt = redact_fn(body.strip()[:300])
    return YouTubeError(f"YouTube API request failed (HTTP {code}): {safe_excerpt}")


class YouTubeAPIClient:
    """Stdlib HTTP client for Google OAuth + YouTube Data API v3 (mockable in tests)."""

    def __init__(self, *, timeout: float = 60.0) -> None:
        self.timeout = timeout

    def exchange_auth_code(
        self,
        *,
        code: str,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
    ) -> dict[str, Any]:
        form = urllib.parse.urlencode(
            {
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            GOOGLE_TOKEN_URL,
            data=form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise _classify_http_error(exc.code, body) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise YouTubeNetworkError(f"Network error exchanging YouTube OAuth code: {exc}") from None

    def refresh_access_token(
        self,
        *,
        refresh_token: str,
        client_id: str,
        client_secret: str,
    ) -> dict[str, Any]:
        form = urllib.parse.urlencode(
            {
                "refresh_token": refresh_token,
                "client_id": client_id,
                "client_secret": client_secret,
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            GOOGLE_TOKEN_URL,
            data=form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise _classify_http_error(exc.code, body) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise YouTubeNetworkError(f"Network error refreshing YouTube token: {exc}") from None

    def get_channel_info(self, access_token: str) -> dict[str, str]:
        url = f"{YOUTUBE_API_BASE}/channels?part=snippet&mine=true"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise _classify_http_error(exc.code, body) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise YouTubeNetworkError(f"Network error reading YouTube channel info: {exc}") from None

        items = data.get("items") or []
        if not items:
            raise YouTubeError("No YouTube channel found on the signed-in Google account.")
        ch = items[0]
        return {
            "channel_id": str(ch.get("id") or ""),
            "channel_title": str((ch.get("snippet") or {}).get("title") or "YouTube Channel"),
        }

    def list_playlists(self, access_token: str) -> list[dict[str, str]]:
        url = f"{YOUTUBE_API_BASE}/playlists?part=snippet&mine=true&maxResults=50"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise _classify_http_error(exc.code, body) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise YouTubeNetworkError(f"Network error listing YouTube playlists: {exc}") from None

        out: list[dict[str, str]] = []
        for item in data.get("items") or []:
            if isinstance(item, dict) and item.get("id"):
                out.append(
                    {
                        "id": str(item["id"]),
                        "title": str((item.get("snippet") or {}).get("title") or item["id"]),
                    }
                )
        return out

    def upload_video_resumable(
        self,
        *,
        access_token: str,
        file_path: Path,
        metadata: dict[str, Any],
        on_progress: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Initiate and execute a real YouTube Data API v3 resumable upload session."""
        total_bytes = file_path.stat().st_size
        init_url = f"{YOUTUBE_UPLOAD_BASE}/videos?uploadType=resumable&part=snippet,status"
        meta_bytes = json.dumps(metadata).encode("utf-8")
        init_req = urllib.request.Request(
            init_url,
            data=meta_bytes,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(total_bytes),
                "X-Upload-Content-Type": "video/mp4",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(init_req, timeout=self.timeout) as resp:
                session_uri = resp.headers.get("Location")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise _classify_http_error(exc.code, body) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise YouTubeNetworkError(f"Network connection failed starting upload: {exc}") from None

        if not session_uri:
            raise YouTubeError("YouTube resumable upload did not return a session Location header.")

        bytes_sent = 0
        with file_path.open("rb") as fh:
            while bytes_sent < total_bytes:
                if cancel_event is not None and cancel_event.is_set():
                    self._abort_resumable_session(session_uri, access_token)
                    raise YouTubeUploadCancelledError("Upload cancelled by user. No video was published.")

                chunk = fh.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                end_byte = bytes_sent + len(chunk) - 1
                put_req = urllib.request.Request(
                    session_uri,
                    data=chunk,
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Content-Length": str(len(chunk)),
                        "Content-Type": "video/mp4",
                        "Content-Range": f"bytes {bytes_sent}-{end_byte}/{total_bytes}",
                    },
                    method="PUT",
                )
                try:
                    with urllib.request.urlopen(put_req, timeout=max(self.timeout, 120.0)) as resp:
                        bytes_sent = end_byte + 1
                        if on_progress:
                            on_progress(bytes_sent, total_bytes)
                        if resp.status in (200, 201):
                            return json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    if exc.code == 308:
                        # Resume Incomplete — expected intermediate chunk response
                        bytes_sent = end_byte + 1
                        if on_progress:
                            on_progress(bytes_sent, total_bytes)
                        continue
                    body = exc.read().decode("utf-8", errors="replace")
                    raise _classify_http_error(exc.code, body) from None
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    raise YouTubeNetworkError(
                        f"Network connection lost during upload ({bytes_sent}/{total_bytes} bytes sent): {exc}"
                    ) from None

        raise YouTubeError("Resumable upload ended without a completed video response from YouTube.")

    def _abort_resumable_session(self, session_uri: str, access_token: str) -> None:
        try:
            req = urllib.request.Request(
                session_uri,
                headers={"Authorization": f"Bearer {access_token}"},
                method="DELETE",
            )
            with urllib.request.urlopen(req, timeout=10.0):
                pass
        except Exception:
            pass

    def add_video_to_playlist(self, *, access_token: str, playlist_id: str, video_id: str) -> dict[str, Any]:
        url = f"{YOUTUBE_API_BASE}/playlistItems?part=snippet"
        payload = {
            "snippet": {
                "playlistId": playlist_id,
                "resourceId": {"kind": "youtube#video", "videoId": video_id},
            }
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise _classify_http_error(exc.code, body) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise YouTubeNetworkError(f"Network error adding video to playlist: {exc}") from None

    def upload_captions_srt(
        self,
        *,
        access_token: str,
        video_id: str,
        srt_path: Path,
        language: str = "en",
        name: str = "English",
    ) -> dict[str, Any]:
        boundary = f"cutforge_srt_{uuid.uuid4().hex}"
        meta = json.dumps(
            {
                "snippet": {
                    "videoId": video_id,
                    "language": language,
                    "name": name,
                    "isDraft": False,
                }
            }
        ).encode("utf-8")
        srt_bytes = srt_path.read_bytes()
        body = (
            f"--{boundary}\r\n"
            "Content-Type: application/json; charset=UTF-8\r\n\r\n"
        ).encode("utf-8") + meta + (
            f"\r\n--{boundary}\r\n"
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8") + srt_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        url = f"{YOUTUBE_UPLOAD_BASE}/captions?uploadType=multipart&part=snippet"
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": f"multipart/related; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise _classify_http_error(exc.code, err_body) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise YouTubeNetworkError(f"Network error uploading SRT captions: {exc}") from None


class YouTubeUploadManager:
    """Stateful local manager enforcing Connect-first, Unlisted default, and Confirmation Gate."""

    def __init__(
        self,
        *,
        token_store: YouTubeTokenStore | None = None,
        api_client: YouTubeAPIClient | None = None,
    ) -> None:
        self.store = token_store or YouTubeTokenStore()
        self.api = api_client or YouTubeAPIClient()
        self._lock = threading.RLock()
        self._oauth_states: dict[str, str] = {}  # state -> redirect_uri
        self._pending_confirmations: dict[str, dict[str, Any]] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    # --- Connection & OAuth ---

    def get_status(self) -> dict[str, Any]:
        tok = self.store.load_token()
        has_client = self.store.has_oauth_client()
        if tok is None:
            return {
                "connected": False,
                "state": "connect_required",
                "oauth_client_configured": has_client,
                "channel_id": None,
                "channel_title": None,
                "token_storage_note": "Tokens are stored locally in your user app-data folder, never inside project folders.",
            }
        return {
            "connected": True,
            "state": "connected",
            "oauth_client_configured": has_client,
            "channel_id": tok.get("channel_id"),
            "channel_title": tok.get("channel_title") or "Connected YouTube Channel",
            "token_storage_note": "Tokens are stored locally in your user app-data folder, never inside project folders.",
        }

    def save_oauth_client(self, client_id: str, client_secret: str) -> dict[str, Any]:
        res = self.store.save_oauth_client(client_id, client_secret)
        return {**self.get_status(), **res}

    def start_oauth_flow(self, redirect_uri: str) -> dict[str, Any]:
        cli = self.store.load_oauth_client()
        if cli is None:
            raise YouTubeError(
                "Configure your Google Cloud OAuth Client ID and Client Secret first (see README -> Preview & Export)."
            )
        state = secrets.token_urlsafe(24)
        with self._lock:
            self._oauth_states[state] = redirect_uri
        params = urllib.parse.urlencode(
            {
                "client_id": cli["client_id"],
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": YOUTUBE_SCOPES,
                "access_type": "offline",
                "prompt": "consent",
                "state": state,
            }
        )
        return {"auth_url": f"{GOOGLE_AUTH_URL}?{params}", "state": state}

    def handle_oauth_callback(self, *, code: str, state: str) -> dict[str, Any]:
        with self._lock:
            redirect_uri = self._oauth_states.pop(state, None)
        if not redirect_uri:
            raise YouTubeError("Invalid or expired OAuth state parameter. Start Connect YouTube again.")
        cli = self.store.load_oauth_client()
        if cli is None:
            raise YouTubeError("OAuth client configuration missing.")

        tok_resp = self.api.exchange_auth_code(
            code=code,
            client_id=cli["client_id"],
            client_secret=cli["client_secret"],
            redirect_uri=redirect_uri,
        )
        access_token = str(tok_resp.get("access_token") or "")
        if not access_token:
            raise YouTubeError("Google OAuth did not return an access_token.")
        expires_in = int(tok_resp.get("expires_in") or 3600)
        channel = self.api.get_channel_info(access_token)
        self.store.save_token(
            {
                "access_token": access_token,
                "refresh_token": tok_resp.get("refresh_token"),
                "expires_at": time.time() + max(60, expires_in - 60),
                "channel_id": channel["channel_id"],
                "channel_title": channel["channel_title"],
                "connected_at_utc": _utc_now_iso(),
            }
        )
        return self.get_status()

    def disconnect(self) -> dict[str, Any]:
        self.store.clear_token()
        with self._lock:
            self._pending_confirmations.clear()
        return self.get_status()

    def _get_valid_access_token(self) -> tuple[str, dict[str, Any]]:
        tok = self.store.load_token()
        if tok is None:
            raise YouTubeNotConnectedError("YouTube channel is not connected. Click 'Connect YouTube' first.")

        expires_at = float(tok.get("expires_at") or 0.0)
        if expires_at > 0 and time.time() >= expires_at:
            refresh_tok = tok.get("refresh_token")
            cli = self.store.load_oauth_client()
            if not refresh_tok or cli is None:
                raise YouTubeAuthExpiredError(
                    "YouTube authentication expired. Click 'Reconnect YouTube' to sign in again."
                )
            refreshed = self.api.refresh_access_token(
                refresh_token=str(refresh_tok),
                client_id=cli["client_id"],
                client_secret=cli["client_secret"],
            )
            new_access = str(refreshed.get("access_token") or "")
            if not new_access:
                raise YouTubeAuthExpiredError(
                    "YouTube token refresh failed. Click 'Reconnect YouTube' to sign in again."
                )
            tok = dict(tok)
            tok["access_token"] = new_access
            tok["expires_at"] = time.time() + max(60, int(refreshed.get("expires_in") or 3600) - 60)
            self.store.save_token(tok)
        return str(tok["access_token"]), tok

    # --- Pre-upload Form (ALWAYS defaults to Unlisted, never remembers Public) ---

    def get_upload_form(self, project_path: Path | None) -> dict[str, Any]:
        status = self.get_status()
        if not status["connected"]:
            # Not-connected state: perform ZERO API calls!
            return {
                "connected": False,
                "state": "connect_required",
                "oauth_client_configured": status["oauth_client_configured"],
                "channel_title": None,
                "playlists": [],
                "form": None,
            }

        outputs_info = discover_project_outputs(project_path)
        if not outputs_info["export_enabled"]:
            return {
                "connected": True,
                "state": "no_outputs",
                "channel_title": status["channel_title"],
                "error": outputs_info["export_disabled_reason"],
                "playlists": [],
                "form": None,
            }

        access_token, _ = self._get_valid_access_token()
        playlists = self.api.list_playlists(access_token)

        default_kind = outputs_info["default_upload_kind"]
        web_out = outputs_info["outputs"]["web"]
        master_out = outputs_info["outputs"]["master"]
        srt_out = outputs_info["outputs"]["srt"]
        chosen_out = web_out if default_kind == "web" else master_out
        fallback_note = (
            "Uploading Master file because no size-capped web encode was found."
            if default_kind == "master"
            else "Uploading size-capped Web encode (default)."
        )

        meta = outputs_info["metadata"]
        return {
            "connected": True,
            "state": "ready",
            "channel_id": status["channel_id"],
            "channel_title": status["channel_title"],
            "playlists": playlists,
            "form": {
                "title": meta["title"],
                "description": meta["description"],
                "tags": list(meta["tags"]),
                "playlist_id": "",
                "visibility": DEFAULT_YOUTUBE_VISIBILITY,  # ALWAYS "unlisted" on every upload
                "visibility_options": list(VALID_YOUTUBE_VISIBILITIES),
                "has_srt": bool(srt_out and srt_out["exists"]),
                "attach_captions": bool(srt_out and srt_out["exists"]),
                "srt_filename": srt_out["filename"] if (srt_out and srt_out["exists"]) else None,
                "upload_file_kind": default_kind,
                "upload_filename": chosen_out["filename"],
                "upload_size_bytes": chosen_out["size_bytes"],
                "file_note": fallback_note,
            },
        }

    # --- Two-Step Confirmation Gate ---

    def prepare_confirmation(
        self,
        *,
        project_path: Path | None,
        title: str,
        description: str = "",
        tags: list[str] | str | None = None,
        playlist_id: str | None = None,
        visibility: str | None = None,
        attach_captions: bool | None = None,
    ) -> dict[str, Any]:
        """Validate form fields and issue a single-use confirmation token (performs ZERO upload)."""
        status = self.get_status()
        if not status["connected"]:
            return {
                "connected": False,
                "state": "connect_required",
                "oauth_client_configured": status["oauth_client_configured"],
            }

        outputs_info = discover_project_outputs(project_path)
        if not outputs_info["export_enabled"] or project_path is None:
            raise YouTubeError(outputs_info["export_disabled_reason"] or "No build output available to upload.")

        clean_title = (title or "").strip()
        if not clean_title:
            raise YouTubeError("Video title is required before uploading to YouTube.")

        vis = (visibility or DEFAULT_YOUTUBE_VISIBILITY).strip().lower()
        if vis not in VALID_YOUTUBE_VISIBILITIES:
            raise YouTubeError(
                f"Invalid visibility {visibility!r}; expected one of: {', '.join(VALID_YOUTUBE_VISIBILITIES)}."
            )

        if isinstance(tags, str):
            clean_tags = [t.strip() for t in tags.split(",") if t.strip()]
        elif isinstance(tags, list):
            clean_tags = [str(t).strip() for t in tags if str(t).strip()]
        else:
            clean_tags = []

        default_kind = outputs_info["default_upload_kind"]
        proj_dir = project_path.resolve().parent
        out_desc = outputs_info["outputs"]["web"] if default_kind == "web" else outputs_info["outputs"]["master"]
        file_path = (proj_dir / out_desc["rel_path"]).resolve()

        srt_desc = outputs_info["outputs"]["srt"]
        has_srt = bool(srt_desc and srt_desc["exists"])
        use_captions = has_srt if attach_captions is None else (bool(attach_captions) and has_srt)
        srt_path = (proj_dir / srt_desc["rel_path"]).resolve() if (use_captions and srt_desc) else None

        conf_token = secrets.token_urlsafe(20)
        summary = {
            "confirmation_token": conf_token,
            "channel_id": status["channel_id"],
            "channel_title": status["channel_title"],
            "title": clean_title,
            "description": (description or "").strip(),
            "tags": clean_tags,
            "playlist_id": (playlist_id or "").strip() or None,
            "visibility": vis,
            "attach_captions": use_captions,
            "srt_path": str(srt_path) if srt_path else None,
            "srt_filename": srt_path.name if srt_path else None,
            "upload_file_kind": default_kind,
            "file_path": str(file_path),
            "filename": file_path.name,
            "size_bytes": file_path.stat().st_size,
        }
        with self._lock:
            self._pending_confirmations[conf_token] = summary

        return {
            "connected": True,
            "state": "awaiting_confirmation",
            "confirmation": {
                "confirmation_token": conf_token,
                "title": summary["title"],
                "channel_title": summary["channel_title"],
                "visibility": summary["visibility"],
                "filename": summary["filename"],
                "upload_file_kind": summary["upload_file_kind"],
                "attach_captions": summary["attach_captions"],
                "srt_filename": summary["srt_filename"],
                "playlist_id": summary["playlist_id"],
            },
        }

    def execute_upload(
        self,
        *,
        confirmed: bool = False,
        confirmation_token: str | None = None,
        sync: bool = False,
    ) -> dict[str, Any]:
        """Execute a YouTube upload ONLY after explicit confirmation with a valid single-use token."""
        if confirmed is not True or not confirmation_token:
            raise YouTubeConfirmationError(
                "Upload refused: explicit confirmation step is required before uploading to YouTube."
            )

        with self._lock:
            summary = self._pending_confirmations.pop(confirmation_token, None)
        if summary is None:
            raise YouTubeConfirmationError(
                "Upload refused: missing or expired confirmation token. Review the confirmation panel and confirm again."
            )

        access_token, _ = self._get_valid_access_token()
        file_path = Path(summary["file_path"])
        if not file_path.is_file():
            raise YouTubeError(f"Upload file not found on disk: {file_path.name}")

        job_id = uuid.uuid4().hex[:12]
        cancel_ev = threading.Event()
        job: dict[str, Any] = {
            "job_id": job_id,
            "state": "uploading",
            "phase": "uploading_video",
            "bytes_sent": 0,
            "total_bytes": file_path.stat().st_size,
            "percent": 0.0,
            "title": summary["title"],
            "channel_title": summary["channel_title"],
            "visibility": summary["visibility"],
            "video_id": None,
            "watch_url": None,
            "captions_attached": False,
            "playlist_added": False,
            "error": None,
            "error_code": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev

        metadata = {
            "snippet": {
                "title": summary["title"],
                "description": summary["description"],
                "tags": summary["tags"],
            },
            "status": {
                "privacyStatus": summary["visibility"],
            },
        }

        def _on_progress(sent: int, total: int) -> None:
            with self._lock:
                job["bytes_sent"] = sent
                job["total_bytes"] = total
                job["percent"] = round((sent / float(total)) * 100.0, 1) if total > 0 else 100.0

        def _worker() -> None:
            try:
                res = self.api.upload_video_resumable(
                    access_token=access_token,
                    file_path=file_path,
                    metadata=metadata,
                    on_progress=_on_progress,
                    cancel_event=cancel_ev,
                )
                video_id = str(res.get("id") or "").strip()
                if not video_id:
                    raise YouTubeError("YouTube did not return a video ID after upload.")

                playlist_added = False
                if summary.get("playlist_id"):
                    with self._lock:
                        job["phase"] = "adding_to_playlist"
                    self.api.add_video_to_playlist(
                        access_token=access_token,
                        playlist_id=str(summary["playlist_id"]),
                        video_id=video_id,
                    )
                    playlist_added = True

                captions_attached = False
                if summary.get("attach_captions") and summary.get("srt_path"):
                    srt_p = Path(summary["srt_path"])
                    if srt_p.is_file():
                        with self._lock:
                            job["phase"] = "uploading_captions"
                        self.api.upload_captions_srt(
                            access_token=access_token,
                            video_id=video_id,
                            srt_path=srt_p,
                            language="en",
                            name="English",
                        )
                        captions_attached = True

                watch_url = f"https://www.youtube.com/watch?v={video_id}"
                self.store.append_upload_log(
                    title=summary["title"],
                    video_id=video_id,
                    visibility=summary["visibility"],
                    channel_title=summary["channel_title"],
                )
                with self._lock:
                    job["state"] = "done"
                    job["phase"] = "complete"
                    job["percent"] = 100.0
                    job["video_id"] = video_id
                    job["watch_url"] = watch_url
                    job["captions_attached"] = captions_attached
                    job["playlist_added"] = playlist_added
            except YouTubeUploadCancelledError as exc:
                with self._lock:
                    job["state"] = "cancelled"
                    job["phase"] = "cancelled"
                    job["video_id"] = None
                    job["watch_url"] = None
                    job["error"] = str(exc)
                    job["error_code"] = "cancelled"
            except YouTubeQuotaError as exc:
                with self._lock:
                    job["state"] = "error"
                    job["phase"] = "failed"
                    job["video_id"] = None
                    job["watch_url"] = None
                    job["error"] = str(exc)
                    job["error_code"] = "quota_exceeded"
            except YouTubeAuthExpiredError as exc:
                with self._lock:
                    job["state"] = "error"
                    job["phase"] = "failed"
                    job["video_id"] = None
                    job["watch_url"] = None
                    job["error"] = str(exc)
                    job["error_code"] = "auth_expired"
            except YouTubeNetworkError as exc:
                with self._lock:
                    job["state"] = "error"
                    job["phase"] = "failed"
                    job["video_id"] = None
                    job["watch_url"] = None
                    job["error"] = self.store.redact(str(exc))
                    job["error_code"] = "network_error"
            except Exception as exc:
                with self._lock:
                    job["state"] = "error"
                    job["phase"] = "failed"
                    job["video_id"] = None
                    job["watch_url"] = None
                    job["error"] = self.store.redact(str(exc))
                    job["error_code"] = "upload_failed"

        if sync:
            _worker()
            with self._lock:
                return dict(self._jobs[job_id])

        t = threading.Thread(target=_worker, name=f"cutforge-yt-{job_id}", daemon=True)
        t.start()
        with self._lock:
            return dict(self._jobs[job_id])

    def cancel_upload(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            job = self._jobs.get(job_id)
        if job is None:
            raise YouTubeError(f"Unknown upload job id: {job_id}")
        if ev is not None:
            ev.set()
        with self._lock:
            return dict(self._jobs[job_id])

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j is not None else None
