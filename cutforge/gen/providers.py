"""LLM providers for CutForge v2 (Gemini default, Claude alternate, Mock offline).

Uses Python standard library `urllib` only — zero external SDK dependencies.
Enforces 30s connect / 120s read timeouts, one retry on HTTP 5xx, and strict
secrets redaction across all errors and logs.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from ..local_ai import (
    LocalModelSelectionError,
    probe_lmstudio,
    probe_ollama,
    resolve_lmstudio_settings,
    resolve_ollama_settings,
    select_local_ollama_model,
)
from ..provider_config import (
    DEFAULT_MUSE_BASE_URL,
    DEFAULT_OPENAI_BASE_URL,
    build_vertex_generate_url,
    resolve_provider_key,
)
from .models import (
    DEFAULT_PROVIDER,
    GenerationError,
    GenerationRequest,
    VALID_PROVIDERS,
    redact_secrets,
)


CONNECT_TIMEOUT_SECONDS = 30.0
READ_TIMEOUT_SECONDS = 120.0
DEFAULT_RETRY_DELAY_SECONDS = 0.25

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"

DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"
DEFAULT_CLAUDE_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_API_VERSION = "2023-06-01"

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_MUSE_MODEL = "muse-default"


class ProviderError(GenerationError):
    """Raised when an LLM provider request fails."""


class ProviderAuthError(ProviderError):
    """Raised when required provider credentials are missing."""


@dataclass(frozen=True)
class ProviderResult:
    raw_text: str
    parsed: Any | None
    parse_error: str | None
    provider: str
    model: str
    usage: dict[str, int]


class _SplitTimeoutHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection enforcing distinct connect and read timeouts."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        timeout: float = READ_TIMEOUT_SECONDS,
        connect_timeout: float = CONNECT_TIMEOUT_SECONDS,
        **kwargs: Any,
    ) -> None:
        super().__init__(host, port=port, timeout=connect_timeout, **kwargs)
        self._read_timeout = timeout

    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            self.sock.settimeout(self._read_timeout)


class _SplitTimeoutHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection enforcing distinct connect and read timeouts."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        timeout: float = READ_TIMEOUT_SECONDS,
        connect_timeout: float = CONNECT_TIMEOUT_SECONDS,
        **kwargs: Any,
    ) -> None:
        super().__init__(host, port=port, timeout=connect_timeout, **kwargs)
        self._read_timeout = timeout

    def connect(self) -> None:
        super().connect()
        if self.sock is not None:
            self.sock.settimeout(self._read_timeout)


class _SplitTimeoutHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, connect_timeout: float = CONNECT_TIMEOUT_SECONDS) -> None:
        super().__init__()
        self._connect_timeout = connect_timeout

    def http_open(self, req: urllib.request.Request) -> Any:
        ct = self._connect_timeout
        return self.do_open(
            lambda host, **kw: _SplitTimeoutHTTPConnection(host, connect_timeout=ct, **kw),
            req,
        )


class _SplitTimeoutHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, connect_timeout: float = CONNECT_TIMEOUT_SECONDS) -> None:
        super().__init__()
        self._connect_timeout = connect_timeout

    def https_open(self, req: urllib.request.Request) -> Any:
        ct = self._connect_timeout
        return self.do_open(
            lambda host, **kw: _SplitTimeoutHTTPSConnection(host, connect_timeout=ct, **kw),
            req,
        )


def _post_json_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    secrets_to_redact: tuple[str, ...] = (),
    connect_timeout: float = CONNECT_TIMEOUT_SECONDS,
    read_timeout: float = READ_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """POST JSON using stdlib urllib with 30s connect / 120s read timeout and 1 retry on 5xx."""
    body_bytes = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    opener = urllib.request.build_opener(
        _SplitTimeoutHTTPHandler(connect_timeout=connect_timeout),
        _SplitTimeoutHTTPSHandler(connect_timeout=connect_timeout),
    )
    retry_delay = float(os.environ.get("CUTFORGE_HTTP_RETRY_DELAY", str(DEFAULT_RETRY_DELAY_SECONDS)))

    last_err: Exception | None = None
    for attempt in range(2):
        req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method="POST")
        try:
            with opener.open(req, timeout=read_timeout) as resp:
                raw_bytes = resp.read()
            text = raw_bytes.decode("utf-8", errors="replace")
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                safe_excerpt = redact_secrets(text[:400], secrets_to_redact)
                raise ProviderError(f"Provider returned non-JSON HTTP response: {exc} ({safe_excerpt})") from exc
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:600]
            except Exception:
                pass
            safe_msg = redact_secrets(f"HTTP {exc.code} from {url}: {err_body}", secrets_to_redact)
            if 500 <= exc.code < 600 and attempt == 0:
                last_err = ProviderError(safe_msg)
                time.sleep(retry_delay)
                continue
            raise ProviderError(safe_msg) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            safe_msg = redact_secrets(f"Network error calling {url}: {exc}", secrets_to_redact)
            raise ProviderError(safe_msg) from None

    assert last_err is not None
    raise last_err


def _extract_json_object(raw_text: str) -> tuple[Any | None, str | None]:
    """Extract and parse a JSON object from raw model text (stripping optional markdown fences)."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None, "Provider returned empty text."

    # Strip ```json ... ``` wrapper if model emitted fences
    fence_match = re.match(r"^```(?:json)?\s*\r?\n(.*?)\r?\n```\s*$", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned), None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON from provider: {exc}"


def _build_user_message(
    request: GenerationRequest,
    *,
    repair_errors: list[str] | None = None,
    previous_raw: str | None = None,
) -> str:
    req_json = json.dumps(request.to_sanitized_dict(), indent=2)
    base = (
        "Generate a CutForge Script Plan JSON object for the following generation request.\n"
        "Return ONLY valid JSON matching the Script Plan schema. Never include any 'duration' field.\n\n"
        f"Generation Request:\n{req_json}\n"
    )
    if repair_errors:
        err_block = "\n".join(f"- {e}" for e in repair_errors)
        prev_excerpt = (previous_raw or "")[:4000]
        base += (
            "\nYour previous output failed validation with these errors:\n"
            f"{err_block}\n\n"
            f"Previous output:\n{prev_excerpt}\n\n"
            "Fix every error above and return ONLY the corrected, complete Script Plan JSON object.\n"
        )
    return base


class BaseProvider:
    name: str = "base"

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        raise NotImplementedError


class GeminiProvider(BaseProvider):
    """Google Gemini generateContent REST provider (default for CutForge v2)."""

    name = "gemini"

    def __init__(self, *, model: str | None = None, base_url: str | None = None) -> None:
        self.model = model or os.environ.get("CUTFORGE_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.base_url = (base_url or os.environ.get("CUTFORGE_GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL).rstrip("/")

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        resolved = resolve_provider_key("gemini")
        if not resolved.configured or not resolved.api_key:
            raise ProviderAuthError(
                "Gemini is not configured (no API key found). Open Settings -> API Keys "
                "or run `cutforge config set-key gemini` (or set GEMINI_API_KEY). "
                "Generation refused — CutForge never silently falls back to mock."
            )
        if resolved.source == "from Settings" and resolved.last_test_ok is False:
            raise ProviderAuthError(
                f"Gemini connection test currently fails ({resolved.last_test_message or 'invalid key'}). "
                "Update and test your key in Settings -> API Keys before generating."
            )
        if resolved.is_bearer_token:
            return {"Authorization": f"Bearer {resolved.api_key}"}, (resolved.api_key,)
        return {"x-goog-api-key": resolved.api_key}, (resolved.api_key,)

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        user_msg = (
            user_message_override
            if user_message_override is not None
            else _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)
        )

        gen_cfg: dict[str, Any] = {"responseMimeType": "application/json"}
        if request.target_minutes > 6.0:
            gen_cfg["maxOutputTokens"] = 32768
        payload = {
            "systemInstruction": {"parts": [{"text": system_template}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": gen_cfg,
        }
        data = _post_json_with_retry(url, auth_headers, payload, secrets_to_redact=secrets)

        candidates = data.get("candidates") or []
        block_reason = ((data.get("promptFeedback") or {}).get("blockReason") or "").strip()
        finish_reason = (candidates[0].get("finishReason") or "").strip() if (candidates and isinstance(candidates[0], dict)) else ""
        text_parts: list[str] = []
        if candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content") or {}
            for part in content.get("parts") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
        raw_text = "\n".join(text_parts).strip()
        if not raw_text and (block_reason or finish_reason.upper() in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST")):
            reason_lbl = block_reason or finish_reason
            raise ProviderError(
                f"External provider '{self.name}' ({self.model}) declined this request (provider limit: {reason_lbl}). "
                "CutForge will not silently substitute a tamer script or another provider — choose a local or alternate provider manually if needed."
            )

        usage_meta = data.get("usageMetadata") or {}
        usage = {
            "input_tokens": int(usage_meta.get("promptTokenCount") or 0),
            "output_tokens": int(usage_meta.get("candidatesTokenCount") or 0),
            "total_tokens": int(usage_meta.get("totalTokenCount") or 0),
        }
        if usage["total_tokens"] == 0:
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]

        parsed, parse_err = _extract_json_object(raw_text)
        return ProviderResult(
            raw_text=redact_secrets(raw_text, secrets),
            parsed=parsed,
            parse_error=redact_secrets(parse_err, secrets) if parse_err else None,
            provider=self.name,
            model=self.model,
            usage=usage,
        )


class ClaudeProvider(BaseProvider):
    """Anthropic Messages REST provider (`--provider claude`)."""

    name = "claude"

    def __init__(self, *, model: str | None = None, base_url: str | None = None) -> None:
        self.model = model or os.environ.get("CUTFORGE_CLAUDE_MODEL") or DEFAULT_CLAUDE_MODEL
        self.base_url = (base_url or os.environ.get("CUTFORGE_CLAUDE_BASE_URL") or DEFAULT_CLAUDE_BASE_URL).rstrip("/")

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        resolved = resolve_provider_key("claude")
        if not resolved.configured or not resolved.api_key:
            raise ProviderAuthError(
                "Claude (Anthropic) is not configured (no API key found). Open Settings -> API Keys "
                "or run `cutforge config set-key claude` (or set ANTHROPIC_API_KEY). "
                "Generation refused — CutForge never silently falls back to mock."
            )
        if resolved.source == "from Settings" and resolved.last_test_ok is False:
            raise ProviderAuthError(
                f"Claude (Anthropic) connection test currently fails ({resolved.last_test_message or 'invalid key'}). "
                "Update and test your key in Settings -> API Keys before generating."
            )
        return {
            "x-api-key": resolved.api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
        }, (resolved.api_key,)

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/v1/messages"
        user_msg = (
            user_message_override
            if user_message_override is not None
            else _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)
        )

        max_toks = 16384 if request.target_minutes > 6.0 else 8192
        payload = {
            "model": self.model,
            "max_tokens": max_toks,
            "system": system_template,
            "messages": [{"role": "user", "content": user_msg}],
        }
        data = _post_json_with_retry(url, auth_headers, payload, secrets_to_redact=secrets)

        text_parts: list[str] = []
        for block in data.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        raw_text = "\n".join(text_parts).strip()
        stop_reason = str(data.get("stop_reason") or "").strip().lower()
        if not raw_text and stop_reason == "refusal":
            raise ProviderError(
                f"External provider '{self.name}' ({self.model}) declined this request (provider limit: refusal). "
                "CutForge will not silently substitute a tamer script or another provider — choose a local or alternate provider manually if needed."
            )

        u_raw = data.get("usage") or {}
        in_tok = int(u_raw.get("input_tokens") or 0)
        out_tok = int(u_raw.get("output_tokens") or 0)
        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        }

        parsed, parse_err = _extract_json_object(raw_text)
        return ProviderResult(
            raw_text=redact_secrets(raw_text, secrets),
            parsed=parsed,
            parse_error=redact_secrets(parse_err, secrets) if parse_err else None,
            provider=self.name,
            model=self.model,
            usage=usage,
        )


class OpenAIProvider(BaseProvider):
    """OpenAI ChatGPT Chat Completions REST provider (`--provider openai`)."""

    name = "openai"

    def __init__(self, *, model: str | None = None, base_url: str | None = None) -> None:
        resolved = resolve_provider_key("openai")
        self.model = model or os.environ.get("CUTFORGE_OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        self.base_url = (base_url or resolved.base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        resolved = resolve_provider_key("openai")
        if not resolved.configured or not resolved.api_key:
            raise ProviderAuthError(
                "ChatGPT (OpenAI) is not configured (no API key found). Open Settings -> API Keys "
                "or run `cutforge config set-key openai` (or set OPENAI_API_KEY). "
                "Generation refused — CutForge never silently falls back to mock."
            )
        if resolved.source == "from Settings" and resolved.last_test_ok is False:
            raise ProviderAuthError(
                f"ChatGPT (OpenAI) connection test currently fails ({resolved.last_test_message or 'invalid key'}). "
                "Update and test your key in Settings -> API Keys before generating."
            )
        return {"Authorization": f"Bearer {resolved.api_key}"}, (resolved.api_key,)

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/v1/chat/completions"
        user_msg = (
            user_message_override
            if user_message_override is not None
            else _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)
        )
        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_template},
                {"role": "user", "content": user_msg},
            ],
        }
        data = _post_json_with_retry(url, auth_headers, payload, secrets_to_redact=secrets)
        choices = data.get("choices") or []
        raw_text = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg.get("content"), str):
                raw_text = msg["content"].strip()
        u_raw = data.get("usage") or {}
        in_tok = int(u_raw.get("prompt_tokens") or 0)
        out_tok = int(u_raw.get("completion_tokens") or 0)
        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": int(u_raw.get("total_tokens") or (in_tok + out_tok)),
        }
        parsed, parse_err = _extract_json_object(raw_text)
        return ProviderResult(
            raw_text=redact_secrets(raw_text, secrets),
            parsed=parsed,
            parse_error=redact_secrets(parse_err, secrets) if parse_err else None,
            provider=self.name,
            model=self.model,
            usage=usage,
        )


class MuseProvider(BaseProvider):
    """Muse REST provider (`--provider muse`) with configurable Base URL."""

    name = "muse"

    def __init__(self, *, model: str | None = None, base_url: str | None = None) -> None:
        resolved = resolve_provider_key("muse")
        self.model = model or os.environ.get("CUTFORGE_MUSE_MODEL") or DEFAULT_MUSE_MODEL
        self.base_url = (base_url or resolved.base_url or DEFAULT_MUSE_BASE_URL).rstrip("/")

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        resolved = resolve_provider_key("muse")
        if not resolved.configured or not resolved.api_key:
            raise ProviderAuthError(
                "Muse is not configured (no API key found). Open Settings -> API Keys "
                "or run `cutforge config set-key muse` (or set MUSE_API_KEY). "
                "Generation refused — CutForge never silently falls back to mock."
            )
        if resolved.source == "from Settings" and resolved.last_test_ok is False:
            raise ProviderAuthError(
                f"Muse connection test currently fails ({resolved.last_test_message or 'invalid key'}). "
                "Update and test your key in Settings -> API Keys before generating."
            )
        return {"Authorization": f"Bearer {resolved.api_key}"}, (resolved.api_key,)

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/v1/chat/completions"
        user_msg = (
            user_message_override
            if user_message_override is not None
            else _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_template},
                {"role": "user", "content": user_msg},
            ],
        }
        data = _post_json_with_retry(url, auth_headers, payload, secrets_to_redact=secrets)
        choices = data.get("choices") or []
        raw_text = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg.get("content"), str):
                raw_text = msg["content"].strip()
        u_raw = data.get("usage") or {}
        in_tok = int(u_raw.get("prompt_tokens") or 0)
        out_tok = int(u_raw.get("completion_tokens") or 0)
        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": int(u_raw.get("total_tokens") or (in_tok + out_tok)),
        }
        parsed, parse_err = _extract_json_object(raw_text)
        return ProviderResult(
            raw_text=redact_secrets(raw_text, secrets),
            parsed=parsed,
            parse_error=redact_secrets(parse_err, secrets) if parse_err else None,
            provider=self.name,
            model=self.model,
            usage=usage,
        )


class OllamaProvider(BaseProvider):
    """Unified Local/Ollama provider (`--provider local` or `--provider ollama`) via /api/tags + /api/chat.

    Always discovers installed models from `/api/tags`, selects strictly from installed models
    (configured tag -> highest installed Qwen -> first installed), and refuses loudly with the
    exact installed list if the server is unreachable, empty, or the configured tag is missing.
    Never silently falls back to cloud or mock.
    """

    name = "local"

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        provider_name: str = "local",
    ) -> None:
        eff = resolve_ollama_settings()
        self.name = (provider_name or "local").strip().lower()
        self.base_url = (base_url or eff["base_url"]).rstrip("/")
        self.configured_model = (model if model is not None else eff["model"] or "").strip()
        self.model = self.configured_model

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        probe = probe_ollama(base_url=self.base_url, configured_model=self.configured_model)
        if not probe["reachable"]:
            raise ProviderAuthError(
                f"Ollama is not reachable at {self.base_url}. {probe['message']} "
                "Installed models: none (server unreachable). "
                "Generation refused — CutForge never silently falls back to cloud or mock."
            )
        installed = list(probe.get("models") or [])
        try:
            selected, _reason = select_local_ollama_model(installed, configured_model=self.configured_model)
        except LocalModelSelectionError as exc:
            raise ProviderAuthError(str(exc)) from exc
        self.model = selected
        return {}, ()

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/api/chat"
        user_msg = (
            user_message_override
            if user_message_override is not None
            else _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)
        )
        think_flag = os.environ.get("CUTFORGE_OLLAMA_THINK", "").strip().lower() in ("1", "true", "yes")
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "think": think_flag,
            "format": "json",
            "messages": [
                {"role": "system", "content": system_template},
                {"role": "user", "content": user_msg},
            ],
            "options": {"temperature": 0.3},
        }
        try:
            data = _post_json_with_retry(
                url,
                auth_headers,
                payload,
                secrets_to_redact=secrets,
                read_timeout=300.0,
            )
        except ProviderError as exc:
            if "HTTP 400" in str(exc) and "think" in str(exc).lower():
                payload_no_think = {k: v for k, v in payload.items() if k != "think"}
                data = _post_json_with_retry(
                    url,
                    auth_headers,
                    payload_no_think,
                    secrets_to_redact=secrets,
                    read_timeout=300.0,
                )
            else:
                raise
        msg = data.get("message") if isinstance(data.get("message"), dict) else {}
        raw_text = str(msg.get("content") or data.get("response") or "").strip()
        in_tok = int(data.get("prompt_eval_count") or 0)
        out_tok = int(data.get("eval_count") or 0)
        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        }
        parsed, parse_err = _extract_json_object(raw_text)
        return ProviderResult(
            raw_text=redact_secrets(raw_text, secrets),
            parsed=parsed,
            parse_error=redact_secrets(parse_err, secrets) if parse_err else None,
            provider=self.name,
            model=self.model,
            usage=usage,
        )


class LMStudioProvider(BaseProvider):
    """Local zero-API-key LM Studio provider (`--provider lmstudio`) via OpenAI-compatible /v1/chat/completions."""

    name = "lmstudio"

    def __init__(self, *, model: str | None = None, base_url: str | None = None) -> None:
        eff = resolve_lmstudio_settings()
        self.base_url = (base_url or eff["base_url"]).rstrip("/")
        self.model = (model or eff["model"] or "").strip()

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        probe = probe_lmstudio(base_url=self.base_url)
        if not probe["reachable"]:
            raise ProviderAuthError(
                f"LM Studio server is not running at {self.base_url}. {probe['message']} "
                "Generation refused — CutForge never silently falls back to mock."
            )
        if not probe["ready"]:
            raise ProviderAuthError(
                f"LM Studio server is running at {self.base_url} but has no model loaded. "
                "Load a model in LM Studio's Local Server tab before generating."
            )
        if not self.model:
            self.model = str(probe.get("selected_model") or probe["models"][0])
        return {}, ()

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/v1/chat/completions"
        user_msg = (
            user_message_override
            if user_message_override is not None
            else _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": system_template},
                {"role": "user", "content": user_msg},
            ],
        }
        data = _post_json_with_retry(
            url,
            auth_headers,
            payload,
            secrets_to_redact=secrets,
            read_timeout=300.0,
        )
        choices = data.get("choices") or []
        raw_text = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg.get("content"), str):
                raw_text = msg["content"].strip()
        u_raw = data.get("usage") or {}
        in_tok = int(u_raw.get("prompt_tokens") or 0)
        out_tok = int(u_raw.get("completion_tokens") or 0)
        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": int(u_raw.get("total_tokens") or (in_tok + out_tok)),
        }
        parsed, parse_err = _extract_json_object(raw_text)
        return ProviderResult(
            raw_text=redact_secrets(raw_text, secrets),
            parsed=parsed,
            parse_error=redact_secrets(parse_err, secrets) if parse_err else None,
            provider=self.name,
            model=self.model,
            usage=usage,
        )


class AMDCloudProvider(BaseProvider):
    """Remote OpenAI-compatible chat-completions provider for the owner's AMD Developer Cloud instance."""

    name = "amd-cloud"

    def __init__(self, *, model: str | None = None, base_url: str | None = None) -> None:
        resolved = resolve_provider_key("amd-cloud")
        self.base_url = (base_url or resolved.base_url or "").rstrip("/")
        self.model = (model or resolved.model or "").strip()

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        resolved = resolve_provider_key("amd-cloud")
        eff_url = (self.base_url or resolved.base_url or "").rstrip("/")
        eff_model = (self.model or resolved.model or "").strip()
        missing: list[str] = []
        if not eff_url:
            missing.append("Base URL")
        if not eff_model:
            missing.append("Model")
        if missing:
            raise ProviderAuthError(
                f"AMD Cloud is not configured (missing: {', '.join(missing)}). "
                "Configure Base URL and Model (plus optional API Key if your server requires one) "
                "in Settings -> API Keys or via `cutforge config set-cloud amd-cloud --url <url> --model <model>`. "
                "Alternatives you can pick instead: ollama, lmstudio, google-cloud, gemini, claude, openai, muse. "
                "Generation refused — CutForge never silently substitutes another provider."
            )
        if resolved.source == "from Settings" and resolved.last_test_ok is False:
            raise ProviderAuthError(
                f"AMD Cloud connection test currently fails ({resolved.last_test_message or 'unreachable'}). "
                f"Fix your AMD Developer Cloud endpoint ({eff_url}) and click Test Connection in Settings -> API Keys, "
                "or pick another provider (ollama, lmstudio, google-cloud, gemini, claude, openai, muse)."
            )
        self.base_url = eff_url
        self.model = eff_model
        if resolved.api_key:
            return {"Authorization": f"Bearer {resolved.api_key}"}, (resolved.api_key,)
        return {}, ()

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/v1/chat/completions"
        user_msg = (
            user_message_override
            if user_message_override is not None
            else _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": system_template},
                {"role": "user", "content": user_msg},
            ],
        }
        try:
            data = _post_json_with_retry(
                url,
                auth_headers,
                payload,
                secrets_to_redact=secrets,
                read_timeout=300.0,
            )
        except ProviderError as exc:
            raise ProviderError(
                f"AMD Cloud request failed at {self.base_url} (model '{self.model}'): {exc}. "
                "Verify your AMD Developer Cloud instance is running or select another provider manually — "
                "CutForge will not silently substitute another provider."
            ) from None

        choices = data.get("choices") or []
        raw_text = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg.get("content"), str):
                raw_text = msg["content"].strip()
        u_raw = data.get("usage") or {}
        in_tok = int(u_raw.get("prompt_tokens") or 0)
        out_tok = int(u_raw.get("completion_tokens") or 0)
        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": int(u_raw.get("total_tokens") or (in_tok + out_tok)),
        }
        parsed, parse_err = _extract_json_object(raw_text)
        return ProviderResult(
            raw_text=redact_secrets(raw_text, secrets),
            parsed=parsed,
            parse_error=redact_secrets(parse_err, secrets) if parse_err else None,
            provider=self.name,
            model=self.model,
            usage=usage,
        )


class GoogleCloudProvider(BaseProvider):
    """Google Cloud Vertex AI provider (`--provider google-cloud`), separate from Gemini AI Studio."""

    name = "google-cloud"

    def __init__(
        self,
        *,
        model: str | None = None,
        project_id: str | None = None,
        location: str | None = None,
        base_url: str | None = None,
    ) -> None:
        resolved = resolve_provider_key("google-cloud")
        self.project_id = (project_id or resolved.project_id or "").strip()
        self.location = (location or resolved.location or "").strip()
        self.model = (model or resolved.model or "").strip()
        self.base_url_override = (base_url or resolved.base_url or "").rstrip("/")

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        resolved = resolve_provider_key("google-cloud")
        eff_project = (self.project_id or resolved.project_id or "").strip()
        eff_location = (self.location or resolved.location or "").strip()
        eff_model = (self.model or resolved.model or "").strip()
        eff_key = (resolved.api_key or "").strip()
        missing: list[str] = []
        if not eff_project:
            missing.append("Project ID")
        if not eff_location:
            missing.append("Location")
        if not eff_model:
            missing.append("Model")
        if not eff_key:
            missing.append("API Key")
        if missing:
            raise ProviderAuthError(
                f"Google Cloud (Vertex AI) is not configured (missing: {', '.join(missing)}). "
                "Fill in Project ID, Location, Model, and API Key in Settings -> API Keys "
                "or via `cutforge config set-cloud google-cloud --project <id> --location <loc> --model <model> --key-stdin`. "
                "Alternatives you can pick instead: ollama, lmstudio, amd-cloud, gemini, claude, openai, muse. "
                "Generation refused — CutForge never silently substitutes another provider."
            )
        if resolved.source == "from Settings" and resolved.last_test_ok is False:
            raise ProviderAuthError(
                f"Google Cloud (Vertex AI) connection test currently fails ({resolved.last_test_message or 'invalid config'}). "
                "Update and test your Google Cloud settings in Settings -> API Keys, "
                "or pick another provider (ollama, lmstudio, amd-cloud, gemini, claude, openai, muse)."
            )
        self.project_id = eff_project
        self.location = eff_location
        self.model = eff_model
        if not self.base_url_override and resolved.base_url:
            self.base_url_override = resolved.base_url.rstrip("/")
        if resolved.is_bearer_token:
            return {"Authorization": f"Bearer {eff_key}"}, (eff_key,)
        return {"x-goog-api-key": eff_key}, (eff_key,)

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = build_vertex_generate_url(
            self.project_id,
            self.location,
            self.model,
            base_url_override=self.base_url_override,
            action="generateContent",
        )
        user_msg = (
            user_message_override
            if user_message_override is not None
            else _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)
        )
        gen_cfg: dict[str, Any] = {"responseMimeType": "application/json"}
        if request.target_minutes > 6.0:
            gen_cfg["maxOutputTokens"] = 32768
        payload = {
            "systemInstruction": {"parts": [{"text": system_template}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": gen_cfg,
        }
        try:
            data = _post_json_with_retry(
                url,
                auth_headers,
                payload,
                secrets_to_redact=secrets,
                read_timeout=180.0,
            )
        except ProviderError as exc:
            raise ProviderError(
                f"Google Cloud Vertex AI request failed (project '{self.project_id}', location '{self.location}', "
                f"model '{self.model}'): {exc}. Verify your Vertex AI settings or select another provider manually — "
                "CutForge will not silently substitute another provider."
            ) from None

        candidates = data.get("candidates") or []
        block_reason = ((data.get("promptFeedback") or {}).get("blockReason") or "").strip()
        finish_reason = (candidates[0].get("finishReason") or "").strip() if (candidates and isinstance(candidates[0], dict)) else ""
        text_parts: list[str] = []
        if candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content") or {}
            for part in content.get("parts") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
        raw_text = "\n".join(text_parts).strip()
        if not raw_text and (block_reason or finish_reason.upper() in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST")):
            reason_lbl = block_reason or finish_reason
            raise ProviderError(
                f"External provider '{self.name}' ({self.model}) declined this request (provider limit: {reason_lbl}). "
                "CutForge will not silently substitute a tamer script or another provider — choose a local or alternate provider manually if needed."
            )

        usage_meta = data.get("usageMetadata") or {}
        usage = {
            "input_tokens": int(usage_meta.get("promptTokenCount") or 0),
            "output_tokens": int(usage_meta.get("candidatesTokenCount") or 0),
            "total_tokens": int(usage_meta.get("totalTokenCount") or 0),
        }
        if usage["total_tokens"] == 0:
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]

        parsed, parse_err = _extract_json_object(raw_text)
        return ProviderResult(
            raw_text=redact_secrets(raw_text, secrets),
            parsed=parsed,
            parse_error=redact_secrets(parse_err, secrets) if parse_err else None,
            provider=self.name,
            model=self.model,
            usage=usage,
        )


def _first_source_path(request: GenerationRequest, *kinds: str) -> str | None:
    for src in request.sources:
        if src.kind in kinds and src.path:
            return src.path
    return None


def _all_source_paths(request: GenerationRequest, *kinds: str) -> list[str]:
    return [src.path for src in request.sources if src.kind in kinds and src.path]


def _short_topic(prompt: str, max_words: int = 12) -> str:
    words = prompt.strip().split()
    return " ".join(words[:max_words]) if words else "the topic"


class MockProvider(BaseProvider):
    """Deterministic offline provider producing schema-compliant plans for all 4 templates."""

    name = "mock"
    model = "cutforge-mock-v2"

    def _build_training_plan(self, request: GenerationRequest) -> dict[str, Any]:
        topic = _short_topic(request.prompt, max_words=14)
        rec_paths = _all_source_paths(request, "screen_recording")
        shot_paths = _all_source_paths(request, "screenshot")

        rec_1 = rec_paths[0] if len(rec_paths) >= 1 else None
        rec_2 = rec_paths[1] if len(rec_paths) >= 2 else rec_1
        shot_1 = shot_paths[0] if len(shot_paths) >= 1 else None

        asset_requests: list[dict[str, str]] = []
        if rec_1 is None:
            asset_requests.append(
                {
                    "id": "ar_rec_setup",
                    "kind": "screen_recording",
                    "for_segment": "task1_step_open",
                    "detail": f"Screen recording walking through initial setup for {request.title}.",
                }
            )
        if shot_1 is None:
            asset_requests.append(
                {
                    "id": "ar_shot_config",
                    "kind": "screenshot",
                    "for_segment": "task1_step_configure",
                    "detail": f"Annotated screenshot of the configuration panel for {request.title}.",
                }
            )
        if rec_2 is None:
            asset_requests.append(
                {
                    "id": "ar_rec_verify",
                    "kind": "screen_recording",
                    "for_segment": "task2_step_verify",
                    "detail": f"Screen recording showing verification run and output checks for {request.title}.",
                }
            )

        segments = [
            {
                "id": "title_intro",
                "chapter": "intro",
                "narration_text": (
                    f"Welcome to {request.title}. In this hands-on walkthrough we cover {topic} "
                    "from initial configuration through final verification."
                ),
                "visual": {
                    "kind": "title_card",
                    "source": None,
                    "prompt": None,
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": None,
                },
                "cards": [{"lines": [request.title.upper(), "Hands-on Software Training"], "purpose": "title"}],
                "on_screen_text": request.title,
                "severity": None,
                "globe_marker": None,
            },
            {
                "id": "learning_objectives",
                "chapter": "intro",
                "narration_text": (
                    "By the end of this lesson you will configure your workspace cleanly, "
                    "avoid common permission pitfalls, and verify every output step by step."
                ),
                "visual": {
                    "kind": "title_card",
                    "source": None,
                    "prompt": None,
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": [
                            "LEARNING OBJECTIVES",
                            "Configure workspace, apply safe defaults, verify output",
                        ],
                        "purpose": "objectives",
                    }
                ],
                "on_screen_text": "Learning Objectives",
                "severity": None,
                "globe_marker": None,
            },
            {
                "id": "task1_step_open",
                "chapter": "task_configure",
                "narration_text": (
                    "First, open the main configuration workspace and select the target project profile "
                    "from the top navigation bar so your edits stay isolated."
                ),
                "visual": {
                    "kind": "screen_recording",
                    "source": rec_1,
                    "prompt": "Cursor selecting project profile in workspace toolbar.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": ["OPEN TARGET PROFILE", "Select the active project from the top bar"],
                        "purpose": "step",
                    }
                ],
                "on_screen_text": "Workspace > Project Profile",
                "severity": None,
                "globe_marker": None,
            },
            {
                "id": "task1_step_configure",
                "chapter": "task_configure",
                "narration_text": (
                    "Next, verify the required settings panel and confirm read-write permissions. "
                    "Never skip validation before saving changes to a shared environment."
                ),
                "visual": {
                    "kind": "screenshot",
                    "source": shot_1,
                    "prompt": "Settings dialog highlighting validation toggle.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": ["CHECK PERMISSIONS BEFORE SAVING", "Unvalidated edits can break shared runs"],
                        "purpose": "warning",
                    }
                ],
                "on_screen_text": "Settings > Validation Toggle",
                "severity": None,
                "globe_marker": None,
            },
            {
                "id": "task1_checkpoint",
                "chapter": "task_configure",
                "narration_text": (
                    "Checkpoint: your workspace profile is active, permissions are confirmed, "
                    "and configuration checks report zero errors."
                ),
                "visual": {
                    "kind": "title_card",
                    "source": None,
                    "prompt": None,
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": ["CHECKPOINT — SETUP COMPLETE", "Profile active and settings validated"],
                        "purpose": "checkpoint",
                    }
                ],
                "on_screen_text": "Checkpoint 1 Complete",
                "severity": None,
                "globe_marker": None,
            },
            {
                "id": "task2_step_verify",
                "chapter": "task_verify",
                "narration_text": (
                    "Now run the built-in verification pass from the command bar and inspect "
                    "the status output to confirm every artifact passed."
                ),
                "visual": {
                    "kind": "screen_recording",
                    "source": rec_2,
                    "prompt": "Terminal running verification command and displaying green status.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": ["RUN VERIFICATION PASS", "Confirm exit code zero and green output"],
                        "purpose": "step",
                    }
                ],
                "on_screen_text": "Verify > All Checks Passed",
                "severity": None,
                "globe_marker": None,
            },
            {
                "id": "task2_summary",
                "chapter": "task_verify",
                "narration_text": (
                    "Summary: you ran the verification command and confirmed the generated report "
                    "matches every expected output artifact."
                ),
                "visual": {
                    "kind": "title_card",
                    "source": None,
                    "prompt": None,
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": ["CHAPTER SUMMARY", "Verification pass confirmed all outputs"],
                        "purpose": "summary",
                    }
                ],
                "on_screen_text": "Chapter 2 Summary",
                "severity": None,
                "globe_marker": None,
            },
            {
                "id": "closing_next_steps",
                "chapter": "closing",
                "narration_text": (
                    "As your next steps, apply this checklist on a sandbox project first, "
                    "bookmark the reference docs, and review the troubleshooting guide before deploying."
                ),
                "visual": {
                    "kind": "title_card",
                    "source": None,
                    "prompt": None,
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": ["NEXT STEPS", "Practice in a sandbox project and review reference docs"],
                        "purpose": "next_steps",
                    }
                ],
                "on_screen_text": "Next Steps",
                "severity": None,
                "globe_marker": None,
            },
        ]

        return {
            "title": request.title,
            "template": "training",
            "voice": {"name": request.voice.name, "gender": request.voice.gender},
            "chapters": [
                {"id": "intro", "title": "Introduction & Objectives", "segment_ids": ["title_intro", "learning_objectives"]},
                {
                    "id": "task_configure",
                    "title": "Configure Workspace",
                    "segment_ids": ["task1_step_open", "task1_step_configure", "task1_checkpoint"],
                },
                {
                    "id": "task_verify",
                    "title": "Run Verification",
                    "segment_ids": ["task2_step_verify", "task2_summary"],
                },
                {"id": "closing", "title": "Next Steps", "segment_ids": ["closing_next_steps"]},
            ],
            "segments": segments,
            "asset_requests": asset_requests,
            "youtube": {
                "description_draft": f"Step-by-step training guide for {request.title}. Covers setup, safety checks, and verification.",
                "tags": ["training", "tutorial", "workflow", "howto"],
            },
            "government_warnings": "none_found",
        }

    def _build_btm_plan(self, request: GenerationRequest) -> dict[str, Any]:
        topic = _short_topic(request.prompt, max_words=10)
        clip_paths = _all_source_paths(request, "clip")
        host_src = clip_paths[0] if len(clip_paths) >= 1 else None
        globe_src = clip_paths[1] if len(clip_paths) >= 2 else host_src

        asset_requests: list[dict[str, str]] = []
        if host_src is None:
            asset_requests.append(
                {
                    "id": "ar_host_main",
                    "kind": "host_clip",
                    "for_segment": "cyber_context_a",
                    "detail": "10s composed masked-host studio clip for low-severity transitions.",
                }
            )
        if globe_src is None:
            asset_requests.append(
                {
                    "id": "ar_globe_loop",
                    "kind": "globe",
                    "for_segment": "war_context",
                    "detail": "10s dark editorial globe rotation clip for regional briefings.",
                }
            )

        segments = [
            # Chapter 1: Cyber Threats & Attacks
            {
                "id": "cyber_headline",
                "chapter": "cyber_threats",
                "narration_text": (
                    f"Starting today's briefing on {topic}. CISA added an actively exploited edge-router flaw "
                    "to its Known Exploited Vulnerabilities catalog, requiring federal agencies to patch."
                ),
                "visual": {
                    "kind": "headline_card",
                    "source": None,
                    "prompt": None,
                    "source_name": "CISA KEV Catalog",
                    "source_url": "https://www.cisa.gov/known-exploited-vulnerabilities-catalog",
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": ["CISA — EXPLOITED EDGE FLAW", "Active exploitation confirmed; patch required"],
                        "purpose": "headline",
                    }
                ],
                "on_screen_text": "CISA KEV Advisory",
                "severity": 4,
                "globe_marker": {"place": "Washington, D.C.", "lat": 38.9072, "lon": -77.0369, "marker_theme": "red"},
            },
            {
                "id": "cyber_context_a",
                "chapter": "cyber_threats",
                "narration_text": "Defenders should audit exposed management interfaces first and confirm firmware builds against vendor checksums.",
                "visual": {
                    "kind": "host_clip",
                    "source": host_src,
                    "prompt": "Calm, composed masked host delivering defensive checklist with one measured gesture.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": "tight_left+push_in",
                },
                "cards": [
                    {"lines": ["DEFENSE CHECKLIST", "Audit external management ports immediately"], "purpose": "info"}
                ],
                "on_screen_text": "Audit Exposed Ports",
                "severity": 2,
                "globe_marker": {"place": "Frankfurt, Germany", "lat": 50.1109, "lon": 8.6821, "marker_theme": "bluegreen"},
            },
            {
                "id": "cyber_context_b",
                "chapter": "cyber_threats",
                "narration_text": "Secondary scanning spikes usually follow public proof-of-concept disclosures within hours across perimeter appliances.",
                "visual": {
                    "kind": "host_clip",
                    "source": host_src,
                    "prompt": "Calm, composed masked host continuing threat context with one measured gesture.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": "tight_right+pull_out",
                },
                "cards": [],
                "on_screen_text": "Watch Perimeter Logs",
                "severity": 2,
                "globe_marker": {"place": "London, UK", "lat": 51.5072, "lon": -0.1276, "marker_theme": "red"},
            },
            # Chapter 2: Government Warnings
            {
                "id": "gov_advisory",
                "chapter": "government_warnings",
                "narration_text": (
                    "In government warnings, national cyber agencies issued a joint bulletin highlighting "
                    "credential-stuffing campaigns targeting municipal water and transit portals."
                ),
                "visual": {
                    "kind": "headline_card",
                    "source": None,
                    "prompt": None,
                    "source_name": "Joint CISA-FBI Advisory",
                    "source_url": "https://www.cisa.gov/news-events/cybersecurity-advisories",
                    "treatment_hint": None,
                },
                "cards": [
                    {
                        "lines": ["GOVERNMENT WARNING — PUBLIC UTILITIES", "Enable phishing-resistant MFA on remote access"],
                        "purpose": "headline",
                    }
                ],
                "on_screen_text": "Joint Utility Advisory",
                "severity": 3,
                "globe_marker": {"place": "Ottawa, Canada", "lat": 45.4215, "lon": -75.6972, "marker_theme": "blue"},
            },
            # Chapter 3: War Reports
            {
                "id": "war_headline",
                "chapter": "war_reports",
                "narration_text": (
                    "Turning to war reports, overnight drone and missile exchanges disrupted regional power "
                    "substations while emergency crews worked to restore grid stability."
                ),
                "visual": {
                    "kind": "headline_card",
                    "source": None,
                    "prompt": None,
                    "source_name": "Reuters World Desk",
                    "source_url": "https://www.reuters.com/world/",
                    "treatment_hint": None,
                },
                "cards": [
                    {"lines": ["REGIONAL GRID DISRUPTION", "Emergency crews restoring substation capacity"], "purpose": "headline"}
                ],
                "on_screen_text": "War Reports — Grid Status",
                "severity": 4,
                "globe_marker": {"place": "Kyiv, Ukraine", "lat": 50.4501, "lon": 30.5234, "marker_theme": "red"},
            },
            {
                "id": "war_context",
                "chapter": "war_reports",
                "narration_text": "Shipping corridors nearby remain under elevated maritime insurance advisories through the week.",
                "visual": {
                    "kind": "globe",
                    "source": globe_src,
                    "prompt": "Editorial globe highlighting maritime transit corridor.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": "tight_center+speed_1.15",
                },
                "cards": [],
                "on_screen_text": "Maritime Advisory Corridor",
                "severity": 2,
                "globe_marker": {"place": "Bab el-Mandeb", "lat": 12.5833, "lon": 43.3333, "marker_theme": "red"},
            },
            # Chapter 4: Earthquakes
            {
                "id": "quake_headline",
                "chapter": "earthquakes",
                "narration_text": (
                    "In seismic activity, USGS recorded a magnitude 5.8 earthquake offshore in the Pacific Rim "
                    "with no tsunami warning issued for coastal communities."
                ),
                "visual": {
                    "kind": "headline_card",
                    "source": None,
                    "prompt": None,
                    "source_name": "USGS Earthquake Hazards",
                    "source_url": "https://earthquake.usgs.gov/earthquakes/map/",
                    "treatment_hint": None,
                },
                "cards": [
                    {"lines": ["M 5.8 OFFSHORE EARTHQUAKE", "USGS — No tsunami warning issued"], "purpose": "headline"}
                ],
                "on_screen_text": "USGS M 5.8 Report",
                "severity": 3,
                "globe_marker": {"place": "Sendai Offshore, Japan", "lat": 38.2682, "lon": 141.9000, "marker_theme": "amber"},
            },
            {
                "id": "quake_context",
                "chapter": "earthquakes",
                "narration_text": "Local stations logged light aftershocks and confirmed rail lines resumed standard operations.",
                "visual": {
                    "kind": "globe",
                    "source": globe_src,
                    "prompt": "Editorial globe highlighting Pacific Rim monitoring stations.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": "full+pull_out",
                },
                "cards": [],
                "on_screen_text": "Aftershock Monitoring",
                "severity": 1,
                "globe_marker": {"place": "Tokyo, Japan", "lat": 35.6762, "lon": 139.6503, "marker_theme": "amber"},
            },
            # Chapter 5: Positive / Good Vibes
            {
                "id": "positive_a",
                "chapter": "positive_good_vibes",
                "narration_text": "Closing on good news: volunteer mesh-radio teams finished installing solar repeaters across twelve rural mountain towns.",
                "visual": {
                    "kind": "host_clip",
                    "source": host_src,
                    "prompt": "Calm, composed masked host closing briefing with one measured gesture.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": "tight_center+mirror",
                },
                "cards": [
                    {"lines": ["COMMUNITY RESILIENCE", "Solar mesh repeaters online across 12 towns"], "purpose": "positive"}
                ],
                "on_screen_text": "Community Solar Mesh",
                "severity": 1,
                "globe_marker": {"place": "Asheville, USA", "lat": 35.5951, "lon": -82.5515, "marker_theme": "green"},
            },
            {
                "id": "positive_b",
                "chapter": "positive_good_vibes",
                "narration_text": "That wraps tonight's briefing. Stay curious, verify primary sources, and check back tomorrow.",
                "visual": {
                    "kind": "host_clip",
                    "source": host_src,
                    "prompt": "Calm, composed masked host signing off with one measured gesture.",
                    "source_name": None,
                    "source_url": None,
                    "treatment_hint": "tight_left+speed_0.85",
                },
                "cards": [],
                "on_screen_text": "Verify Primary Sources",
                "severity": 1,
                "globe_marker": {"place": "Geneva, Switzerland", "lat": 46.2044, "lon": 6.1432, "marker_theme": "green"},
            },
        ]

        return {
            "title": request.title,
            "template": "behind-the-mask",
            "voice": {"name": request.voice.name, "gender": request.voice.gender},
            "chapters": [
                {
                    "id": "cyber_threats",
                    "title": "Cyber Threats & Attacks",
                    "segment_ids": ["cyber_headline", "cyber_context_a", "cyber_context_b"],
                },
                {
                    "id": "government_warnings",
                    "title": "Government Warnings",
                    "segment_ids": ["gov_advisory"],
                },
                {
                    "id": "war_reports",
                    "title": "War Reports",
                    "segment_ids": ["war_headline", "war_context"],
                },
                {
                    "id": "earthquakes",
                    "title": "Earthquakes",
                    "segment_ids": ["quake_headline", "quake_context"],
                },
                {
                    "id": "positive_good_vibes",
                    "title": "Positive / Good Vibes",
                    "segment_ids": ["positive_a", "positive_b"],
                },
            ],
            "segments": segments,
            "asset_requests": asset_requests,
            "youtube": {
                "description_draft": (
                    f"{request.title}: daily editorial roundup covering cyber advisories, "
                    "government warnings, conflict updates, seismic activity, and community resilience. "
                    "All items cite primary public sources."
                ),
                "tags": ["cybersecurity", "briefing", "earthquakes", "world news", "editorial"],
            },
            "government_warnings": "present",
        }

    def _build_short_plan(self, request: GenerationRequest) -> dict[str, Any]:
        topic = _short_topic(request.prompt, max_words=10)
        host_src = _first_source_path(request, "clip")
        asset_requests: list[dict[str, str]] = []
        if host_src is None:
            asset_requests.append(
                {
                    "id": "ar_short_host",
                    "kind": "host_clip",
                    "for_segment": "short_hook",
                    "detail": "10s vertical 1080x1920 clip of a calm, composed host with one measured gesture.",
                }
            )
        return {
            "title": request.title,
            "template": "short",
            "voice": {"name": request.voice.name, "gender": request.voice.gender},
            "chapters": [
                {
                    "id": "single_story",
                    "title": request.title,
                    "segment_ids": ["short_hook", "short_headline", "short_takeaway"],
                }
            ],
            "segments": [
                {
                    "id": "short_hook",
                    "chapter": "single_story",
                    "narration_text": f"Quick verified update on {topic} straight from today's primary incident bulletin.",
                    "visual": {
                        "kind": "host_clip",
                        "source": host_src,
                        "prompt": "Vertical 1080x1920 shot of a calm, composed host making one measured gesture.",
                        "source_name": None,
                        "source_url": None,
                        "treatment_hint": "tight_left+push_in",
                    },
                    "cards": [{"lines": [request.title.upper(), "Verified briefing"], "purpose": "info"}],
                    "on_screen_text": "Verified Update",
                    "severity": 2,
                    "globe_marker": {"place": "Washington, D.C.", "lat": 38.9072, "lon": -77.0369, "marker_theme": "bluegreen"},
                },
                {
                    "id": "short_headline",
                    "chapter": "single_story",
                    "narration_text": "Official status pages confirmed intermittent disruption while engineers published mitigation guidance.",
                    "visual": {
                        "kind": "headline_card",
                        "source": None,
                        "prompt": None,
                        "source_name": "CISA Advisories",
                        "source_url": "https://www.cisa.gov/news-events/cybersecurity-advisories",
                        "treatment_hint": None,
                    },
                    "cards": [{"lines": ["PRIMARY SOURCE CONFIRMED", "Follow published mitigation steps"], "purpose": "headline"}],
                    "on_screen_text": "Source: CISA",
                    "severity": 3,
                    "globe_marker": {"place": "Washington, D.C.", "lat": 38.9072, "lon": -77.0369, "marker_theme": "red"},
                },
                {
                    "id": "short_takeaway",
                    "chapter": "single_story",
                    "narration_text": "Check official notices before acting and keep reference logs handy.",
                    "visual": {
                        "kind": "host_clip",
                        "source": host_src,
                        "prompt": "Vertical 1080x1920 shot of a calm, composed host finishing with one measured gesture.",
                        "source_name": None,
                        "source_url": None,
                        "treatment_hint": "tight_right+pull_out",
                    },
                    "cards": [],
                    "on_screen_text": "Verify Primary Notices",
                    "severity": 1,
                    "globe_marker": {"place": "Washington, D.C.", "lat": 38.9072, "lon": -77.0369, "marker_theme": "bluegreen"},
                },
            ],
            "asset_requests": asset_requests,
            "youtube": {
                "description_draft": f"{request.title} — verified single-story briefing citing primary public notices.",
                "tags": ["briefing", "verified", "shorts"],
            },
            "government_warnings": "none_found",
        }

    def _build_reel_plan(self, request: GenerationRequest) -> dict[str, Any]:
        topic = _short_topic(request.prompt, max_words=10)
        clip_src = _first_source_path(request, "clip")
        asset_requests: list[dict[str, str]] = []
        if clip_src is None:
            asset_requests.append(
                {
                    "id": "ar_reel_clip",
                    "kind": "host_clip",
                    "for_segment": "reel_open",
                    "detail": "10s vertical 1080x1920 clip for multi-angle reel assembly.",
                }
            )
        return {
            "title": request.title,
            "template": "reel",
            "voice": {"name": request.voice.name, "gender": request.voice.gender},
            "chapters": [
                {
                    "id": "reel_main",
                    "title": request.title,
                    "segment_ids": ["reel_open", "reel_mid", "reel_close"],
                }
            ],
            "segments": [
                {
                    "id": "reel_open",
                    "chapter": "reel_main",
                    "narration_text": f"Here is what matters right now about {topic} in thirty seconds.",
                    "visual": {
                        "kind": "host_clip",
                        "source": clip_src,
                        "prompt": "Vertical presenter opening hook.",
                        "source_name": None,
                        "source_url": None,
                        "treatment_hint": "tight_left+push_in",
                    },
                    "cards": [{"lines": [request.title.upper(), "Key facts in 30 seconds"], "purpose": "info"}],
                    "on_screen_text": request.title,
                    "severity": None,
                    "globe_marker": None,
                },
                {
                    "id": "reel_mid",
                    "chapter": "reel_main",
                    "narration_text": "Every angle switches cleanly so nothing repeats and every claim stays readable.",
                    "visual": {
                        "kind": "host_clip",
                        "source": clip_src,
                        "prompt": "Vertical presenter mid angle.",
                        "source_name": None,
                        "source_url": None,
                        "treatment_hint": "tight_right+pull_out",
                    },
                    "cards": [],
                    "on_screen_text": "Clean Multi-Angle Cuts",
                    "severity": None,
                    "globe_marker": None,
                },
                {
                    "id": "reel_close",
                    "chapter": "reel_main",
                    "narration_text": "Follow along for the full verified episode tonight.",
                    "visual": {
                        "kind": "host_clip",
                        "source": clip_src,
                        "prompt": "Vertical presenter closing call.",
                        "source_name": None,
                        "source_url": None,
                        "treatment_hint": "tight_center+mirror",
                    },
                    "cards": [],
                    "on_screen_text": "Full Briefing Tonight",
                    "severity": None,
                    "globe_marker": None,
                },
            ],
            "asset_requests": asset_requests,
            "youtube": {
                "description_draft": f"{request.title} — vertical briefing reel.",
                "tags": ["reel", "briefing", "vertical"],
            },
            "government_warnings": "none_found",
        }

    def _build_longform_plan(self, request: GenerationRequest) -> dict[str, Any]:
        """Deterministically size a structured multi-chapter long-form plan (15-30m baseline, 2+ hr capable) at ~140 wpm."""
        voice = {"name": request.voice.name, "gender": request.voice.gender}
        target_words = max(120, int(round(request.target_minutes * 140.0)))
        if request.target_minutes <= 30.0:
            num_chapters = max(2, min(10, int(round(request.target_minutes / 3.0)) + 1))
        else:
            num_chapters = max(10, min(36, int(round(request.target_minutes / 5.0))))

        # Extract concise topical keywords from user prompt so generated chapters & cards reflect it
        clean_prompt = re.sub(r"\s+", " ", request.prompt).strip()
        short_topic = request.title.strip()
        prompt_excerpt = clean_prompt[:120].rstrip(".,;:")

        chapter_themes = [
            ("Opening Overview & Core Thesis", "Set context and clarify what the viewer will walk away with."),
            ("Foundations & Key Architecture", "Break down the essential building blocks in plain terms."),
            ("Step-by-Step Workflow in Practice", "Walk through concrete operational execution from start to finish."),
            ("Real-World Scenarios & Edge Cases", "Examine practical trade-offs, failure modes, and safeguards."),
            ("Performance, Reliability & Verification", "Measure outcomes objectively and confirm repeatable quality."),
            ("Automation & Scaling Patterns", "Turn manual procedures into deterministic, repeatable pipelines."),
            ("Common Pitfalls & How to Avoid Them", "Identify subtle traps early and enforce guardrails."),
            ("Advanced Tuning & Optimization", "Refine pacing, framing, and output quality for production."),
            ("Field Checklist & Operational Readiness", "Verify every prerequisite before shipping to production."),
            ("Summary, Takeaways & Next Steps", "Recap the key decisions and outline immediate next actions."),
        ]

        chosen_chapters: list[tuple[str, str, str]] = []
        for idx in range(num_chapters):
            if idx == 0:
                title_c, focus_c = chapter_themes[0]
            elif idx == num_chapters - 1:
                title_c, focus_c = chapter_themes[-1]
            else:
                base_t, focus_c = chapter_themes[1 + ((idx - 1) % (len(chapter_themes) - 2))]
                cycle = (idx - 1) // (len(chapter_themes) - 2)
                title_c = f"{base_t} (Part {cycle + 1})" if cycle > 0 else base_t
            chosen_chapters.append((f"ch_{idx + 1:02d}", title_c, focus_c))

        # Target ~42-55 words per segment (15 min -> ~50 segs, 30 min -> ~100 segs, 120 min -> ~305 segs)
        target_wps = 42.0 if request.target_minutes <= 35.0 else 55.0
        total_segments = max(num_chapters * 2, int(round(target_words / target_wps)))
        base_per_ch, rem = divmod(total_segments, num_chapters)
        words_per_seg = max(22, int(round(target_words / float(total_segments))))

        webcam_clips = list(request.webcam_clips)
        treatment_cycle = (
            "tight_center push_in",
            "tight_left pull_out",
            "tight_right push_in",
            "full pull_out speed=0.92",
            "tight_center push_in mirror",
            "tight_left speed=1.08",
            "tight_right pull_out mirror",
            "full push_in",
        )

        # Sentence pool used to hit the exact target word budget cleanly and deterministically
        filler_sentences = [
            f"In {short_topic}, every stage builds directly on verified inputs so nothing drifts under deadline.",
            f"Focus on {prompt_excerpt} with clear milestones and measurable checkpoints at each transition.",
            "Breaking complex topics into crisp visual beats keeps viewers engaged without stalling on a static frame.",
            "Consistent framing, readable callouts, and steady narration pacing make long-form episodes effortless to follow.",
            "Verify every claim, asset, and transition before moving forward so final assembly remains completely deterministic.",
            "Keep each chapter focused on one clear decision, one concrete workflow, and one practical takeaway.",
        ]

        def _make_narration(lead: str, goal_words: int, seed_idx: int) -> str:
            parts = [lead.strip()]
            w_count = len(parts[0].split())
            k = 0
            while w_count < goal_words:
                sent = filler_sentences[(seed_idx + k) % len(filler_sentences)]
                parts.append(sent)
                w_count += len(sent.split())
                k += 1
            words_list = " ".join(parts).split()
            if len(words_list) > goal_words + 6:
                words_list = words_list[:goal_words]
                if not words_list[-1].endswith((".", "!", "?")):
                    words_list[-1] = words_list[-1].rstrip(",;:") + "."
            return " ".join(words_list)

        chapters_out: list[dict[str, Any]] = []
        segments_out: list[dict[str, Any]] = []
        seg_global = 0
        webcam_uses = 0

        for ch_idx, (ch_id, ch_title, ch_focus) in enumerate(chosen_chapters):
            n_segs = base_per_ch + (1 if ch_idx < rem else 0)
            ch_sids: list[str] = []

            for local_idx in range(n_segs):
                seg_global += 1
                sid = f"ch{ch_idx + 1:02d}_s{local_idx + 1:02d}"
                ch_sids.append(sid)

                is_very_first = (ch_idx == 0 and local_idx == 0)
                is_very_last = (ch_idx == num_chapters - 1 and local_idx == n_segs - 1)
                use_webcam = bool(webcam_clips) and (
                    (ch_idx == 0 and local_idx == 1)
                    or (ch_idx > 0 and local_idx == 0)
                    or is_very_last
                    or (local_idx % 3 == 2)
                )

                if is_very_first:
                    v_kind = "title_card"
                    v_source = None
                    v_prompt = f"Clean editorial studio title card for {short_topic}."
                    t_hint = "push_in"
                    purpose = "title"
                    card_lines = [short_topic.upper(), f"Chapter 1 — {ch_title}"]
                    lead = f"Welcome to {short_topic}. {ch_focus}"
                elif use_webcam:
                    v_kind = "webcam_clip"
                    v_source = webcam_clips[webcam_uses % len(webcam_clips)]
                    v_prompt = f"Workstation webcam presenter beat {webcam_uses + 1} discussing {ch_title}."
                    t_hint = treatment_cycle[webcam_uses % len(treatment_cycle)]
                    webcam_uses += 1
                    purpose = "summary" if is_very_last else "presenter"
                    card_lines = [ch_title.upper(), f"Presenter Note — Part {ch_idx + 1}"]
                    lead = (
                        f"Wrapping up {short_topic}, here are the essential takeaways from {ch_title}."
                        if is_very_last
                        else f"Now let us look directly at {ch_title}: {ch_focus}"
                    )
                elif local_idx % 2 == 1:
                    v_kind = "slide_card"
                    v_source = None
                    v_prompt = f"High-contrast modern studio visual illustrating {ch_title} for {short_topic}."
                    t_hint = "push_in" if (seg_global % 2 == 0) else "pull_out"
                    purpose = "slide"
                    card_lines = [
                        ch_title,
                        f"Key focus: {ch_focus}",
                        f"Topic scope: {short_topic}",
                        f"Section {ch_idx + 1}.{local_idx + 1} verified workflow checkpoint",
                    ]
                    lead = f"In section {ch_idx + 1} point {local_idx + 1}, we examine {ch_title}. {ch_focus}"
                else:
                    v_kind = "callout_card"
                    v_source = None
                    v_prompt = f"Editorial visual plate highlighting core insight {ch_idx + 1}.{local_idx + 1} for {ch_title}."
                    t_hint = "pull_out" if (seg_global % 2 == 0) else "push_in"
                    purpose = "summary" if is_very_last else "callout"
                    card_lines = [
                        f"TAKEAWAY {ch_idx + 1}.{local_idx + 1} — {ch_title.upper()}",
                        f"Checkpoint {seg_global}: {ch_focus}",
                    ]
                    lead = f"The critical principle in {ch_title} part {local_idx + 1} is disciplined execution. {ch_focus}"

                narration = _make_narration(lead, words_per_seg, seg_global)
                segments_out.append(
                    {
                        "id": sid,
                        "chapter": ch_id,
                        "narration_text": narration,
                        "visual": {
                            "kind": v_kind,
                            "source": v_source,
                            "prompt": v_prompt,
                            "source_name": None,
                            "source_url": None,
                            "treatment_hint": t_hint,
                        },
                        "cards": [{"lines": card_lines, "purpose": purpose}],
                        "on_screen_text": ch_title,
                        "severity": None,
                        "globe_marker": None,
                    }
                )

            chapters_out.append({"id": ch_id, "title": ch_title, "segment_ids": ch_sids})

        return {
            "title": request.title,
            "template": "longform",
            "voice": voice,
            "chapters": chapters_out,
            "segments": segments_out,
            "asset_requests": [],
            "youtube": {
                "description_draft": f"{request.title} — {prompt_excerpt}.",
                "tags": ["cutforge", "longform", "studio"],
            },
            "government_warnings": "none_found",
        }

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
        user_message_override: str | None = None,
    ) -> ProviderResult:
        if request.template == "training":
            plan = self._build_training_plan(request)
        elif request.template == "behind-the-mask":
            plan = self._build_btm_plan(request)
        elif request.template == "short":
            plan = self._build_short_plan(request)
        elif request.template == "longform":
            plan = self._build_longform_plan(request)
        else:
            plan = self._build_reel_plan(request)

        if request.presenter_id:
            plan["presenter_id"] = request.presenter_id

        raw = json.dumps(plan, indent=2)
        in_tok = max(1, len(system_template.split()) + len(request.prompt.split()))
        out_tok = max(1, len(raw.split()))
        return ProviderResult(
            raw_text=raw,
            parsed=plan,
            parse_error=None,
            provider=self.name,
            model=self.model,
            usage={"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
        )


def get_provider(name: str | None = None, *, model: str | None = None) -> BaseProvider:
    chosen = (name or DEFAULT_PROVIDER).strip().lower()
    if chosen == "chatgpt":
        chosen = "openai"
    elif chosen == "lm-studio":
        chosen = "lmstudio"
    elif chosen in ("amd", "amd_cloud"):
        chosen = "amd-cloud"
    elif chosen in ("gcp", "vertex", "google_cloud"):
        chosen = "google-cloud"
    if chosen not in VALID_PROVIDERS:
        raise ProviderError(f"Unknown provider {chosen!r}; expected one of: {', '.join(VALID_PROVIDERS)}.")
    if chosen in ("local", "ollama"):
        return OllamaProvider(model=model, provider_name=chosen)
    if chosen == "lmstudio":
        return LMStudioProvider(model=model)
    if chosen == "amd-cloud":
        return AMDCloudProvider(model=model)
    if chosen == "google-cloud":
        return GoogleCloudProvider(model=model)
    if chosen == "gemini":
        return GeminiProvider(model=model)
    if chosen == "claude":
        return ClaudeProvider(model=model)
    if chosen == "openai":
        return OpenAIProvider(model=model)
    if chosen == "muse":
        return MuseProvider(model=model)
    return MockProvider()


def assert_provider_ready(provider: BaseProvider | str) -> None:
    """Refuse generation before creating any draft if a real provider lacks valid credentials."""
    impl = provider if isinstance(provider, BaseProvider) else get_provider(provider)
    if impl.name == "mock":
        return
    if hasattr(impl, "_resolve_auth_headers"):
        impl._resolve_auth_headers()  # type: ignore[attr-defined]


def generate(
    request: GenerationRequest,
    system_template: str,
    *,
    provider: BaseProvider | str | None = None,
    repair_errors: list[str] | None = None,
    previous_raw: str | None = None,
    user_message_override: str | None = None,
) -> ProviderResult:
    """Unified provider entry point: `generate(request, system_template) -> ProviderResult`."""
    impl = provider if isinstance(provider, BaseProvider) else get_provider(provider or request.provider)
    if user_message_override is not None:
        return impl.generate(
            request,
            system_template,
            repair_errors=repair_errors,
            previous_raw=previous_raw,
            user_message_override=user_message_override,
        )
    return impl.generate(
        request,
        system_template,
        repair_errors=repair_errors,
        previous_raw=previous_raw,
    )
