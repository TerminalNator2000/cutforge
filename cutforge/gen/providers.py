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
    ) -> ProviderResult:
        raise NotImplementedError


class GeminiProvider(BaseProvider):
    """Google Gemini generateContent REST provider (default for CutForge v2)."""

    name = "gemini"

    def __init__(self, *, model: str | None = None, base_url: str | None = None) -> None:
        self.model = model or os.environ.get("CUTFORGE_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.base_url = (base_url or os.environ.get("CUTFORGE_GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL).rstrip("/")

    def _resolve_auth_headers(self) -> tuple[dict[str, str], tuple[str, ...]]:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if api_key:
            return {"x-goog-api-key": api_key}, (api_key,)
        access_token = os.environ.get("GEMINI_ACCESS_TOKEN")
        if access_token:
            return {"Authorization": f"Bearer {access_token}"}, (access_token,)
        raise ProviderAuthError(
            "Gemini credentials not found. Provision Gemini in your environment or set "
            "GEMINI_API_KEY (or GOOGLE_API_KEY / GEMINI_ACCESS_TOKEN), or use --provider mock / --provider claude."
        )

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        user_msg = _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)

        payload = {
            "systemInstruction": {"parts": [{"text": system_template}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        data = _post_json_with_retry(url, auth_headers, payload, secrets_to_redact=secrets)

        candidates = data.get("candidates") or []
        text_parts: list[str] = []
        if candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content") or {}
            for part in content.get("parts") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
        raw_text = "\n".join(text_parts).strip()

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
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderAuthError(
                "ANTHROPIC_API_KEY is not set in the environment. Set ANTHROPIC_API_KEY or use --provider gemini / mock."
            )
        return {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
        }, (api_key,)

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
    ) -> ProviderResult:
        auth_headers, secrets = self._resolve_auth_headers()
        url = f"{self.base_url}/v1/messages"
        user_msg = _build_user_message(request, repair_errors=repair_errors, previous_raw=previous_raw)

        payload = {
            "model": self.model,
            "max_tokens": 8192,
            "system": system_template,
            "messages": [{"role": "user", "content": user_msg}],
        }
        data = _post_json_with_retry(url, auth_headers, payload, secrets_to_redact=secrets)

        text_parts: list[str] = []
        for block in data.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        raw_text = "\n".join(text_parts).strip()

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

    def generate(
        self,
        request: GenerationRequest,
        system_template: str,
        *,
        repair_errors: list[str] | None = None,
        previous_raw: str | None = None,
    ) -> ProviderResult:
        if request.template == "training":
            plan = self._build_training_plan(request)
        elif request.template == "behind-the-mask":
            plan = self._build_btm_plan(request)
        elif request.template == "short":
            plan = self._build_short_plan(request)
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


def get_provider(name: str | None = None) -> BaseProvider:
    chosen = (name or DEFAULT_PROVIDER).strip().lower()
    if chosen not in VALID_PROVIDERS:
        raise ProviderError(f"Unknown provider {chosen!r}; expected one of: {', '.join(VALID_PROVIDERS)}.")
    if chosen == "gemini":
        return GeminiProvider()
    if chosen == "claude":
        return ClaudeProvider()
    return MockProvider()


def generate(
    request: GenerationRequest,
    system_template: str,
    *,
    provider: BaseProvider | str | None = None,
    repair_errors: list[str] | None = None,
    previous_raw: str | None = None,
) -> ProviderResult:
    """Unified provider entry point: `generate(request, system_template) -> ProviderResult`."""
    impl = provider if isinstance(provider, BaseProvider) else get_provider(provider or request.provider)
    return impl.generate(
        request,
        system_template,
        repair_errors=repair_errors,
        previous_raw=previous_raw,
    )
