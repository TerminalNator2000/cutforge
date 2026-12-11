"""Local Provider API Key secrets store, masking, precedence, and connection tests (v2.9.0).

Security & storage rules:
- Keys live ONLY in the OS-local CutForge user config/app-data directory
  (`%LOCALAPPDATA%\\CutForge\\provider_keys.json` on Windows,
   `~/Library/Application Support/CutForge/provider_keys.json` on macOS,
   `~/.local/share/cutforge/provider_keys.json` on Linux — or `CUTFORGE_APP_DATA_DIR`),
  with owner-only file permissions (`0o600` on POSIX).
- Keys are NEVER written to any project folder, `project.json`, `bank/bank.db`,
  draft folder, build report, app log, or export.
- Precedence: environment variables override stored Settings keys.
- Masked display NEVER reveals more than the last 4 characters.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .youtube_upload import get_local_app_data_dir


ANTHROPIC_API_VERSION = "2023-06-01"

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_CLAUDE_BASE_URL = "https://api.anthropic.com"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com"
DEFAULT_MUSE_BASE_URL = "https://api.muse.ai"


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    env_vars: tuple[str, ...]
    default_base_url: str
    base_url_env_vars: tuple[str, ...]
    supports_base_url: bool = False
    supports_model: bool = False
    supports_project_location: bool = False
    api_key_optional: bool = False
    model_env_vars: tuple[str, ...] = ()
    project_env_vars: tuple[str, ...] = ()
    location_env_vars: tuple[str, ...] = ()


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        id="gemini",
        label="Gemini",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_ACCESS_TOKEN"),
        default_base_url=DEFAULT_GEMINI_BASE_URL,
        base_url_env_vars=("CUTFORGE_GEMINI_BASE_URL",),
        supports_base_url=False,
    ),
    "claude": ProviderSpec(
        id="claude",
        label="Claude (Anthropic)",
        env_vars=("ANTHROPIC_API_KEY",),
        default_base_url=DEFAULT_CLAUDE_BASE_URL,
        base_url_env_vars=("CUTFORGE_CLAUDE_BASE_URL",),
        supports_base_url=False,
    ),
    "openai": ProviderSpec(
        id="openai",
        label="ChatGPT (OpenAI)",
        env_vars=("OPENAI_API_KEY",),
        default_base_url=DEFAULT_OPENAI_BASE_URL,
        base_url_env_vars=("CUTFORGE_OPENAI_BASE_URL",),
        supports_base_url=False,
    ),
    "muse": ProviderSpec(
        id="muse",
        label="Muse",
        env_vars=("MUSE_API_KEY",),
        default_base_url=DEFAULT_MUSE_BASE_URL,
        base_url_env_vars=("MUSE_BASE_URL", "CUTFORGE_MUSE_BASE_URL"),
        supports_base_url=True,
    ),
    "amd-cloud": ProviderSpec(
        id="amd-cloud",
        label="AMD Cloud",
        env_vars=("AMD_CLOUD_API_KEY",),
        default_base_url="",
        base_url_env_vars=("AMD_CLOUD_BASE_URL", "CUTFORGE_AMD_CLOUD_BASE_URL"),
        supports_base_url=True,
        supports_model=True,
        api_key_optional=True,
        model_env_vars=("AMD_CLOUD_MODEL", "CUTFORGE_AMD_CLOUD_MODEL"),
    ),
    "google-cloud": ProviderSpec(
        id="google-cloud",
        label="Google Cloud",
        env_vars=("GOOGLE_CLOUD_API_KEY", "VERTEX_API_KEY"),
        default_base_url="",
        base_url_env_vars=("CUTFORGE_GCP_BASE_URL", "GOOGLE_CLOUD_BASE_URL"),
        supports_base_url=False,
        supports_model=True,
        supports_project_location=True,
        api_key_optional=False,
        model_env_vars=("GOOGLE_CLOUD_MODEL", "CUTFORGE_GCP_MODEL"),
        project_env_vars=("GOOGLE_CLOUD_PROJECT", "CUTFORGE_GCP_PROJECT_ID"),
        location_env_vars=("GOOGLE_CLOUD_LOCATION", "CUTFORGE_GCP_LOCATION"),
    ),
}

PROVIDER_ORDER: tuple[str, ...] = ("gemini", "claude", "openai", "muse", "amd-cloud", "google-cloud")

PROVIDER_ALIASES: dict[str, str] = {
    "gemini": "gemini",
    "google": "gemini",
    "claude": "claude",
    "anthropic": "claude",
    "openai": "openai",
    "chatgpt": "openai",
    "gpt": "openai",
    "muse": "muse",
    "amd-cloud": "amd-cloud",
    "amd_cloud": "amd-cloud",
    "amd": "amd-cloud",
    "google-cloud": "google-cloud",
    "google_cloud": "google-cloud",
    "gcp": "google-cloud",
    "vertex": "google-cloud",
}


class ProviderConfigError(RuntimeError):
    """Raised on invalid provider configuration or missing provider credentials."""


@dataclass(frozen=True)
class ResolvedProviderKey:
    provider: str
    label: str
    configured: bool
    source: str  # "from environment" | "from Settings" | "not configured"
    env_var: str | None
    api_key: str | None
    is_bearer_token: bool
    base_url: str
    masked_key: str
    last_test_ok: bool | None
    last_test_message: str | None
    last_test_at: str | None
    model: str = ""
    project_id: str = ""
    location: str = ""
    missing_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProviderTestResult:
    provider: str
    label: str
    ok: bool
    status_code: int | None
    message: str
    source: str
    tested_at_utc: str
    models: tuple[str, ...] = ()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _key_fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]


def canonical_provider_id(raw: str) -> str:
    key = (raw or "").strip().lower()
    if key in PROVIDER_ALIASES:
        return PROVIDER_ALIASES[key]
    raise ProviderConfigError(
        f"Unknown provider {raw!r}. Supported providers: gemini, claude, openai (chatgpt), muse, amd-cloud, google-cloud."
    )


def build_vertex_generate_url(
    project_id: str,
    location: str,
    model: str,
    *,
    base_url_override: str = "",
    action: str = "generateContent",
) -> str:
    """Build Vertex AI endpoint URL for the configured project, location, and model."""
    clean_proj = urllib.parse.quote(project_id.strip(), safe="")
    clean_loc = urllib.parse.quote(location.strip(), safe="")
    clean_model = urllib.parse.quote(model.strip(), safe=".-_@")
    if base_url_override and base_url_override.strip():
        root = base_url_override.strip().rstrip("/")
    elif location.strip().lower() == "global":
        root = "https://aiplatform.googleapis.com"
    else:
        root = f"https://{location.strip()}-aiplatform.googleapis.com"
    return f"{root}/v1/projects/{clean_proj}/locations/{clean_loc}/publishers/google/models/{clean_model}:{action}"


def format_generating_with_header(
    provider: str,
    model: str,
    *,
    project_id: str | None = None,
) -> str:
    """Truthful pre-generation & draft header line naming the exact active provider and model."""
    p = (provider or "").strip().lower()
    m = (model or "").strip() or "(unspecified model)"
    if p == "amd-cloud":
        return f"Generating with: AMD Cloud · {m} — your AMD Developer Cloud instance"
    if p == "google-cloud":
        proj = (project_id or "").strip() or resolve_provider_key("google-cloud").project_id or "(unset)"
        return f"Generating with: Google Cloud · {m} — Vertex AI, project {proj}"
    if p == "local":
        return f"Generating with: Local (Ollama) · {m} — local"
    if p == "ollama":
        return f"Generating with: Ollama · {m} — local"
    if p == "lmstudio":
        return f"Generating with: LM Studio · {m} — local"
    if p == "mock":
        return f"Generating with: Mock · {m} — explicit offline mock"
    spec = PROVIDER_SPECS.get(p)
    lbl = spec.label if spec else p
    return f"Generating with: {lbl} · {m}"


def mask_api_key(key: str | None) -> str:
    """Return a masked key showing at most the last 4 characters (never the full key)."""
    if not key:
        return ""
    s = str(key).strip()
    if not s:
        return ""
    if len(s) <= 4:
        return "••••"
    return "••••••••" + s[-4:]


def get_provider_keys_path() -> Path:
    """Return path to the local-only provider keys secrets file (outside projects & repo)."""
    override = os.environ.get("CUTFORGE_PROVIDER_KEYS_PATH")
    if override and override.strip():
        return Path(override).expanduser().resolve()
    return (get_local_app_data_dir() / "provider_keys.json").resolve()


def _load_store() -> dict[str, Any]:
    path = get_provider_keys_path()
    if not path.is_file():
        return {"version": 1, "providers": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("providers"), dict):
            return raw
    except (OSError, json.JSONDecodeError):
        pass
    return {"version": 1, "providers": {}}


def _save_store(data: dict[str, Any]) -> Path:
    path = get_provider_keys_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    os.replace(tmp, path)
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return path


def all_stored_secret_values() -> tuple[str, ...]:
    """Return all currently configured secret strings (env + stored Settings) for redaction."""
    found: list[str] = []
    for spec in PROVIDER_SPECS.values():
        for env_name in spec.env_vars:
            val = os.environ.get(env_name, "").strip()
            if val:
                found.append(val)
    store = _load_store()
    for entry in (store.get("providers") or {}).values():
        if isinstance(entry, dict):
            val = str(entry.get("api_key") or "").strip()
            if val:
                found.append(val)
    return tuple(dict.fromkeys(found))


def redact_all_keys(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub all configured env + Settings API keys (raw and URL-encoded) from text."""
    if not text:
        return text
    secrets = list(all_stored_secret_values()) + [s for s in extra_secrets if s]
    out = text
    for secret in sorted(set(secrets), key=len, reverse=True):
        if len(secret) < 4:
            continue
        out = out.replace(secret, "[REDACTED]")
        quoted = urllib.parse.quote(secret, safe="")
        if quoted != secret:
            out = out.replace(quoted, "[REDACTED]")
    return out


def set_provider_config(
    provider: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    project_id: str | None = None,
    location: str | None = None,
    clear_api_key: bool = False,
) -> dict[str, Any]:
    """Save or update a cloud provider's settings and optional/required API key in the local secrets store."""
    pid = canonical_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    store = _load_store()
    providers = store.setdefault("providers", {})
    entry: dict[str, Any] = dict(providers.get(pid) or {})

    if clear_api_key:
        entry.pop("api_key", None)
        entry.pop("key_fp", None)
    elif api_key is not None and api_key.strip():
        clean_key = api_key.strip()
        entry["api_key"] = clean_key
        entry["key_fp"] = _key_fingerprint(clean_key)
        entry["last_test_ok"] = None
        entry["last_test_message"] = None
        entry["last_test_at"] = None

    if base_url is not None:
        if not spec.supports_base_url:
            raise ProviderConfigError(f"{spec.label} does not accept a custom Base URL.")
        clean_url = base_url.strip().rstrip("/")
        if clean_url and not clean_url.startswith(("http://", "https://")):
            raise ProviderConfigError("Base URL must start with http:// or https://.")
        entry["base_url"] = clean_url or None
        entry["last_test_ok"] = None
        entry["last_test_message"] = None
        entry["last_test_at"] = None

    if model is not None:
        if not spec.supports_model:
            raise ProviderConfigError(f"{spec.label} does not store a free-text model field in Settings.")
        entry["model"] = model.strip() or None
        entry["last_test_ok"] = None
        entry["last_test_message"] = None
        entry["last_test_at"] = None

    if project_id is not None or location is not None:
        if not spec.supports_project_location:
            raise ProviderConfigError(f"{spec.label} does not use Project ID / Location fields.")
        if project_id is not None:
            entry["project_id"] = project_id.strip() or None
        if location is not None:
            entry["location"] = location.strip() or None
        entry["last_test_ok"] = None
        entry["last_test_message"] = None
        entry["last_test_at"] = None

    entry["updated_at"] = _utc_now_iso()
    providers[pid] = entry
    _save_store(store)
    return get_provider_public_status(pid)


def set_provider_key(
    provider: str,
    api_key: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    project_id: str | None = None,
    location: str | None = None,
) -> dict[str, Any]:
    """Save or update a provider's API key (and provider-specific fields) in the local secrets store."""
    pid = canonical_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ProviderConfigError(f"API key for {spec.label} cannot be empty.")

    return set_provider_config(
        pid,
        api_key=clean_key,
        base_url=base_url,
        model=model,
        project_id=project_id,
        location=location,
    )


def set_provider_base_url(provider: str, base_url: str | None) -> dict[str, Any]:
    """Update a configurable provider's Base URL (Muse / AMD Cloud) without exposing or clearing its key."""
    pid = canonical_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    if not spec.supports_base_url:
        raise ProviderConfigError(
            f"{spec.label} uses its standard endpoint; custom Base URL is only supported for Muse and AMD Cloud."
        )
    return set_provider_config(pid, base_url=base_url or "")


def remove_provider_key(provider: str) -> dict[str, Any]:
    """Remove a stored provider key from Settings (does not modify OS environment variables)."""
    pid = canonical_provider_id(provider)
    store = _load_store()
    providers = store.setdefault("providers", {})
    providers.pop(pid, None)
    _save_store(store)
    return get_provider_public_status(pid)


def resolve_provider_key(provider: str) -> ResolvedProviderKey:
    """Resolve effective API key and cloud provider settings honoring precedence: env var > Settings > none."""
    pid = canonical_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    store = _load_store()
    stored = (store.get("providers") or {}).get(pid)
    stored_dict = stored if isinstance(stored, dict) else {}

    # Resolve base URL (env var overrides stored custom URL overrides default)
    eff_base_url = spec.default_base_url
    base_url_from_env = False
    if spec.supports_base_url and stored_dict.get("base_url"):
        eff_base_url = str(stored_dict["base_url"]).rstrip("/")
    for b_env in spec.base_url_env_vars:
        bv = os.environ.get(b_env, "").strip()
        if bv:
            eff_base_url = bv.rstrip("/")
            base_url_from_env = True
            break

    # Resolve optional model / project_id / location (env overrides stored)
    eff_model = str(stored_dict.get("model") or "").strip() if spec.supports_model else ""
    model_from_env = False
    for m_env in spec.model_env_vars:
        mv = os.environ.get(m_env, "").strip()
        if mv:
            eff_model = mv
            model_from_env = True
            break

    eff_project = str(stored_dict.get("project_id") or "").strip() if spec.supports_project_location else ""
    proj_from_env = False
    for p_env in spec.project_env_vars:
        pv = os.environ.get(p_env, "").strip()
        if pv:
            eff_project = pv
            proj_from_env = True
            break

    eff_location = str(stored_dict.get("location") or "").strip() if spec.supports_project_location else ""
    loc_from_env = False
    for l_env in spec.location_env_vars:
        lv = os.environ.get(l_env, "").strip()
        if lv:
            eff_location = lv
            loc_from_env = True
            break

    # Resolve API key (env overrides Settings)
    eff_key: str | None = None
    key_env_var: str | None = None
    key_source = "not configured"
    is_bearer = False
    for env_name in spec.env_vars:
        val = os.environ.get(env_name, "").strip()
        if val:
            eff_key = val
            key_env_var = env_name
            key_source = "from environment"
            is_bearer = (env_name == "GEMINI_ACCESS_TOKEN") or val.startswith("ya29.")
            break
    if eff_key is None:
        stored_key = str(stored_dict.get("api_key") or "").strip()
        if stored_key:
            eff_key = stored_key
            key_source = "from Settings"
            is_bearer = stored_key.startswith("ya29.")

    # Compute missing required fields & effective source per provider type
    missing: list[str] = []
    if pid == "amd-cloud":
        if not eff_base_url:
            missing.append("base_url")
        if not eff_model:
            missing.append("model")
        configured = len(missing) == 0
        if configured:
            if key_source == "from environment" or base_url_from_env or model_from_env:
                eff_source = "from environment"
            else:
                eff_source = "from Settings"
        else:
            eff_source = "not configured"
    elif pid == "google-cloud":
        if not eff_project:
            missing.append("project_id")
        if not eff_location:
            missing.append("location")
        if not eff_model:
            missing.append("model")
        if not eff_key:
            missing.append("api_key")
        configured = len(missing) == 0
        if configured:
            if key_source == "from environment" or proj_from_env or loc_from_env or model_from_env:
                eff_source = "from environment"
            else:
                eff_source = "from Settings"
        else:
            eff_source = "not configured"
    else:
        if not eff_key:
            missing.append("api_key")
        configured = bool(eff_key)
        eff_source = key_source

    use_stored_test = eff_source == "from Settings"
    return ResolvedProviderKey(
        provider=pid,
        label=spec.label,
        configured=configured,
        source=eff_source,
        env_var=key_env_var,
        api_key=eff_key,
        is_bearer_token=is_bearer,
        base_url=eff_base_url,
        masked_key=mask_api_key(eff_key),
        last_test_ok=stored_dict.get("last_test_ok") if use_stored_test else None,
        last_test_message=stored_dict.get("last_test_message") if use_stored_test else None,
        last_test_at=stored_dict.get("last_test_at") if use_stored_test else None,
        model=eff_model,
        project_id=eff_project,
        location=eff_location,
        missing_fields=tuple(missing),
    )


def get_provider_public_status(provider: str) -> dict[str, Any]:
    """Return UI/CLI-safe provider status (masked <=4 chars, NEVER raw key)."""
    pid = canonical_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    res = resolve_provider_key(pid)
    store = _load_store()
    stored = (store.get("providers") or {}).get(pid)
    stored_dict = stored if isinstance(stored, dict) else {}
    return {
        "provider": pid,
        "label": spec.label,
        "configured": res.configured,
        "status": "CONFIGURED" if res.configured else "NOT CONFIGURED",
        "source": res.source,
        "env_var": res.env_var,
        "masked_key": res.masked_key,
        "has_stored_key": bool(str(stored_dict.get("api_key") or "").strip()),
        "has_stored_config": bool(stored_dict),
        "api_key_optional": spec.api_key_optional,
        "supports_base_url": spec.supports_base_url,
        "supports_model": spec.supports_model,
        "supports_project_location": spec.supports_project_location,
        "base_url": res.base_url if spec.supports_base_url else None,
        "stored_base_url": stored_dict.get("base_url") if spec.supports_base_url else None,
        "model": res.model if spec.supports_model else None,
        "stored_model": stored_dict.get("model") if spec.supports_model else None,
        "project_id": res.project_id if spec.supports_project_location else None,
        "stored_project_id": stored_dict.get("project_id") if spec.supports_project_location else None,
        "location": res.location if spec.supports_project_location else None,
        "stored_location": stored_dict.get("location") if spec.supports_project_location else None,
        "missing_fields": list(res.missing_fields),
        "last_test_ok": res.last_test_ok,
        "last_test_message": res.last_test_message,
        "last_test_at": res.last_test_at,
    }


def list_provider_statuses() -> list[dict[str, Any]]:
    return [get_provider_public_status(pid) for pid in PROVIDER_ORDER]


def _summarize_http_error(label: str, code: int, body: str) -> str:
    detail = ""
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("status") or "").strip()
            elif isinstance(err, str):
                detail = err.strip()
            elif isinstance(parsed.get("message"), str):
                detail = parsed["message"].strip()
    except Exception:
        pass
    detail = redact_all_keys(detail[:180])
    suffix = f" ({detail})" if detail else ""
    if code in (401, 403):
        return f"Bad or unauthorized API key for {label} (HTTP {code}){suffix}."
    if code == 429:
        return f"Quota or rate limit exceeded for {label} (HTTP 429){suffix}."
    if code == 404:
        return f"Endpoint not found for {label} (HTTP 404) — check endpoint/Base URL{suffix}."
    if 500 <= code < 600:
        return f"{label} service error (HTTP {code}) — try again shortly{suffix}."
    return f"{label} rejected request (HTTP {code}){suffix}."


def _summarize_vertex_http_error(
    code: int,
    body: str,
    *,
    project_id: str,
    location: str,
    model: str,
    extra_secrets: tuple[str, ...] = (),
) -> str:
    detail = ""
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("status") or "").strip()
            elif isinstance(err, str):
                detail = err.strip()
    except Exception:
        pass
    low = detail.lower()
    if code in (401, 403):
        if "api key" in low or "invalid" in low or "unauthenticated" in low:
            return f"Bad API key for Google Cloud Vertex AI (HTTP {code}) — verify your key in Settings -> API Keys."
        if "project" in low or "permission" in low:
            return (
                f"Access denied for Google Cloud project '{project_id}' in '{location}' (HTTP {code}) — "
                "verify your API key and Vertex AI permissions."
            )
        return f"Unauthorized Google Cloud Vertex AI request (HTTP {code}) — check your API key."
    if code == 404:
        if "project" in low and "model" not in low:
            return f"Unknown or inaccessible Google Cloud project '{project_id}' (HTTP 404) — check Project ID."
        return (
            f"Model '{model}' unavailable in location '{location}' for project '{project_id}' (HTTP 404) — "
            "check Model name, Location, and Project ID."
        )
    if code == 429:
        return f"Google Cloud Vertex AI quota or rate limit exceeded (HTTP 429) for project '{project_id}'."
    if 500 <= code < 600:
        return f"Google Cloud Vertex AI service error (HTTP {code}) — try again shortly."
    safe_detail = redact_all_keys(detail[:160], extra_secrets)
    suffix = f" ({safe_detail})" if safe_detail else ""
    return f"Google Cloud Vertex AI rejected request (HTTP {code}){suffix}."


def test_provider_connection(
    provider: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    project_id: str | None = None,
    location: str | None = None,
    timeout: float = 15.0,
) -> ProviderTestResult:
    """Make one minimal real HTTP API call to verify connectivity & auth; never returns stack traces."""
    pid = canonical_provider_id(provider)
    spec = PROVIDER_SPECS[pid]
    resolved = resolve_provider_key(pid)

    eff_key = (api_key or "").strip() if (api_key is not None and api_key.strip()) else (resolved.api_key or "")
    eff_source = "ad-hoc input" if (api_key is not None and api_key.strip()) else resolved.source
    eff_base = (base_url.strip().rstrip("/") if (base_url and base_url.strip()) else resolved.base_url)
    eff_model = (model.strip() if (model and model.strip()) else resolved.model)
    eff_project = (project_id.strip() if (project_id and project_id.strip()) else resolved.project_id)
    eff_location = (location.strip() if (location and location.strip()) else resolved.location)
    now = _utc_now_iso()

    def _persist_test(ok_val: bool, msg_val: str) -> None:
        if api_key is None and resolved.source in ("from Settings", "not configured"):
            store = _load_store()
            entry = (store.get("providers") or {}).get(pid)
            if isinstance(entry, dict):
                entry["last_test_ok"] = ok_val
                entry["last_test_message"] = redact_all_keys(msg_val, (eff_key,))
                entry["last_test_at"] = now
                _save_store(store)

    # --- AMD Cloud: remote OpenAI-compatible model-list probe (optional API key) ---
    if pid == "amd-cloud":
        if not eff_base:
            msg = (
                "AMD Cloud Base URL is missing. Enter your AMD Developer Cloud endpoint URL "
                "(e.g. http://<host>:8000) in Settings -> API Keys or set AMD_CLOUD_BASE_URL."
            )
            return ProviderTestResult(pid, spec.label, False, None, msg, eff_source, now)
        url = f"{eff_base}/v1/models"
        headers = {"Accept": "application/json", "User-Agent": "CutForge/2.12"}
        if eff_key:
            headers["Authorization"] = f"Bearer {eff_key}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        found_models: list[str] = []
        status_code: int | None = None
        ok = False
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = int(getattr(resp, "status", 200))
                raw_text = resp.read(65536).decode("utf-8", errors="replace")
                ok = 200 <= status_code < 300
                try:
                    parsed = json.loads(raw_text)
                except json.JSONDecodeError:
                    parsed = {}
                if isinstance(parsed, dict):
                    for item in parsed.get("data") or []:
                        if isinstance(item, dict) and item.get("id"):
                            found_models.append(str(item["id"]).strip())
                    if not found_models:
                        for item in parsed.get("models") or []:
                            if isinstance(item, dict) and (item.get("name") or item.get("id")):
                                found_models.append(str(item.get("name") or item.get("id")).strip())
                if found_models:
                    preview = ", ".join(found_models[:5]) + ("..." if len(found_models) > 5 else "")
                    message = f"Reachable at {eff_base} — {len(found_models)} model(s) found: {preview}."
                else:
                    message = f"Reachable at {eff_base} (HTTP {status_code}), but no models were listed at /v1/models."
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            body = ""
            try:
                body = exc.read(2048).decode("utf-8", errors="replace")
            except Exception:
                pass
            if status_code in (401, 403):
                message = f"AMD Cloud at {eff_base} rejected credentials (HTTP {status_code}) — check your optional API key."
            else:
                message = f"AMD Cloud at {eff_base} returned HTTP {status_code}: {_summarize_http_error(spec.label, status_code, body)}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = redact_all_keys(str(getattr(exc, "reason", exc)), (eff_key,))
            message = f"AMD Cloud unreachable at {eff_base}: {reason}."

        clean_msg = redact_all_keys(message, (eff_key,))
        _persist_test(ok, clean_msg)
        return ProviderTestResult(pid, spec.label, ok, status_code, clean_msg, eff_source, now, tuple(found_models))

    # --- Google Cloud (Vertex AI): minimal authenticated probe against project/location/model ---
    if pid == "google-cloud":
        missing_g: list[str] = []
        if not eff_project:
            missing_g.append("Project ID")
        if not eff_location:
            missing_g.append("Location")
        if not eff_model:
            missing_g.append("Model")
        if not eff_key:
            missing_g.append("API Key")
        if missing_g:
            msg = (
                f"Google Cloud (Vertex AI) is missing: {', '.join(missing_g)}. "
                "Fill in all four fields in Settings -> API Keys."
            )
            return ProviderTestResult(pid, spec.label, False, None, msg, eff_source, now)

        url = build_vertex_generate_url(
            eff_project,
            eff_location,
            eff_model,
            base_url_override=eff_base,
            action="generateContent",
        )
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "CutForge/2.12",
        }
        if eff_key.startswith("ya29."):
            headers["Authorization"] = f"Bearer {eff_key}"
        else:
            headers["x-goog-api-key"] = eff_key

        probe_body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
                "generationConfig": {"maxOutputTokens": 1},
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=probe_body, headers=headers, method="POST")
        status_code = None
        ok = False
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = int(getattr(resp, "status", 200))
                _ = resp.read(2048)
                ok = 200 <= status_code < 300
                message = (
                    f"Connected to Google Cloud (Vertex AI, project {eff_project}, "
                    f"location {eff_location}, model {eff_model})."
                )
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            body = ""
            try:
                body = exc.read(4096).decode("utf-8", errors="replace")
            except Exception:
                pass
            message = _summarize_vertex_http_error(
                status_code,
                body,
                project_id=eff_project,
                location=eff_location,
                model=eff_model,
                extra_secrets=(eff_key,),
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = redact_all_keys(str(getattr(exc, "reason", exc)), (eff_key,))
            message = f"Could not reach Google Cloud Vertex AI ({eff_location}): {reason}."

        clean_msg = redact_all_keys(message, (eff_key,))
        _persist_test(ok, clean_msg)
        return ProviderTestResult(pid, spec.label, ok, status_code, clean_msg, eff_source, now)

    # --- Standard API-key providers (Gemini AI Studio, Claude, OpenAI, Muse) ---
    if not eff_key:
        return ProviderTestResult(
            provider=pid,
            label=spec.label,
            ok=False,
            status_code=None,
            message=f"{spec.label} is not configured. Add an API key in Settings -> API Keys or set {spec.env_vars[0]}.",
            source=eff_source,
            tested_at_utc=now,
        )

    headers = {"Accept": "application/json", "User-Agent": "CutForge/2.12"}
    if pid == "gemini":
        url = f"{eff_base}/v1beta/models"
        if resolved.is_bearer_token and api_key is None:
            headers["Authorization"] = f"Bearer {eff_key}"
        else:
            headers["x-goog-api-key"] = eff_key
    elif pid == "claude":
        url = f"{eff_base}/v1/models"
        headers["x-api-key"] = eff_key
        headers["anthropic-version"] = ANTHROPIC_API_VERSION
    elif pid == "openai":
        url = f"{eff_base}/v1/models"
        headers["Authorization"] = f"Bearer {eff_key}"
    else:  # muse
        url = f"{eff_base}/v1/models"
        headers["Authorization"] = f"Bearer {eff_key}"

    ok = False
    status_code = None
    message = ""
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = int(getattr(resp, "status", 200))
            _ = resp.read(2048)
            ok = 200 <= status_code < 300
            message = f"Connected to {spec.label} successfully (HTTP {status_code})."
    except urllib.error.HTTPError as exc:
        status_code = int(exc.code)
        body = ""
        try:
            body = exc.read(2048).decode("utf-8", errors="replace")
        except Exception:
            pass
        message = _summarize_http_error(spec.label, status_code, body)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = redact_all_keys(str(getattr(exc, "reason", exc)), (eff_key,))
        message = f"Network error connecting to {spec.label}: {reason}."

    clean_msg = redact_all_keys(message, (eff_key,))
    _persist_test(ok, clean_msg)
    return ProviderTestResult(
        provider=pid,
        label=spec.label,
        ok=ok,
        status_code=status_code,
        message=clean_msg,
        source=eff_source,
        tested_at_utc=now,
    )


def format_config_check() -> str:
    """Format human-readable `cutforge config check` output (names & status only, NEVER keys)."""
    lines = [
        f"CutForge Provider Configuration ({get_provider_keys_path()})",
        "-" * 78,
        f"{'Provider':<22} {'Status':<16} {'Source':<18} {'Key / Endpoint'}",
        "-" * 78,
    ]
    for st in list_provider_statuses():
        extra = st["masked_key"] or ("(no key)" if st.get("api_key_optional") else "-")
        if st["provider"] == "amd-cloud":
            parts = [extra]
            if st.get("base_url"):
                parts.append(str(st["base_url"]))
            if st.get("model"):
                parts.append(f"model={st['model']}")
            extra = "  ".join(parts)
        elif st["provider"] == "google-cloud":
            parts = [extra]
            if st.get("project_id"):
                parts.append(f"project={st['project_id']}")
            if st.get("location"):
                parts.append(f"loc={st['location']}")
            if st.get("model"):
                parts.append(f"model={st['model']}")
            extra = "  ".join(parts)
        elif st["supports_base_url"] and st["base_url"]:
            extra = f"{extra}  ({st['base_url']})"
        lines.append(f"{st['label']:<22} {st['status']:<16} {st['source']:<18} {extra}")
    return "\n".join(lines)
