"""Hybrid Local-First Generative AI configuration & live probing (CutForge v2.11.0).

Supports zero-API-key local AI runtimes alongside optional Cloud API providers:
  - Ollama    (default http://127.0.0.1:11434 — local LLMs via /api/tags & /api/chat)
  - LM Studio (default http://127.0.0.1:1234  — local OpenAI-compatible LLMs via /v1/models & /v1/chat/completions)
  - ComfyUI   (default http://127.0.0.1:8188  — local AI image & video workflows via /system_stats, /prompt, /history, /view)

Design guarantees:
- Pure Python standard library (`urllib`), zero external dependencies.
- Config lives in the OS-local CutForge app data directory (`local_ai.json`), strictly outside
  project folders and outside the repo tree.
- Environment variables override stored Settings URLs/models cleanly.
- Never silently falls back to `mock` when a requested provider is offline or unconfigured.
"""

from __future__ import annotations

import json
import os
import re
import stat
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .youtube_upload import get_local_app_data_dir


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LMSTUDIO_BASE_URL = "http://127.0.0.1:1234"
DEFAULT_COMFYUI_BASE_URL = "http://127.0.0.1:8188"

VALID_LOCAL_BACKENDS: tuple[str, ...] = ("ollama", "lmstudio", "comfyui")
VALID_ROUTING_MODES: tuple[str, ...] = ("local_first", "local_only", "cloud_only")
DEFAULT_ROUTING_MODE = "local_first"

PROBE_TIMEOUT_SECONDS = 2.5


class LocalAIConfigError(RuntimeError):
    """Raised when local AI backend configuration is invalid."""


class LocalModelSelectionError(LocalAIConfigError):
    """Raised when no usable local model can be selected (empty install or missing configured tag)."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_local_ai_config_path() -> Path:
    """Return path to local AI settings JSON (strictly outside project folders & repo)."""
    override = os.environ.get("CUTFORGE_LOCAL_AI_CONFIG_PATH")
    if override and override.strip():
        return Path(override).expanduser().resolve()
    return (get_local_app_data_dir() / "local_ai.json").resolve()


def _default_config() -> dict[str, Any]:
    return {
        "version": 1,
        "routing_mode": DEFAULT_ROUTING_MODE,
        "ollama": {
            "base_url": DEFAULT_OLLAMA_BASE_URL,
            "model": "",
            "local_model": "",
        },
        "lmstudio": {
            "base_url": DEFAULT_LMSTUDIO_BASE_URL,
            "model": "",
        },
        "comfyui": {
            "base_url": DEFAULT_COMFYUI_BASE_URL,
            "checkpoint": "",
            "image_workflow": "",
            "video_workflow": "",
        },
        "updated_at": None,
    }


def load_local_ai_config() -> dict[str, Any]:
    """Load persisted local AI config with safe defaults."""
    cfg = _default_config()
    p = get_local_ai_config_path()
    if not p.is_file():
        return cfg
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return cfg
    if not isinstance(raw, dict):
        return cfg

    rm = str(raw.get("routing_mode") or DEFAULT_ROUTING_MODE).strip().lower()
    if rm in VALID_ROUTING_MODES:
        cfg["routing_mode"] = rm

    for key in VALID_LOCAL_BACKENDS:
        sec = raw.get(key)
        if isinstance(sec, dict):
            for field_name in cfg[key]:
                val = sec.get(field_name)
                if isinstance(val, str):
                    cfg[key][field_name] = val.strip()
    # Keep `ollama.local_model` and `ollama.model` synchronized for backward compatibility
    top_local_model = raw.get("local_model")
    eff_ollama_model = (
        (top_local_model.strip() if isinstance(top_local_model, str) and top_local_model.strip() else "")
        or cfg["ollama"].get("local_model")
        or cfg["ollama"].get("model")
        or ""
    )
    cfg["ollama"]["model"] = eff_ollama_model
    cfg["ollama"]["local_model"] = eff_ollama_model
    cfg["updated_at"] = raw.get("updated_at")
    return cfg


def save_local_ai_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Atomically persist local AI settings JSON."""
    p = get_local_ai_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = _default_config()
    rm = str(cfg.get("routing_mode") or DEFAULT_ROUTING_MODE).strip().lower()
    if rm not in VALID_ROUTING_MODES:
        raise LocalAIConfigError(
            f"Invalid routing_mode {rm!r}. Must be one of: {', '.join(VALID_ROUTING_MODES)}."
        )
    clean["routing_mode"] = rm
    for key in VALID_LOCAL_BACKENDS:
        sec = cfg.get(key) if isinstance(cfg.get(key), dict) else {}
        for field_name in clean[key]:
            val = sec.get(field_name)
            if isinstance(val, str):
                clean[key][field_name] = val.strip()
    # Ensure base URLs never blank out and keep local_model / model synchronized
    if not clean["ollama"]["base_url"]:
        clean["ollama"]["base_url"] = DEFAULT_OLLAMA_BASE_URL
    ol_sec = cfg.get("ollama") if isinstance(cfg.get("ollama"), dict) else {}
    if "local_model" in ol_sec and isinstance(ol_sec.get("local_model"), str):
        synced_m = ol_sec["local_model"].strip()
        if not synced_m and isinstance(ol_sec.get("model"), str) and ol_sec["model"].strip():
            synced_m = ol_sec["model"].strip()
    else:
        synced_m = clean["ollama"]["model"]
    clean["ollama"]["model"] = synced_m
    clean["ollama"]["local_model"] = synced_m
    clean["local_model"] = synced_m
    if not clean["lmstudio"]["base_url"]:
        clean["lmstudio"]["base_url"] = DEFAULT_LMSTUDIO_BASE_URL
    if not clean["comfyui"]["base_url"]:
        clean["comfyui"]["base_url"] = DEFAULT_COMFYUI_BASE_URL
    clean["updated_at"] = _utc_now_iso()

    tmp = Path(f"{p}.tmp")
    tmp.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    os.replace(tmp, p)
    try:
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return clean


def normalize_local_url(url: str, default_url: str) -> str:
    val = (url or "").strip()
    if not val:
        return default_url
    if not val.startswith(("http://", "https://")):
        val = f"http://{val}"
    return val.rstrip("/")


def resolve_ollama_settings() -> dict[str, str]:
    cfg = load_local_ai_config()["ollama"]
    env_url = (
        os.environ.get("CUTFORGE_LOCAL_BASE_URL")
        or os.environ.get("CUTFORGE_OLLAMA_BASE_URL")
        or os.environ.get("OLLAMA_HOST")
    )
    env_local_model = os.environ.get("CUTFORGE_LOCAL_MODEL")
    env_ollama_model = os.environ.get("CUTFORGE_OLLAMA_MODEL")
    base_url = normalize_local_url(env_url or cfg.get("base_url") or "", DEFAULT_OLLAMA_BASE_URL)
    if env_local_model is not None and env_local_model.strip():
        model = env_local_model.strip()
        model_source = "env:CUTFORGE_LOCAL_MODEL"
    elif env_ollama_model is not None and env_ollama_model.strip():
        model = env_ollama_model.strip()
        model_source = "env:CUTFORGE_OLLAMA_MODEL"
    elif (cfg.get("local_model") or cfg.get("model") or "").strip():
        model = (cfg.get("local_model") or cfg.get("model") or "").strip()
        model_source = "from Settings"
    else:
        model = ""
        model_source = "auto"
    return {
        "base_url": base_url,
        "model": model,
        "local_model": model,
        "model_source": model_source,
        "url_source": "from environment" if (env_url and env_url.strip()) else "from Settings",
    }


def resolve_lmstudio_settings() -> dict[str, str]:
    cfg = load_local_ai_config()["lmstudio"]
    env_url = os.environ.get("CUTFORGE_LMSTUDIO_BASE_URL") or os.environ.get("LM_STUDIO_BASE_URL")
    env_model = os.environ.get("CUTFORGE_LMSTUDIO_MODEL")
    base_url = normalize_local_url(env_url or cfg.get("base_url") or "", DEFAULT_LMSTUDIO_BASE_URL)
    model = (env_model if env_model is not None else cfg.get("model") or "").strip()
    return {
        "base_url": base_url,
        "model": model,
        "url_source": "from environment" if (env_url and env_url.strip()) else "from Settings",
    }


def resolve_comfyui_settings() -> dict[str, str]:
    cfg = load_local_ai_config()["comfyui"]
    env_url = os.environ.get("CUTFORGE_COMFYUI_BASE_URL") or os.environ.get("COMFYUI_BASE_URL")
    env_ckpt = os.environ.get("CUTFORGE_COMFYUI_CHECKPOINT")
    env_img_wf = os.environ.get("CUTFORGE_COMFYUI_IMAGE_WORKFLOW")
    env_vid_wf = os.environ.get("CUTFORGE_COMFYUI_VIDEO_WORKFLOW")
    base_url = normalize_local_url(env_url or cfg.get("base_url") or "", DEFAULT_COMFYUI_BASE_URL)
    return {
        "base_url": base_url,
        "checkpoint": (env_ckpt if env_ckpt is not None else cfg.get("checkpoint") or "").strip(),
        "image_workflow": (env_img_wf if env_img_wf is not None else cfg.get("image_workflow") or "").strip(),
        "video_workflow": (env_vid_wf if env_vid_wf is not None else cfg.get("video_workflow") or "").strip(),
        "url_source": "from environment" if (env_url and env_url.strip()) else "from Settings",
    }


def resolve_routing_mode() -> str:
    env_rm = (os.environ.get("CUTFORGE_AI_ROUTING") or "").strip().lower()
    if env_rm in VALID_ROUTING_MODES:
        return env_rm
    return load_local_ai_config().get("routing_mode", DEFAULT_ROUTING_MODE)


def set_routing_mode(mode: str) -> dict[str, Any]:
    clean = (mode or "").strip().lower()
    if clean not in VALID_ROUTING_MODES:
        raise LocalAIConfigError(
            f"Unknown routing mode {mode!r}. Supported: {', '.join(VALID_ROUTING_MODES)}."
        )
    cfg = load_local_ai_config()
    cfg["routing_mode"] = clean
    return save_local_ai_config(cfg)


def update_local_backend_config(
    backend: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    local_model: str | None = None,
    checkpoint: str | None = None,
    image_workflow: str | None = None,
    video_workflow: str | None = None,
) -> dict[str, Any]:
    key = (backend or "").strip().lower()
    if key == "local":
        key = "ollama"
    elif key == "lm-studio":
        key = "lmstudio"
    if key not in VALID_LOCAL_BACKENDS:
        raise LocalAIConfigError(
            f"Unknown local AI backend {backend!r}. Supported: {', '.join(VALID_LOCAL_BACKENDS)}."
        )
    cfg = load_local_ai_config()
    defaults = _default_config()[key]
    if base_url is not None:
        cfg[key]["base_url"] = normalize_local_url(base_url, defaults["base_url"])
    chosen_model = local_model if local_model is not None else model
    if key == "ollama" and chosen_model is not None:
        cfg["ollama"]["model"] = chosen_model.strip()
        cfg["ollama"]["local_model"] = chosen_model.strip()
    elif key == "lmstudio" and chosen_model is not None:
        cfg["lmstudio"]["model"] = chosen_model.strip()
    if key == "comfyui":
        if checkpoint is not None:
            cfg[key]["checkpoint"] = checkpoint.strip()
        if image_workflow is not None:
            cfg[key]["image_workflow"] = image_workflow.strip()
        if video_workflow is not None:
            cfg[key]["video_workflow"] = video_workflow.strip()
    return save_local_ai_config(cfg)


_QWEN_NAME_RE = re.compile(r"(?:^|/)qwen(?:(\d+)(?:\.(\d+))?)?(?:[-_a-z0-9]*)?$", re.IGNORECASE)
_PARAM_SIZE_RE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*([bm])(?=$|[^a-z0-9])", re.IGNORECASE)


def parse_qwen_version_rank(tag: str) -> tuple[tuple[int, int], float, str] | None:
    """Return a sortable rank `(version_tuple, param_billions, tag)` if `tag` is a Qwen model, else None."""
    clean = (tag or "").strip()
    if not clean:
        return None
    name_part, _, tag_part = clean.partition(":")
    base_name = name_part.rsplit("/", 1)[-1].strip()
    m_name = _QWEN_NAME_RE.match(base_name)
    if not m_name:
        return None
    major = int(m_name.group(1)) if m_name.group(1) else 1
    minor = int(m_name.group(2)) if m_name.group(2) else 0

    param_billions = 0.0
    # Prefer parameter count from the tag portion (e.g. `:14b`, `:32b-instruct`, `:0.5b`),
    # falling back to the model name if encoded there (e.g. `qwen2.5-14b`).
    search_sources = [tag_part, base_name] if tag_part else [base_name]
    for src in search_sources:
        m_param = _PARAM_SIZE_RE.search(src)
        if m_param:
            val = float(m_param.group(1))
            unit = m_param.group(2).lower()
            param_billions = val / 1000.0 if unit == "m" else val
            break
    return ((major, minor), param_billions, clean.lower())


def _match_installed_tag(installed: Sequence[str], target: str) -> str | None:
    """Return the exact installed tag matching `target` (including `:latest` shorthand), or None."""
    want = (target or "").strip()
    if not want:
        return None
    # 1. Exact case-sensitive match
    for item in installed:
        if item == want:
            return item
    # 2. Exact case-insensitive match
    want_low = want.lower()
    for item in installed:
        if item.lower() == want_low:
            return item
    # 3. Shorthand without `:tag` matches `<name>:latest`
    if ":" not in want_low:
        want_latest = f"{want_low}:latest"
        for item in installed:
            if item.lower() == want_latest:
                return item
    return None


def select_local_ollama_model(
    installed_models: Sequence[str],
    configured_model: str = "",
) -> tuple[str, str]:
    """Select an Ollama model strictly from `installed_models` (never guessing or fabricating a tag).

    Selection order:
      (a) Configured tag, if set and installed (if set and NOT installed -> raise LocalModelSelectionError).
      (b) Otherwise, installed Qwen model with the highest version/parameter tag.
      (c) Otherwise, the first installed model.
      If no models are installed -> raise LocalModelSelectionError naming what was found (none).
    """
    installed = [str(m).strip() for m in installed_models if str(m).strip()]
    want = (configured_model or "").strip()

    if not installed:
        if want:
            raise LocalModelSelectionError(
                f"Configured local model {want!r} is not available because Ollama has no models installed "
                "(installed models found: none). Pull a model first (e.g. `ollama pull qwen2.5:7b`). "
                "CutForge never silently falls back to another provider."
            )
        raise LocalModelSelectionError(
            "Ollama is running, but no models are installed (installed models found: none). "
            "Install a model first (e.g. `ollama pull qwen2.5:7b`). "
            "CutForge never silently falls back to another provider."
        )

    if want:
        matched = _match_installed_tag(installed, want)
        if matched is not None:
            return matched, "configured"
        raise LocalModelSelectionError(
            f"Configured local model {want!r} is not installed in Ollama. "
            f"Installed models: {', '.join(installed)}. "
            f"Install it with `ollama pull {want}` or update CUTFORGE_LOCAL_MODEL / Settings -> Advanced. "
            "CutForge never silently falls back to cloud or mock."
        )

    qwen_candidates: list[tuple[tuple[tuple[int, int], float, str], str]] = []
    for tag in installed:
        rank = parse_qwen_version_rank(tag)
        if rank is not None:
            qwen_candidates.append((rank, tag))
    if qwen_candidates:
        qwen_candidates.sort(key=lambda item: item[0], reverse=True)
        return qwen_candidates[0][1], "highest_qwen"

    return installed[0], "first_installed"


def friendly_local_model_label(tag: str) -> str:
    """Plain-language label for Studio Step 1 (keeps raw tags under Advanced)."""
    clean = (tag or "").strip()
    if not clean:
        return "Your computer's writing helper"
    if parse_qwen_version_rank(clean) is not None:
        return "Using your computer's Qwen helper"
    base = clean.split(":", 1)[0].rsplit("/", 1)[-1].replace("-", " ").replace("_", " ").strip()
    nice = base[:1].upper() + base[1:] if base else "local"
    return f"Using your computer's {nice} helper"


def _http_get_json(url: str, *, timeout: float = PROBE_TIMEOUT_SECONDS) -> tuple[int, Any | None, str | None]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), None
            except json.JSONDecodeError as exc:
                return resp.status, None, f"Invalid JSON response: {exc}"
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        return exc.code, None, f"HTTP {exc.code}: {body or exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return 0, None, str(reason)


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 30.0,
) -> tuple[int, Any | None, str | None]:
    raw_body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw_body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), None
            except json.JSONDecodeError as exc:
                return resp.status, None, f"Invalid JSON response: {exc}"
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return exc.code, None, f"HTTP {exc.code}: {body or exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return 0, None, str(reason)


def discover_ollama_models(
    *,
    base_url: str | None = None,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Query Ollama `GET /api/tags` and return discovered installed model tags."""
    eff = resolve_ollama_settings()
    url_base = normalize_local_url(base_url, eff["base_url"]) if base_url else eff["base_url"]
    code, data, err = _http_get_json(f"{url_base}/api/tags", timeout=timeout)
    if code == 200 and isinstance(data, dict):
        models: list[str] = []
        for item in data.get("models") or []:
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("model") or "").strip()
                if name and name not in models:
                    models.append(name)
        return {
            "reachable": True,
            "base_url": url_base,
            "models": models,
            "error": None,
        }
    return {
        "reachable": False,
        "base_url": url_base,
        "models": [],
        "error": err or f"HTTP {code}",
    }


def probe_ollama(
    *,
    base_url: str | None = None,
    configured_model: str | None = None,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    eff = resolve_ollama_settings()
    url_base = normalize_local_url(base_url, eff["base_url"]) if base_url else eff["base_url"]
    cfg_model = eff["model"] if configured_model is None else configured_model.strip()
    disc = discover_ollama_models(base_url=url_base, timeout=timeout)
    if disc["reachable"]:
        models = list(disc["models"])
        selection_reason = ""
        sel_err: str | None = None
        selected = ""
        try:
            selected, selection_reason = select_local_ollama_model(models, configured_model=cfg_model)
            ready = True
        except LocalModelSelectionError as exc:
            ready = False
            sel_err = str(exc)

        if ready:
            status = "READY"
            msg = f"Online at {url_base} — {len(models)} model(s) installed (active: {selected})."
        elif not models:
            status = "NO MODELS"
            msg = (
                f"Ollama is running at {url_base}, but no models are installed (found: none). "
                "Run `ollama pull qwen2.5:7b` (or another model) to generate scripts locally."
            )
        else:
            status = "MODEL MISSING"
            msg = sel_err or f"Configured model {cfg_model!r} is not installed."

        return {
            "backend": "ollama",
            "label": "Ollama (Local LLM)",
            "base_url": url_base,
            "url_source": eff["url_source"],
            "model_source": eff["model_source"],
            "reachable": True,
            "ready": ready,
            "status": status,
            "models": models,
            "selected_model": selected,
            "selection_reason": selection_reason,
            "configured_model": cfg_model,
            "local_model": cfg_model,
            "friendly_label": friendly_local_model_label(selected) if selected else "",
            "error": sel_err,
            "message": msg,
        }

    err = disc["error"] or "connection refused"
    return {
        "backend": "ollama",
        "label": "Ollama (Local LLM)",
        "base_url": url_base,
        "url_source": eff["url_source"],
        "model_source": eff["model_source"],
        "reachable": False,
        "ready": False,
        "status": "OFFLINE",
        "models": [],
        "selected_model": "",
        "selection_reason": "",
        "configured_model": cfg_model,
        "local_model": cfg_model,
        "friendly_label": "",
        "error": f"Ollama server unreachable at {url_base} ({err}).",
        "message": (
            f"Not reachable at {url_base} ({err}). "
            "Install Ollama (https://ollama.com), start it, and pull a model (e.g. `ollama pull qwen2.5:7b`)."
        ),
    }


def _parse_smoke_json(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    txt = (raw_text or "").strip()
    if not txt:
        return None, "Empty response from Ollama /api/chat."
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed, None
        return None, f"Expected JSON object reply, got {type(parsed).__name__}."
    except json.JSONDecodeError:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(txt[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed, None
            except json.JSONDecodeError as exc:
                return None, f"Reply did not parse as JSON: {exc}"
        return None, f"Reply did not parse as JSON: {txt[:140]!r}"


def run_local_model_check(
    *,
    base_url: str | None = None,
    configured_model: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Run the 4-step `cutforge model check` diagnostic against Ollama.

    Steps:
      1. Ping `GET /api/tags` to verify server reachability.
      2. List installed models from `/api/tags`.
      3. Confirm the selected model (configured tag -> highest Qwen -> first installed) is present.
      4. Run a minimal generation smoke test (`POST /api/chat`) and verify the reply parses as JSON.
    """
    eff = resolve_ollama_settings()
    url_base = normalize_local_url(base_url, eff["base_url"]) if base_url else eff["base_url"]
    cfg_model = eff["model"] if configured_model is None else configured_model.strip()

    steps: list[dict[str, Any]] = []
    disc = discover_ollama_models(base_url=url_base, timeout=min(timeout, 5.0))

    if not disc["reachable"]:
        reason = f"Ollama server unreachable at {url_base} ({disc['error'] or 'connection refused'})."
        steps.append({"id": "server", "label": "Ollama server reachable", "passed": False, "detail": reason})
        steps.append({"id": "installed_models", "label": "Installed models", "passed": False, "detail": "Skipped — server unreachable."})
        steps.append({"id": "selected_model", "label": "Selected model present", "passed": False, "detail": "Skipped — server unreachable."})
        steps.append({"id": "smoke_test", "label": "Generation smoke test", "passed": False, "detail": "Skipped — server unreachable."})
        return {
            "ok": False,
            "base_url": url_base,
            "configured_model": cfg_model,
            "model_source": eff["model_source"],
            "installed_models": [],
            "selected_model": "",
            "selection_reason": "",
            "is_qwen": False,
            "friendly_label": "",
            "steps": steps,
            "error": reason,
        }

    steps.append({
        "id": "server",
        "label": "Ollama server reachable",
        "passed": True,
        "detail": f"Connected to {url_base} (/api/tags returned HTTP 200).",
    })

    models = list(disc["models"])
    if not models:
        no_mod_msg = "No models installed in Ollama (found: none). Pull a Qwen model (e.g. `ollama pull qwen2.5:7b`)."
        steps.append({"id": "installed_models", "label": "Installed models", "passed": False, "detail": no_mod_msg})
        steps.append({"id": "selected_model", "label": "Selected model present", "passed": False, "detail": "No models available to select."})
        steps.append({"id": "smoke_test", "label": "Generation smoke test", "passed": False, "detail": "Skipped — no models installed."})
        return {
            "ok": False,
            "base_url": url_base,
            "configured_model": cfg_model,
            "model_source": eff["model_source"],
            "installed_models": [],
            "selected_model": "",
            "selection_reason": "",
            "is_qwen": False,
            "friendly_label": "",
            "steps": steps,
            "error": no_mod_msg,
        }

    steps.append({
        "id": "installed_models",
        "label": "Installed models",
        "passed": True,
        "detail": f"{len(models)} installed: {', '.join(models)}",
    })

    try:
        selected, sel_reason = select_local_ollama_model(models, configured_model=cfg_model)
    except LocalModelSelectionError as exc:
        err_msg = str(exc)
        steps.append({"id": "selected_model", "label": "Selected model present", "passed": False, "detail": err_msg})
        steps.append({"id": "smoke_test", "label": "Generation smoke test", "passed": False, "detail": "Skipped — selected model missing."})
        return {
            "ok": False,
            "base_url": url_base,
            "configured_model": cfg_model,
            "model_source": eff["model_source"],
            "installed_models": models,
            "selected_model": "",
            "selection_reason": "",
            "is_qwen": False,
            "friendly_label": "",
            "steps": steps,
            "error": err_msg,
        }

    is_qwen = parse_qwen_version_rank(selected) is not None
    reason_desc = {
        "configured": f"configured via {eff['model_source'] if configured_model is None else 'override'}",
        "highest_qwen": "highest installed Qwen model",
        "first_installed": "first installed model (no Qwen model installed)",
    }.get(sel_reason, sel_reason)
    steps.append({
        "id": "selected_model",
        "label": "Selected model present",
        "passed": True,
        "detail": f"{selected} ({reason_desc})",
    })

    # Step 4: Minimal generation smoke test via POST /api/chat
    think_flag = os.environ.get("CUTFORGE_OLLAMA_THINK", "").strip().lower() in ("1", "true", "yes")
    smoke_payload: dict[str, Any] = {
        "model": selected,
        "stream": False,
        "think": think_flag,
        "format": "json",
        "messages": [
            {"role": "system", "content": "Reply ONLY with a compact JSON object."},
            {"role": "user", "content": 'Return JSON: {"ok": true, "ready": "yes"}'},
        ],
        "options": {"temperature": 0.0},
    }
    chat_url = f"{url_base}/api/chat"
    code, resp_data, post_err = _http_post_json(chat_url, smoke_payload, timeout=timeout)
    if code == 400 and post_err and "think" in post_err.lower():
        smoke_no_think = {k: v for k, v in smoke_payload.items() if k != "think"}
        code, resp_data, post_err = _http_post_json(chat_url, smoke_no_think, timeout=timeout)

    if code != 200 or not isinstance(resp_data, dict):
        fail_msg = f"Generation failed for {selected} at {chat_url}: {post_err or f'HTTP {code}'}."
        steps.append({"id": "smoke_test", "label": "Generation smoke test", "passed": False, "detail": fail_msg})
        return {
            "ok": False,
            "base_url": url_base,
            "configured_model": cfg_model,
            "model_source": eff["model_source"],
            "installed_models": models,
            "selected_model": selected,
            "selection_reason": sel_reason,
            "is_qwen": is_qwen,
            "friendly_label": friendly_local_model_label(selected),
            "steps": steps,
            "error": fail_msg,
        }

    msg_obj = resp_data.get("message") if isinstance(resp_data.get("message"), dict) else {}
    raw_reply = str(msg_obj.get("content") or resp_data.get("response") or "").strip()
    parsed_reply, parse_err = _parse_smoke_json(raw_reply)
    if parsed_reply is None:
        fail_msg = f"Generation smoke test failed for {selected}: {parse_err}"
        steps.append({"id": "smoke_test", "label": "Generation smoke test", "passed": False, "detail": fail_msg})
        return {
            "ok": False,
            "base_url": url_base,
            "configured_model": cfg_model,
            "model_source": eff["model_source"],
            "installed_models": models,
            "selected_model": selected,
            "selection_reason": sel_reason,
            "is_qwen": is_qwen,
            "friendly_label": friendly_local_model_label(selected),
            "steps": steps,
            "error": fail_msg,
        }

    steps.append({
        "id": "smoke_test",
        "label": "Generation smoke test",
        "passed": True,
        "detail": f"Valid JSON reply received from {selected}.",
    })
    return {
        "ok": True,
        "base_url": url_base,
        "configured_model": cfg_model,
        "model_source": eff["model_source"],
        "installed_models": models,
        "selected_model": selected,
        "selection_reason": sel_reason,
        "is_qwen": is_qwen,
        "friendly_label": friendly_local_model_label(selected),
        "steps": steps,
        "error": None,
    }


def format_local_model_check(result: dict[str, Any]) -> str:
    """Format human-readable PASS/FAIL output for `cutforge model check`."""
    lines = [f"CutForge Local Model Check ({result.get('base_url', DEFAULT_OLLAMA_BASE_URL)})"]
    for step in result.get("steps") or []:
        badge = "PASS" if step.get("passed") else "FAIL"
        lines.append(f"  [{badge}] {step.get('label')}: {step.get('detail')}")
    if result.get("ok"):
        lines.append(f"RESULT: PASS (selected model: {result.get('selected_model')})")
    else:
        lines.append(f"RESULT: FAIL — {result.get('error') or 'Local model check failed.'}")
    return "\n".join(lines)


def probe_lmstudio(*, base_url: str | None = None, timeout: float = PROBE_TIMEOUT_SECONDS) -> dict[str, Any]:
    eff = resolve_lmstudio_settings()
    url_base = normalize_local_url(base_url, eff["base_url"]) if base_url else eff["base_url"]
    code, data, err = _http_get_json(f"{url_base}/v1/models", timeout=timeout)
    models: list[str] = []
    if code == 200 and isinstance(data, dict):
        for item in data.get("data") or []:
            if isinstance(item, dict):
                mid = str(item.get("id") or "").strip()
                if mid:
                    models.append(mid)
        selected = eff["model"] or (models[0] if models else "")
        ready = bool(models)
        if ready:
            msg = f"Online at {url_base} — {len(models)} loaded model(s) (active: {selected})."
        else:
            msg = (
                f"LM Studio server is running at {url_base}, but no model is loaded. "
                "Load a chat model in LM Studio's Local Server tab."
            )
        return {
            "backend": "lmstudio",
            "label": "LM Studio (Local LLM)",
            "base_url": url_base,
            "url_source": eff["url_source"],
            "reachable": True,
            "ready": ready,
            "status": "READY" if ready else "NO MODELS",
            "models": models,
            "selected_model": selected,
            "configured_model": eff["model"],
            "message": msg,
        }

    return {
        "backend": "lmstudio",
        "label": "LM Studio (Local LLM)",
        "base_url": url_base,
        "url_source": eff["url_source"],
        "reachable": False,
        "ready": False,
        "status": "OFFLINE",
        "models": [],
        "selected_model": eff["model"],
        "configured_model": eff["model"],
        "message": (
            f"Not reachable at {url_base} ({err or 'connection refused'}). "
            "Open LM Studio (https://lmstudio.ai), load a model, and start the Local Server on port 1234."
        ),
    }


def probe_comfyui(*, base_url: str | None = None, timeout: float = PROBE_TIMEOUT_SECONDS) -> dict[str, Any]:
    eff = resolve_comfyui_settings()
    url_base = normalize_local_url(base_url, eff["base_url"]) if base_url else eff["base_url"]
    code, stats, err = _http_get_json(f"{url_base}/system_stats", timeout=timeout)
    if code != 200 or not isinstance(stats, dict):
        return {
            "backend": "comfyui",
            "label": "ComfyUI (Local Images & Video)",
            "base_url": url_base,
            "url_source": eff["url_source"],
            "reachable": False,
            "ready": False,
            "status": "OFFLINE",
            "checkpoints": [],
            "selected_checkpoint": eff["checkpoint"],
            "image_workflow": eff["image_workflow"],
            "video_workflow": eff["video_workflow"],
            "video_workflow_configured": bool(eff["video_workflow"] and Path(eff["video_workflow"]).is_file()),
            "gpu_summary": None,
            "message": (
                f"Not reachable at {url_base} ({err or 'connection refused'}). "
                "Start ComfyUI (https://comfy.org) locally on port 8188 for free local image & video generation."
            ),
        }

    # Parse optional GPU info from /system_stats
    gpu_summary: str | None = None
    devices = stats.get("devices")
    if isinstance(devices, list) and devices and isinstance(devices[0], dict):
        dev0 = devices[0]
        dname = str(dev0.get("name") or dev0.get("type") or "").strip()
        vram = dev0.get("vram_total")
        if isinstance(vram, (int, float)) and vram > 0:
            gpu_summary = f"{dname} ({vram / (1024**3):.1f} GB VRAM)"
        elif dname:
            gpu_summary = dname

    # Fetch available checkpoints from /object_info/CheckpointLoaderSimple (or /models/checkpoints)
    checkpoints: list[str] = []
    c_code, c_data, _ = _http_get_json(f"{url_base}/object_info/CheckpointLoaderSimple", timeout=timeout)
    if c_code == 200 and isinstance(c_data, dict):
        cls = c_data.get("CheckpointLoaderSimple")
        if isinstance(cls, dict):
            req = (cls.get("input") or {}).get("required") or {}
            ck = req.get("ckpt_name")
            if isinstance(ck, list) and ck and isinstance(ck[0], list):
                checkpoints = [str(x).strip() for x in ck[0] if str(x).strip()]
    if not checkpoints:
        m_code, m_data, _ = _http_get_json(f"{url_base}/models/checkpoints", timeout=timeout)
        if m_code == 200 and isinstance(m_data, list):
            checkpoints = [str(x).strip() for x in m_data if str(x).strip()]

    selected_ckpt = eff["checkpoint"] or (checkpoints[0] if checkpoints else "")
    has_custom_img_wf = bool(eff["image_workflow"] and Path(eff["image_workflow"]).is_file())
    has_custom_vid_wf = bool(eff["video_workflow"] and Path(eff["video_workflow"]).is_file())
    ready = bool(selected_ckpt or has_custom_img_wf)

    if ready:
        gpu_note = f" [{gpu_summary}]" if gpu_summary else ""
        vid_note = " + video workflow ready" if has_custom_vid_wf else ""
        msg = (
            f"Online at {url_base}{gpu_note} — {len(checkpoints)} checkpoint(s)"
            f"{f' (active: {selected_ckpt})' if selected_ckpt else ''}{vid_note}."
        )
    else:
        msg = (
            f"ComfyUI is running at {url_base}, but no checkpoint models were found and no custom "
            "image workflow is configured. Place a checkpoint in ComfyUI/models/checkpoints or set an Image Workflow JSON."
        )

    return {
        "backend": "comfyui",
        "label": "ComfyUI (Local Images & Video)",
        "base_url": url_base,
        "url_source": eff["url_source"],
        "reachable": True,
        "ready": ready,
        "status": "READY" if ready else "NO CHECKPOINT",
        "checkpoints": checkpoints,
        "selected_checkpoint": selected_ckpt,
        "configured_checkpoint": eff["checkpoint"],
        "image_workflow": eff["image_workflow"],
        "video_workflow": eff["video_workflow"],
        "video_workflow_configured": has_custom_vid_wf,
        "gpu_summary": gpu_summary,
        "message": msg,
    }


def probe_all_local_ai(*, timeout: float = PROBE_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Probe Ollama, LM Studio, and ComfyUI and return complete local AI status."""
    ollama = probe_ollama(timeout=timeout)
    lmstudio = probe_lmstudio(timeout=timeout)
    comfyui = probe_comfyui(timeout=timeout)
    routing_mode = resolve_routing_mode()
    return {
        "routing_mode": routing_mode,
        "valid_routing_modes": list(VALID_ROUTING_MODES),
        "config_path": str(get_local_ai_config_path()),
        "backends": {
            "ollama": ollama,
            "lmstudio": lmstudio,
            "comfyui": comfyui,
        },
        "any_local_llm_ready": bool(ollama["ready"] or lmstudio["ready"]),
        "comfyui_ready": bool(comfyui["ready"]),
    }


def format_local_ai_check(*, timeout: float = PROBE_TIMEOUT_SECONDS) -> str:
    """Human-readable `cutforge config local-check` report."""
    info = probe_all_local_ai(timeout=timeout)
    lines = [
        f"CutForge Local AI Status (routing={info['routing_mode']} | config={info['config_path']}):",
    ]
    for key in ("ollama", "lmstudio", "comfyui"):
        st = info["backends"][key]
        lines.append(f"  - {st['label']}: {st['status']} ({st['base_url']}, {st['url_source']})")
        lines.append(f"      {st['message']}")
    return "\n".join(lines)
