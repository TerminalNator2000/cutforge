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
import stat
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .youtube_upload import get_local_app_data_dir


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_LMSTUDIO_BASE_URL = "http://127.0.0.1:1234"
DEFAULT_COMFYUI_BASE_URL = "http://127.0.0.1:8188"

VALID_LOCAL_BACKENDS: tuple[str, ...] = ("ollama", "lmstudio", "comfyui")
VALID_ROUTING_MODES: tuple[str, ...] = ("local_first", "local_only", "cloud_only")
DEFAULT_ROUTING_MODE = "local_first"

PROBE_TIMEOUT_SECONDS = 2.5


class LocalAIConfigError(RuntimeError):
    """Raised when local AI backend configuration is invalid."""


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
    # Ensure base URLs never blank out
    if not clean["ollama"]["base_url"]:
        clean["ollama"]["base_url"] = DEFAULT_OLLAMA_BASE_URL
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
    env_url = os.environ.get("CUTFORGE_OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST")
    env_model = os.environ.get("CUTFORGE_OLLAMA_MODEL")
    base_url = normalize_local_url(env_url or cfg.get("base_url") or "", DEFAULT_OLLAMA_BASE_URL)
    model = (env_model if env_model is not None else cfg.get("model") or "").strip()
    return {
        "base_url": base_url,
        "model": model,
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
    checkpoint: str | None = None,
    image_workflow: str | None = None,
    video_workflow: str | None = None,
) -> dict[str, Any]:
    key = (backend or "").strip().lower()
    if key == "lm-studio":
        key = "lmstudio"
    if key not in VALID_LOCAL_BACKENDS:
        raise LocalAIConfigError(
            f"Unknown local AI backend {backend!r}. Supported: {', '.join(VALID_LOCAL_BACKENDS)}."
        )
    cfg = load_local_ai_config()
    defaults = _default_config()[key]
    if base_url is not None:
        cfg[key]["base_url"] = normalize_local_url(base_url, defaults["base_url"])
    if key in ("ollama", "lmstudio") and model is not None:
        cfg[key]["model"] = model.strip()
    if key == "comfyui":
        if checkpoint is not None:
            cfg[key]["checkpoint"] = checkpoint.strip()
        if image_workflow is not None:
            cfg[key]["image_workflow"] = image_workflow.strip()
        if video_workflow is not None:
            cfg[key]["video_workflow"] = video_workflow.strip()
    return save_local_ai_config(cfg)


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


def probe_ollama(*, base_url: str | None = None, timeout: float = PROBE_TIMEOUT_SECONDS) -> dict[str, Any]:
    eff = resolve_ollama_settings()
    url_base = normalize_local_url(base_url, eff["base_url"]) if base_url else eff["base_url"]
    code, data, err = _http_get_json(f"{url_base}/api/tags", timeout=timeout)
    models: list[str] = []
    if code == 200 and isinstance(data, dict):
        for item in data.get("models") or []:
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("model") or "").strip()
                if name:
                    models.append(name)
        selected = eff["model"] or (models[0] if models else "")
        ready = bool(models)
        if ready:
            msg = f"Online at {url_base} — {len(models)} model(s) installed (active: {selected})."
        else:
            msg = (
                f"Ollama is running at {url_base}, but no models are installed. "
                "Run `ollama pull qwen2.5:7b` (or another model) to generate scripts locally."
            )
        return {
            "backend": "ollama",
            "label": "Ollama (Local LLM)",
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
        "backend": "ollama",
        "label": "Ollama (Local LLM)",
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
            "Install Ollama (https://ollama.com), start it, and pull a model (e.g. `ollama pull qwen2.5:7b`)."
        ),
    }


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
