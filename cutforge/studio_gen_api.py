"""Backend controller for CutForge Studio's Prompt-to-Video & Webcam workflow (<= 30 min)."""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from .gen.compile import compile_draft
from .gen.models import (
    ApprovalError,
    BASELINE_LONGFORM_MINUTES,
    DEFAULT_PROVIDER,
    GenerationError,
    RequestValidationError,
    VALID_PROVIDERS,
    VALID_VISUAL_GEN_MODES,
)
from .gen.providers import assert_provider_ready, get_provider
from .gen.workflow import approve_draft, generate_draft
from .local_ai import probe_all_local_ai
from .pipeline import BuildError, build_project
from .provider_config import format_generating_with_header, list_provider_statuses, resolve_provider_key
from .schema import DEFAULT_VIDEO_STYLE, normalize_video_style_value, safe_filename
from .tts_local import default_local_tts_cmd, list_local_voices


class StudioGenController:
    """Manages guarded generate -> approve -> compile & build jobs for the local Studio web UI."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def get_config(self) -> dict[str, Any]:
        statuses = list_provider_statuses()
        by_id = {st["provider"]: st for st in statuses}
        has_gemini = bool(by_id["gemini"]["configured"])
        has_claude = bool(by_id["claude"]["configured"])
        has_openai = bool(by_id["openai"]["configured"])
        has_muse = bool(by_id["muse"]["configured"])
        has_amd_cloud = bool(by_id["amd-cloud"]["configured"])
        has_google_cloud = bool(by_id["google-cloud"]["configured"])

        local_ai = probe_all_local_ai(timeout=1.0)
        routing_mode = local_ai["routing_mode"]
        has_ollama = bool(local_ai["backends"]["ollama"]["ready"])
        has_lmstudio = bool(local_ai["backends"]["lmstudio"]["ready"])
        has_comfyui = bool(local_ai["backends"]["comfyui"]["ready"])

        # Hybrid routing default provider (NEVER silently defaults to mock!
        # Fresh installs ALWAYS default to Local (`ollama`). AMD Cloud & Google Cloud are ONLY
        # used when explicitly selected by the owner — never auto-selected.)
        cloud_first = (
            "gemini"
            if has_gemini
            else ("claude" if has_claude else ("openai" if has_openai else ("muse" if has_muse else None)))
        )
        local_first = "ollama" if has_ollama else ("lmstudio" if has_lmstudio else None)

        if routing_mode == "local_only":
            default_provider = local_first or "ollama"
        elif routing_mode == "cloud_only":
            default_provider = cloud_first or "gemini"
        else:
            # Fresh install & local_first: Local is ALWAYS the default when no local/cloud is configured,
            # and whenever a local runtime is ready.
            default_provider = local_first or cloud_first or "ollama"

        default_visual_gen = "comfyui" if (has_comfyui and routing_mode != "cloud_only") else "local"
        default_tts = os.environ.get("CUTFORGE_TTS_CMD") or (
            default_local_tts_cmd() if sys.platform == "win32" else None
        )
        ollama_info = local_ai["backends"]["ollama"]
        return {
            "baseline_minutes": BASELINE_LONGFORM_MINUTES,
            "default_minutes": 15,
            "presets_minutes": [15, 30, 60, 120],
            "providers": list(VALID_PROVIDERS),
            "provider_statuses": statuses,
            "local_ai": local_ai,
            "routing_mode": routing_mode,
            "default_provider": default_provider,
            "local_model": ollama_info.get("selected_model") or "",
            "local_model_configured": ollama_info.get("configured_model") or "",
            "local_model_source": ollama_info.get("model_source") or "auto",
            "local_model_friendly": ollama_info.get("friendly_label") or "",
            "local_model_ready": bool(ollama_info.get("ready")),
            "local_model_error": ollama_info.get("error") or "",
            "local_installed_models": list(ollama_info.get("models") or []),
            "visual_gen_modes": ["local", "gemini"],
            "all_visual_gen_modes": list(VALID_VISUAL_GEN_MODES),
            "default_visual_gen": default_visual_gen,
            "has_ollama": has_ollama,
            "has_lmstudio": has_lmstudio,
            "has_comfyui": has_comfyui,
            "has_amd_cloud": has_amd_cloud,
            "has_google_cloud": has_google_cloud,
            "has_gemini_key": has_gemini,
            "has_claude_key": has_claude,
            "has_openai_key": has_openai,
            "has_muse_key": has_muse,
            "local_voices": list_local_voices(),
            "default_tts_cmd": default_tts,
        }

    def has_active_build_for_project(self, project_dir: Path) -> bool:
        """Return True if any Studio build job is currently running inside `project_dir`."""
        target = project_dir.resolve()
        with self._lock:
            for job in self._jobs.values():
                if job.get("state") != "running":
                    continue
                for key in ("project_path", "draft_dir"):
                    raw = job.get(key)
                    if not raw:
                        continue
                    try:
                        p = Path(raw).resolve()
                        if p == target or target in p.parents or p in target.parents:
                            return True
                    except OSError:
                        continue
        return False

    def generate_from_prompt(
        self,
        *,
        title: str,
        prompt: str,
        target_minutes: float = 15.0,
        provider: str = DEFAULT_PROVIDER,
        visual_gen: str = "local",
        style: str = "realistic",
        webcam_clips: list[str] | None = None,
        voice_name: str = "default",
        voice_speed: int = 100,
        tts_cmd: str | None = None,
        out_root: Path | None = None,
    ) -> dict[str, Any]:
        clean_title = (title or "").strip()
        clean_prompt = (prompt or "").strip()
        if not clean_title:
            raise RequestValidationError("Title is required.")
        if not clean_prompt:
            raise RequestValidationError("Prompt is required.")
        try:
            mins = float(target_minutes)
        except (TypeError, ValueError) as exc:
            raise RequestValidationError("Target minutes must be numeric.") from exc
        if mins <= 0:
            raise RequestValidationError(
                f"Target minutes must be positive (got {mins:g})."
            )

        chosen_style = normalize_video_style_value(style)
        if chosen_style is None:
            raise RequestValidationError(
                f"Video style must be 'realistic' or 'animation' (got {style!r})."
            )

        chosen_provider = (provider or DEFAULT_PROVIDER).strip().lower()
        if chosen_provider == "chatgpt":
            chosen_provider = "openai"
        elif chosen_provider == "lm-studio":
            chosen_provider = "lmstudio"
        elif chosen_provider in ("amd", "amd_cloud"):
            chosen_provider = "amd-cloud"
        elif chosen_provider in ("gcp", "vertex", "google_cloud"):
            chosen_provider = "google-cloud"
        # No silent fallback rule (v2.9): verify provider credentials BEFORE writing request or creating draft!
        assert_provider_ready(get_provider(chosen_provider))

        base = (out_root or (self.workspace_dir / "studio_projects")).resolve()
        base.mkdir(parents=True, exist_ok=True)
        stem = safe_filename(clean_title)
        req_path = base / f"{stem}.request.json"

        wc_list = [str(p).strip() for p in (webcam_clips or []) if str(p).strip()]
        default_cap_mb = max(98.0, round(mins * 8.0, 1)) if mins > 30.0 else 98.0
        req_payload: dict[str, Any] = {
            "template": "longform",
            "title": clean_title,
            "prompt": clean_prompt,
            "provider": chosen_provider,
            "target_minutes": mins,
            "visual_gen": visual_gen or "local",
            **({"style": chosen_style} if chosen_style != DEFAULT_VIDEO_STYLE else {}),
            "voice": {"name": (voice_name or "default").strip(), "speed": int(voice_speed or 100)},
            "canvas": {"width": 1280, "height": 720},
            "output": {"size_cap_mb": default_cap_mb},
        }
        if wc_list:
            req_payload["webcam_clips"] = wc_list
        eff_tts = tts_cmd or os.environ.get("CUTFORGE_TTS_CMD") or (
            default_local_tts_cmd() if sys.platform == "win32" else None
        )
        if eff_tts:
            req_payload["tts_cmd"] = eff_tts

        req_path.write_text(json.dumps(req_payload, indent=2) + "\n", encoding="utf-8")
        draft_dir = generate_draft(req_path, provider_override=chosen_provider)

        plan = json.loads((draft_dir / "script-plan.json").read_text(encoding="utf-8"))
        script_md = (draft_dir / "script.md").read_text(encoding="utf-8")
        report = json.loads((draft_dir / "generation-report.json").read_text(encoding="utf-8"))
        wc_seg_count = sum(
            1 for s in (plan.get("segments") or []) if (s.get("visual") or {}).get("kind") == "webcam_clip"
        )
        return {
            "draft_dir": str(draft_dir),
            "request_path": str(req_path),
            "status": "draft",
            "title": plan.get("title"),
            "provider": report.get("provider"),
            "model": report.get("model"),
            "generating_with": report.get("generating_with")
            or format_generating_with_header(str(report.get("provider") or ""), str(report.get("model") or "")),
            "is_mock": bool(report.get("is_mock", report.get("provider") == "mock")),
            "style": chosen_style,
            "target_minutes": mins,
            "total_words": report.get("total_words"),
            "estimated_minutes": report.get("estimated_minutes"),
            "chapter_count": len(plan.get("chapters") or []),
            "segment_count": len(plan.get("segments") or []),
            "webcam_segment_count": wc_seg_count,
            "script_md": script_md,
        }

    def approve(self, draft_dir: str, *, approved_by: str = "studio-user") -> dict[str, Any]:
        if not draft_dir or not draft_dir.strip():
            raise ApprovalError("Missing draft_dir to approve.")
        status = approve_draft(Path(draft_dir), approved_by=approved_by)
        return {"draft_dir": str(Path(draft_dir).resolve()), **status}

    def start_build(
        self,
        draft_dir: str,
        *,
        tts_cmd: str | None = None,
        skip_web: bool = False,
        sync: bool = False,
    ) -> dict[str, Any]:
        if not draft_dir or not draft_dir.strip():
            raise ApprovalError("Missing draft_dir to compile and build.")
        resolved = Path(draft_dir).resolve()
        status_path = resolved / "status.json"
        if not status_path.is_file():
            raise ApprovalError(f"Draft is not approved: missing {status_path}")
        st_data = json.loads(status_path.read_text(encoding="utf-8"))
        if st_data.get("state") != "approved":
            raise ApprovalError(
                f"Refusing to build unapproved draft (state={st_data.get('state')!r}). Approve the draft first."
            )

        eff_tts = tts_cmd or os.environ.get("CUTFORGE_TTS_CMD") or (
            default_local_tts_cmd() if sys.platform == "win32" else None
        )
        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "job_id": job_id,
            "draft_dir": str(resolved),
            "state": "running",
            "phase": "compiling",
            "project_path": None,
            "master_path": None,
            "web_path": None,
            "srt_path": None,
            "chapters_txt_path": None,
            "report_txt_path": None,
            "master_duration_seconds": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            try:
                comp = compile_draft(resolved, tts_cmd_override=eff_tts)
                with self._lock:
                    job["phase"] = "building"
                    job["project_path"] = str(comp.project_path)
                    job["chapters_txt_path"] = str(comp.chapters_txt_path) if comp.chapters_txt_path else None
                rep = build_project(
                    comp.project_path,
                    skip_web=skip_web,
                    tts_cmd_override=eff_tts,
                )
                with self._lock:
                    job["state"] = "done"
                    job["phase"] = "complete"
                    job["master_path"] = rep.master_path
                    job["web_path"] = rep.web_path
                    job["srt_path"] = rep.srt_path
                    job["master_duration_seconds"] = rep.master_duration_seconds
                    job["report_txt_path"] = str(
                        Path(rep.master_path).with_name(
                            Path(rep.master_path).name.replace(".master.mp4", ".report.txt")
                        )
                    ) if rep.master_path else None
            except (GenerationError, BuildError, Exception) as exc:
                with self._lock:
                    job["state"] = "error"
                    job["phase"] = "failed"
                    job["error"] = str(exc)

        if sync:
            _worker()
            with self._lock:
                return dict(self._jobs[job_id])

        t = threading.Thread(target=_worker, name=f"cutforge-build-{job_id}", daemon=True)
        t.start()
        with self._lock:
            return dict(self._jobs[job_id])

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j is not None else None
