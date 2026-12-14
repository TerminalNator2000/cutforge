"""Data models, hand-rolled stdlib schema validation, gender/voice guard, and secrets redaction."""

from __future__ import annotations

import json
import os
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..schema import DEFAULT_VIDEO_STYLE, THEMES, VALID_VIDEO_STYLES, normalize_video_style_value


VALID_TEMPLATES: tuple[str, ...] = ("training", "behind-the-mask", "short", "reel", "longform")
VALID_PROVIDERS: tuple[str, ...] = (
    "local",
    "ollama",
    "lmstudio",
    "amd-cloud",
    "google-cloud",
    "gemini",
    "claude",
    "openai",
    "muse",
    "mock",
)
DEFAULT_PROVIDER = "local"
VALID_VISUAL_GEN_MODES: tuple[str, ...] = ("local", "comfyui", "gemini")
BASELINE_LONGFORM_MINUTES = 30.0

VALID_PRESENTER_KINDS: tuple[str, ...] = ("none", "masked_host", "female_defender", "presenter")
VALID_GENDERS: tuple[str, ...] = ("male", "female", "neutral")
VALID_SOURCE_KINDS: tuple[str, ...] = (
    "screen_recording",
    "screenshot",
    "doc",
    "url",
    "clip",
    "audio",
    "webcam",
)
VALID_VISUAL_KINDS: tuple[str, ...] = (
    "screen_recording",
    "screenshot",
    "host_clip",
    "webcam_clip",
    "globe",
    "headline_card",
    "title_card",
    "slide_card",
    "callout_card",
    "broll",
    "still",
)
VALID_GOV_WARNINGS: tuple[str, ...] = ("present", "none_found")

DEFAULT_TARGET_MINUTES: dict[str, float] = {
    "training": 3.0,
    "behind-the-mask": 5.0,
    "short": 0.75,
    "reel": 0.5,
    "longform": 15.0,
}

SECRET_ENV_VARS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_ACCESS_TOKEN",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "MUSE_API_KEY",
    "AMD_CLOUD_API_KEY",
    "GOOGLE_CLOUD_API_KEY",
    "VERTEX_API_KEY",
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class GenerationError(RuntimeError):
    """Base error for CutForge v2 generation, approval, and compilation."""


class RequestValidationError(GenerationError):
    """Raised when a generation request fails validation or the gender/voice guard."""


class PlanValidationError(GenerationError):
    """Raised when a generated script plan fails validation after repair retry."""


class ApprovalError(GenerationError):
    """Raised when attempting to compile an unapproved draft or approve an invalid draft."""


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Replace any configured API key / token value (env or Settings, raw or URL-encoded) with [REDACTED]."""
    if not text:
        return text
    secrets: list[str] = []
    for env_name in SECRET_ENV_VARS:
        val = os.environ.get(env_name, "")
        if val:
            secrets.append(val)
    try:
        from ..provider_config import all_stored_secret_values

        secrets.extend(all_stored_secret_values())
    except Exception:
        pass
    for extra in extra_secrets:
        if extra:
            secrets.append(extra)

    # Longest first to avoid partial masking leaving fragments behind
    result = text
    for secret in sorted(set(secrets), key=len, reverse=True):
        if len(secret) < 4:
            continue
        result = result.replace(secret, "[REDACTED]")
        quoted = urllib.parse.quote(secret, safe="")
        if quoted != secret:
            result = result.replace(quoted, "[REDACTED]")
    return result


def redact_structure(obj: Any, extra_secrets: Sequence[str] = ()) -> Any:
    """Recursively redact secrets in JSON-compatible structures."""
    if isinstance(obj, str):
        return redact_secrets(obj, extra_secrets)
    if isinstance(obj, list):
        return [redact_structure(item, extra_secrets) for item in obj]
    if isinstance(obj, dict):
        return {k: redact_structure(v, extra_secrets) for k, v in obj.items()}
    return obj


def load_system_prompt(template: str) -> str:
    """Load the editable markdown system prompt for a template."""
    if template not in VALID_TEMPLATES:
        raise RequestValidationError(f"Unknown template {template!r}; expected one of: {', '.join(VALID_TEMPLATES)}")
    prompt_path = PROMPTS_DIR / f"{template}.md"
    if not prompt_path.is_file():
        raise GenerationError(f"System prompt file missing: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


@dataclass(frozen=True)
class RequestVoice:
    name: str
    gender: str | None = None
    speed: int = 100


@dataclass(frozen=True)
class RequestPresenter:
    kind: str = "none"
    gender: str | None = None


@dataclass(frozen=True)
class RequestSource:
    kind: str
    path: str | None = None
    url: str | None = None
    note: str = ""


@dataclass(frozen=True)
class GenerationRequest:
    template: str
    title: str
    prompt: str
    provider: str
    audience: str
    target_minutes: float
    voice: RequestVoice
    presenter: RequestPresenter
    sources: tuple[RequestSource, ...]
    canvas_width: int
    canvas_height: int
    size_cap_mb: float
    presenter_id: str | None = None
    webcam_clips: tuple[str, ...] = ()
    visual_gen: str = "local"
    style: str = DEFAULT_VIDEO_STYLE
    raw_voice_provided: bool = False
    raw_presenter_provided: bool = False
    tts_cmd: str | None = None
    request_dir: Path | None = None
    raw_data: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def effective_presenter_gender(self) -> str | None:
        if self.presenter.gender:
            return self.presenter.gender
        if self.presenter.kind == "female_defender":
            return "female"
        return None

    def to_sanitized_dict(self) -> dict[str, Any]:
        return redact_structure(
            {
                "template": self.template,
                "title": self.title,
                "prompt": self.prompt,
                "provider": self.provider,
                "audience": self.audience,
                "target_minutes": self.target_minutes,
                **({"presenter_id": self.presenter_id} if self.presenter_id else {}),
                **({"webcam_clips": list(self.webcam_clips)} if self.webcam_clips else {}),
                **({"visual_gen": self.visual_gen} if self.visual_gen != "local" else {}),
                **({"style": self.style} if self.style != DEFAULT_VIDEO_STYLE else {}),
                "voice": {
                    "name": self.voice.name,
                    "gender": self.voice.gender,
                    "speed": self.voice.speed,
                },
                "presenter": {
                    "kind": self.presenter.kind,
                    "gender": self.presenter.gender,
                },
                "sources": [
                    {
                        "kind": s.kind,
                        **({"path": s.path} if s.path is not None else {}),
                        **({"url": s.url} if s.url is not None else {}),
                        **({"note": s.note} if s.note else {}),
                    }
                    for s in self.sources
                ],
                "canvas": {"width": self.canvas_width, "height": self.canvas_height},
                "output": {"size_cap_mb": self.size_cap_mb},
                **({"tts_cmd": self.tts_cmd} if self.tts_cmd else {}),
            }
        )


def parse_generation_request(
    raw: dict[str, Any],
    *,
    provider_override: str | None = None,
    request_dir: Path | None = None,
) -> GenerationRequest:
    """Validate a generation request dict including the mandatory gender/voice guard."""
    if not isinstance(raw, dict):
        raise RequestValidationError("Generation request JSON must be an object.")

    errors: list[str] = []

    if "duration" in raw:
        errors.append("Forbidden hand-typed 'duration' field in generation request; use 'target_minutes' to size script.")

    template = raw.get("template")
    if not isinstance(template, str) or template not in VALID_TEMPLATES:
        errors.append(f"Invalid 'template' {template!r}; expected one of: {', '.join(VALID_TEMPLATES)}.")
        template_val = "training"
    else:
        template_val = template

    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        errors.append("Missing or empty 'title' string.")
        title_val = ""
    else:
        title_val = title.strip()

    prompt = raw.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        errors.append("Missing or empty 'prompt' string.")
        prompt_val = ""
    else:
        prompt_val = prompt.strip()

    provider = provider_override if provider_override is not None else raw.get("provider", DEFAULT_PROVIDER)
    if isinstance(provider, str) and provider.strip().lower() == "chatgpt":
        provider = "openai"
    if not isinstance(provider, str) or provider not in VALID_PROVIDERS:
        errors.append(f"Invalid 'provider' {provider!r}; expected one of: {', '.join(VALID_PROVIDERS)}.")
        provider_val = DEFAULT_PROVIDER
    else:
        provider_val = provider

    audience = raw.get("audience", "")
    if audience is None:
        audience = ""
    if not isinstance(audience, str):
        errors.append("'audience' must be a string.")
        audience = ""

    raw_target = raw.get("target_minutes", DEFAULT_TARGET_MINUTES.get(template_val, 3.0))
    if not _is_number(raw_target) or float(raw_target) <= 0:
        errors.append("'target_minutes' must be a positive number.")
        target_minutes = DEFAULT_TARGET_MINUTES.get(template_val, 3.0)
    else:
        target_minutes = float(raw_target)

    raw_visual_gen = raw.get("visual_gen", "local")
    if raw_visual_gen is None:
        raw_visual_gen = "local"
    if not isinstance(raw_visual_gen, str) or raw_visual_gen.strip().lower() not in VALID_VISUAL_GEN_MODES:
        errors.append(
            f"Invalid 'visual_gen' {raw_visual_gen!r}; expected one of: {', '.join(VALID_VISUAL_GEN_MODES)}."
        )
        visual_gen = "local"
    else:
        visual_gen = raw_visual_gen.strip().lower()

    # Video style (v2.15.0): "realistic" default, or "animation"
    style_val = normalize_video_style_value(raw.get("style", DEFAULT_VIDEO_STYLE))
    if style_val is None:
        errors.append(
            f"Invalid 'style' {raw.get('style')!r}; expected one of: {', '.join(VALID_VIDEO_STYLES)}."
        )
        style_val = DEFAULT_VIDEO_STYLE

    # Optional explicit webcam_clips list (also merged with any sources[kind=='webcam'])
    parsed_webcam_clips: list[str] = []
    raw_wc = raw.get("webcam_clips")
    if raw_wc is not None:
        if isinstance(raw_wc, str) and raw_wc.strip():
            parsed_webcam_clips.append(raw_wc.strip())
        elif isinstance(raw_wc, list):
            for idx_wc, item in enumerate(raw_wc):
                if not isinstance(item, str) or not item.strip():
                    errors.append(f"webcam_clips[{idx_wc}] must be a non-empty file path string.")
                else:
                    parsed_webcam_clips.append(item.strip())
        else:
            errors.append("'webcam_clips' must be an array of file path strings (or a single path string).")

    # Optional presenter_id (Voice & Avatar Bank pair lock)
    raw_pid = raw.get("presenter_id")
    presenter_id: str | None = None
    if raw_pid is not None:
        if not isinstance(raw_pid, str) or not raw_pid.strip():
            errors.append("'presenter_id' must be a non-empty string if provided.")
        else:
            presenter_id = raw_pid.strip()

    # Voice
    raw_voice = raw.get("voice")
    raw_voice_provided = raw_voice is not None
    voice_name = "default"
    voice_gender: str | None = None
    voice_speed = 100
    if raw_voice is not None:
        if not isinstance(raw_voice, dict):
            errors.append("'voice' must be an object.")
        else:
            vn = raw_voice.get("name", "default")
            if not isinstance(vn, str) or not vn.strip():
                errors.append("'voice.name' must be a non-empty string.")
            else:
                voice_name = vn.strip()
            vg = raw_voice.get("gender")
            if vg is not None:
                if not isinstance(vg, str) or vg.strip().lower() not in VALID_GENDERS:
                    errors.append(f"'voice.gender' must be one of {', '.join(VALID_GENDERS)} (got {vg!r}).")
                else:
                    voice_gender = vg.strip().lower()
            vs = raw_voice.get("speed", 100)
            if not _is_number(vs) or float(vs) <= 0:
                errors.append("'voice.speed' must be a positive number.")
            else:
                voice_speed = int(round(float(vs)))

    # Presenter
    raw_pres = raw.get("presenter")
    raw_presenter_provided = raw_pres is not None
    pres_kind = "none"
    pres_gender: str | None = None
    if raw_pres is not None:
        if not isinstance(raw_pres, dict):
            errors.append("'presenter' must be an object.")
        else:
            pk = raw_pres.get("kind", "none")
            if not isinstance(pk, str) or pk not in VALID_PRESENTER_KINDS:
                errors.append(f"'presenter.kind' must be one of {', '.join(VALID_PRESENTER_KINDS)} (got {pk!r}).")
            else:
                pres_kind = pk
            pg = raw_pres.get("gender")
            if pg is not None:
                if not isinstance(pg, str) or pg.strip().lower() not in VALID_GENDERS:
                    errors.append(f"'presenter.gender' must be one of {', '.join(VALID_GENDERS)} (got {pg!r}).")
                else:
                    pres_gender = pg.strip().lower()

    # CRITICAL GUARD (before any provider call): presenter gender must not conflict with voice gender
    eff_pres_gender = pres_gender or ("female" if pres_kind == "female_defender" else None)
    if eff_pres_gender is not None and voice_gender is not None and eff_pres_gender != voice_gender:
        errors.append(
            f"Gender/voice mismatch: presenter gender '{eff_pres_gender}' does not match "
            f"voice gender '{voice_gender}'. Match presenter and voice genders before generating."
        )

    # Sources
    raw_sources = raw.get("sources", [])
    parsed_sources: list[RequestSource] = []
    if raw_sources is None:
        raw_sources = []
    if not isinstance(raw_sources, list):
        errors.append("'sources' must be an array.")
    else:
        for idx, s_raw in enumerate(raw_sources):
            if not isinstance(s_raw, dict):
                errors.append(f"sources[{idx}] must be an object.")
                continue
            sk = s_raw.get("kind")
            if not isinstance(sk, str) or sk not in VALID_SOURCE_KINDS:
                errors.append(f"sources[{idx}].kind invalid ({sk!r}); valid: {', '.join(VALID_SOURCE_KINDS)}.")
                sk = "doc"
            sp = s_raw.get("path")
            su = s_raw.get("url")
            sn = s_raw.get("note", "")
            if sp is not None and (not isinstance(sp, str) or not sp.strip()):
                errors.append(f"sources[{idx}].path must be a non-empty string if set.")
                sp = None
            if su is not None and (not isinstance(su, str) or not su.strip()):
                errors.append(f"sources[{idx}].url must be a non-empty string if set.")
                su = None
            if sp is None and su is None:
                errors.append(f"sources[{idx}] must specify 'path' or 'url'.")
            if sn is not None and not isinstance(sn, str):
                errors.append(f"sources[{idx}].note must be a string.")
                sn = ""
            parsed_sources.append(RequestSource(kind=sk, path=sp, url=su, note=sn or ""))

    # Canvas
    default_w, default_h = (1080, 1920) if template_val in ("short", "reel") else (1280, 720)
    raw_canvas = raw.get("canvas")
    canvas_w, canvas_h = default_w, default_h
    if raw_canvas is not None:
        if not isinstance(raw_canvas, dict):
            errors.append("'canvas' must be an object with 'width' and 'height'.")
        else:
            cw = raw_canvas.get("width", default_w)
            ch = raw_canvas.get("height", default_h)
            if not isinstance(cw, int) or isinstance(cw, bool) or cw <= 0:
                errors.append("'canvas.width' must be a positive integer.")
            else:
                canvas_w = cw
            if not isinstance(ch, int) or isinstance(ch, bool) or ch <= 0:
                errors.append("'canvas.height' must be a positive integer.")
            else:
                canvas_h = ch

    if template_val == "short" and (canvas_w != 1080 or canvas_h != 1920):
        errors.append(f"'short' template requires vertical 1080x1920 canvas (got {canvas_w}x{canvas_h}).")

    # Output (auto-scale default size cap for multi-hour videos when not explicitly set)
    default_cap_mb = max(98.0, round(target_minutes * 8.0, 1)) if (template_val == "longform" and target_minutes > 30.0) else 98.0
    raw_output = raw.get("output")
    size_cap_mb = default_cap_mb
    if raw_output is not None:
        if not isinstance(raw_output, dict):
            errors.append("'output' must be an object.")
        else:
            sc = raw_output.get("size_cap_mb", default_cap_mb)
            if not _is_number(sc) or float(sc) <= 0:
                errors.append("'output.size_cap_mb' must be a positive number.")
            else:
                size_cap_mb = float(sc)

    tts_cmd = raw.get("tts_cmd")
    if tts_cmd is not None and (not isinstance(tts_cmd, str) or not tts_cmd.strip()):
        errors.append("'tts_cmd' must be a non-empty string if provided.")
        tts_cmd = None

    # Merge any sources with kind == "webcam" into webcam_clips
    for src_item in parsed_sources:
        if src_item.kind == "webcam" and src_item.path and src_item.path not in parsed_webcam_clips:
            parsed_webcam_clips.append(src_item.path)

    if errors:
        raise RequestValidationError("Generation request validation failed:\n  - " + "\n  - ".join(errors))

    return GenerationRequest(
        template=template_val,
        title=title_val,
        prompt=prompt_val,
        provider=provider_val,
        audience=audience,
        target_minutes=target_minutes,
        voice=RequestVoice(name=voice_name, gender=voice_gender, speed=voice_speed),
        presenter=RequestPresenter(kind=pres_kind, gender=pres_gender),
        sources=tuple(parsed_sources),
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        size_cap_mb=size_cap_mb,
        presenter_id=presenter_id,
        webcam_clips=tuple(parsed_webcam_clips),
        visual_gen=visual_gen,
        style=style_val,
        raw_voice_provided=raw_voice_provided,
        raw_presenter_provided=raw_presenter_provided,
        tts_cmd=tts_cmd,
        request_dir=request_dir,
        raw_data=dict(raw),
    )


def apply_bank_presenter(request: GenerationRequest, resolved: Any) -> GenerationRequest:
    """Enforce pair lock and populate voice, presenter, and banked assets from a DB-resolved presenter."""
    char = resolved.character
    allowed_voices = {v for v in (char.voice_id, resolved.voice_id) if v}
    errors: list[str] = []

    if request.raw_voice_provided:
        if request.voice.name and request.voice.name != "default" and request.voice.name not in allowed_voices:
            errors.append(
                f"Pair lock conflict: presenter_id '{char.id}' locks voice to '{char.voice_id}', "
                f"which conflicts with raw voice.name '{request.voice.name}'."
            )
        if request.voice.gender is not None and request.voice.gender != char.gender:
            errors.append(
                f"Pair lock conflict: presenter_id '{char.id}' locks gender to '{char.gender}', "
                f"which conflicts with raw voice.gender '{request.voice.gender}'."
            )

    if request.raw_presenter_provided:
        if request.presenter.kind != "none" and request.presenter.kind != char.avatar_kind:
            errors.append(
                f"Pair lock conflict: presenter_id '{char.id}' locks presenter.kind to '{char.avatar_kind}', "
                f"which conflicts with raw presenter.kind '{request.presenter.kind}'."
            )
        if request.presenter.gender is not None and request.presenter.gender != char.gender:
            errors.append(
                f"Pair lock conflict: presenter_id '{char.id}' locks gender to '{char.gender}', "
                f"which conflicts with raw presenter.gender '{request.presenter.gender}'."
            )

    if errors:
        raise RequestValidationError("Presenter pair lock failed:\n  - " + "\n  - ".join(errors))

    # Append banked asset files to sources if not already present
    existing_paths = {s.path for s in request.sources if s.path}
    extra_sources: list[RequestSource] = []
    for angle, asset_path in resolved.resolved_assets.items():
        path_str = str(asset_path)
        if path_str in existing_paths:
            continue
        src_kind = "screenshot" if asset_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp") else "clip"
        extra_sources.append(
            RequestSource(kind=src_kind, path=path_str, note=f"bank:{char.id}:{angle}")
        )

    return GenerationRequest(
        template=request.template,
        title=request.title,
        prompt=request.prompt,
        provider=request.provider,
        audience=request.audience,
        target_minutes=request.target_minutes,
        voice=RequestVoice(name=resolved.voice_id, gender=char.gender, speed=request.voice.speed),
        presenter=RequestPresenter(kind=char.avatar_kind, gender=char.gender),
        sources=(*extra_sources, *request.sources),
        canvas_width=request.canvas_width,
        canvas_height=request.canvas_height,
        size_cap_mb=request.size_cap_mb,
        presenter_id=char.id,
        webcam_clips=request.webcam_clips,
        visual_gen=request.visual_gen,
        style=request.style,
        raw_voice_provided=False,
        raw_presenter_provided=False,
        tts_cmd=request.tts_cmd,
        request_dir=request.request_dir,
        raw_data=request.raw_data,
    )


def load_generation_request(
    request_path: Path,
    *,
    provider_override: str | None = None,
) -> GenerationRequest:
    resolved = request_path.resolve()
    if not resolved.exists():
        raise RequestValidationError(f"Request file not found: {resolved}")
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RequestValidationError(f"Invalid JSON in request file {resolved}: {exc}") from exc
    return parse_generation_request(raw, provider_override=provider_override, request_dir=resolved.parent)


@dataclass(frozen=True)
class PlanValidationResult:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    total_words: int
    estimated_minutes: float

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def validate_script_plan(plan: Any, request: GenerationRequest) -> PlanValidationResult:
    """Hand-rolled stdlib validation of the Script Plan JSON + template-specific rules."""
    from .rules_btm import validate_btm_plan, validate_reel_plan, validate_short_plan
    from .rules_longform import validate_longform_plan
    from .rules_training import validate_training_plan

    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(plan, dict):
        return PlanValidationResult(
            errors=("Script plan must be a JSON object.",),
            warnings=(),
            total_words=0,
            estimated_minutes=0.0,
        )

    # Reject hand-typed duration anywhere
    if "duration" in plan:
        errors.append("Forbidden 'duration' field at top level of script plan; durations are always probed from media.")

    # Required top-level fields
    title = plan.get("title")
    if not isinstance(title, str) or not title.strip():
        errors.append("plan.title must be a non-empty string.")

    template = plan.get("template")
    if not isinstance(template, str) or template not in VALID_TEMPLATES:
        errors.append(f"plan.template invalid ({template!r}); expected one of: {', '.join(VALID_TEMPLATES)}.")
    elif template != request.template:
        errors.append(f"plan.template ({template!r}) does not match request.template ({request.template!r}).")

    # Voice
    voice = plan.get("voice")
    if not isinstance(voice, dict):
        errors.append("plan.voice must be an object with 'name' and 'gender'.")
    else:
        v_name = voice.get("name")
        if not isinstance(v_name, str) or not v_name.strip():
            errors.append("plan.voice.name must be a non-empty string.")
        v_gender = voice.get("gender")
        if v_gender is not None:
            if not isinstance(v_gender, str) or v_gender.strip().lower() not in VALID_GENDERS:
                errors.append(f"plan.voice.gender must be one of {', '.join(VALID_GENDERS)} or null.")
            elif request.effective_presenter_gender and v_gender.strip().lower() != request.effective_presenter_gender:
                errors.append(
                    f"plan.voice.gender ({v_gender!r}) conflicts with presenter gender ({request.effective_presenter_gender!r})."
                )

    gov_warnings = plan.get("government_warnings")
    if gov_warnings not in VALID_GOV_WARNINGS:
        errors.append(
            f"plan.government_warnings must be one of {', '.join(VALID_GOV_WARNINGS)} (got {gov_warnings!r})."
        )

    # YouTube metadata
    yt = plan.get("youtube")
    if not isinstance(yt, dict):
        errors.append("plan.youtube must be an object with 'description_draft' and 'tags'.")
    else:
        if not isinstance(yt.get("description_draft"), str):
            errors.append("plan.youtube.description_draft must be a string.")
        tags = yt.get("tags")
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            errors.append("plan.youtube.tags must be an array of strings.")

    # Segments
    raw_segments = plan.get("segments")
    seg_by_id: dict[str, dict[str, Any]] = {}
    seg_order: list[str] = []
    total_words = 0

    if not isinstance(raw_segments, list) or len(raw_segments) == 0:
        errors.append("plan.segments must be a non-empty array.")
        raw_segments = []
    else:
        for idx, seg in enumerate(raw_segments):
            loc = f"segments[{idx}]"
            if not isinstance(seg, dict):
                errors.append(f"{loc} must be an object.")
                continue
            if "duration" in seg:
                errors.append(f"{loc}: forbidden 'duration' field; durations are always probed from media.")

            sid = seg.get("id")
            if not isinstance(sid, str) or not sid.strip():
                errors.append(f"{loc}.id must be a non-empty string.")
                continue
            sid = sid.strip()
            loc = f"segment '{sid}'"
            if sid in seg_by_id:
                errors.append(f"Duplicate segment id '{sid}'.")
            else:
                seg_by_id[sid] = seg
                seg_order.append(sid)

            ch_id = seg.get("chapter")
            if not isinstance(ch_id, str) or not ch_id.strip():
                errors.append(f"{loc}.chapter must be a non-empty string.")

            narr = seg.get("narration_text")
            if not isinstance(narr, str) or not narr.strip():
                errors.append(f"{loc}.narration_text must be a non-empty string.")
            else:
                total_words += len(narr.split())

            vis = seg.get("visual")
            if not isinstance(vis, dict):
                errors.append(f"{loc}.visual must be an object.")
            else:
                if "duration" in vis:
                    errors.append(f"{loc}.visual: forbidden 'duration' field.")
                v_kind = vis.get("kind")
                if not isinstance(v_kind, str) or v_kind not in VALID_VISUAL_KINDS:
                    errors.append(
                        f"{loc}.visual.kind invalid ({v_kind!r}); expected one of: {', '.join(VALID_VISUAL_KINDS)}."
                    )
                for opt_str in ("source", "prompt", "source_name", "source_url", "treatment_hint"):
                    val = vis.get(opt_str)
                    if val is not None and not isinstance(val, str):
                        errors.append(f"{loc}.visual.{opt_str} must be a string or null.")

            cards = seg.get("cards")
            if not isinstance(cards, list):
                errors.append(f"{loc}.cards must be an array.")
            else:
                for c_idx, card in enumerate(cards):
                    c_loc = f"{loc}.cards[{c_idx}]"
                    if not isinstance(card, dict):
                        errors.append(f"{c_loc} must be an object.")
                        continue
                    lines = card.get("lines")
                    if (
                        not isinstance(lines, list)
                        or len(lines) == 0
                        or not all(isinstance(ln, str) and ln.strip() for ln in lines)
                    ):
                        errors.append(f"{c_loc}.lines must be a non-empty array of non-empty strings.")
                    purpose = card.get("purpose")
                    if not isinstance(purpose, str) or not purpose.strip():
                        errors.append(f"{c_loc}.purpose must be a non-empty string.")

            ost = seg.get("on_screen_text")
            if ost is not None and not isinstance(ost, str):
                errors.append(f"{loc}.on_screen_text must be a string or null.")

            sev = seg.get("severity")
            if sev is not None:
                if not isinstance(sev, int) or isinstance(sev, bool) or not (1 <= sev <= 5):
                    errors.append(f"{loc}.severity must be an integer 1..5 or null (got {sev!r}).")

            gm = seg.get("globe_marker")
            if gm is not None:
                if not isinstance(gm, dict):
                    errors.append(f"{loc}.globe_marker must be an object or null.")
                else:
                    place = gm.get("place")
                    lat = gm.get("lat")
                    lon = gm.get("lon")
                    m_theme = gm.get("marker_theme")
                    if not isinstance(place, str) or not place.strip():
                        errors.append(f"{loc}.globe_marker.place must be a non-empty string.")
                    if not _is_number(lat) or not (-90.0 <= float(lat) <= 90.0):
                        errors.append(f"{loc}.globe_marker.lat must be a number in [-90, 90].")
                    if not _is_number(lon) or not (-180.0 <= float(lon) <= 180.0):
                        errors.append(f"{loc}.globe_marker.lon must be a number in [-180, 180].")
                    if not isinstance(m_theme, str) or m_theme not in THEMES:
                        errors.append(
                            f"{loc}.globe_marker.marker_theme invalid ({m_theme!r}); expected one of: {', '.join(THEMES.keys())}."
                        )

    # Chapters
    raw_chapters = plan.get("chapters")
    chapter_ids_seen: set[str] = set()
    flattened_chapter_sids: list[str] = []
    if not isinstance(raw_chapters, list) or len(raw_chapters) == 0:
        errors.append("plan.chapters must be a non-empty array.")
        raw_chapters = []
    else:
        for ch_idx, ch in enumerate(raw_chapters):
            ch_loc = f"chapters[{ch_idx}]"
            if not isinstance(ch, dict):
                errors.append(f"{ch_loc} must be an object.")
                continue
            cid = ch.get("id")
            ctitle = ch.get("title")
            csids = ch.get("segment_ids")
            if not isinstance(cid, str) or not cid.strip():
                errors.append(f"{ch_loc}.id must be a non-empty string.")
                continue
            cid = cid.strip()
            if cid in chapter_ids_seen:
                errors.append(f"Duplicate chapter id '{cid}'.")
            chapter_ids_seen.add(cid)
            if not isinstance(ctitle, str) or not ctitle.strip():
                errors.append(f"chapter '{cid}'.title must be a non-empty string.")
            if not isinstance(csids, list) or not all(isinstance(s, str) and s.strip() for s in csids):
                errors.append(f"chapter '{cid}'.segment_ids must be an array of segment id strings.")
                continue
            for sid in csids:
                if sid not in seg_by_id:
                    errors.append(f"chapter '{cid}' references unknown segment id '{sid}'.")
                else:
                    if seg_by_id[sid].get("chapter") != cid:
                        errors.append(
                            f"segment '{sid}' declares chapter {seg_by_id[sid].get('chapter')!r} "
                            f"but appears in chapter '{cid}'.segment_ids."
                        )
                flattened_chapter_sids.append(sid)

    if seg_order and flattened_chapter_sids:
        if len(flattened_chapter_sids) != len(set(flattened_chapter_sids)):
            errors.append("A segment id appears in more than one chapter.")
        elif flattened_chapter_sids != seg_order:
            errors.append(
                "Chapter segment_ids must cover every segment in exact segment order "
                f"(chapters list {flattened_chapter_sids!r} vs segments {seg_order!r})."
            )

    # Asset requests
    raw_ar = plan.get("asset_requests")
    if not isinstance(raw_ar, list):
        errors.append("plan.asset_requests must be an array.")
    else:
        ar_ids: set[str] = set()
        for ar_idx, ar in enumerate(raw_ar):
            ar_loc = f"asset_requests[{ar_idx}]"
            if not isinstance(ar, dict):
                errors.append(f"{ar_loc} must be an object.")
                continue
            aid = ar.get("id")
            if not isinstance(aid, str) or not aid.strip():
                errors.append(f"{ar_loc}.id must be a non-empty string.")
            elif aid in ar_ids:
                errors.append(f"Duplicate asset_request id '{aid}'.")
            else:
                ar_ids.add(aid)
            for req_field in ("kind", "for_segment", "detail"):
                val = ar.get(req_field)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"{ar_loc}.{req_field} must be a non-empty string.")
            for_seg = ar.get("for_segment")
            if isinstance(for_seg, str) and seg_by_id and for_seg not in seg_by_id:
                errors.append(f"{ar_loc}.for_segment references unknown segment '{for_seg}'.")

    # Word-count runtime estimate (warning only, ±35% of target_minutes at 140 wpm)
    est_minutes = total_words / 140.0
    if request.target_minutes > 0 and total_words > 0:
        deviation = abs(est_minutes - request.target_minutes) / request.target_minutes
        if deviation > 0.35:
            warnings.append(
                f"Estimated script runtime ({est_minutes:.2f} min from {total_words} words at 140 wpm) "
                f"differs by {deviation * 100:.0f}% from target_minutes ({request.target_minutes:.2f} min; ±35% window)."
            )

    # Template-specific validation rules (run whenever structure allows)
    if not errors:
        if request.template == "training":
            t_errs, t_warns = validate_training_plan(plan, request)
        elif request.template == "behind-the-mask":
            t_errs, t_warns = validate_btm_plan(plan, request)
        elif request.template == "short":
            t_errs, t_warns = validate_short_plan(plan, request)
        elif request.template == "longform":
            t_errs, t_warns = validate_longform_plan(plan, request)
        else:
            t_errs, t_warns = validate_reel_plan(plan, request)
        errors.extend(t_errs)
        warnings.extend(t_warns)

    return PlanValidationResult(
        errors=tuple(errors),
        warnings=tuple(warnings),
        total_words=total_words,
        estimated_minutes=round(est_minutes, 3),
    )
