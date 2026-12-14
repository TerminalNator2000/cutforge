"""Opt-in Gemini visual-plate generator for CutForge long-form videos (stdlib urllib + Pillow)."""

from __future__ import annotations

import base64
import hashlib
import io
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..provider_config import resolve_provider_key
from .models import redact_secrets
from .providers import (
    DEFAULT_GEMINI_BASE_URL,
    ProviderAuthError,
    ProviderError,
    _post_json_with_retry,
)

DEFAULT_GEMINI_IMAGE_MODEL = "gemini-nano-banana-2.1"
GEMINI_INTERACTIONS_API_REVISION = "2026-05-20"

# Video style direction for generated plates (v2.15.0). "realistic" is the
# historical behavior: the plate prompt is used exactly as written, with no
# added direction. "animation" appends one explicit directive so generated
# plates come out as clean cel-shaded animation instead of photorealistic.
ANIMATION_PLATE_DIRECTIVE = (
    "Visual style: animated cartoon — clean cel-shaded animation, bold outlines, "
    "flat vibrant colors, hand-drawn animated look. Not photorealistic; no live-action photography."
)


def styled_plate_prompt(prompt: str, style: str | None) -> str:
    """Apply the project's video style to a generative plate prompt.

    "realistic" (and any missing/unknown value, for backward compatibility)
    returns `prompt` word-for-word unchanged. "animation" returns the prompt
    with ANIMATION_PLATE_DIRECTIVE appended. Because both plate generators
    cache on the prompt text, the styled prompt also separates their caches
    between styles.
    """
    if not isinstance(style, str) or style.strip().lower() != "animation":
        return prompt
    clean = (prompt or "").strip()
    if not clean:
        return ANIMATION_PLATE_DIRECTIVE
    return f"{clean} {ANIMATION_PLATE_DIRECTIVE}"


def _resolve_gemini_image_auth() -> tuple[dict[str, str], tuple[str, ...]]:
    resolved = resolve_provider_key("gemini")
    if resolved.configured and resolved.api_key:
        if resolved.is_bearer_token:
            return (
                {
                    "Authorization": f"Bearer {resolved.api_key}",
                    "Api-Revision": GEMINI_INTERACTIONS_API_REVISION,
                },
                (resolved.api_key,),
            )
        return (
            {
                "x-goog-api-key": resolved.api_key,
                "Api-Revision": GEMINI_INTERACTIONS_API_REVISION,
            },
            (resolved.api_key,),
        )
    raise ProviderAuthError(
        "Gemini visual-plate generation (--visual-gen gemini) requires a Gemini API key "
        "in Settings -> API Keys (or GEMINI_API_KEY / GOOGLE_API_KEY / GEMINI_ACCESS_TOKEN). "
        "Configure a key, use --visual-gen comfyui (local AI), or use --visual-gen local."
    )


def _extract_image_bytes(data: dict[str, Any]) -> bytes | None:
    """Extract base64 image bytes from Gemini Interactions API (or generateContent fallback) JSON."""
    # 1. Interactions API: output_image.data
    out_img = data.get("output_image")
    if isinstance(out_img, dict) and isinstance(out_img.get("data"), str) and out_img["data"].strip():
        return base64.b64decode(out_img["data"])

    # 2. Interactions API: outputs[] blocks with type == "image"
    outputs = data.get("outputs")
    if isinstance(outputs, list):
        for item in reversed(outputs):
            if isinstance(item, dict) and item.get("type") == "image" and isinstance(item.get("data"), str):
                return base64.b64decode(item["data"])

    # 3. Classic generateContent compatibility shape: candidates[0].content.parts[*].inlineData.data
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        content = candidates[0].get("content") or {}
        for part in content.get("parts") or []:
            if isinstance(part, dict):
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and isinstance(inline.get("data"), str):
                    return base64.b64decode(inline["data"])
    return None


def generate_gemini_visual_plate(
    prompt: str,
    out_dir: Path,
    *,
    width: int = 1280,
    height: int = 720,
    model: str | None = None,
    base_url: str | None = None,
) -> Path:
    """Generate (or return SHA-256 cached) canvas-fitted PNG visual plate via Gemini Interactions API."""
    eff_model = model or os.environ.get("CUTFORGE_GEMINI_IMAGE_MODEL") or DEFAULT_GEMINI_IMAGE_MODEL
    eff_base = (base_url or os.environ.get("CUTFORGE_GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL).rstrip("/")

    clean_prompt = prompt.strip() or "Clean modern dark editorial studio background."
    cache_hash = hashlib.sha256(
        f"{eff_model}|{width}x{height}|{clean_prompt}".encode("utf-8")
    ).hexdigest()[:20]
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_png = out_dir / f"gemini_plate_{cache_hash}.png"
    if cached_png.is_file() and cached_png.stat().st_size > 0:
        return cached_png

    auth_headers, secrets = _resolve_gemini_image_auth()
    url = f"{eff_base}/v1beta/interactions"
    aspect_hint = "16:9 widescreen" if width >= height else "9:16 vertical"
    styled_prompt = (
        f"Create a clean, high-contrast {aspect_hint} editorial video background visual plate with NO text overlays: "
        f"{clean_prompt}"
    )
    payload = {
        "model": eff_model,
        "input": [{"type": "text", "text": styled_prompt}],
    }
    data = _post_json_with_retry(url, auth_headers, payload, secrets_to_redact=secrets)
    img_bytes = _extract_image_bytes(data)
    if not img_bytes:
        raise ProviderError(
            redact_secrets(
                f"Gemini visual-plate API ({eff_model}) returned no image data for prompt: {clean_prompt[:120]}",
                secrets,
            )
        )

    try:
        with Image.open(io.BytesIO(img_bytes)) as raw_im:
            fitted = ImageOps.fit(raw_im.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
            tmp_png = Path(f"{cached_png}.tmp.png")
            fitted.save(tmp_png, format="PNG")
            os.replace(tmp_png, cached_png)
    except Exception as exc:
        raise ProviderError(f"Failed to decode/fit Gemini visual plate image: {exc}") from exc

    return cached_png
