"""Local zero-API-key ComfyUI image & video generator (CutForge v2.11.0).

Uses Python standard library `urllib` + Pillow + bundled `ffmpeg` — zero external dependencies.
Supports:
  - Image plates (`generate_comfyui_image`): built-in standard ComfyUI txt2img API graph OR any
    user-exported ComfyUI API workflow JSON with `{{PROMPT}}`, `{{NEGATIVE_PROMPT}}`,
    `{{WIDTH}}`, `{{HEIGHT}}`, `{{SEED}}`, `{{CHECKPOINT}}` placeholders.
  - AI video clips (`generate_comfyui_video`): user-supplied ComfyUI video API workflow JSON
    (Wan 2.1, AnimateDiff, CogVideoX, LTX-Video, SVD, etc.) with optional `{{REF_IMAGE}}`
    character-reference upload via `POST /upload/image`, plus SHA-256 caching and ffmpeg
    normalization to CutForge's canvas/fps.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import mimetypes
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..local_ai import probe_comfyui, resolve_comfyui_settings
from ..media import atomic_tmp_path, resolve_binary
from .models import GenerationError


DEFAULT_NEGATIVE_PROMPT = "text, watermark, logo, blurry, distorted anatomy, low quality, artifacts"
DEFAULT_POLL_INTERVAL_SECONDS = 0.5
DEFAULT_COMFYUI_TIMEOUT_SECONDS = 300.0


class ComfyUIGenerationError(GenerationError):
    """Raised when ComfyUI image or video generation fails or ComfyUI is unreachable."""


def _round_to_8(val: int) -> int:
    return max(64, int(round(val / 8.0)) * 8)


def _deterministic_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF


def _comfy_request_bytes(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        raise ComfyUIGenerationError(f"ComfyUI HTTP {exc.code} at {url}: {body or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ComfyUIGenerationError(
            f"Could not reach ComfyUI at {url}: {getattr(exc, 'reason', exc)}. "
            "Make sure ComfyUI is running locally (Settings -> Local AI)."
        ) from exc


def _comfy_request_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> Any:
    raw_data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if raw_data is not None:
        headers["Content-Type"] = "application/json"
    raw = _comfy_request_bytes(url, method=method, data=raw_data, headers=headers, timeout=timeout)
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise ComfyUIGenerationError(f"ComfyUI returned invalid JSON at {url}: {exc}") from exc


def upload_comfyui_image(base_url: str, image_path: Path, *, overwrite: bool = True) -> str:
    """Upload a local PNG/JPEG reference image to ComfyUI's input directory via POST /upload/image."""
    resolved = image_path.resolve()
    if not resolved.is_file():
        raise ComfyUIGenerationError(f"Reference image not found for ComfyUI upload: {resolved}")

    boundary = f"----CutForgeBoundary{uuid.uuid4().hex}"
    ctype = mimetypes.guess_type(resolved.name)[0] or "image/png"
    file_bytes = resolved.read_bytes()

    parts: list[bytes] = []
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{resolved.name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
            f"{'true' if overwrite else 'false'}\r\n"
        ).encode("utf-8")
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    url = f"{base_url.rstrip('/')}/upload/image"
    raw = _comfy_request_bytes(
        url,
        method="POST",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json"},
        timeout=30.0,
    )
    try:
        resp = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise ComfyUIGenerationError(f"Invalid JSON from ComfyUI /upload/image: {exc}") from exc
    name = str(resp.get("name") or resolved.name).strip()
    subfolder = str(resp.get("subfolder") or "").strip()
    return f"{subfolder}/{name}" if subfolder else name


def apply_workflow_placeholders(workflow: Any, replacements: dict[str, Any]) -> Any:
    """Recursively substitute `{{KEY}}` placeholders in a ComfyUI API workflow JSON object."""
    if isinstance(workflow, dict):
        return {k: apply_workflow_placeholders(v, replacements) for k, v in workflow.items()}
    if isinstance(workflow, list):
        return [apply_workflow_placeholders(v, replacements) for v in workflow]
    if isinstance(workflow, str):
        # Exact placeholder match preserves int/float types (e.g. "{{WIDTH}}" -> 1280)
        for key, val in replacements.items():
            token = "{{" + key + "}}"
            if workflow == token:
                return val
        out = workflow
        for key, val in replacements.items():
            token = "{{" + key + "}}"
            if token in out:
                out = out.replace(token, str(val))
        return out
    return copy.deepcopy(workflow)


def build_default_image_workflow(
    *,
    prompt: str,
    negative_prompt: str,
    checkpoint: str,
    width: int,
    height: int,
    seed: int,
    steps: int = 20,
    cfg: float = 7.0,
) -> dict[str, Any]:
    """Standard ComfyUI API-format txt2img workflow compatible with SDXL / SD1.5 checkpoints."""
    gen_w = _round_to_8(min(1344, max(512, width)))
    gen_h = _round_to_8(min(1344, max(512, height)))
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": gen_w, "height": gen_h, "batch_size": 1},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["4", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["4", 1]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "cutforge_plate", "images": ["8", 0]},
        },
    }


def _queue_and_wait_outputs(
    base_url: str,
    workflow: dict[str, Any],
    *,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
    timeout_seconds: float = DEFAULT_COMFYUI_TIMEOUT_SECONDS,
) -> list[dict[str, str]]:
    """Submit a ComfyUI API prompt graph, poll /history/{prompt_id}, and return output file descriptors."""
    client_id = f"cutforge-{uuid.uuid4().hex[:12]}"
    queued = _comfy_request_json(
        f"{base_url.rstrip('/')}/prompt",
        method="POST",
        payload={"prompt": workflow, "client_id": client_id},
        timeout=30.0,
    )
    if not isinstance(queued, dict) or not queued.get("prompt_id"):
        node_errs = queued.get("node_errors") if isinstance(queued, dict) else None
        raise ComfyUIGenerationError(
            f"ComfyUI rejected workflow prompt: {node_errs or queued}"
        )
    prompt_id = str(queued["prompt_id"])

    deadline = time.monotonic() + max(2.0, float(timeout_seconds))
    while time.monotonic() < deadline:
        hist = _comfy_request_json(
            f"{base_url.rstrip('/')}/history/{urllib.parse.quote(prompt_id, safe='')}",
            method="GET",
            timeout=20.0,
        )
        entry = hist.get(prompt_id) if isinstance(hist, dict) else None
        if isinstance(entry, dict):
            status_obj = entry.get("status") if isinstance(entry.get("status"), dict) else {}
            if status_obj.get("status_str") == "error":
                raise ComfyUIGenerationError(
                    f"ComfyUI execution failed for prompt_id={prompt_id}: {status_obj.get('messages') or status_obj}"
                )
            outputs = entry.get("outputs")
            if isinstance(outputs, dict) and outputs:
                files: list[dict[str, str]] = []
                for _node_id, node_out in outputs.items():
                    if not isinstance(node_out, dict):
                        continue
                    for bucket in ("videos", "gifs", "images"):
                        items = node_out.get(bucket)
                        if isinstance(items, list):
                            for it in items:
                                if isinstance(it, dict) and it.get("filename"):
                                    files.append(
                                        {
                                            "bucket": bucket,
                                            "filename": str(it["filename"]),
                                            "subfolder": str(it.get("subfolder") or ""),
                                            "type": str(it.get("type") or "output"),
                                        }
                                    )
                if files:
                    return files
                if status_obj.get("completed") is True:
                    raise ComfyUIGenerationError(
                        f"ComfyUI completed prompt_id={prompt_id} but produced no image/video outputs."
                    )
        time.sleep(max(0.02, float(poll_interval)))

    raise ComfyUIGenerationError(
        f"ComfyUI timed out after {timeout_seconds:.0f}s waiting for prompt_id={prompt_id}."
    )


def _download_comfy_output(base_url: str, desc: dict[str, str]) -> bytes:
    qs = urllib.parse.urlencode(
        {
            "filename": desc["filename"],
            "subfolder": desc.get("subfolder", ""),
            "type": desc.get("type", "output"),
        }
    )
    return _comfy_request_bytes(f"{base_url.rstrip('/')}/view?{qs}", method="GET", timeout=60.0)


def generate_comfyui_image(
    prompt: str,
    out_dir: Path,
    *,
    width: int = 1280,
    height: int = 720,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    checkpoint: str | None = None,
    workflow_path: Path | str | None = None,
    base_url: str | None = None,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
    timeout_seconds: float = DEFAULT_COMFYUI_TIMEOUT_SECONDS,
) -> Path:
    """Generate (or return SHA-256 cached) canvas-fitted PNG visual plate via local ComfyUI."""
    eff = resolve_comfyui_settings()
    url_base = (base_url or eff["base_url"]).rstrip("/")
    wf_raw_path = str(workflow_path if workflow_path is not None else eff["image_workflow"]).strip()
    wf_file = Path(wf_raw_path).expanduser().resolve() if wf_raw_path else None

    clean_prompt = (prompt or "").strip() or "Clean modern dark editorial studio background, cinematic lighting"
    eff_ckpt = (checkpoint if checkpoint is not None else eff["checkpoint"]).strip()

    # Check cache before touching network when checkpoint/workflow key is known
    wf_sig = ""
    if wf_file is not None:
        if not wf_file.is_file():
            raise ComfyUIGenerationError(f"Configured ComfyUI image workflow JSON not found: {wf_file}")
        wf_sig = hashlib.sha256(wf_file.read_bytes()).hexdigest()[:12]
    elif not eff_ckpt:
        probe = probe_comfyui(base_url=url_base)
        if not probe["reachable"]:
            raise ComfyUIGenerationError(probe["message"])
        eff_ckpt = str(probe.get("selected_checkpoint") or "").strip()
        if not eff_ckpt:
            raise ComfyUIGenerationError(probe["message"])

    cache_key = f"comfyui-img|{url_base}|{eff_ckpt}|{wf_sig}|{width}x{height}|{clean_prompt}"
    cache_hash = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:20]
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_png = out_dir / f"comfyui_plate_{cache_hash}.png"
    if cached_png.is_file() and cached_png.stat().st_size > 0:
        return cached_png

    seed = _deterministic_seed(cache_key)
    if wf_file is not None:
        try:
            wf_template = json.loads(wf_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ComfyUIGenerationError(f"Invalid ComfyUI image workflow JSON ({wf_file}): {exc}") from exc
        workflow = apply_workflow_placeholders(
            wf_template,
            {
                "PROMPT": clean_prompt,
                "NEGATIVE_PROMPT": negative_prompt,
                "WIDTH": _round_to_8(width),
                "HEIGHT": _round_to_8(height),
                "SEED": seed,
                "CHECKPOINT": eff_ckpt,
            },
        )
    else:
        workflow = build_default_image_workflow(
            prompt=clean_prompt,
            negative_prompt=negative_prompt,
            checkpoint=eff_ckpt,
            width=width,
            height=height,
            seed=seed,
        )

    outputs = _queue_and_wait_outputs(
        url_base,
        workflow,
        poll_interval=poll_interval,
        timeout_seconds=timeout_seconds,
    )
    img_desc = next((o for o in outputs if o["bucket"] == "images"), outputs[0])
    img_bytes = _download_comfy_output(url_base, img_desc)

    try:
        with Image.open(io.BytesIO(img_bytes)) as raw_img:
            fitted = ImageOps.fit(raw_img.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
            tmp_png = atomic_tmp_path(cached_png)
            fitted.save(tmp_png, format="PNG")
            os.replace(tmp_png, cached_png)
    except Exception as exc:
        raise ComfyUIGenerationError(f"Failed decoding ComfyUI output image '{img_desc['filename']}': {exc}") from exc

    return cached_png


def generate_comfyui_video(
    prompt: str,
    out_mp4: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 15,
    duration: float = 6.0,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    character_ref_image: Path | None = None,
    checkpoint: str | None = None,
    workflow_path: Path | str | None = None,
    base_url: str | None = None,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
    timeout_seconds: float = DEFAULT_COMFYUI_TIMEOUT_SECONDS,
) -> Path:
    """Generate a normalized MP4 motion clip via local ComfyUI video workflow JSON.

    Requires a ComfyUI video workflow JSON (Settings -> Local AI -> Video Workflow JSON or
    `CUTFORGE_COMFYUI_VIDEO_WORKFLOW`). Supports `{{PROMPT}}`, `{{NEGATIVE_PROMPT}}`,
    `{{WIDTH}}`, `{{HEIGHT}}`, `{{FRAMES}}`, `{{SEED}}`, `{{CHECKPOINT}}`, and `{{REF_IMAGE}}`.
    When `character_ref_image` is supplied, uploads it first via `POST /upload/image`.
    """
    eff = resolve_comfyui_settings()
    url_base = (base_url or eff["base_url"]).rstrip("/")
    wf_raw_path = str(workflow_path if workflow_path is not None else eff["video_workflow"]).strip()
    if not wf_raw_path:
        raise ComfyUIGenerationError(
            "No ComfyUI video workflow JSON is configured. Export a ComfyUI API-format video workflow "
            "(e.g. Wan 2.1, LTX-Video, AnimateDiff, or CogVideoX) and configure it in Settings -> Local AI "
            "or via `cutforge config set-local comfyui --video-workflow <path>`."
        )
    wf_file = Path(wf_raw_path).expanduser().resolve()
    if not wf_file.is_file():
        raise ComfyUIGenerationError(f"Configured ComfyUI video workflow JSON not found: {wf_file}")

    try:
        wf_template = json.loads(wf_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ComfyUIGenerationError(f"Invalid ComfyUI video workflow JSON ({wf_file}): {exc}") from exc

    clean_prompt = (prompt or "").strip() or "Cinematic slow camera motion through a dramatic futuristic scene"
    eff_ckpt = (checkpoint if checkpoint is not None else eff["checkpoint"]).strip()
    ref_sig = ""
    uploaded_ref_name = ""
    if character_ref_image is not None and Path(character_ref_image).is_file():
        ref_path = Path(character_ref_image).resolve()
        ref_sig = hashlib.sha256(ref_path.read_bytes()).hexdigest()[:12]
        uploaded_ref_name = upload_comfyui_image(url_base, ref_path)

    frames = max(16, int(round(max(2.0, duration) * max(8, fps))))
    wf_sig = hashlib.sha256(wf_file.read_bytes()).hexdigest()[:12]
    cache_key = f"comfyui-vid|{url_base}|{eff_ckpt}|{wf_sig}|{ref_sig}|{width}x{height}|{frames}|{clean_prompt}"
    seed = _deterministic_seed(cache_key)

    workflow = apply_workflow_placeholders(
        wf_template,
        {
            "PROMPT": clean_prompt,
            "NEGATIVE_PROMPT": negative_prompt,
            "WIDTH": _round_to_8(width),
            "HEIGHT": _round_to_8(height),
            "FRAMES": frames,
            "FPS": int(fps),
            "SEED": seed,
            "CHECKPOINT": eff_ckpt,
            "REF_IMAGE": uploaded_ref_name,
        },
    )

    outputs = _queue_and_wait_outputs(
        url_base,
        workflow,
        poll_interval=poll_interval,
        timeout_seconds=timeout_seconds,
    )
    vid_desc = next(
        (
            o
            for o in outputs
            if o["bucket"] in ("videos", "gifs")
            or o["filename"].lower().endswith((".mp4", ".webm", ".mov", ".mkv", ".gif"))
        ),
        None,
    )
    if vid_desc is None:
        raise ComfyUIGenerationError(
            f"ComfyUI video workflow produced no video output (buckets: {[o['bucket'] for o in outputs]})."
        )

    raw_bytes = _download_comfy_output(url_base, vid_desc)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_ext = Path(vid_desc["filename"]).suffix.lower() or ".mp4"
    raw_tmp = out_mp4.with_name(f".{out_mp4.stem}.comfy_raw{raw_ext}")
    norm_tmp = atomic_tmp_path(out_mp4)
    try:
        raw_tmp.write_bytes(raw_bytes)
        ffmpeg_bin = resolve_binary("ffmpeg")
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={fps},format=yuv420p"
        )
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_tmp),
            "-vf",
            vf,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(norm_tmp),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not norm_tmp.is_file() or norm_tmp.stat().st_size == 0:
            raise ComfyUIGenerationError(
                f"ffmpeg failed normalizing ComfyUI video output: {proc.stderr.strip()}"
            )
        os.replace(norm_tmp, out_mp4)
    finally:
        for p in (raw_tmp, norm_tmp):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
    return out_mp4
