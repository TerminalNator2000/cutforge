"""Compile an approved CutForge draft folder into a standard v1/v1.1 project.json + assets."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import __version__
from ..bank import ResolvedPresenter, resolve_presenter_from_db
from ..cards import render_callout_card_still, render_full_card_still, render_slide_card_still, resolve_fonts
from ..media import FFmpegError, probe_media
from ..narration import prepare_segment_narration
from ..schema import DEFAULT_GAP_SECONDS, THEMES, get_project_paths, load_project
from .models import (
    ApprovalError,
    GenerationError,
    GenerationRequest,
    apply_bank_presenter,
    parse_generation_request,
    redact_secrets,
    redact_structure,
    validate_script_plan,
)
from .rules_longform import longform_theme_for_segment
from .rules_training import training_theme_for_segment
from .comfyui_gen import generate_comfyui_image
from .visual_gen import generate_gemini_visual_plate, styled_plate_prompt
from .workflow import GENERATED_VISUAL_KINDS


# Distinct anti-loop treatment presets used when mapping treatment_hints or deduplicating
ANTI_LOOP_PRESETS: tuple[dict[str, Any], ...] = (
    {"crop": "tight_left", "zoom": {"mode": "push_in", "rate": 0.12}, "speed": 1.0, "mirror": False},
    {"crop": "tight_right", "zoom": {"mode": "pull_out", "rate": 0.12}, "speed": 1.0, "mirror": False},
    {"crop": "tight_center", "zoom": {"mode": "none"}, "speed": 1.15, "mirror": False},
    {"crop": "tight_center", "zoom": {"mode": "push_in", "rate": 0.10}, "speed": 1.0, "mirror": True},
    {"crop": "full", "zoom": {"mode": "pull_out", "rate": 0.10}, "speed": 0.85, "mirror": False},
    {"crop": "tight_left", "zoom": {"mode": "none"}, "speed": 0.85, "mirror": False},
    {"crop": "tight_right", "zoom": {"mode": "push_in", "rate": 0.10}, "speed": 1.0, "mirror": True},
    {"crop": "tight_center", "zoom": {"mode": "pull_out", "rate": 0.10}, "speed": 1.1, "mirror": False},
    {"crop": "full", "zoom": {"mode": "push_in", "rate": 0.08}, "speed": 1.05, "mirror": True},
    {"crop": "tight_left", "zoom": {"mode": "pull_out", "rate": 0.09}, "speed": 0.95, "mirror": True},
    {"crop": "tight_right", "zoom": {"mode": "none"}, "speed": 1.12, "mirror": False},
    {"crop": "full", "zoom": {"mode": "push_in", "rate": 0.14}, "speed": 0.92, "mirror": False},
)


@dataclass(frozen=True)
class CompileResult:
    draft_dir: Path
    out_dir: Path
    project_path: Path
    compile_report_path: Path
    chapters_txt_path: Path | None
    missing_assets: tuple[str, ...]
    segment_count: int


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(redact_secrets(text), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(redact_structure(payload), indent=2, ensure_ascii=False) + "\n")


def _parse_treatment_hint(hint: str | None) -> dict[str, Any] | None:
    """Translate a script-plan treatment_hint string into a valid CutForge v1.1 visual_treatment dict."""
    if not hint or not hint.strip():
        return None
    low = hint.strip().lower()

    crop = "full"
    for preset in ("tight_left", "tight_right", "tight_center", "full"):
        if preset in low:
            crop = preset
            break

    zoom: dict[str, Any] = {"mode": "none"}
    if "push_in" in low or "push-in" in low or "zoom_in" in low:
        zoom = {"mode": "push_in", "rate": 0.12}
    elif "pull_out" in low or "pull-out" in low or "zoom_out" in low:
        zoom = {"mode": "pull_out", "rate": 0.12}

    speed = 1.0
    m_speed = re.search(r"speed[_\s=:@]?([0-9]+(?:\.[0-9]+)?)", low)
    if m_speed:
        try:
            spd = float(m_speed.group(1))
            if 0.25 <= spd <= 4.0:
                speed = spd
        except ValueError:
            pass

    mirror = "mirror" in low or "flip" in low
    return {
        "crop": crop,
        "zoom": zoom,
        "speed": speed,
        "mirror": mirror,
    }


def _resolve_existing_visual(source_str: str | None, search_dirs: list[Path]) -> Path | None:
    if not source_str or not source_str.strip():
        return None
    p = Path(source_str)
    if p.is_absolute():
        return p if p.is_file() else None
    for base in search_dirs:
        cand = (base / p).resolve()
        if cand.is_file():
            return cand
    return None


def _theme_for_segment(plan: dict[str, Any], seg: dict[str, Any]) -> str:
    if plan["template"] == "training":
        return training_theme_for_segment(seg)
    if plan["template"] == "longform":
        return longform_theme_for_segment(seg)
    gm = seg.get("globe_marker")
    if isinstance(gm, dict) and gm.get("marker_theme") in THEMES:
        return str(gm["marker_theme"])
    # Fallback from card purposes
    purposes = {str(c.get("purpose", "")).lower() for c in (seg.get("cards") or []) if isinstance(c, dict)}
    if "warning" in purposes:
        return "red"
    if "positive" in purposes or "summary" in purposes:
        return "green"
    return "bluegreen"


def _visual_mode_for_kind(kind: str) -> str:
    if kind in ("screenshot", "still", "title_card", "headline_card", "slide_card", "callout_card"):
        return "still"
    if kind == "screen_recording":
        return "stretch"
    return "loop"


def _format_youtube_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _build_card_windows(
    raw_cards: list[dict[str, Any]],
    *,
    duration_seconds: float,
    step_counter_ref: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Build CutForge card specs cleanly bounded inside `duration_seconds`."""
    if not raw_cards:
        return []
    safe_start = min(0.25, duration_seconds * 0.1)
    safe_end = max(safe_start + 0.5, duration_seconds - 0.25)
    span = max(0.5, safe_end - safe_start)
    slot = span / len(raw_cards)

    compiled: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_cards):
        lines = [str(ln).strip() for ln in (c.get("lines") or []) if str(ln).strip()]
        if not lines:
            continue
        purpose = str(c.get("purpose", "")).strip().lower()
        if step_counter_ref is not None and purpose == "step":
            step_counter_ref[0] += 1
            if not re.match(r"^step\s+\d+\b", lines[0], flags=re.IGNORECASE):
                lines[0] = f"STEP {step_counter_ref[0]} — {lines[0]}"

        c_start = round(safe_start + idx * slot, 2)
        c_end = round(min(safe_end, safe_start + (idx + 1) * slot - (0.05 if idx < len(raw_cards) - 1 else 0.0)), 2)
        if c_end <= c_start:
            c_end = round(c_start + 0.4, 2)
        compiled.append({"start": c_start, "end": c_end, "lines": lines})
    return compiled


def compile_draft(
    draft_dir: Path,
    *,
    out_dir: Path | None = None,
    tts_cmd_override: str | None = None,
    db_path: Path | None = None,
) -> CompileResult:
    """Compile an APPROVED draft folder into a standard CutForge project.json.

    Strictly enforces the approval gate: refuses unapproved drafts with ApprovalError
    and writes NOTHING to disk.
    """
    resolved_draft = draft_dir.resolve()
    if not resolved_draft.is_dir():
        raise ApprovalError(f"Draft folder not found: {resolved_draft}")

    status_path = resolved_draft / "status.json"
    if not status_path.is_file():
        raise ApprovalError(f"Cannot compile draft {resolved_draft}: missing status.json (draft is not approved).")
    try:
        status_data = json.loads(status_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ApprovalError(f"Cannot compile draft {resolved_draft}: corrupt status.json ({exc}).") from exc

    if status_data.get("state") != "approved":
        raise ApprovalError(
            f"Refusing to compile unapproved draft '{resolved_draft.name}' "
            f"(state={status_data.get('state')!r}). Run `cutforge approve {resolved_draft}` first."
        )

    plan_path = resolved_draft / "script-plan.json"
    req_path = resolved_draft / "request.json"
    for needed in (plan_path, req_path):
        if not needed.is_file():
            raise GenerationError(f"Approved draft is missing {needed.name}: {resolved_draft}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    req_data = json.loads(req_path.read_text(encoding="utf-8"))
    src_dir_str = req_data.get("_source_dir")
    orig_req_dir = Path(src_dir_str) if isinstance(src_dir_str, str) and src_dir_str else resolved_draft
    request = parse_generation_request(req_data, request_dir=orig_req_dir)

    effective_tts = tts_cmd_override or request.tts_cmd or os.environ.get("CUTFORGE_TTS_CMD")

    # Re-check banked presenter strictly against SQLite DB at compile time
    presenter_id = request.presenter_id or (plan.get("presenter_id") if isinstance(plan.get("presenter_id"), str) else None)
    resolved_bank: ResolvedPresenter | None = None
    if presenter_id:
        recorded_db = Path(req_data["_bank_db"]) if isinstance(req_data.get("_bank_db"), str) and req_data["_bank_db"] else None
        bank_lane = "training" if plan["template"] == "longform" else plan["template"]
        resolved_bank = resolve_presenter_from_db(
            presenter_id,
            lane=bank_lane,
            db_path=db_path or recorded_db,
            search_roots=(orig_req_dir, resolved_draft),
            tts_cmd=effective_tts,
            check_tts=True,
        )
        request = apply_bank_presenter(request, resolved_bank)

    val = validate_script_plan(plan, request)
    if not val.ok:
        raise GenerationError(
            "Cannot compile draft because script-plan.json fails validation:\n  - " + "\n  - ".join(val.errors)
        )

    # Approval, bank check, and validation succeeded — now we may create output files
    target_dir = (out_dir.resolve() if out_dir is not None else (resolved_draft / "compiled"))
    target_dir.mkdir(parents=True, exist_ok=True)
    gen_assets_dir = target_dir / "generated_assets"

    search_dirs = [orig_req_dir, resolved_draft, target_dir]
    if resolved_bank is not None:
        search_dirs.append(resolved_bank.db_path.parent.parent)
    fonts = resolve_fonts()

    # Track treatments & probed clip durations per visual source path so anti-loop treatments never collide
    used_treatments_by_source: dict[str, set[str]] = {}
    source_start_cursor: dict[str, float] = {}
    probed_source_durations: dict[str, float] = {}
    chapter_title_by_id = {ch["id"]: ch["title"] for ch in plan.get("chapters") or [] if isinstance(ch, dict)}
    use_gemini_plates = request.visual_gen == "gemini"
    use_comfyui_plates = request.visual_gen == "comfyui"
    gemini_plated_seg_ids: set[str] = set()

    # Step numbering per chapter (for `training`)
    chapter_step_counters: dict[str, list[int]] = {}

    compiled_segments: list[dict[str, Any]] = []
    report_segments: list[dict[str, Any]] = []
    missing_assets: list[str] = []

    compiled_voice_name = resolved_bank.voice_id if resolved_bank is not None else plan["voice"]["name"]

    for seg_idx, seg in enumerate(plan["segments"]):
        sid = seg["id"]
        ch_id = seg["chapter"]
        vis = seg["visual"]
        v_kind = vis["kind"]
        theme = _theme_for_segment(plan, seg)

        asset_missing = False
        asset_status = "provided"
        visual_obj: dict[str, Any]
        vt_obj: dict[str, Any] | None = None

        # Opt-in AI visual-plate generation (ComfyUI local AI or Gemini) for longform/prompt plates
        wants_ai_plate = (
            (use_gemini_plates or use_comfyui_plates)
            and v_kind in ("slide_card", "broll", "still")
            and not _resolve_existing_visual(vis.get("source"), search_dirs)
        )

        if wants_ai_plate:
            plate_prompt = styled_plate_prompt(
                (vis.get("prompt") or seg.get("on_screen_text") or plan["title"]).strip(),
                request.style,
            )
            if use_comfyui_plates:
                png_path = generate_comfyui_image(
                    plate_prompt,
                    gen_assets_dir,
                    width=request.canvas_width,
                    height=request.canvas_height,
                )
            else:
                png_path = generate_gemini_visual_plate(
                    plate_prompt,
                    gen_assets_dir,
                    width=request.canvas_width,
                    height=request.canvas_height,
                )
            rel_png = f"generated_assets/{png_path.name}"
            visual_obj = {"source": rel_png, "mode": "still"}
            zoom_mode = "push_in" if (seg_idx % 2 == 0) else "pull_out"
            vt_obj = {"crop": "full", "zoom": {"mode": zoom_mode, "rate": 0.08}, "speed": 1.0, "mirror": False}
            asset_status = "gemini_generated"
            gemini_plated_seg_ids.add(sid)
        elif v_kind in GENERATED_VISUAL_KINDS or (
            plan["template"] == "longform"
            and v_kind in ("broll", "still")
            and not _resolve_existing_visual(vis.get("source"), search_dirs)
        ):
            # Render full-frame PIL visual still (title_card, headline_card, slide_card, callout_card)
            hero_lines: list[str] = []
            if seg.get("cards"):
                hero_lines = list(seg["cards"][0].get("lines") or [])
            elif seg.get("on_screen_text"):
                hero_lines = [seg["on_screen_text"]]
            else:
                hero_lines = [plan["title"]]

            png_path = gen_assets_dir / f"{sid}_{v_kind}.png"
            if v_kind == "callout_card":
                c_head = hero_lines[0] if hero_lines else plan["title"]
                c_detail = " — ".join(hero_lines[1:]) if len(hero_lines) > 1 else seg.get("on_screen_text")
                render_callout_card_still(
                    c_head,
                    c_detail,
                    theme,
                    png_path,
                    kicker=chapter_title_by_id.get(ch_id, "KEY TAKEAWAY"),
                    canvas_width=request.canvas_width,
                    canvas_height=request.canvas_height,
                    fonts=fonts,
                )
            elif v_kind in ("slide_card", "broll", "still"):
                s_title = hero_lines[0] if hero_lines else (seg.get("on_screen_text") or plan["title"])
                s_bullets = hero_lines[1:] if len(hero_lines) > 1 else ([vis.get("prompt")] if vis.get("prompt") else [])
                render_slide_card_still(
                    s_title,
                    [b for b in s_bullets if b],
                    theme,
                    png_path,
                    chapter_label=chapter_title_by_id.get(ch_id),
                    canvas_width=request.canvas_width,
                    canvas_height=request.canvas_height,
                    fonts=fonts,
                )
            else:
                subtitle: str | None = None
                badge: str | None = None
                if v_kind == "headline_card":
                    sev = seg.get("severity")
                    badge = f"SEVERITY {sev}/5" if sev is not None else "BREAKING BRIEFING"
                    src_name = vis.get("source_name") or ""
                    src_url = vis.get("source_url") or ""
                    if src_name or src_url:
                        subtitle = f"Source: {src_name} — {src_url}".strip(" —")
                elif v_kind == "title_card" and seg.get("on_screen_text") and seg["on_screen_text"] not in hero_lines:
                    subtitle = seg["on_screen_text"]

                render_full_card_still(
                    hero_lines,
                    theme,
                    png_path,
                    subtitle=subtitle,
                    badge=badge,
                    canvas_width=request.canvas_width,
                    canvas_height=request.canvas_height,
                    fonts=fonts,
                )
            rel_png = f"generated_assets/{png_path.name}"
            visual_obj = {"source": rel_png, "mode": "still"}
            zoom_mode = "push_in" if (seg_idx % 2 == 0) else "pull_out"
            zoom_rate = round(0.05 + (seg_idx % 5) * 0.015, 3)
            vt_obj = {"crop": "full", "zoom": {"mode": zoom_mode, "rate": zoom_rate}, "speed": 1.0, "mirror": False}
            asset_status = "generated"
        else:
            raw_src = vis.get("source")
            if not raw_src and v_kind == "webcam_clip" and request.webcam_clips:
                raw_src = request.webcam_clips[0]
            existing = _resolve_existing_visual(raw_src, search_dirs)
            mode = _visual_mode_for_kind(v_kind)
            if existing is not None:
                try:
                    rel_str = os.path.relpath(existing, target_dir)
                except ValueError:
                    rel_str = str(existing)
                visual_obj = {"source": Path(rel_str).as_posix(), "mode": mode}
                asset_status = "provided"

                # Map treatment_hint and guarantee distinct treatment per source for loop-guard safety
                if mode == "loop":
                    src_key = str(existing)
                    used = used_treatments_by_source.setdefault(src_key, set())
                    candidate = _parse_treatment_hint(vis.get("treatment_hint"))
                    if candidate is None:
                        candidate = dict(ANTI_LOOP_PRESETS[len(used) % len(ANTI_LOOP_PRESETS)])
                    sig = json.dumps(candidate, sort_keys=True)
                    if sig in used:
                        for preset in ANTI_LOOP_PRESETS:
                            p_sig = json.dumps(preset, sort_keys=True)
                            if p_sig not in used:
                                candidate = dict(preset)
                                sig = p_sig
                                break
                        else:
                            # Cycle presets with slight deterministic speed nudges for 15-30 min videos
                            idx_c = len(used)
                            base_preset = dict(ANTI_LOOP_PRESETS[idx_c % len(ANTI_LOOP_PRESETS)])
                            nudge = round(0.88 + ((idx_c % 7) * 0.04), 2)
                            base_preset["speed"] = nudge
                            candidate = base_preset
                            sig = json.dumps(candidate, sort_keys=True)
                    used.add(sig)
                    vt_obj = candidate

                    # Probe actual clip duration once so webcam start offsets always stay safely in-bounds
                    if src_key not in probed_source_durations:
                        try:
                            info = probe_media(existing)
                            probed_source_durations[src_key] = float(info.duration or 0.0)
                        except FFmpegError:
                            probed_source_durations[src_key] = 0.0
                    clip_dur = probed_source_durations[src_key]
                    start_off = source_start_cursor.get(src_key, 0.0)
                    if clip_dur > 2.5:
                        safe_max = max(0.0, clip_dur - 1.5)
                        start_off = start_off % safe_max if safe_max > 0.5 else 0.0
                        if start_off > 0.0:
                            visual_obj["start"] = round(start_off, 2)
                        step_adv = max(1.5, min(6.0, clip_dur / 6.0))
                        source_start_cursor[src_key] = (start_off + step_adv) % max(1.5, safe_max)
                    else:
                        if start_off > 0.0 and (clip_dur <= 0.0 or start_off < clip_dur - 0.25):
                            visual_obj["start"] = round(start_off, 2)
                        source_start_cursor[src_key] = (start_off + 1.5) % 4.5
                elif mode == "still":
                    vt_obj = {"crop": "full", "zoom": {"mode": "push_in", "rate": 0.08}, "speed": 1.0, "mirror": False}
                else:
                    parsed_hint = _parse_treatment_hint(vis.get("treatment_hint"))
                    if parsed_hint is not None:
                        vt_obj = parsed_hint
            else:
                # Never invent a path: leave original declared path (or empty string) and flag asset_missing
                declared_src = raw_src or ""
                visual_obj = {"source": declared_src, "mode": mode}
                asset_missing = True
                asset_status = "missing"
                missing_assets.append(f"{sid} ({v_kind}: {declared_src or 'no source path'})")
                parsed_hint = _parse_treatment_hint(vis.get("treatment_hint"))
                if parsed_hint is not None:
                    vt_obj = parsed_hint

        # Initial conservative card windows (refined from probed durations below when TTS is probed)
        words = max(1, len(seg["narration_text"].split()))
        conservative_dur = max(1.6, min(3.0, words * 0.25))
        step_ref = chapter_step_counters.setdefault(ch_id, [0]) if plan["template"] == "training" else None
        compiled_cards = _build_card_windows(
            seg.get("cards") or [],
            duration_seconds=conservative_dur,
            step_counter_ref=step_ref,
        )

        # Avoid duplicating identical full-frame card text as a redundant overlay card
        if v_kind in GENERATED_VISUAL_KINDS and sid not in gemini_plated_seg_ids and len(compiled_cards) == 1:
            purpose = str((seg.get("cards") or [{}])[0].get("purpose", "")).lower()
            if purpose in ("title", "headline", "slide", "callout", "summary"):
                compiled_cards = []

        seg_entry: dict[str, Any] = {
            "id": sid,
            "narration_text": seg["narration_text"],
            "voice": {
                "name": compiled_voice_name,
                "speed": request.voice.speed,
            },
            "visual": visual_obj,
            "theme": theme,
            "cards": compiled_cards,
        }
        if vt_obj is not None:
            seg_entry["visual_treatment"] = vt_obj

        compiled_segments.append(seg_entry)
        report_segments.append(
            {
                "id": sid,
                "chapter": ch_id,
                "visual_kind": v_kind,
                "theme": theme,
                "asset_status": asset_status,
                "asset_missing": asset_missing,
                "probed_duration": None,
            }
        )

    lane = plan["template"]
    gap_seconds = DEFAULT_GAP_SECONDS
    gen_meta: dict[str, Any] | None = None
    gen_rep_path = resolved_draft / "generation-report.json"
    if gen_rep_path.is_file():
        try:
            gr = json.loads(gen_rep_path.read_text(encoding="utf-8"))
            if isinstance(gr, dict) and gr.get("provider"):
                gen_meta = {
                    "provider": str(gr.get("provider")),
                    "model": str(gr.get("model") or "unknown"),
                    "is_mock": bool(gr.get("is_mock", str(gr.get("provider")).lower() == "mock")),
                    "style": request.style,
                }
        except (OSError, json.JSONDecodeError):
            pass

    project_data: dict[str, Any] = {
        "title": plan["title"],
        "lane": lane,
        "style": request.style,
        "width": request.canvas_width,
        "height": request.canvas_height,
        "fps": 30,
        "size_cap_mb": request.size_cap_mb,
        "gap_seconds": gap_seconds,
        "crossfade": False,
        "loop_guard": {
            "enabled": True,
            "window_seconds": 20,
            "max_unique_motion_seconds": 9,
        },
        "segments": compiled_segments,
    }
    if gen_meta is not None:
        project_data["generation"] = gen_meta
    if effective_tts:
        project_data["tts_cmd"] = effective_tts

    project_path = target_dir / "project.json"
    _atomic_write_json(project_path, project_data)

    # Probe narrations using existing narration.prepare_segment_narration:
    # - Required for `training` to produce YouTube chapters.txt from PROBED durations.
    # - Also refines card windows to probed segment durations whenever TTS is available.
    chapters_txt_path: Path | None = None
    should_probe = (plan["template"] == "training") or (effective_tts is not None)
    if should_probe:
        proj_spec, _ = load_project(project_path, tts_cmd_override=effective_tts)
        if proj_spec is None:
            raise GenerationError(f"Compiled project could not be loaded for narration probing: {project_path}")
        paths = get_project_paths(project_path, proj_spec.title)
        paths.cache_dir.mkdir(parents=True, exist_ok=True)

        probed_durs: dict[str, float] = {}
        seg_offsets: dict[str, float] = {}
        cursor = 0.0

        # Reset step numbering when regenerating cards with probed durations
        probed_step_counters: dict[str, list[int]] = {}
        plan_seg_by_id = {s["id"]: s for s in plan["segments"]}

        for idx, seg_spec in enumerate(proj_spec.segments):
            prep = prepare_segment_narration(proj_spec, seg_spec, paths.cache_dir)
            dur = prep.probed_duration
            probed_durs[seg_spec.id] = dur
            seg_offsets[seg_spec.id] = cursor
            report_segments[idx]["probed_duration"] = round(dur, 3)

            # Refine card windows cleanly to the true probed duration
            orig_seg = plan_seg_by_id[seg_spec.id]
            v_kind = orig_seg["visual"]["kind"]
            step_ref = (
                probed_step_counters.setdefault(orig_seg["chapter"], [0])
                if plan["template"] == "training"
                else None
            )
            refined_cards = _build_card_windows(
                orig_seg.get("cards") or [],
                duration_seconds=dur,
                step_counter_ref=step_ref,
            )
            if v_kind in GENERATED_VISUAL_KINDS and seg_spec.id not in gemini_plated_seg_ids and len(refined_cards) == 1:
                purpose = str((orig_seg.get("cards") or [{}])[0].get("purpose", "")).lower()
                if purpose in ("title", "headline", "slide", "callout", "summary"):
                    refined_cards = []
            project_data["segments"][idx]["cards"] = refined_cards

            if idx < len(proj_spec.segments) - 1:
                cursor += dur + proj_spec.gap_seconds
            else:
                cursor += dur

        # Re-save project.json with probe-fitted card windows
        _atomic_write_json(project_path, project_data)

        if plan["template"] in ("training", "longform"):
            chapter_lines: list[str] = []
            for ch_idx, ch in enumerate(plan["chapters"]):
                ch_sids = ch.get("segment_ids") or []
                if not ch_sids:
                    continue
                first_sid = ch_sids[0]
                offset_s = 0.0 if ch_idx == 0 else seg_offsets.get(first_sid, 0.0)
                chapter_lines.append(f"{_format_youtube_timestamp(offset_s)} {ch['title']}")
            chapters_txt_path = target_dir / "chapters.txt"
            _atomic_write_text(chapters_txt_path, "\n".join(chapter_lines) + "\n")

    # Build asset-requests status checklist
    seg_missing_map = {r["id"]: r["asset_missing"] for r in report_segments}
    asset_checklist = [
        {
            **ar,
            "state": "needs-human" if seg_missing_map.get(ar["for_segment"], True) else "resolved",
        }
        for ar in (plan.get("asset_requests") or [])
    ]

    compile_report_path = target_dir / "compile-report.json"
    bank_compile_info: dict[str, Any] | None = None
    if resolved_bank is not None:
        fb = resolved_bank.fallback_used
        bank_compile_info = {
            "presenter_id": resolved_bank.character.id,
            "presenter_name": resolved_bank.character.name,
            "db_path": str(resolved_bank.db_path),
            "voice_used": resolved_bank.voice_id,
            "readiness": resolved_bank.readiness,
            "fallback_used": (
                {
                    "voice_id": fb.voice_id,
                    "approved_by": fb.approved_by,
                    "approved_on": fb.approved_on,
                    "scope": fb.scope,
                }
                if fb is not None
                else None
            ),
        }

    _atomic_write_json(
        compile_report_path,
        {
            "tool_version": __version__,
            "draft_dir": str(resolved_draft),
            "project_path": str(project_path),
            "chapters_txt_path": str(chapters_txt_path) if chapters_txt_path else None,
            "template": plan["template"],
            "title": plan["title"],
            "style": request.style,
            "missing_asset_count": len(missing_assets),
            "missing_assets": missing_assets,
            "segments": report_segments,
            "asset_requests": asset_checklist,
            "bank": bank_compile_info,
        },
    )

    return CompileResult(
        draft_dir=resolved_draft,
        out_dir=target_dir,
        project_path=project_path,
        compile_report_path=compile_report_path,
        chapters_txt_path=chapters_txt_path,
        missing_assets=tuple(missing_assets),
        segment_count=len(compiled_segments),
    )
