"""Template validation rules and compile helpers for `training` software videos."""

from __future__ import annotations

from typing import Any

from .models import GenerationRequest


ALLOWED_UI_VISUAL_KINDS: tuple[str, ...] = ("screen_recording", "screenshot", "title_card")


def _card_purposes(seg: dict[str, Any]) -> set[str]:
    return {
        str(c.get("purpose", "")).strip().lower()
        for c in (seg.get("cards") or [])
        if isinstance(c, dict)
    }


def _is_objectives_segment(seg: dict[str, Any], chapter: dict[str, Any] | None) -> bool:
    sid = str(seg.get("id", "")).lower()
    if "objective" in sid or "goals" in sid:
        return True
    if "objectives" in _card_purposes(seg):
        return True
    if chapter and "objective" in str(chapter.get("title", "")).lower():
        return True
    for card in seg.get("cards") or []:
        for ln in card.get("lines") or []:
            if "objective" in str(ln).lower():
                return True
    return False


def _is_checkpoint_or_summary(seg: dict[str, Any]) -> bool:
    sid = str(seg.get("id", "")).lower()
    if "checkpoint" in sid or "summary" in sid or "recap" in sid:
        return True
    purposes = _card_purposes(seg)
    return bool(purposes & {"checkpoint", "summary"})


def _is_closing_segment(seg: dict[str, Any], chapter: dict[str, Any] | None) -> bool:
    sid = str(seg.get("id", "")).lower()
    if any(tok in sid for tok in ("closing", "next_step", "outro", "wrap")):
        return True
    purposes = _card_purposes(seg)
    if purposes & {"next_steps", "closing"}:
        return True
    if chapter and any(tok in str(chapter.get("title", "")).lower() for tok in ("closing", "next step", "wrap")):
        return True
    text = str(seg.get("narration_text", "")).lower()
    return "next step" in text


def training_theme_for_segment(seg: dict[str, Any]) -> str:
    """Resolve CutForge theme from training card purposes: warning=red, summary=green, default=bluegreen."""
    purposes = _card_purposes(seg)
    if "warning" in purposes:
        return "red"
    if purposes & {"summary", "checkpoint"}:
        return "green"
    return "bluegreen"


def validate_training_plan(
    plan: dict[str, Any],
    request: GenerationRequest,
) -> tuple[list[str], list[str]]:
    """Validate structural and UI-visual rules for the `training` template."""
    errors: list[str] = []
    warnings: list[str] = []

    chapters: list[dict[str, Any]] = plan.get("chapters") or []
    segments: list[dict[str, Any]] = plan.get("segments") or []
    seg_by_id = {s["id"]: s for s in segments}
    chap_by_id = {c["id"]: c for c in chapters}

    if len(segments) < 5:
        errors.append(
            "Training plan must contain at least 5 segments: title -> learning objectives -> "
            "at least one task step + checkpoint/summary -> closing with next steps."
        )
        return errors, warnings

    # 1. Title segment (first segment)
    first_seg = segments[0]
    first_kind = (first_seg.get("visual") or {}).get("kind")
    if first_kind != "title_card":
        errors.append(
            f"Training plan first segment '{first_seg['id']}' must be a title segment with "
            f"visual.kind == 'title_card' (got {first_kind!r})."
        )

    # 2. Learning-objectives segment (second segment)
    second_seg = segments[1]
    if not _is_objectives_segment(second_seg, chap_by_id.get(second_seg.get("chapter", ""))):
        errors.append(
            f"Training plan second segment '{second_seg['id']}' must be a learning-objectives segment "
            "(id containing 'objectives' or card purpose 'objectives')."
        )

    # 3. Closing segment with next steps (final segment)
    last_seg = segments[-1]
    if not _is_closing_segment(last_seg, chap_by_id.get(last_seg.get("chapter", ""))):
        errors.append(
            f"Training plan final segment '{last_seg['id']}' must be a closing segment with next steps "
            "(id containing 'closing'/'next_steps', card purpose 'next_steps', or narration mentioning next steps)."
        )

    # 4. Identify task chapters (chapters containing segments strictly between objectives and closing)
    intro_ids = {first_seg["id"], second_seg["id"]}
    closing_id = last_seg["id"]
    task_chapters: list[dict[str, Any]] = []
    for ch in chapters:
        ch_sids = ch.get("segment_ids") or []
        task_sids = [sid for sid in ch_sids if sid not in intro_ids and sid != closing_id]
        if task_sids:
            task_chapters.append({"chapter": ch, "task_sids": task_sids})

    if not task_chapters:
        errors.append("Training plan must include at least one task chapter between objectives and closing.")
        return errors, warnings

    for tc in task_chapters:
        ch = tc["chapter"]
        task_sids: list[str] = tc["task_sids"]
        if len(task_sids) < 2:
            errors.append(
                f"Training task chapter '{ch['id']}' must contain at least one procedural step segment "
                "followed by a checkpoint/summary segment."
            )
            continue

        last_task_seg = seg_by_id[task_sids[-1]]
        if not _is_checkpoint_or_summary(last_task_seg):
            errors.append(
                f"Training task chapter '{ch['id']}' must end with a checkpoint/summary segment "
                f"(last segment '{last_task_seg['id']}' lacks checkpoint/summary role or card purpose)."
            )

        # Every procedural step segment must show UI (screen_recording, screenshot, or title_card)
        for step_sid in task_sids[:-1]:
            step_seg = seg_by_id[step_sid]
            v_kind = (step_seg.get("visual") or {}).get("kind")
            if v_kind not in ALLOWED_UI_VISUAL_KINDS:
                errors.append(
                    f"Training procedural step segment '{step_sid}' uses visual.kind={v_kind!r}; "
                    f"every procedural step must use one of {', '.join(ALLOWED_UI_VISUAL_KINDS)} "
                    "(talking about a UI with no UI shown is not allowed)."
                )

    return errors, warnings
