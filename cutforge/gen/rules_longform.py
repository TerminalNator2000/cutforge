"""Template validation and theme mapping rules for the `longform` prompt-to-video template (<= 30 min)."""

from __future__ import annotations

from typing import Any

from .models import GenerationRequest

LONGFORM_CARD_THEMES: dict[str, str] = {
    "title": "blue",
    "slide": "bluegreen",
    "callout": "amber",
    "step": "bluegreen",
    "summary": "green",
    "checkpoint": "green",
    "warning": "red",
    "presenter": "bluegreen",
}


def longform_theme_for_segment(seg: dict[str, Any]) -> str:
    """Map segment visual kind and card purpose to a CutForge visual theme."""
    cards = seg.get("cards") or []
    for c in cards:
        if isinstance(c, dict):
            purpose = str(c.get("purpose", "")).strip().lower()
            if purpose in LONGFORM_CARD_THEMES:
                return LONGFORM_CARD_THEMES[purpose]
    v_kind = str((seg.get("visual") or {}).get("kind", "")).strip().lower()
    if v_kind == "title_card":
        return "blue"
    if v_kind == "callout_card":
        return "amber"
    if v_kind == "headline_card":
        return "red"
    return "bluegreen"


def validate_longform_plan(
    plan: dict[str, Any],
    request: GenerationRequest,
) -> tuple[list[str], list[str]]:
    """Validate structure, webcam incorporation, and visual pacing for `longform` (15-30m baseline, multi-hour capable)."""
    errors: list[str] = []
    warnings: list[str] = []

    chapters = plan.get("chapters") or []
    segments = plan.get("segments") or []

    if len(chapters) < 2:
        errors.append("Long-form plan must organize content into at least 2 chapters.")
    if len(segments) < 3:
        errors.append("Long-form plan must contain at least 3 segments.")

    if segments:
        first_kind = (segments[0].get("visual") or {}).get("kind")
        if first_kind not in ("title_card", "webcam_clip", "slide_card"):
            errors.append(
                f"Opening segment '{segments[0].get('id')}' must use 'title_card', 'webcam_clip', or 'slide_card' "
                f"(got {first_kind!r})."
            )

    # When workstation webcam recordings are supplied, require them to be woven into the plan
    webcam_set = set(request.webcam_clips)
    if webcam_set:
        webcam_segs = [
            s for s in segments if (s.get("visual") or {}).get("kind") == "webcam_clip"
        ]
        if not webcam_segs:
            errors.append(
                "Request supplied webcam_clips, but no segment in the plan uses visual.kind='webcam_clip' "
                "to incorporate the webcam recording."
            )
        else:
            for ws in webcam_segs:
                src = (ws.get("visual") or {}).get("source")
                if not src or src not in webcam_set:
                    errors.append(
                        f"Webcam segment '{ws.get('id')}' must reference one of the supplied webcam_clips "
                        f"{sorted(webcam_set)!r} (got {src!r})."
                    )
            if request.target_minutes >= 10.0 and len(webcam_segs) < 3:
                warnings.append(
                    f"15+ min webcam video has only {len(webcam_segs)} webcam_clip beat(s); "
                    "recommend recurring presenter beats across chapters."
                )

    # Anti-loop check on consecutive webcam_clip segments sharing identical treatment_hint
    for idx in range(1, len(segments)):
        prev_v = segments[idx - 1].get("visual") or {}
        curr_v = segments[idx].get("visual") or {}
        if (
            prev_v.get("kind") == "webcam_clip"
            and curr_v.get("kind") == "webcam_clip"
            and prev_v.get("source") == curr_v.get("source")
            and (prev_v.get("treatment_hint") or "").strip().lower()
            == (curr_v.get("treatment_hint") or "").strip().lower()
        ):
            warnings.append(
                f"Consecutive webcam segments '{segments[idx - 1].get('id')}' and '{segments[idx].get('id')}' "
                "share the same treatment_hint; compiler will diversify anti-loop framing."
            )

    return errors, warnings
