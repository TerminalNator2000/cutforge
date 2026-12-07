"""Template validation rules for `behind-the-mask`, `short`, and `reel` templates."""

from __future__ import annotations

import json
import re
from typing import Any

from .models import GenerationRequest, PROMPTS_DIR


BTM_LOCKED_CHAPTERS: tuple[str, ...] = (
    "Cyber Threats & Attacks",
    "Government Warnings",
    "War Reports",
    "Earthquakes",
    "Positive / Good Vibes",
)

BTM_SECTION_MARKER_THEMES: dict[int, tuple[str, ...]] = {
    0: ("red", "bluegreen"),  # Cyber Threats & Attacks: red while discussing attack, else bluegreen
    1: ("blue",),             # Government Warnings
    2: ("red",),              # War Reports
    3: ("amber",),            # Earthquakes
    4: ("green",),            # Positive / Good Vibes
}

ANTI_LOOP_MAX_WORDS = 22
ANTI_LOOP_VISUAL_KINDS: tuple[str, ...] = ("host_clip", "globe")


def _norm_title(title: str) -> str:
    return re.sub(r"\s+", " ", title.strip()).lower()


def load_btm_blocked_terms() -> list[str]:
    """Parse the blocked-terms JSON config block from prompts/behind-the-mask.md."""
    prompt_path = PROMPTS_DIR / "behind-the-mask.md"
    if not prompt_path.is_file():
        return []
    text = prompt_path.read_text(encoding="utf-8")
    match = re.search(r"```json\s+blocked-terms\s*\r?\n(.*?)\r?\n```", text, flags=re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    terms = data.get("blocked_terms")
    if not isinstance(terms, list):
        return []
    return [str(t).strip().lower() for t in terms if isinstance(t, str) and t.strip()]


def _check_lane_purity(plan: dict[str, Any], errors: list[str]) -> None:
    blocked = load_btm_blocked_terms()
    if not blocked:
        return
    yt = plan.get("youtube") or {}
    desc = str(yt.get("description_draft") or "")
    desc_low = desc.lower()
    tags = [str(t) for t in (yt.get("tags") or [])]

    for term in blocked:
        if term in desc_low:
            errors.append(
                f"Lane purity violation: youtube.description_draft contains blocked marketing/product term {term!r}."
            )
        for tag in tags:
            if term in tag.lower():
                errors.append(
                    f"Lane purity violation: youtube.tags entry {tag!r} contains blocked marketing/product term {term!r}."
                )


def _check_anti_loop(segments: list[dict[str, Any]], errors: list[str]) -> None:
    prev_visual_seg: dict[str, Any] | None = None

    for seg in segments:
        sid = seg["id"]
        vis = seg.get("visual") or {}
        v_kind = vis.get("kind")
        if v_kind in ANTI_LOOP_VISUAL_KINDS:
            words = len(str(seg.get("narration_text") or "").split())
            if words > ANTI_LOOP_MAX_WORDS:
                errors.append(
                    f"Anti-loop violation in segment '{sid}': {v_kind} narration has {words} words "
                    f"(max {ANTI_LOOP_MAX_WORDS} words). Split into shorter segments with differing treatment_hint values."
                )

            if prev_visual_seg is not None:
                prev_vis = prev_visual_seg.get("visual") or {}
                same_source = (
                    prev_vis.get("kind") == v_kind
                    and (prev_vis.get("source") or None) == (vis.get("source") or None)
                )
                if same_source:
                    hint_prev = (prev_vis.get("treatment_hint") or "").strip().lower()
                    hint_curr = (vis.get("treatment_hint") or "").strip().lower()
                    if not hint_curr or hint_curr == hint_prev:
                        errors.append(
                            f"Anti-loop violation: adjacent {v_kind} segments '{prev_visual_seg['id']}' and '{sid}' "
                            f"must specify differing treatment_hint values (got {hint_prev!r} and {hint_curr!r})."
                        )
            prev_visual_seg = seg
        else:
            prev_visual_seg = None


def _is_valid_http_url(url: Any) -> bool:
    return isinstance(url, str) and (url.startswith("http://") or url.startswith("https://")) and len(url.strip()) > 10


def validate_btm_plan(
    plan: dict[str, Any],
    request: GenerationRequest,
) -> tuple[list[str], list[str]]:
    """Validate all Behind the Mask episode rules."""
    errors: list[str] = []
    warnings: list[str] = []

    chapters: list[dict[str, Any]] = plan.get("chapters") or []
    segments: list[dict[str, Any]] = plan.get("segments") or []
    seg_by_id = {s["id"]: s for s in segments}
    gov_status = plan.get("government_warnings")

    # 1. Exactly 5 chapters in locked order
    if len(chapters) != 5:
        errors.append(
            f"Behind the Mask requires exactly 5 chapters in locked order ({', '.join(BTM_LOCKED_CHAPTERS)}); "
            f"got {len(chapters)}."
        )
    else:
        for idx, (ch, expected_title) in enumerate(zip(chapters, BTM_LOCKED_CHAPTERS)):
            actual_title = str(ch.get("title") or "")
            if _norm_title(actual_title) != _norm_title(expected_title):
                errors.append(
                    f"Behind the Mask chapter[{idx}] must be {expected_title!r} (got {actual_title!r})."
                )

            ch_sids = ch.get("segment_ids") or []
            if idx == 1:
                # Government Warnings chapter: empty ONLY when government_warnings == "none_found"
                if len(ch_sids) == 0 and gov_status != "none_found":
                    errors.append(
                        "Chapter 2 (Government Warnings) is empty, which is only allowed when "
                        "government_warnings == 'none_found'."
                    )
                if len(ch_sids) > 0 and gov_status == "none_found":
                    errors.append(
                        "Chapter 2 (Government Warnings) contains segments, so government_warnings must be 'present'."
                    )
            else:
                if len(ch_sids) == 0:
                    errors.append(f"Behind the Mask chapter '{expected_title}' must contain at least one segment.")

            # Validate every story segment inside this chapter
            allowed_themes = BTM_SECTION_MARKER_THEMES[idx]
            for sid in ch_sids:
                seg = seg_by_id.get(sid)
                if not seg:
                    continue
                vis = seg.get("visual") or {}
                v_kind = vis.get("kind")

                # Severity 1-5 required on every story segment
                sev = seg.get("severity")
                if not isinstance(sev, int) or isinstance(sev, bool) or not (1 <= sev <= 5):
                    errors.append(f"BTM story segment '{sid}' must specify integer severity 1..5.")
                else:
                    if sev >= 3:
                        if v_kind != "headline_card":
                            errors.append(
                                f"BTM segment '{sid}' has severity={sev} (>=3) so visual.kind must be "
                                f"'headline_card' (got {v_kind!r})."
                            )
                        src_name = vis.get("source_name")
                        src_url = vis.get("source_url")
                        if not isinstance(src_name, str) or not src_name.strip():
                            errors.append(
                                f"BTM segment '{sid}' (severity={sev}) requires non-empty visual.source_name."
                            )
                        if not _is_valid_http_url(src_url):
                            errors.append(
                                f"BTM segment '{sid}' (severity={sev}) requires valid visual.source_url (http/https)."
                            )
                    else:
                        if v_kind not in ("globe", "host_clip"):
                            errors.append(
                                f"BTM segment '{sid}' has severity={sev} (<3) so visual.kind must be "
                                f"'globe' or 'host_clip' (got {v_kind!r})."
                            )

                # Globe marker required with section-locked theme
                gm = seg.get("globe_marker")
                if not isinstance(gm, dict):
                    errors.append(f"BTM story segment '{sid}' requires a 'globe_marker' object.")
                else:
                    m_theme = gm.get("marker_theme")
                    if m_theme not in allowed_themes:
                        errors.append(
                            f"BTM segment '{sid}' in '{expected_title}' has globe_marker.marker_theme={m_theme!r}; "
                            f"expected one of: {', '.join(allowed_themes)}."
                        )

    # 2. Anti-loop rule
    _check_anti_loop(segments, errors)

    # 3. Lane purity (blocked terms from prompts/behind-the-mask.md)
    _check_lane_purity(plan, errors)

    return errors, warnings


def validate_short_plan(
    plan: dict[str, Any],
    request: GenerationRequest,
) -> tuple[list[str], list[str]]:
    """Validate rules for the `short` vertical single-story variant."""
    errors: list[str] = []
    warnings: list[str] = []

    if request.canvas_width != 1080 or request.canvas_height != 1920:
        errors.append(f"Short template requires 1080x1920 canvas (got {request.canvas_width}x{request.canvas_height}).")

    chapters: list[dict[str, Any]] = plan.get("chapters") or []
    segments: list[dict[str, Any]] = plan.get("segments") or []

    if len(chapters) != 1:
        errors.append(f"Short variant must cover a single story (exactly 1 chapter; got {len(chapters)}).")

    has_credited_source = False
    for seg in segments:
        sid = seg["id"]
        vis = seg.get("visual") or {}
        if isinstance(vis.get("source_name"), str) and vis["source_name"].strip() and _is_valid_http_url(vis.get("source_url")):
            has_credited_source = True
        if vis.get("kind") == "host_clip":
            prompt_txt = str(vis.get("prompt") or "").lower()
            if not (("calm" in prompt_txt or "composed" in prompt_txt) and "gesture" in prompt_txt):
                errors.append(
                    f"Short host_clip segment '{sid}' visual.prompt must specify a calm, composed host "
                    "with one measured gesture."
                )

    if not has_credited_source:
        errors.append("Short variant must credit its source with visual.source_name and visual.source_url.")

    _check_anti_loop(segments, errors)
    _check_lane_purity(plan, errors)
    return errors, warnings


def validate_reel_plan(
    plan: dict[str, Any],
    request: GenerationRequest,
) -> tuple[list[str], list[str]]:
    """Validate rules for the `reel` vertical multi-angle variant."""
    errors: list[str] = []
    warnings: list[str] = []

    if request.canvas_width != 1080 or request.canvas_height != 1920:
        warnings.append(
            f"Reel template recommends 1080x1920 vertical canvas (got {request.canvas_width}x{request.canvas_height})."
        )

    segments: list[dict[str, Any]] = plan.get("segments") or []
    _check_anti_loop(segments, errors)
    return errors, warnings
