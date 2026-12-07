"""Draft generation workflow, single repair retry, markdown renderers, and approval gate."""

from __future__ import annotations

import getpass
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import __version__
from ..bank import ResolvedPresenter, resolve_presenter_from_db
from ..schema import safe_filename
from .models import (
    ApprovalError,
    GenerationRequest,
    PlanValidationError,
    PlanValidationResult,
    apply_bank_presenter,
    load_generation_request,
    load_system_prompt,
    parse_generation_request,
    redact_secrets,
    redact_structure,
    validate_script_plan,
)
from .providers import BaseProvider, ProviderResult, generate as call_provider, get_provider


GENERATED_VISUAL_KINDS: tuple[str, ...] = ("title_card", "headline_card")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(redact_secrets(text), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    sanitized = redact_structure(payload)
    _atomic_write_text(path, json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n")


def _resolve_source_exists(source_path: str | None, request_dir: Path | None) -> bool:
    if not source_path:
        return False
    p = Path(source_path)
    if p.is_absolute():
        return p.is_file()
    if request_dir is not None and (request_dir / p).is_file():
        return True
    return p.is_file()


def render_script_markdown(plan: dict[str, Any], request: GenerationRequest, val: PlanValidationResult) -> str:
    """Render a human-readable script + storyboard for review before approval."""
    seg_by_id = {s["id"]: s for s in plan["segments"]}
    lines: list[str] = [
        f"# {plan['title']}",
        "",
        f"- **Template:** `{plan['template']}`",
        f"- **Voice:** `{plan['voice']['name']}` (gender: `{plan['voice'].get('gender') or 'unspecified'}`)",
        f"- **Canvas:** `{request.canvas_width}x{request.canvas_height}`",
        f"- **Word Count:** `{val.total_words}` words (~`{val.estimated_minutes:.2f}` min at 140 wpm; target `{request.target_minutes:.2f}` min)",
        f"- **Government Warnings:** `{plan['government_warnings']}`",
        "",
    ]

    if val.warnings:
        lines.append("## Validation Warnings")
        for w in val.warnings:
            lines.append(f"- {w}")
        lines.append("")

    for ch_idx, ch in enumerate(plan["chapters"], start=1):
        lines.append(f"## Chapter {ch_idx}: {ch['title']} (`{ch['id']}`)")
        lines.append("")
        sids = ch.get("segment_ids") or []
        if not sids:
            lines.append("*(No segments in this chapter.)*")
            lines.append("")
            continue
        for sid in sids:
            seg = seg_by_id[sid]
            vis = seg["visual"]
            words = len(seg["narration_text"].split())
            lines.append(f"### Segment `{sid}` ({words} words)")
            vis_desc = f"`{vis['kind']}`"
            if vis.get("source"):
                vis_desc += f" — source: `{vis['source']}`"
            if vis.get("treatment_hint"):
                vis_desc += f" — treatment: `{vis['treatment_hint']}`"
            lines.append(f"- **Visual:** {vis_desc}")
            if vis.get("prompt"):
                lines.append(f"- **Visual Prompt:** {vis['prompt']}")
            if vis.get("source_name") or vis.get("source_url"):
                lines.append(f"- **Source Credit:** {vis.get('source_name') or ''} ({vis.get('source_url') or ''})")
            if seg.get("severity") is not None:
                lines.append(f"- **Severity:** `{seg['severity']}/5`")
            if seg.get("globe_marker"):
                gm = seg["globe_marker"]
                lines.append(
                    f"- **Globe Marker:** {gm['place']} ({gm['lat']}, {gm['lon']}) — theme `{gm['marker_theme']}`"
                )
            if seg.get("on_screen_text"):
                lines.append(f"- **On-Screen Text:** {seg['on_screen_text']}")
            if seg.get("cards"):
                lines.append("- **Cards:**")
                for card in seg["cards"]:
                    lines.append(f"  - `[{card['purpose']}]` " + " / ".join(card["lines"]))
            lines.append("")
            lines.append(f"> {seg['narration_text']}")
            lines.append("")

    yt = plan.get("youtube") or {}
    lines.extend(
        [
            "## YouTube Draft Metadata",
            "",
            yt.get("description_draft") or "",
            "",
            "**Tags:** " + ", ".join(yt.get("tags") or []),
            "",
        ]
    )
    return "\n".join(lines)


def render_asset_plan_markdown(plan: dict[str, Any], request: GenerationRequest) -> str:
    """Render an asset checklist categorizing every asset as provided / generatable-by-tool / needs-human."""
    lines: list[str] = [
        f"# Asset Plan — {plan['title']}",
        "",
        "| Segment | Visual Kind | Status | Source / Detail |",
        "| --- | --- | --- | --- |",
    ]
    for seg in plan["segments"]:
        sid = seg["id"]
        vis = seg["visual"]
        v_kind = vis["kind"]
        src = vis.get("source")
        if v_kind in GENERATED_VISUAL_KINDS:
            status = "generatable-by-tool"
            detail = "PIL card still rendered at compile time"
        elif _resolve_source_exists(src, request.request_dir):
            status = "provided"
            detail = f"`{src}`"
        else:
            status = "needs-human"
            detail = f"Missing file (`{src}`)" if src else (vis.get("prompt") or "Source file required before build")
        lines.append(f"| `{sid}` | `{v_kind}` | **{status}** | {detail} |")

    asset_requests = plan.get("asset_requests") or []
    lines.append("")
    lines.append("## Requested Assets Checklist")
    lines.append("")
    if not asset_requests:
        lines.append("- All required visual assets are provided or generatable by CutForge.")
    else:
        for ar in asset_requests:
            lines.append(f"- [ ] `{ar['id']}` (`{ar['kind']}` for `{ar['for_segment']}`): {ar['detail']}")
    lines.append("")
    return "\n".join(lines)


def generate_draft(
    request_path: Path,
    *,
    provider_override: str | None = None,
    provider_impl: BaseProvider | None = None,
    out_dir: Path | None = None,
    db_path: Path | None = None,
    tts_cmd_override: str | None = None,
) -> Path:
    """Generate a validated draft folder (with at most ONE repair retry) awaiting human approval."""
    # 1. Load & validate request — runs gender/voice guard BEFORE any provider call!
    request = load_generation_request(request_path, provider_override=provider_override)
    resolved_req = request_path.resolve()

    # 1b. If presenter_id is specified, resolve strictly from SQLite bank/bank.db BEFORE writing anything
    resolved_bank: ResolvedPresenter | None = None
    bank_warnings: list[str] = []
    effective_tts = tts_cmd_override or request.tts_cmd or os.environ.get("CUTFORGE_TTS_CMD")
    if request.presenter_id is not None:
        resolved_bank = resolve_presenter_from_db(
            request.presenter_id,
            lane=request.template,
            db_path=db_path,
            search_roots=(resolved_req.parent,),
            tts_cmd=effective_tts,
            check_tts=True,
        )
        request = apply_bank_presenter(request, resolved_bank)
        bank_warnings.extend(resolved_bank.warnings)
        for bw in bank_warnings:
            print(f"[WARN] bank: {bw}", file=sys.stderr)

    system_prompt = load_system_prompt(request.template)

    if out_dir is not None:
        draft_dir = out_dir.resolve()
    else:
        stem = safe_filename(resolved_req.stem)
        draft_dir = resolved_req.parent / f"{stem}.draft"
    draft_dir.mkdir(parents=True, exist_ok=True)

    # Record sanitized request copy (with source_request_dir metadata for relative source resolution)
    req_copy = request.to_sanitized_dict()
    req_copy["_source_dir"] = str(resolved_req.parent)
    if resolved_bank is not None:
        req_copy["_bank_db"] = str(resolved_bank.db_path)
    _atomic_write_json(draft_dir / "request.json", req_copy)

    impl = provider_impl if provider_impl is not None else get_provider(request.provider)

    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    attempt_records: list[dict[str, Any]] = []
    last_errors: list[str] = []
    last_raw = ""
    final_plan: dict[str, Any] | None = None
    final_val: PlanValidationResult | None = None
    last_result: ProviderResult | None = None

    # Attempt 1 + at most ONE repair retry (Attempt 2)
    for attempt in (1, 2):
        res = call_provider(
            request,
            system_prompt,
            provider=impl,
            repair_errors=last_errors if attempt == 2 else None,
            previous_raw=last_raw if attempt == 2 else None,
        )
        last_result = res
        last_raw = res.raw_text
        for k in total_usage:
            total_usage[k] += int(res.usage.get(k, 0))

        if res.parse_error is not None or res.parsed is None:
            errs = [res.parse_error or "Provider returned unparseable JSON."]
            attempt_records.append(
                {"attempt": attempt, "ok": False, "errors": errs, "usage": res.usage}
            )
            last_errors = errs
            continue

        val = validate_script_plan(res.parsed, request)
        if val.ok:
            attempt_records.append(
                {"attempt": attempt, "ok": True, "errors": [], "warnings": list(val.warnings), "usage": res.usage}
            )
            final_plan = res.parsed
            final_val = val
            break

        errs = list(val.errors)
        attempt_records.append(
            {"attempt": attempt, "ok": False, "errors": errs, "warnings": list(val.warnings), "usage": res.usage}
        )
        last_errors = errs

    if final_plan is None or final_val is None:
        # Save validation errors and failed generation report into draft folder, then fail loudly
        _atomic_write_json(
            draft_dir / "validation-errors.json",
            {
                "status": "failed",
                "attempts": len(attempt_records),
                "errors": last_errors,
                "attempt_history": attempt_records,
            },
        )
        _atomic_write_json(
            draft_dir / "generation-report.json",
            {
                "tool_version": __version__,
                "generated_at_utc": _utc_now_iso(),
                "status": "failed",
                "template": request.template,
                "title": request.title,
                "provider": last_result.provider if last_result else impl.name,
                "model": last_result.model if last_result else getattr(impl, "model", "unknown"),
                "attempts": len(attempt_records),
                "usage": total_usage,
                "errors": last_errors,
            },
        )
        _atomic_write_json(
            draft_dir / "status.json",
            {"state": "failed", "updated_at": _utc_now_iso()},
        )
        err_summary = "\n  - ".join(last_errors)
        raise PlanValidationError(
            f"Script plan failed validation after {len(attempt_records)} attempt(s) "
            f"(errors saved to {draft_dir / 'validation-errors.json'}):\n  - {err_summary}"
        )

    assert last_result is not None
    if request.presenter_id and not final_plan.get("presenter_id"):
        final_plan["presenter_id"] = request.presenter_id

    bank_report_obj: dict[str, Any] | None = None
    if resolved_bank is not None:
        fb = resolved_bank.fallback_used
        bank_report_obj = {
            "presenter_id": resolved_bank.character.id,
            "presenter_name": resolved_bank.character.name,
            "db_path": str(resolved_bank.db_path),
            "primary_voice": resolved_bank.character.voice_id,
            "voice_used": resolved_bank.voice_id,
            "readiness": resolved_bank.readiness,
            "fallback_used": (
                {
                    "voice_id": fb.voice_id,
                    "voice_name": fb.voice_name,
                    "scope": fb.scope,
                    "approved_by": fb.approved_by,
                    "approved_on": fb.approved_on,
                }
                if fb is not None
                else None
            ),
        }

    # Write complete draft folder atomically
    _atomic_write_json(draft_dir / "script-plan.json", final_plan)
    _atomic_write_text(draft_dir / "script.md", render_script_markdown(final_plan, request, final_val))
    _atomic_write_text(draft_dir / "asset-plan.md", render_asset_plan_markdown(final_plan, request))
    _atomic_write_json(
        draft_dir / "generation-report.json",
        {
            "tool_version": __version__,
            "generated_at_utc": _utc_now_iso(),
            "status": "ok",
            "template": request.template,
            "title": request.title,
            "provider": last_result.provider,
            "model": last_result.model,
            "attempts": len(attempt_records),
            "usage": total_usage,
            "total_words": final_val.total_words,
            "estimated_minutes": final_val.estimated_minutes,
            "target_minutes": request.target_minutes,
            "warnings": [*bank_warnings, *final_val.warnings],
            "segment_count": len(final_plan["segments"]),
            "chapter_count": len(final_plan["chapters"]),
            "bank": bank_report_obj,
        },
    )
    _atomic_write_json(
        draft_dir / "status.json",
        {
            "state": "draft",
            "created_at": _utc_now_iso(),
            "approved_by": None,
            "approved_at": None,
        },
    )
    return draft_dir


def approve_draft(draft_dir: Path, *, approved_by: str | None = None) -> dict[str, Any]:
    """Human approval gate: validate draft artifacts and transition status.json to `approved`."""
    resolved = draft_dir.resolve()
    if not resolved.is_dir():
        raise ApprovalError(f"Draft folder not found: {resolved}")

    status_path = resolved / "status.json"
    plan_path = resolved / "script-plan.json"
    req_path = resolved / "request.json"

    for needed in (status_path, plan_path, req_path):
        if not needed.is_file():
            raise ApprovalError(f"Incomplete draft folder ({resolved}): missing {needed.name}")

    try:
        status_data = json.loads(status_path.read_text(encoding="utf-8"))
        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        req_data = json.loads(req_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ApprovalError(f"Corrupt JSON in draft folder {resolved}: {exc}") from exc

    src_dir_str = req_data.get("_source_dir")
    req_dir = Path(src_dir_str) if isinstance(src_dir_str, str) and src_dir_str else resolved
    request = parse_generation_request(req_data, request_dir=req_dir)
    val = validate_script_plan(plan_data, request)
    if not val.ok:
        raise ApprovalError(
            "Cannot approve draft because script-plan.json fails validation:\n  - " + "\n  - ".join(val.errors)
        )

    approver = (approved_by or "").strip() or getpass.getuser() or "human"
    now = _utc_now_iso()
    updated = {
        "state": "approved",
        "created_at": status_data.get("created_at") or now,
        "approved_by": approver,
        "approved_at": now,
    }
    _atomic_write_json(status_path, updated)
    return updated
