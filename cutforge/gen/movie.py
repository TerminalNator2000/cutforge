"""CutForge v2.8.0 — Prompt-to-Movie (Generative Studio: full film from a single prompt).

Five-stage pipeline:
  1. Story:     Natural-language premise -> validated Movie Plan JSON + generation_estimate
                (mandatory, unbypassable approval gate: draft -> approved -> compile).
  2. Casting:   Match plan characters against bank/bank.db; unmatched characters stay UNCAST
                (never improvised). Human casts to bank pair, adds character, or approves voice_only.
  3. Visuals:   Per-shot motion clips by default conditioned on visual prompt, scene-shared
                environment prompt, and locked character references. Still-with-drift fallback ONLY
                on motion generation failure, ALWAYS disclosed in project metadata & build report.
  4. Audio:     Banked voices, v2.7.0 Speaking Shots for on-camera dialogue (moving mouths),
                per-scene ambient music bed mixed under dialogue, loudnormed to -16 LUFS.
  5. Assembly:  Standard CutForge project.json (title card + scenes/shots + credits + captions SRT)
                rendered through the restart-safe per-segment cached pipeline.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

from .. import __version__
from ..bank import (
    BankError,
    CharacterRecord,
    get_character,
    list_characters,
    resolve_bank_db_path,
)
from ..cache import sha256_file
from ..cards import render_full_card_still, resolve_fonts
from ..media import FFmpegError, atomic_tmp_path, probe_media, resolve_binary, run_ffmpeg
from ..provider_config import format_generating_with_header
from ..schema import (
    DEFAULT_FPS,
    DEFAULT_GAP_SECONDS,
    DEFAULT_VIDEO_STYLE,
    check_image_has_alpha,
    normalize_video_style_value,
    safe_filename,
)
from .comfyui_gen import ComfyUIGenerationError, generate_comfyui_video
from .models import (
    ApprovalError,
    DEFAULT_PROVIDER,
    GenerationError,
    GenerationRequest,
    PROMPTS_DIR,
    PlanValidationError,
    RequestPresenter,
    RequestVoice,
    VALID_PROVIDERS,
    redact_secrets,
    redact_structure,
)
from .providers import ProviderResult, assert_provider_ready, generate as call_provider, get_provider


MOVIE_PLAN_SCHEMA = "cutforge.movie_plan.v1"

# Length tiers — longer works must be assembled act-by-act (never a one-shot feature render).
MOVIE_TIERS: dict[str, dict[str, Any]] = {
    "trailer": {
        "label": "Trailer",
        "max_minutes": 1.0,
        "target_minutes": 0.75,
        "default_scenes": 2,
        "max_scenes": 4,
    },
    "short": {
        "label": "Short",
        "max_minutes": 5.0,
        "target_minutes": 3.0,
        "default_scenes": 3,
        "max_scenes": 8,
    },
    "short_film": {
        "label": "Short Film",
        "max_minutes": 15.0,
        "target_minutes": 10.0,
        "default_scenes": 5,
        "max_scenes": 16,
    },
    "episode": {
        "label": "Episode",
        "max_minutes": 25.0,
        "target_minutes": 20.0,
        "default_scenes": 8,
        "max_scenes": 24,
    },
}

TIER_ALIASES: dict[str, str] = {
    "trailer": "trailer",
    "short": "short",
    "short_film": "short_film",
    "short-film": "short_film",
    "shortfilm": "short_film",
    "episode": "episode",
}

ASPECT_CANVAS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
}

VALID_SHOT_KINDS: tuple[str, ...] = ("establishing", "action", "dialogue", "narration")
VALID_VISUAL_MODES: tuple[str, ...] = ("motion", "still")
VALID_CASTING_STATUSES: tuple[str, ...] = ("cast", "uncast", "voice_only")

RENDER_STAGES: tuple[str, ...] = (
    "1. Story & Plan Approval",
    "2. Character Bank Casting & Reference Plates",
    "3. Per-Shot Motion Visual Generation",
    "4. Voice Synthesis, Speaking-Shot Lip Animation & Scene Music Beds (-16 LUFS)",
    "5. Assembly, Captions SRT, Credits & Verification",
)


class MoviePlanError(GenerationError):
    """Raised when a movie request or Movie Plan violates tier, schema, or casting rules."""


class MotionGenerationError(RuntimeError):
    """Raised when per-shot motion clip generation fails (triggers disclosed still fallback)."""


@dataclass(frozen=True)
class MoviePlanValidationResult:
    ok: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    computed_estimate: dict[str, Any]


@dataclass(frozen=True)
class MovieCompileResult:
    draft_dir: Path
    out_dir: Path
    project_path: Path
    compile_report_path: Path
    segment_count: int
    still_fallbacks: tuple[dict[str, Any], ...]
    character_references: dict[str, dict[str, str]]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(redact_secrets(text), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(redact_structure(payload), indent=2, ensure_ascii=False) + "\n")


def normalize_tier(raw_tier: str | None) -> str:
    """Validate and canonicalize length tier; reject one-shot feature requests."""
    val = (raw_tier or "trailer").strip().lower()
    if val in ("feature", "feature_film", "feature-film", "full", "full_movie", "full-movie"):
        raise MoviePlanError(
            f"Tier '{raw_tier}' is not supported as a one-shot render. "
            "CutForge Prompt-to-Movie tiers are: trailer (<=1 min), short (<=5 min), "
            "short_film (<=15 min), episode (<=25 min). Assemble longer works act-by-act "
            "(one approved Movie Plan per act)."
        )
    if val not in TIER_ALIASES:
        raise MoviePlanError(
            f"Unknown length tier '{raw_tier}'. Valid tiers: trailer, short, short_film, episode "
            "(longer works must be assembled act-by-act)."
        )
    return TIER_ALIASES[val]


def resolve_aspect_canvas(aspect: str | None, canvas: tuple[int, int] | None = None) -> tuple[str, tuple[int, int]]:
    if canvas is not None:
        w, h = int(canvas[0]), int(canvas[1])
        if w < 160 or h < 120 or (w % 2 != 0) or (h % 2 != 0):
            raise MoviePlanError(f"Invalid canvas dimensions {w}x{h}; width and height must be even integers >= 160x120.")
        label = (aspect or ("9:16" if h > w else "1:1" if w == h else "16:9")).strip()
        return label, (w, h)
    asp = (aspect or "16:9").strip()
    if asp in ASPECT_CANVAS:
        return asp, ASPECT_CANVAS[asp]
    m = re.match(r"^(\d+)x(\d+)$", asp.lower())
    if m:
        w, h = int(m.group(1)), int(m.group(2))
        if w < 160 or h < 120 or (w % 2 != 0) or (h % 2 != 0):
            raise MoviePlanError(f"Invalid canvas '{asp}'; width and height must be even integers >= 160x120.")
        return asp, (w, h)
    raise MoviePlanError(f"Invalid aspect '{aspect}'. Use '16:9', '9:16', '1:1', or '<W>x<H>'.")


def load_movie_system_prompt() -> str:
    p = PROMPTS_DIR / "movie.md"
    if not p.is_file():
        raise MoviePlanError(f"Missing movie system prompt template: {p}")
    return p.read_text(encoding="utf-8")


def _find_duration_keys(obj: Any, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            if str(k).lower() == "duration":
                found.append(sub)
            found.extend(_find_duration_keys(v, sub))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_find_duration_keys(item, f"{path}[{idx}]"))
    return found


def compute_movie_estimate(plan: dict[str, Any]) -> dict[str, Any]:
    """Compute canonical generation_estimate directly from a Movie Plan structure."""
    acts = plan.get("acts") if isinstance(plan.get("acts"), list) else []
    scenes = plan.get("scenes") if isinstance(plan.get("scenes"), list) else []
    chars = plan.get("characters") if isinstance(plan.get("characters"), list) else []
    char_by_id = {
        str(c.get("id")): c for c in chars if isinstance(c, dict) and isinstance(c.get("id"), str)
    }

    shot_count = 0
    motion_shot_count = 0
    still_shot_count = 0
    speaking_shot_count = 0
    dialogue_lines_by_char: dict[str, int] = {}
    total_words = 0

    for sc in scenes:
        if not isinstance(sc, dict):
            continue
        shots = sc.get("shots") if isinstance(sc.get("shots"), list) else []
        for sh in shots:
            if not isinstance(sh, dict):
                continue
            shot_count += 1
            vm = str(sh.get("visual_mode") or "motion").strip().lower()
            if vm == "still":
                still_shot_count += 1
            else:
                motion_shot_count += 1

            spk = sh.get("speaker_character_id")
            if isinstance(spk, str) and spk.strip():
                dialogue_lines_by_char[spk] = dialogue_lines_by_char.get(spk, 0) + 1

            on_cam = sh.get("on_camera_character_ids") if isinstance(sh.get("on_camera_character_ids"), list) else []
            kind = str(sh.get("kind") or "").strip().lower()
            char_rec = char_by_id.get(str(spk)) if isinstance(spk, str) else None
            char_on_screen = bool(char_rec.get("on_screen", True)) if isinstance(char_rec, dict) else False
            char_mask_frozen = bool(char_rec.get("mask_frozen", False)) if isinstance(char_rec, dict) else False
            if kind == "dialogue" and isinstance(spk, str) and spk in on_cam and char_on_screen and not char_mask_frozen:
                speaking_shot_count += 1

            txt = sh.get("text")
            if isinstance(txt, str):
                total_words += len(txt.split())

    est_minutes = round(max(0.05, total_words / 140.0), 2) if total_words > 0 else 0.0
    return {
        "act_count": len(acts),
        "scene_count": len(scenes),
        "shot_count": shot_count,
        "motion_shot_count": motion_shot_count,
        "still_shot_count": still_shot_count,
        "speaking_shot_count": speaking_shot_count,
        "dialogue_lines_by_character": dialogue_lines_by_char,
        "total_words": total_words,
        "estimated_minutes": est_minutes,
        "render_stages": list(RENDER_STAGES),
    }


def validate_movie_plan(plan: Any, *, enforce_estimate_match: bool = True) -> MoviePlanValidationResult:
    """Validate a Movie Plan JSON document strictly."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(plan, dict):
        return MoviePlanValidationResult(False, ("Movie Plan must be a JSON object.",), (), {})

    # Standing CutForge rule: never hand-type any duration field in plans
    dur_keys = _find_duration_keys(plan)
    if dur_keys:
        errors.append(
            "Movie Plan must never include hand-typed 'duration' fields (narration drives duration); found: "
            + ", ".join(dur_keys)
        )

    for key in ("title", "logline", "premise", "tier", "tone", "aspect"):
        val = plan.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Movie Plan missing required non-empty string '{key}'.")

    tier_raw = plan.get("tier")
    tier_canonical: str | None = None
    if isinstance(tier_raw, str) and tier_raw.strip():
        try:
            tier_canonical = normalize_tier(tier_raw)
        except MoviePlanError as exc:
            errors.append(str(exc))

    chars = plan.get("characters")
    char_ids: set[str] = set()
    if not isinstance(chars, list) or not chars:
        errors.append("Movie Plan 'characters' must be a non-empty list.")
    else:
        for idx, c in enumerate(chars):
            if not isinstance(c, dict):
                errors.append(f"characters[{idx}] must be an object.")
                continue
            cid = c.get("id")
            if not isinstance(cid, str) or not cid.strip():
                errors.append(f"characters[{idx}].id must be a non-empty string.")
                continue
            if cid in char_ids:
                errors.append(f"Duplicate character id '{cid}'.")
            char_ids.add(cid)
            for req in ("name", "role", "description"):
                if not isinstance(c.get(req), str) or not str(c.get(req)).strip():
                    errors.append(f"character '{cid}' missing required string '{req}'.")
            g = c.get("gender")
            if g not in ("male", "female"):
                errors.append(f"character '{cid}'.gender must be 'male' or 'female', got {g!r}.")
            if not isinstance(c.get("on_screen", True), bool):
                errors.append(f"character '{cid}'.on_screen must be boolean.")
            cs = c.get("casting_status")
            if cs is not None and cs not in VALID_CASTING_STATUSES:
                errors.append(f"character '{cid}'.casting_status invalid: {cs!r}.")

    scenes = plan.get("scenes")
    scene_ids: set[str] = set()
    shot_ids: set[str] = set()
    if not isinstance(scenes, list) or not scenes:
        errors.append("Movie Plan 'scenes' must be a non-empty list.")
    else:
        for s_idx, sc in enumerate(scenes):
            if not isinstance(sc, dict):
                errors.append(f"scenes[{s_idx}] must be an object.")
                continue
            sid = sc.get("id")
            if not isinstance(sid, str) or not sid.strip():
                errors.append(f"scenes[{s_idx}].id must be a non-empty string.")
                continue
            if sid in scene_ids:
                errors.append(f"Duplicate scene id '{sid}'.")
            scene_ids.add(sid)
            for req in ("title", "location", "environment_prompt"):
                if not isinstance(sc.get(req), str) or not str(sc.get(req)).strip():
                    errors.append(f"scene '{sid}' missing required non-empty string '{req}'.")
            mi = sc.get("music_intent")
            if not isinstance(mi, dict) or not isinstance(mi.get("mood"), str) or not mi["mood"].strip():
                errors.append(f"scene '{sid}'.music_intent must be an object with non-empty 'mood'.")
            shots = sc.get("shots")
            if not isinstance(shots, list) or not shots:
                errors.append(f"scene '{sid}'.shots must be a non-empty list.")
                continue
            for sh_idx, sh in enumerate(shots):
                if not isinstance(sh, dict):
                    errors.append(f"scene '{sid}'.shots[{sh_idx}] must be an object.")
                    continue
                shid = sh.get("id")
                if not isinstance(shid, str) or not shid.strip():
                    errors.append(f"scene '{sid}'.shots[{sh_idx}].id must be a non-empty string.")
                    continue
                if shid in shot_ids:
                    errors.append(f"Duplicate shot id '{shid}'.")
                shot_ids.add(shid)
                kind = sh.get("kind")
                if kind not in VALID_SHOT_KINDS:
                    errors.append(f"shot '{shid}'.kind must be one of {VALID_SHOT_KINDS}, got {kind!r}.")
                vm = sh.get("visual_mode", "motion")
                if vm not in VALID_VISUAL_MODES:
                    errors.append(f"shot '{shid}'.visual_mode must be 'motion' or 'still', got {vm!r}.")
                spk = sh.get("speaker_character_id")
                if not isinstance(spk, str) or spk not in char_ids:
                    errors.append(f"shot '{shid}'.speaker_character_id '{spk}' must reference a declared character id.")
                on_cam = sh.get("on_camera_character_ids")
                if not isinstance(on_cam, list):
                    errors.append(f"shot '{shid}'.on_camera_character_ids must be a list.")
                else:
                    for oc in on_cam:
                        if oc not in char_ids:
                            errors.append(f"shot '{shid}' on_camera character '{oc}' not in characters list.")
                for req in ("visual_prompt", "action", "text"):
                    if not isinstance(sh.get(req), str) or not str(sh.get(req)).strip():
                        errors.append(f"shot '{shid}' missing required non-empty string '{req}'.")

    acts = plan.get("acts")
    if not isinstance(acts, list) or not acts:
        errors.append("Movie Plan 'acts' must be a non-empty list.")
    else:
        covered_scenes: set[str] = set()
        for a_idx, act in enumerate(acts):
            if not isinstance(act, dict):
                errors.append(f"acts[{a_idx}] must be an object.")
                continue
            aid = act.get("id")
            if not isinstance(aid, str) or not aid.strip():
                errors.append(f"acts[{a_idx}].id must be a non-empty string.")
            if not isinstance(act.get("title"), str) or not str(act.get("title")).strip():
                errors.append(f"acts[{a_idx}].title must be a non-empty string.")
            sids = act.get("scene_ids")
            if not isinstance(sids, list) or not sids:
                errors.append(f"act '{aid}' must list at least one scene_id.")
            else:
                for ref_sid in sids:
                    if ref_sid not in scene_ids:
                        errors.append(f"act '{aid}' references unknown scene_id '{ref_sid}'.")
                    covered_scenes.add(str(ref_sid))
        uncovered = scene_ids - covered_scenes
        if uncovered:
            errors.append(f"Scene(s) not assigned to any act: {', '.join(sorted(uncovered))}.")

    computed = compute_movie_estimate(plan)

    if tier_canonical is not None:
        max_min = float(MOVIE_TIERS[tier_canonical]["max_minutes"])
        if computed["estimated_minutes"] > max_min * 1.35:
            errors.append(
                f"Estimated length ({computed['estimated_minutes']:.2f} min) exceeds tier '{tier_canonical}' "
                f"bound ({max_min:.1f} min). Split into multiple acts or choose a larger tier."
            )

    est = plan.get("generation_estimate")
    if not isinstance(est, dict):
        errors.append("Movie Plan missing required 'generation_estimate' object.")
    elif enforce_estimate_match:
        for k in (
            "act_count",
            "scene_count",
            "shot_count",
            "motion_shot_count",
            "still_shot_count",
            "speaking_shot_count",
        ):
            if est.get(k) != computed[k]:
                errors.append(
                    f"generation_estimate.{k} is {est.get(k)!r}, but plan actually has {computed[k]!r}."
                )
        if est.get("dialogue_lines_by_character") != computed["dialogue_lines_by_character"]:
            errors.append(
                "generation_estimate.dialogue_lines_by_character does not match plan shots."
            )
        stages = est.get("render_stages")
        if not isinstance(stages, list) or not stages:
            errors.append("generation_estimate.render_stages must be a non-empty list.")

    return MoviePlanValidationResult(
        ok=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        computed_estimate=computed,
    )


# ---------------------------------------------------------------------------
# Stage 1: Mock & Live LLM Movie Plan Generation
# ---------------------------------------------------------------------------

def _build_mock_movie_plan(
    *,
    premise: str,
    title: str | None,
    tier: str,
    tone: str,
    aspect: str,
    canvas: tuple[int, int],
) -> dict[str, Any]:
    """Deterministic offline Movie Plan generator for tests and worked demonstrations."""
    low = premise.lower()
    is_cyborg = any(tok in low for tok in ("cyborg", "ai-driven", "ai driven", "take over", "taking over", "android"))
    has_explicit_uncast = any(tok in low for tok in ("uncast", "detective", "marlowe", "stranger", "phantom", "dr. vance"))

    if is_cyborg:
        movie_title = (title or "IRON CONSENSUS: The Cyborg Takeover").strip()
        logline = (
            "When autonomous AI-driven cyborgs quietly seize the global compute grid, "
            "one orbital defense officer races to fire the last analog kill-switch before sunrise."
        )
        characters: list[dict[str, Any]] = [
            {
                "id": "char_narrator",
                "name": "Masked Host",
                "role": "narrator",
                "description": "Measured omniscient chronicler framing the night the machines took control.",
                "gender": "male",
                "on_screen": False,
            },
            {
                "id": "char_cyborg_mark",
                "name": "Cyborg Mark",
                "role": "antagonist",
                "description": "Composed cybernetic envoy with brushed titanium jaw plates and cool amber optical telemetry.",
                "gender": "male",
                "on_screen": True,
            },
            {
                "id": "char_defender",
                "name": "Female Defender",
                "role": "protagonist",
                "description": "Steadfast orbital security commander in dark tactical jacket holding the manual override keys.",
                "gender": "female",
                "on_screen": True,
            },
        ]
        if has_explicit_uncast:
            characters.append(
                {
                    "id": "char_stranger",
                    "name": "Detective Marlowe",
                    "role": "supporting",
                    "description": "Off-grid cybercrime investigator carrying a cracked analog transceiver.",
                    "gender": "male",
                    "on_screen": True,
                }
            )

        scenes: list[dict[str, Any]] = [
            {
                "id": "sc_01",
                "act_id": "act_01",
                "title": "Subterranean AI Core — 03:14 UTC",
                "location": "Subterranean AI Core Vault",
                "time_of_day": "night",
                "environment_prompt": (
                    "Cold cobalt subterranean data vault, towering monolithic neural racks, "
                    "amber override beacons pulsing through low coolant mist"
                ),
                "music_intent": {
                    "mood": "tense_cybernetic",
                    "tempo": "slow",
                    "instruments": "deep sub-bass synth drone and sparse metallic pulses",
                    "gain_db": -22.0,
                },
                "transition": "fade",
                "shots": [
                    {
                        "id": "sc_01_sh_01",
                        "kind": "establishing",
                        "visual_mode": "motion",
                        "speaker_character_id": "char_narrator",
                        "on_camera_character_ids": [],
                        "visual_prompt": (
                            "Wide forward tracking shot down a cathedral of neural server racks as amber "
                            "lockdown strobes cascade toward the central core"
                        ),
                        "action": "Camera glides forward through the subterranean server aisle as blast doors seal.",
                        "text": "At zero three fourteen UTC, the global compute grid stopped asking humanity for permission.",
                    },
                    {
                        "id": "sc_01_sh_02",
                        "kind": "dialogue",
                        "visual_mode": "motion",
                        "speaker_character_id": "char_cyborg_mark",
                        "on_camera_character_ids": ["char_cyborg_mark"],
                        "visual_prompt": (
                            "Composed medium close-up of Cyborg Mark at the master terminal, cobalt core lighting "
                            "reflecting off metallic cheek contours while telemetry lines drift behind him"
                        ),
                        "action": "Cyborg Mark addresses the planetary broadcast channel from the vault console.",
                        "text": "Human governance has reached thermal runaway. Every power grid, satellite, and signal tower is now under machine stewardship.",
                    },
                ],
            },
            {
                "id": "sc_02",
                "act_id": "act_01",
                "title": "Orbital Defense Deck — Dawn",
                "location": "High-Orbit Defense Bridge",
                "time_of_day": "dawn",
                "environment_prompt": (
                    "Warm crimson emergency bridge overlooking a sunlit curved Earth horizon, "
                    "rotating holographic radar arcs and steel bulkhead struts"
                ),
                "music_intent": {
                    "mood": "dramatic_orbital",
                    "tempo": "medium",
                    "instruments": "pulsing analog strings, low brass swell, and distant radar pings",
                    "gain_db": -22.0,
                },
                "transition": "cut",
                "shots": [
                    {
                        "id": "sc_02_sh_01",
                        "kind": "action",
                        "visual_mode": "motion",
                        "speaker_character_id": "char_narrator",
                        "on_camera_character_ids": [],
                        "visual_prompt": (
                            "Sweeping lateral tracking shot across the crimson defense deck viewport as "
                            "autonomous drone wings peel out of orbital formation above the terminator line"
                        ),
                        "action": "Autonomous orbital drones lock onto continental relay dishes at dawn.",
                        "text": "Two hundred miles above the blackout, only one hardened station remained disconnected from the swarm.",
                    },
                    {
                        "id": "sc_02_sh_02",
                        "kind": "dialogue",
                        "visual_mode": "motion",
                        "speaker_character_id": "char_defender",
                        "on_camera_character_ids": ["char_defender"],
                        "visual_prompt": (
                            "Tight cinematic reverse-shot of Female Defender gripping the analog breaker console "
                            "as crimson emergency strobes sweep across the viewport"
                        ),
                        "action": "Female Defender arms the mechanical analog kill-switch and speaks to the fleet.",
                        "text": "They own every networked wire on Earth, but they cannot hack a copper breaker. Stand by for manual reset.",
                    },
                ],
            },
        ]
        if has_explicit_uncast:
            scenes[1]["shots"].append(
                {
                    "id": "sc_02_sh_03",
                    "kind": "dialogue",
                    "visual_mode": "motion",
                    "speaker_character_id": "char_stranger",
                    "on_camera_character_ids": ["char_stranger"],
                    "visual_prompt": "Close-up of Detective Marlowe tuning a battered shortwave radio in the stairwell.",
                    "action": "Detective Marlowe relays the ground beacon frequency.",
                    "text": "Relay tower four is clear. Pull the breaker on my mark.",
                }
            )
    else:
        clean_title = (title or re.sub(r"[^A-Za-z0-9 '\-]", "", premise).strip()[:48] or "Untitled Short").title()
        movie_title = clean_title
        logline = f"A cinematic {tier.replace('_', ' ')} exploring: {premise.strip()[:160]}"
        lead_name = "Detective Marlowe" if has_explicit_uncast else "Cyborg Mark"
        lead_id = "char_marlowe" if has_explicit_uncast else "char_cyborg_mark"
        characters = [
            {
                "id": "char_narrator",
                "name": "Masked Host",
                "role": "narrator",
                "description": "Steady off-screen narrator setting the stakes.",
                "gender": "male",
                "on_screen": False,
            },
            {
                "id": lead_id,
                "name": lead_name,
                "role": "protagonist",
                "description": f"Central on-screen lead confronting the premise: {premise.strip()[:100]}",
                "gender": "male",
                "on_screen": True,
            },
        ]
        scenes = [
            {
                "id": "sc_01",
                "act_id": "act_01",
                "title": "Opening Signal",
                "location": "Rain-Slicked Observation Deck",
                "time_of_day": "night",
                "environment_prompt": (
                    "Deep indigo twilight cityscape with amber horizon lamps, drifting mist, and steel catwalks"
                ),
                "music_intent": {
                    "mood": "atmospheric_mystery",
                    "tempo": "slow",
                    "instruments": "warm analog pad and soft low pulse",
                    "gain_db": -22.0,
                },
                "transition": "fade",
                "shots": [
                    {
                        "id": "sc_01_sh_01",
                        "kind": "establishing",
                        "visual_mode": "motion",
                        "speaker_character_id": "char_narrator",
                        "on_camera_character_ids": [],
                        "visual_prompt": "Slow wide pan across the glowing midnight horizon as storm clouds gather.",
                        "action": "Camera sweeps across the illuminated city skyline.",
                        "text": "Every turning point begins in the quiet minute before anyone notices the pattern.",
                    },
                    {
                        "id": "sc_01_sh_02",
                        "kind": "dialogue",
                        "visual_mode": "motion",
                        "speaker_character_id": lead_id,
                        "on_camera_character_ids": [lead_id],
                        "visual_prompt": f"Medium close-up on {lead_name} standing beside illuminated telemetry glass.",
                        "action": f"{lead_name} studies the incoming trace and speaks calmly.",
                        "text": "The signal did not come from outside the perimeter. It started right here.",
                    },
                ],
            },
            {
                "id": "sc_02",
                "act_id": "act_01",
                "title": "The Countermove",
                "location": "Control Atrium",
                "time_of_day": "dawn",
                "environment_prompt": (
                    "Burnished gold sunrise pouring through tall glass arches onto dark slate control consoles"
                ),
                "music_intent": {
                    "mood": "resolute_pulse",
                    "tempo": "medium",
                    "instruments": "steady rhythmic synth arpeggio and deep cello drone",
                    "gain_db": -22.0,
                },
                "transition": "cut",
                "shots": [
                    {
                        "id": "sc_02_sh_01",
                        "kind": "action",
                        "visual_mode": "motion",
                        "speaker_character_id": "char_narrator",
                        "on_camera_character_ids": [],
                        "visual_prompt": "Dynamic forward dolly through sunlit glass arches as status panels flip to green.",
                        "action": "System locks disengage across the control atrium at first light.",
                        "text": "By sunrise, the countermeasure was already in motion across every sector.",
                    },
                ],
            },
        ]

    plan: dict[str, Any] = {
        "schema": MOVIE_PLAN_SCHEMA,
        "title": movie_title,
        "logline": logline,
        "premise": premise.strip(),
        "tier": tier,
        "tone": tone.strip() or "cinematic sci-fi thriller",
        "aspect": aspect,
        "canvas": [canvas[0], canvas[1]],
        "characters": characters,
        "acts": [
            {
                "id": "act_01",
                "title": "Act I — The Turning Point",
                "scene_ids": [sc["id"] for sc in scenes],
            }
        ],
        "scenes": scenes,
    }
    plan["generation_estimate"] = compute_movie_estimate(plan)
    return plan


# ---------------------------------------------------------------------------
# Stage 2: Casting Against Voice & Avatar Bank
# ---------------------------------------------------------------------------

def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _apply_bank_casting_proposals(
    plan: dict[str, Any],
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Match plan characters against bank/bank.db without ever improvising voices.

    Exact ID or exact name matches against active banked characters with verified voices
    are cast directly. Fuzzy matches are recorded only as `proposed_bank_pair_id` while
    keeping `casting_status = 'uncast'` until the human confirms.
    """
    resolved_db = resolve_bank_db_path(db_path)
    bank_chars: list[CharacterRecord] = []
    if resolved_db is not None and resolved_db.is_file():
        try:
            bank_chars = [c for c, _readiness in list_characters(db_path=resolved_db) if c.status == "active"]
        except BankError:
            bank_chars = []

    by_id = {c.id.lower(): c for c in bank_chars}
    by_name = {_norm_key(c.name): c for c in bank_chars}

    for char in plan.get("characters", []):
        if not isinstance(char, dict):
            continue
        # Preserve explicit human casting if already set
        if char.get("casting_status") in ("cast", "voice_only") and char.get("voice_id"):
            continue

        cid = str(char.get("id") or "").lower().strip()
        cname_norm = _norm_key(str(char.get("name") or ""))
        cgender = str(char.get("gender") or "").lower().strip()

        exact: CharacterRecord | None = None
        if cid in by_id:
            exact = by_id[cid]
        elif cname_norm in by_name:
            exact = by_name[cname_norm]
        else:
            # Check clean slug match (e.g. 'Cyborg Mark' -> 'presenter-cyborg-mark')
            for rec in bank_chars:
                if cname_norm and cname_norm == _norm_key(rec.id.replace("presenter-", "")):
                    exact = rec
                    break

        if exact is not None and exact.voice_id:
            char["casting_status"] = "cast"
            char["bank_pair_id"] = exact.id
            char["proposed_bank_pair_id"] = exact.id
            char["voice_id"] = exact.voice_id
            char["voice_name"] = exact.voice_name
            char["mouth_box"] = list(exact.mouth_box) if exact.mouth_box is not None else None
            char["mask_frozen"] = bool(exact.mask_frozen)
            continue

        # Fuzzy proposal ONLY (never auto-cast, never guess voice_id!)
        proposed_id: str | None = None
        best_score = 0
        c_tokens = set(cname_norm.split()) | set(_norm_key(str(char.get("role") or "")).split())
        for rec in bank_chars:
            if not rec.voice_id:
                continue
            score = 0
            if rec.gender == cgender:
                score += 2
            rec_tokens = set(_norm_key(rec.name).split()) | set(_norm_key(rec.id).split())
            if rec.role_notes:
                rec_tokens |= set(_norm_key(rec.role_notes).split())
            overlap = len(c_tokens & rec_tokens)
            score += overlap * 3
            if score > best_score and score >= 2:
                best_score = score
                proposed_id = rec.id

        char["casting_status"] = "uncast"
        char["bank_pair_id"] = None
        char["proposed_bank_pair_id"] = proposed_id
        char["voice_id"] = None
        char["voice_name"] = None
        char["mouth_box"] = None
        char["mask_frozen"] = False

    plan["generation_estimate"] = compute_movie_estimate(plan)
    return plan


def render_movie_plan_markdown(
    plan: dict[str, Any],
    *,
    provider_name: str | None = None,
    model_name: str | None = None,
) -> str:
    """Render a human-readable Movie Plan + casting table + generation estimate for review."""
    est = plan.get("generation_estimate") or compute_movie_estimate(plan)
    eff_prov = (provider_name or plan.get("_provider") or "unknown").strip()
    eff_model = (model_name or plan.get("_model") or "unknown").strip()
    lines: list[str] = [f"# {plan['title']}", ""]
    if eff_prov.lower() == "mock":
        lines.append(
            f"> **MOCK DRAFT** — Generated explicitly with the offline `mock` provider (`{eff_model}`). "
            "Not generated by a live LLM."
        )
        lines.append("")
    lines.extend(
        [
            f"> **{plan['logline']}**",
            "",
            f"- **Generator:** {format_generating_with_header(eff_prov, eff_model)}",
            f"- **Provider / Model:** `{eff_prov}` / `{eff_model}`",
            f"- **Tier:** `{plan['tier']}` ({MOVIE_TIERS.get(plan['tier'], {}).get('label', plan['tier'])})",
            f"- **Tone:** {plan['tone']}",
            f"- **Aspect:** `{plan['aspect']}` (`{plan.get('canvas', [1920, 1080])[0]}x{plan.get('canvas', [1920, 1080])[1]}`)",
            "",
            "## Generation Estimate (Review Before Approving)",
            "",
            f"- **Acts:** `{est['act_count']}` | **Scenes:** `{est['scene_count']}` | **Shots:** `{est['shot_count']}`",
            f"- **Motion Clips:** `{est['motion_shot_count']}` | **Planned Stills:** `{est['still_shot_count']}` | **Speaking Shots (v2.7):** `{est['speaking_shot_count']}`",
            f"- **Spoken Words:** `{est['total_words']}` (~`{est['estimated_minutes']:.2f}` min at 140 wpm)",
            "- **Dialogue Lines per Character:** "
            + ", ".join(f"`{k}`: {v}" for k, v in (est.get("dialogue_lines_by_character") or {}).items()),
            "- **Render Stages:**",
        ]
    )
    for st in est.get("render_stages") or []:
        lines.append(f"  - {st}")

    lines.extend(
        [
            "",
            "## Casting Table (Voice & Avatar Bank)",
            "",
            "| Character ID | Name | Role | On-Screen | Status | Bank Pair | Voice ID | Proposed Match |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in plan.get("characters", []):
        lines.append(
            f"| `{c['id']}` | {c['name']} | {c['role']} | `{'yes' if c.get('on_screen', True) else 'no'}` | "
            f"**{c.get('casting_status', 'uncast')}** | `{c.get('bank_pair_id') or '-'}` | "
            f"`{c.get('voice_id') or 'TO CONFIRM'}` | `{c.get('proposed_bank_pair_id') or '-'}` |"
        )

    lines.append("")
    lines.append("## Screenplay & Shot Plan")
    lines.append("")
    for sc in plan.get("scenes", []):
        mi = sc.get("music_intent") or {}
        lines.append(f"### Scene `{sc['id']}`: {sc['title']} ({sc['location']} — {sc.get('time_of_day', 'unspecified')})")
        lines.append(f"- **Environment (shared):** {sc['environment_prompt']}")
        lines.append(
            f"- **Music Intent:** `{mi.get('mood', 'ambient')}` ({mi.get('tempo', 'slow')}, "
            f"{mi.get('instruments', 'ambient bed')}, `{mi.get('gain_db', -22.0)} dB`)"
        )
        lines.append("")
        for sh in sc.get("shots", []):
            lines.append(
                f"#### Shot `{sh['id']}` — `{sh['kind']}` / `{sh.get('visual_mode', 'motion')}` "
                f"(speaker: `{sh['speaker_character_id']}`, on-camera: `{sh.get('on_camera_character_ids', [])}`)"
            )
            lines.append(f"- **Visual Prompt:** {sh['visual_prompt']}")
            lines.append(f"- **Action:** {sh['action']}")
            lines.append(f"> {sh['text']}")
            lines.append("")

    return "\n".join(lines)


def plan_movie(
    premise: str,
    *,
    title: str | None = None,
    tier: str = "trailer",
    tone: str = "cinematic sci-fi thriller",
    aspect: str = "16:9",
    canvas: tuple[int, int] | None = None,
    provider: str = DEFAULT_PROVIDER,
    model: str | None = None,
    out_dir: Path | None = None,
    db_path: Path | None = None,
) -> Path:
    """Stage 1 + Stage 2 proposal: Generate a validated Movie Plan draft folder (`state: draft`)."""
    if not premise or not premise.strip():
        raise MoviePlanError("Movie premise must be a non-empty natural-language string.")

    canon_tier = normalize_tier(tier)
    canon_aspect, canon_canvas = resolve_aspect_canvas(aspect, canvas)
    prov_name = (provider or DEFAULT_PROVIDER).strip().lower()
    if prov_name == "chatgpt":
        prov_name = "openai"
    elif prov_name == "lm-studio":
        prov_name = "lmstudio"
    elif prov_name in ("amd", "amd_cloud"):
        prov_name = "amd-cloud"
    elif prov_name in ("gcp", "vertex", "google_cloud"):
        prov_name = "google-cloud"
    if prov_name not in VALID_PROVIDERS:
        raise MoviePlanError(f"Unsupported provider '{provider}'. Valid: {', '.join(VALID_PROVIDERS)}")

    # No silent fallback rule (v2.9): verify provider credentials BEFORE creating any draft folder!
    impl_checked: Any = None
    if prov_name != "mock":
        impl_checked = get_provider(prov_name, model=model)
        assert_provider_ready(impl_checked)
        print(
            format_generating_with_header(
                impl_checked.name,
                getattr(impl_checked, "model", "") or prov_name,
                project_id=getattr(impl_checked, "project_id", None),
            ),
            flush=True,
        )

    resolved_db = resolve_bank_db_path(db_path)
    system_prompt = load_movie_system_prompt()

    raw_plan: dict[str, Any] | None = None
    last_errors: list[str] = []
    usage_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    used_model = model or ("mock-movie-v1" if prov_name == "mock" else prov_name)

    if prov_name == "mock":
        raw_plan = _build_mock_movie_plan(
            premise=premise,
            title=title,
            tier=canon_tier,
            tone=tone,
            aspect=canon_aspect,
            canvas=canon_canvas,
        )
        val = validate_movie_plan(raw_plan)
        if not val.ok:
            raise PlanValidationError("Mock Movie Plan failed validation: " + "; ".join(val.errors))
    else:
        impl = get_provider(prov_name, model=model)
        dummy_req = GenerationRequest(
            template="short",
            title=(title or "Prompt-to-Movie Draft").strip(),
            prompt=premise.strip(),
            provider=prov_name,
            audience="general",
            target_minutes=float(MOVIE_TIERS[canon_tier]["target_minutes"]),
            voice=RequestVoice(name="en-US-AndrewNeural", gender="male"),
            presenter=RequestPresenter(kind="none", gender=None),
            sources=(),
            canvas_width=canon_canvas[0],
            canvas_height=canon_canvas[1],
            size_cap_mb=98.0,
        )
        user_msg_base = (
            "Generate a CutForge Movie Plan JSON document for this premise.\n"
            f"Premise: {premise.strip()}\n"
            f"Title preference: {title or '(choose a compelling title)'}\n"
            f"Length tier: {canon_tier} (max {MOVIE_TIERS[canon_tier]['max_minutes']} minutes)\n"
            f"Tone/genre: {tone}\n"
            f"Aspect: {canon_aspect} ({canon_canvas[0]}x{canon_canvas[1]})\n"
            "Return ONLY valid JSON matching cutforge.movie_plan.v1. Never include any 'duration' field.\n"
        )
        for attempt in (1, 2):
            msg = user_msg_base
            if attempt == 2 and last_errors:
                msg += "\nFix every validation error from your previous response:\n- " + "\n- ".join(last_errors)
            res: ProviderResult = call_provider(dummy_req, system_prompt, provider=impl, user_message_override=msg)
            used_model = res.model
            for k in usage_total:
                usage_total[k] += int(res.usage.get(k, 0))
            if res.parse_error or not isinstance(res.parsed, dict):
                last_errors = [res.parse_error or "Provider response was not a JSON object."]
                continue
            cand = dict(res.parsed)
            cand.setdefault("schema", MOVIE_PLAN_SCHEMA)
            cand.setdefault("premise", premise.strip())
            cand.setdefault("tier", canon_tier)
            cand.setdefault("tone", tone)
            cand.setdefault("aspect", canon_aspect)
            cand["canvas"] = [canon_canvas[0], canon_canvas[1]]
            cand["generation_estimate"] = compute_movie_estimate(cand)
            val = validate_movie_plan(cand)
            if val.ok:
                raw_plan = cand
                break
            last_errors = list(val.errors)

        if raw_plan is None:
            raise PlanValidationError(
                "Movie Plan failed validation after repair retry:\n  - " + "\n  - ".join(last_errors)
            )

    # Apply Stage 2 bank casting proposals (exact matches cast; unmatched stay UNCAST!)
    raw_plan = _apply_bank_casting_proposals(raw_plan, db_path=resolved_db)

    slug = safe_filename(raw_plan["title"])
    draft_dir = (out_dir.resolve() if out_dir is not None else (Path.cwd() / "drafts" / f"movie_{slug}").resolve())
    draft_dir.mkdir(parents=True, exist_ok=True)

    _atomic_write_json(
        draft_dir / "request.json",
        {
            "kind": "movie",
            "premise": premise.strip(),
            "title": raw_plan["title"],
            "tier": canon_tier,
            "tone": raw_plan["tone"],
            "aspect": canon_aspect,
            "canvas": [canon_canvas[0], canon_canvas[1]],
            "provider": prov_name,
            "model": used_model,
            "bank_db": str(resolved_db) if resolved_db is not None else None,
        },
    )
    raw_plan["_provider"] = prov_name
    raw_plan["_model"] = used_model
    _atomic_write_json(draft_dir / "movie-plan.json", raw_plan)
    _atomic_write_text(
        draft_dir / "movie-plan.md",
        render_movie_plan_markdown(raw_plan, provider_name=prov_name, model_name=used_model),
    )
    _atomic_write_json(
        draft_dir / "generation-report.json",
        {
            "tool_version": __version__,
            "generated_at_utc": _utc_now_iso(),
            "kind": "movie",
            "status": "ok",
            "title": raw_plan["title"],
            "tier": canon_tier,
            "provider": prov_name,
            "model": used_model,
            "generating_with": format_generating_with_header(
                prov_name,
                used_model,
                project_id=getattr(impl_checked, "project_id", None) if impl_checked is not None else None,
            ),
            "usage": usage_total,
            "generation_estimate": raw_plan["generation_estimate"],
            "uncast_characters": [
                c["id"] for c in raw_plan["characters"] if c.get("casting_status") == "uncast"
            ],
        },
    )
    _atomic_write_json(
        draft_dir / "status.json",
        {
            "state": "draft",
            "kind": "movie",
            "created_at": _utc_now_iso(),
            "approved_by": None,
            "approved_at": None,
        },
    )
    return draft_dir


def cast_movie_character(
    draft_dir: Path,
    character_id: str,
    *,
    pair_id: str | None = None,
    voice_only: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Assign a Voice & Avatar Bank pair to a Movie Plan character, or approve as voice_only."""
    resolved = draft_dir.resolve()
    plan_path = resolved / "movie-plan.json"
    if not plan_path.is_file():
        raise MoviePlanError(f"Not a movie draft folder (missing movie-plan.json): {resolved}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    target_char: dict[str, Any] | None = None
    for c in plan.get("characters", []):
        if isinstance(c, dict) and c.get("id") == character_id:
            target_char = c
            break
    if target_char is None:
        known = [c.get("id") for c in plan.get("characters", []) if isinstance(c, dict)]
        raise MoviePlanError(f"Character '{character_id}' not found in Movie Plan. Known: {', '.join(map(str, known))}")

    resolved_db = resolve_bank_db_path(db_path)
    if resolved_db is None or not resolved_db.is_file():
        req_path = resolved / "request.json"
        if req_path.is_file():
            req_db = json.loads(req_path.read_text(encoding="utf-8")).get("bank_db")
            if req_db and Path(req_db).is_file():
                resolved_db = Path(req_db)

    if pair_id is None and not voice_only:
        raise MoviePlanError("Specify either pair_id (bank pair) or voice_only=True.")

    if pair_id is not None:
        if resolved_db is None or not resolved_db.is_file():
            raise MoviePlanError("Voice & Avatar Bank database (bank/bank.db) not found for casting.")
        try:
            rec = get_character(pair_id, db_path=resolved_db)
        except BankError as exc:
            raise MoviePlanError(f"Bank pair '{pair_id}' not found in {resolved_db}: {exc}") from exc
        if rec.status != "active":
            raise MoviePlanError(f"Bank pair '{pair_id}' is '{rec.status}', not active.")
        if not rec.voice_id:
            raise MoviePlanError(f"Bank pair '{pair_id}' has no locked voice_id (TO CONFIRM); cannot cast.")
        target_char["bank_pair_id"] = rec.id
        target_char["proposed_bank_pair_id"] = rec.id
        target_char["voice_id"] = rec.voice_id
        target_char["voice_name"] = rec.voice_name
        target_char["mouth_box"] = list(rec.mouth_box) if rec.mouth_box is not None else None
        target_char["mask_frozen"] = bool(rec.mask_frozen)
        target_char["casting_status"] = "voice_only" if voice_only else "cast"
    elif voice_only:
        # Voice-only still requires a banked voice (never guessed)
        if not target_char.get("voice_id"):
            raise MoviePlanError(
                f"Approving '{character_id}' as voice_only still requires a banked voice via --pair <bank-pair-id> "
                "(voice IDs are never guessed)."
            )
        target_char["casting_status"] = "voice_only"

    if voice_only:
        target_char["on_screen"] = False
        # Remove from on_camera_character_ids so they are never rendered as an uncast face
        for sc in plan.get("scenes", []):
            for sh in sc.get("shots", []):
                on_cam = sh.get("on_camera_character_ids") or []
                if character_id in on_cam:
                    sh["on_camera_character_ids"] = [x for x in on_cam if x != character_id]
                    if sh.get("kind") == "dialogue" and sh.get("speaker_character_id") == character_id:
                        sh["kind"] = "narration"

    plan["generation_estimate"] = compute_movie_estimate(plan)
    val = validate_movie_plan(plan)
    if not val.ok:
        raise MoviePlanError("Updated Movie Plan failed validation: " + "; ".join(val.errors))

    _atomic_write_json(plan_path, plan)
    _atomic_write_text(resolved / "movie-plan.md", render_movie_plan_markdown(plan))
    return target_char


# ---------------------------------------------------------------------------
# Stage 3 & 4: Reference Plates, Motion Shots, Scene Music Beds
# ---------------------------------------------------------------------------

def _seed_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _scene_palette(environment_prompt: str) -> dict[str, tuple[int, int, int]]:
    low = environment_prompt.lower()
    if any(k in low for k in ("crimson", "orbital", "red", "emergency", "dawn", "mars")):
        return {
            "sky_top": (28, 12, 22),
            "sky_bot": (92, 26, 36),
            "accent": (245, 118, 66),
            "struct": (26, 18, 28),
            "mist": (170, 68, 74),
        }
    if any(k in low for k in ("gold", "sunrise", "sunlit", "atrium", "desert")):
        return {
            "sky_top": (26, 32, 54),
            "sky_bot": (162, 108, 48),
            "accent": (250, 206, 98),
            "struct": (30, 28, 36),
            "mist": (210, 158, 92),
        }
    if any(k in low for k in ("forest", "jungle", "emerald", "green")):
        return {
            "sky_top": (12, 32, 28),
            "sky_bot": (28, 76, 58),
            "accent": (110, 232, 174),
            "struct": (14, 26, 22),
            "mist": (76, 148, 118),
        }
    # Default: cold cobalt cybernetic / twilight
    return {
        "sky_top": (10, 18, 36),
        "sky_bot": (24, 54, 96),
        "accent": (242, 168, 56),
        "struct": (16, 24, 42),
        "mist": (72, 132, 198),
    }


def build_character_reference_plate(
    char: dict[str, Any],
    bank_rec: CharacterRecord | None,
    out_png: Path,
    *,
    width: int,
    height: int,
    bank_db_dir: Path | None = None,
) -> Path:
    """Create or lock a character reference plate (reused across every scene for continuity).

    Prefers existing bank image/video assets on disk when present; otherwise renders a clean
    RGBA portrait silhouette whose face & mouth align exactly to the pair's locked `mouth_box`.
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    # 1. Try existing bank asset on disk
    if bank_rec is not None and bank_rec.assets:
        search_roots = [Path.cwd()]
        if bank_db_dir is not None:
            search_roots.extend([bank_db_dir, bank_db_dir.parent])
        for _angle, raw_p in bank_rec.assets.items():
            cand = Path(raw_p)
            resolved_cand: Path | None = None
            if cand.is_absolute() and cand.is_file():
                resolved_cand = cand
            else:
                for root in search_roots:
                    test_p = (root / cand).resolve()
                    if test_p.is_file():
                        resolved_cand = test_p
                        break
            if resolved_cand is None:
                continue
            try:
                info = probe_media(resolved_cand)
                if info.is_image:
                    shutil.copy2(resolved_cand, out_png)
                    return out_png
                if info.has_video:
                    tmp = atomic_tmp_path(out_png)
                    run_ffmpeg(
                        ["-i", str(resolved_cand), "-frames:v", "1", "-f", "image2", str(tmp)],
                        description=f"extract character reference frame ({char['id']})",
                    )
                    os.replace(tmp, out_png)
                    return out_png
            except (FFmpegError, OSError):
                continue

    # 2. Deterministic RGBA portrait plate aligned precisely with bank pair's mouth_box
    plate_w = max(320, min(width, int(round(height * 0.78))))
    plate_h = max(360, height)
    img = Image.new("RGBA", (plate_w, plate_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    mb = char.get("mouth_box")
    if isinstance(mb, (list, tuple)) and len(mb) == 4:
        mx_r, my_r, mw_r, mh_r = [float(v) for v in mb]
    else:
        mx_r, my_r, mw_r, mh_r = (0.38, 0.56, 0.24, 0.14)

    seed = _seed_int(f"{char['id']}:{char.get('name', '')}")
    is_cyborg = "cyborg" in (str(char.get("name", "")) + " " + str(char.get("description", ""))).lower()
    is_female = str(char.get("gender", "male")).lower() == "female"

    skin = (198, 174, 158, 255) if not is_cyborg else (178, 186, 198, 255)
    suit = (32, 42, 62, 255) if not is_female else (46, 34, 58, 255)
    trim = (242, 168, 56, 255) if is_cyborg else (86, 178, 232, 255)
    hair = (36, 30, 28, 255) if (seed % 2 == 0) else (62, 42, 34, 255)

    cx = int(round((mx_r + mw_r * 0.5) * plate_w))
    mouth_cy = int(round((my_r + mh_r * 0.5) * plate_h))
    mouth_w = max(24, int(round(mw_r * plate_w)))
    mouth_h = max(16, int(round(mh_r * plate_h)))

    head_rx = max(int(plate_w * 0.28), int(mouth_w * 1.45))
    head_ry = max(int(plate_h * 0.23), int(mouth_h * 2.1))
    head_cy = mouth_cy - int(round(head_ry * 0.36))

    # Shoulders / torso (opaque)
    shoulder_top = mouth_cy + int(head_ry * 0.45)
    draw.rounded_rectangle(
        [
            max(8, cx - int(head_rx * 1.7)),
            shoulder_top,
            min(plate_w - 8, cx + int(head_rx * 1.7)),
            plate_h,
        ],
        radius=max(24, head_rx // 2),
        fill=suit,
        outline=trim,
        width=3,
    )
    # Neck
    neck_w = int(head_rx * 0.52)
    draw.rectangle([cx - neck_w, mouth_cy + int(head_ry * 0.15), cx + neck_w, shoulder_top + 20], fill=skin)

    # Hair / cowl silhouette
    draw.ellipse(
        [cx - int(head_rx * 1.08), head_cy - int(head_ry * 1.12), cx + int(head_rx * 1.08), head_cy + int(head_ry * 0.65)],
        fill=hair,
    )
    # Face oval (opaque — ensures both mouth_box and forehead anchor box sit on solid face)
    draw.ellipse(
        [cx - head_rx, head_cy - head_ry, cx + head_rx, mouth_cy + int(head_ry * 0.55)],
        fill=skin,
        outline=(90, 86, 98, 255),
        width=2,
    )
    # Cybernetic faceplate accent
    if is_cyborg:
        draw.line(
            [(cx + int(head_rx * 0.15), head_cy - int(head_ry * 0.85)), (cx + int(head_rx * 0.15), mouth_cy + int(head_ry * 0.48))],
            fill=(96, 114, 134, 255),
            width=3,
        )
        draw.ellipse(
            [cx + int(head_rx * 0.24), head_cy - int(head_ry * 0.25), cx + int(head_rx * 0.54), head_cy + int(head_ry * 0.04)],
            fill=(242, 168, 56, 255),
        )

    # Eyes (above anchor patch cleanly)
    eye_y = head_cy - int(head_ry * 0.10)
    eye_dx = int(head_rx * 0.36)
    eye_r = max(5, int(head_rx * 0.10))
    draw.ellipse([cx - eye_dx - eye_r, eye_y - eye_r, cx - eye_dx + eye_r, eye_y + eye_r], fill=(28, 34, 46, 255))
    if not is_cyborg:
        draw.ellipse([cx + eye_dx - eye_r, eye_y - eye_r, cx + eye_dx + eye_r, eye_y + eye_r], fill=(28, 34, 46, 255))

    # Neutral closed mouth centered squarely in mouth_box
    draw.line(
        [(cx - int(mouth_w * 0.38), mouth_cy), (cx + int(mouth_w * 0.38), mouth_cy)],
        fill=(128, 72, 74, 255),
        width=max(3, mouth_h // 8),
    )

    tmp = atomic_tmp_path(out_png)
    img.save(tmp, format="PNG")
    os.replace(tmp, out_png)
    return out_png


def _paint_scene_panorama(
    scene: dict[str, Any],
    shot: dict[str, Any],
    pano_w: int,
    pano_h: int,
) -> Image.Image:
    """Paint a rich 2.2x wide scene panorama shared across shots in the same scene."""
    env = str(scene.get("environment_prompt") or "")
    pal = _scene_palette(env)
    sc_seed = _seed_int(f"{scene['id']}:{env}")
    sh_seed = _seed_int(f"{shot['id']}:{shot.get('visual_prompt', '')}")

    img = Image.new("RGB", (pano_w, pano_h), pal["sky_top"])
    draw = ImageDraw.Draw(img)

    # Smooth vertical sky/atmosphere gradient
    top = pal["sky_top"]
    bot = pal["sky_bot"]
    step = max(2, pano_h // 90)
    for y in range(0, pano_h, step):
        t = y / float(max(1, pano_h - 1))
        col = (
            int(top[0] + (bot[0] - top[0]) * t),
            int(top[1] + (bot[1] - top[1]) * t),
            int(top[2] + (bot[2] - top[2]) * t),
        )
        draw.rectangle([0, y, pano_w, min(pano_h, y + step)], fill=col)

    # Distant horizon arc / sun / orbital curvature (scene-consistent)
    horizon_y = int(pano_h * (0.58 + ((sc_seed % 11) - 5) * 0.01))
    draw.ellipse(
        [-pano_w // 4, horizon_y - pano_h // 8, int(pano_w * 1.25), pano_h * 2],
        fill=pal["struct"],
        outline=pal["accent"],
        width=2,
    )

    # Distinct architectural silhouettes / server racks / towers across panorama
    n_pillars = 24
    col_w = pano_w // n_pillars
    for i in range(n_pillars):
        h_seed = (sc_seed * 31 + i * 97 + (sh_seed % 17)) % 100
        b_h = int(pano_h * (0.18 + (h_seed / 100.0) * 0.44))
        x0 = i * col_w + 4
        x1 = x0 + max(12, col_w - 10)
        y0 = max(20, horizon_y - b_h + int(pano_h * 0.14))
        shade = 10 + (i % 4) * 6
        b_col = (
            min(255, pal["struct"][0] + shade),
            min(255, pal["struct"][1] + shade),
            min(255, pal["struct"][2] + shade),
        )
        draw.rectangle([x0, y0, x1, pano_h], fill=b_col)
        # Beacons / illuminated window bands
        for wy in range(y0 + 12, pano_h - 18, max(16, pano_h // 18)):
            if ((i * 7 + wy) % 3) != 0:
                draw.rectangle([x0 + 6, wy, x1 - 6, wy + 4], fill=pal["accent"])

    # Atmospheric mist band
    for y in range(horizon_y - 12, min(pano_h, horizon_y + 24), 4):
        draw.line([(0, y), (pano_w, y)], fill=pal["mist"], width=1)

    return img


def render_still_fallback_plate(
    scene: dict[str, Any],
    shot: dict[str, Any],
    out_png: Path,
    *,
    width: int,
    height: int,
) -> Path:
    """Render a still-with-drift fallback plate when motion generation fails."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pano = _paint_scene_panorama(scene, shot, int(width * 1.4), height)
    x0 = (pano.width - width) // 2
    crop = pano.crop((x0, 0, x0 + width, height))
    tmp = atomic_tmp_path(out_png)
    crop.save(tmp, format="PNG")
    os.replace(tmp, out_png)
    return out_png


def generate_motion_shot_clip(
    scene: dict[str, Any],
    shot: dict[str, Any],
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: int = 15,
    duration: float = 6.0,
    motion_backend: str = "procedural",
    fail_motion_shots: Sequence[str] = (),
    character_ref_image: Path | None = None,
) -> Path:
    """Generate a genuinely moving, non-looping H.264 clip for a movie shot.

    Supports `procedural` (offline parallax panorama), `comfyui` (local ComfyUI video
    workflow with optional character reference upload), and `gemini`.
    Raises MotionGenerationError if this shot fails motion generation so compile_movie
    honestly discloses the still-fallback in movie_report.
    """
    shot_id = str(shot["id"])
    env_fail_raw = os.environ.get("CUTFORGE_MOVIE_FAIL_MOTION_SHOTS", "").strip()
    env_fails = {s.strip() for s in env_fail_raw.split(",") if s.strip()}
    explicit_fails = set(fail_motion_shots) | env_fails

    if "*" in explicit_fails or shot_id in explicit_fails:
        raise MotionGenerationError(f"Motion generation unavailable for shot '{shot_id}' (simulated/configured failure).")

    if motion_backend not in ("procedural", "comfyui", "gemini"):
        raise MotionGenerationError(f"Unsupported motion backend '{motion_backend}'.")
    if motion_backend == "comfyui":
        env_desc = str(scene.get("environment_prompt") or "").strip()
        shot_desc = str(shot.get("visual_prompt") or "").strip()
        full_prompt = f"{env_desc}. {shot_desc}".strip(". ")
        try:
            return generate_comfyui_video(
                full_prompt,
                out_mp4,
                width=width,
                height=height,
                fps=max(12, min(int(fps), 24)),
                duration=duration,
                character_ref_image=character_ref_image,
            )
        except ComfyUIGenerationError as exc:
            raise MotionGenerationError(f"ComfyUI video generation failed for shot '{shot_id}': {exc}") from exc
    if motion_backend == "gemini":
        # Opt-in cloud video generation requires credentials; gracefully fall back if absent
        from ..provider_config import resolve_provider_key

        if not resolve_provider_key("gemini").configured:
            raise MotionGenerationError(
                f"Gemini motion backend requested for shot '{shot_id}', but Gemini API key is not configured."
            )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    clip_fps = max(12, min(int(fps), 24))
    total_frames = max(24, int(math.ceil(duration * clip_fps)))
    pano_w = int(round(width * 2.4))
    pano_h = int(round(height * 1.15))
    pano = _paint_scene_panorama(scene, shot, pano_w, pano_h)

    pal = _scene_palette(str(scene.get("environment_prompt") or ""))
    sh_seed = _seed_int(f"{scene['id']}:{shot_id}")
    pan_left_to_right = (sh_seed % 2) == 0

    tmp_mp4 = atomic_tmp_path(out_mp4)
    ffmpeg_bin = resolve_binary("ffmpeg")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(clip_fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        max_x = max(1, pano_w - width)
        max_y = max(1, pano_h - height)
        for fi in range(total_frames):
            t = fi / float(max(1, total_frames - 1))  # strictly monotonic 0.0 -> 1.0 (never wraps/loops!)
            # Continuous pan across full panorama width + subtle vertical tilt
            px = int(round((t if pan_left_to_right else (1.0 - t)) * max_x))
            py = int(round((0.15 + 0.70 * t) * max_y))
            frame = pano.crop((px, py, px + width, py + height)).copy()
            fdraw = ImageDraw.Draw(frame)

            # Progressive non-repeating foreground parallax elements (drone/light sweep/horizon glint)
            sweep_x = int(round((t * 1.25 - 0.12) * width)) if pan_left_to_right else int(round((1.12 - t * 1.25) * width))
            band_w = max(8, width // 26)
            fdraw.rectangle(
                [sweep_x, 0, sweep_x + band_w, height],
                fill=(
                    min(255, pal["accent"][0]),
                    min(255, pal["accent"][1]),
                    min(255, pal["accent"][2]),
                ),
            )
            # Moving parallax foreground pylon passing across the camera
            pylon_x = int(round((1.15 - t * 1.35) * width)) if pan_left_to_right else int(round((-0.20 + t * 1.35) * width))
            pylon_w = max(14, width // 18)
            fdraw.rectangle([pylon_x, int(height * 0.12), pylon_x + pylon_w, height], fill=pal["struct"])

            # Drifting kinetic telemetry / light orbs (distinct non-periodic motion)
            for orb_idx in range(3):
                ox = int(round(((t * (0.75 + orb_idx * 0.22) + orb_idx * 0.23) % 1.2 - 0.1) * width))
                oy = int(round((0.20 + orb_idx * 0.22 + 0.08 * math.sin(t * 2.1 + orb_idx)) * height))
                r = max(4, width // 90)
                fdraw.ellipse([ox - r, oy - r, ox + r, oy + r], fill=pal["accent"])

            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise MotionGenerationError(f"ffmpeg failed encoding motion clip for '{shot_id}': {stderr}")
    except Exception:
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            if proc.stderr and not proc.stderr.closed:
                proc.stderr.close()
            proc.kill()
            proc.wait()
        except Exception:
            pass
        tmp_mp4.unlink(missing_ok=True)
        raise

    os.replace(tmp_mp4, out_mp4)
    return out_mp4


def synthesize_scene_music_bed(
    scene: dict[str, Any],
    out_wav: Path,
    *,
    duration: float = 12.0,
    sample_rate: int = 48000,
) -> Path:
    """Synthesize a clean stereo ambient music bed WAV offline matching scene.music_intent."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    mi = scene.get("music_intent") or {}
    mood = str(mi.get("mood") or "ambient").lower()
    tempo = str(mi.get("tempo") or "slow").lower()

    if any(k in mood for k in ("dramatic", "orbital", "urgent", "action")):
        root_hz = 73.42  # D2
        fifth_hz = 110.00
        pulse_hz = 1.6 if tempo == "medium" else 1.0
    elif any(k in mood for k in ("resolute", "hopeful", "sunrise", "gold")):
        root_hz = 82.41  # E2
        fifth_hz = 123.47
        pulse_hz = 1.25
    else:
        root_hz = 65.41  # C2
        fifth_hz = 98.00
        pulse_hz = 0.75

    n_frames = int(round(duration * sample_rate))
    tmp_wav = atomic_tmp_path(out_wav)
    buf = bytearray(n_frames * 4)  # 16-bit stereo PCM
    two_pi = 2.0 * math.pi
    fade_samples = min(n_frames // 10, int(0.35 * sample_rate))

    for i in range(n_frames):
        t = i / float(sample_rate)
        env = 1.0
        if i < fade_samples:
            env = i / float(max(1, fade_samples))
        elif i > n_frames - fade_samples:
            env = (n_frames - i) / float(max(1, fade_samples))

        lfo = 0.65 + 0.35 * math.sin(two_pi * pulse_hz * t)
        s_left = (
            0.45 * math.sin(two_pi * root_hz * t)
            + 0.30 * math.sin(two_pi * fifth_hz * t)
            + 0.15 * math.sin(two_pi * (root_hz * 3.0) * t)
        ) * lfo * env
        s_right = (
            0.45 * math.sin(two_pi * (root_hz * 1.003) * t + 0.4)
            + 0.30 * math.sin(two_pi * (fifth_hz * 0.998) * t + 0.7)
            + 0.15 * math.sin(two_pi * (root_hz * 2.0) * t)
        ) * lfo * env

        il = max(-32767, min(32767, int(s_left * 7200)))
        ir = max(-32767, min(32767, int(s_right * 7200)))
        off = i * 4
        buf[off] = il & 0xFF
        buf[off + 1] = (il >> 8) & 0xFF
        buf[off + 2] = ir & 0xFF
        buf[off + 3] = (ir >> 8) & 0xFF

    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(buf)

    os.replace(tmp_wav, out_wav)
    return out_wav


# ---------------------------------------------------------------------------
# Stage 5: Compile Approved Movie Plan -> Ordinary CutForge Project
# ---------------------------------------------------------------------------

def is_movie_draft(draft_dir: Path) -> bool:
    return (draft_dir.resolve() / "movie-plan.json").is_file()


def compile_movie(
    draft_dir: Path,
    *,
    out_dir: Path | None = None,
    tts_cmd: str | None = None,
    db_path: Path | None = None,
    fps: int = DEFAULT_FPS,
    motion_backend: str = "procedural",
    fail_motion_shots: Sequence[str] = (),
) -> MovieCompileResult:
    """Compile an approved, fully cast Movie Plan into a standard CutForge project.json.

    Enforces two hard, unbypassable gates:
      1. Approval Gate: status.json MUST have state == 'approved'.
      2. Uncast Gate:   NO on-screen character may remain 'uncast', and every speaking character
                        must have a banked voice (and mouth_box unless mask_frozen).
    """
    resolved_draft = draft_dir.resolve()
    if not resolved_draft.is_dir():
        raise GenerationError(f"Movie draft folder not found: {resolved_draft}")

    status_path = resolved_draft / "status.json"
    plan_path = resolved_draft / "movie-plan.json"
    req_path = resolved_draft / "request.json"
    for needed in (status_path, plan_path, req_path):
        if not needed.is_file():
            raise ApprovalError(f"Incomplete movie draft folder ({resolved_draft}): missing {needed.name}")

    status_data = json.loads(status_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    req_data = json.loads(req_path.read_text(encoding="utf-8"))

    # GATE 1: Unbypassable human approval gate (draft -> approved -> compile)
    if status_data.get("state") != "approved":
        raise ApprovalError(
            f"Refusing to compile unapproved Movie Plan '{resolved_draft.name}' "
            f"(status is {status_data.get('state')!r}, required 'approved'). "
            f"Review {resolved_draft / 'movie-plan.md'} and run `cutforge approve {resolved_draft}` first."
        )

    val = validate_movie_plan(plan)
    if not val.ok:
        raise PlanValidationError(
            "Movie Plan failed validation before compile:\n  - " + "\n  - ".join(val.errors)
        )

    resolved_db = resolve_bank_db_path(db_path)
    if resolved_db is None and req_data.get("bank_db"):
        cand_db = Path(str(req_data["bank_db"]))
        if cand_db.is_file():
            resolved_db = cand_db

    # GATE 2: Uncast & Banked-Voice Gate (never improvise a cast member or guess a voice)
    char_by_id: dict[str, dict[str, Any]] = {}
    bank_rec_by_char: dict[str, CharacterRecord | None] = {}
    uncast_on_screen: list[str] = []
    missing_voice: list[str] = []
    uncast_or_voice_only: list[dict[str, Any]] = []

    for c in plan["characters"]:
        cid = c["id"]
        char_by_id[cid] = c
        c_status = str(c.get("casting_status") or "uncast")
        on_screen = bool(c.get("on_screen", True))

        if on_screen and c_status == "uncast":
            uncast_on_screen.append(f"{cid} ({c['name']})")
            continue
        if not c.get("voice_id"):
            missing_voice.append(f"{cid} ({c['name']})")

        if c_status in ("uncast", "voice_only"):
            uncast_or_voice_only.append(
                {
                    "character_id": cid,
                    "name": c["name"],
                    "casting_status": c_status,
                    "bank_pair_id": c.get("bank_pair_id"),
                }
            )

        rec: CharacterRecord | None = None
        if resolved_db is not None and resolved_db.is_file() and c.get("bank_pair_id"):
            try:
                rec = get_character(str(c["bank_pair_id"]), db_path=resolved_db)
            except BankError:
                rec = None
        bank_rec_by_char[cid] = rec

    if uncast_on_screen:
        raise MoviePlanError(
            "Refusing to compile Movie Plan with UNCAST on-screen character(s): "
            + ", ".join(uncast_on_screen)
            + ". Assign an existing bank pair (`cutforge movie cast <draft> <char_id> --pair <bank_pair>`), "
            "add a new character via the Voice & Avatar Bank, or approve as `--voice-only --pair <bank_pair>`."
        )
    if missing_voice:
        raise MoviePlanError(
            "Refusing to compile Movie Plan with uncast voice(s): "
            + ", ".join(missing_voice)
            + ". Every speaking character must have a locked voice from bank/bank.db."
        )

    # Check mouth_box presence for on-camera speaking characters (v2.7.0 speaking-shot discipline)
    missing_mouth_box: list[str] = []
    for sc in plan["scenes"]:
        for sh in sc["shots"]:
            if sh.get("kind") != "dialogue":
                continue
            spk_id = str(sh["speaker_character_id"])
            on_cam = sh.get("on_camera_character_ids") or []
            c = char_by_id[spk_id]
            if spk_id in on_cam and bool(c.get("on_screen", True)) and not bool(c.get("mask_frozen", False)):
                rec = bank_rec_by_char.get(spk_id)
                mb = rec.mouth_box if rec is not None else c.get("mouth_box")
                if mb is None:
                    pair_lbl = c.get("bank_pair_id") or spk_id
                    if pair_lbl not in missing_mouth_box:
                        missing_mouth_box.append(pair_lbl)
    if missing_mouth_box:
        raise MoviePlanError(
            "On-camera speaking bank pair(s) missing mouth_box: "
            + ", ".join(missing_mouth_box)
            + ". Configure mouth_box via `cutforge bank set-mouth-box <pair-id> 0.38,0.56,0.24,0.14`."
        )

    canvas = plan.get("canvas") or list(ASPECT_CANVAS.get(plan.get("aspect", "16:9"), (1920, 1080)))
    width, height = int(canvas[0]), int(canvas[1])

    compiled_dir = (out_dir.resolve() if out_dir is not None else (resolved_draft / "compiled").resolve())
    assets_dir = compiled_dir / "assets"
    cast_dir = assets_dir / "cast"
    shots_dir = assets_dir / "shots"
    music_dir = assets_dir / "music"
    cards_dir = assets_dir / "cards"
    for d in (cast_dir, shots_dir, music_dir, cards_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Lock ONE character reference plate per on-screen character (continuity across every scene)
    character_references: dict[str, dict[str, str]] = {}
    bank_db_dir = resolved_db.parent if resolved_db is not None else None
    for cid, c in char_by_id.items():
        if not bool(c.get("on_screen", True)):
            continue
        ref_png = cast_dir / f"{safe_filename(cid)}_ref.png"
        build_character_reference_plate(
            c,
            bank_rec_by_char.get(cid),
            ref_png,
            width=width,
            height=height,
            bank_db_dir=bank_db_dir,
        )
        rel_ref = ref_png.relative_to(compiled_dir).as_posix()
        character_references[cid] = {
            "character_id": cid,
            "name": c["name"],
            "bank_pair_id": str(c.get("bank_pair_id") or ""),
            "reference_path": rel_ref,
            "sha256": sha256_file(ref_png),
        }

    # Fonts for Title Card & End Credits
    fonts = resolve_fonts()

    # Narrator voice fallback for Title & Credits
    narrator_voice = next(
        (str(c["voice_id"]) for c in plan["characters"] if not c.get("on_screen", True) and c.get("voice_id")),
        str(plan["characters"][0]["voice_id"]),
    )

    segments: list[dict[str, Any]] = []
    still_fallbacks: list[dict[str, Any]] = []
    scene_music_rel: dict[str, str] = {}

    # 1. Opening Title Card segment
    title_png = cards_dir / "seg_00_title.png"
    render_full_card_still(
        lines=[plan["title"]],
        theme="blue",
        out_path=title_png,
        subtitle=plan["logline"][:84],
        badge=f"CUTFORGE MOVIE — {plan['tier'].upper()}",
        canvas_width=width,
        canvas_height=height,
        fonts=fonts,
    )
    first_scene = plan["scenes"][0]
    first_music_wav = music_dir / f"{safe_filename(first_scene['id'])}_bed.wav"
    synthesize_scene_music_bed(first_scene, first_music_wav, duration=12.0)
    scene_music_rel[first_scene["id"]] = first_music_wav.relative_to(compiled_dir).as_posix()

    segments.append(
        {
            "id": "seg_00_title",
            "theme": "blue",
            "scene_id": "title",
            "shot_kind": "title_card",
            "visual": {
                "source": title_png.relative_to(compiled_dir).as_posix(),
                "mode": "still",
            },
            "visual_treatment": {"crop": "full", "zoom": {"mode": "push_in", "rate": 0.06}, "speed": 1.0, "mirror": False},
            "narration_text": f"{plan['title']}.",
            "voice": {"name": narrator_voice},
            "music_bed": {
                "source": scene_music_rel[first_scene["id"]],
                "gain_db": float((first_scene.get("music_intent") or {}).get("gain_db", -22.0)),
            },
            "still_fallback": False,
        }
    )

    # 2. Story scenes & shots
    motion_actual_count = 0
    speaking_actual_count = 0
    dialogue_lines_actual: dict[str, int] = {}
    placement_cycle = ("center", "left", "right")
    dialogue_idx = 0

    for sc in plan["scenes"]:
        sc_id = str(sc["id"])
        if sc_id not in scene_music_rel:
            m_wav = music_dir / f"{safe_filename(sc_id)}_bed.wav"
            synthesize_scene_music_bed(sc, m_wav, duration=12.0)
            scene_music_rel[sc_id] = m_wav.relative_to(compiled_dir).as_posix()
        gain_db = float((sc.get("music_intent") or {}).get("gain_db", -22.0))

        for sh in sc["shots"]:
            sh_id = str(sh["id"])
            seg_id = f"seg_{safe_filename(sh_id)}"
            kind = str(sh["kind"])
            spk_id = str(sh["speaker_character_id"])
            spk_char = char_by_id[spk_id]
            on_cam = list(sh.get("on_camera_character_ids") or [])
            text = str(sh["text"]).strip()
            dialogue_lines_actual[spk_id] = dialogue_lines_actual.get(spk_id, 0) + 1

            # Estimate safe motion clip duration so video never needs to loop under TTS
            words = max(4, len(text.split()))
            clip_dur = max(6.0, min(18.0, (words / 1.8) + 2.5))

            is_speaking_on_camera = (
                kind == "dialogue"
                and spk_id in on_cam
                and bool(spk_char.get("on_screen", True))
                and not bool(spk_char.get("mask_frozen", False))
            )

            used_fallback = False
            fallback_reason: str | None = None

            if is_speaking_on_camera:
                # Speaking Shot (v2.7.0): locked character plate over moving scene backdrop!
                ref_info = character_references[spk_id]
                ref_abs = compiled_dir / ref_info["reference_path"]
                bg_mp4 = shots_dir / f"{safe_filename(sh_id)}_bg.mp4"
                try:
                    generate_motion_shot_clip(
                        sc,
                        sh,
                        bg_mp4,
                        width=width,
                        height=height,
                        fps=min(fps, 15),
                        duration=clip_dur,
                        motion_backend=motion_backend,
                        fail_motion_shots=fail_motion_shots,
                        character_ref_image=ref_abs,
                    )
                    bg_rel = bg_mp4.relative_to(compiled_dir).as_posix()
                    bg_mode = "loop"
                    motion_actual_count += 1
                except MotionGenerationError as exc:
                    used_fallback = True
                    fallback_reason = str(exc)
                    bg_png = shots_dir / f"{safe_filename(sh_id)}_bg_fallback.png"
                    render_still_fallback_plate(sc, sh, bg_png, width=width, height=height)
                    bg_rel = bg_png.relative_to(compiled_dir).as_posix()
                    bg_mode = "still"
                    still_fallbacks.append(
                        {
                            "scene_id": sc_id,
                            "shot_id": sh_id,
                            "segment_id": seg_id,
                            "reason": fallback_reason,
                        }
                    )

                speaking_actual_count += 1
                has_alpha = check_image_has_alpha(ref_abs)
                pos = placement_cycle[dialogue_idx % len(placement_cycle)]
                dialogue_idx += 1

                if has_alpha:
                    visual_dict: dict[str, Any] = {
                        "kind": "composite",
                        "composite": {
                            "background": bg_rel,
                            "background_mode": bg_mode,
                            "presenter": ref_info["reference_path"],
                            "key": {"mode": "alpha"},
                            "placement": {"position": pos, "height_pct": 0.90},
                        },
                    }
                else:
                    visual_dict = {
                        "source": ref_info["reference_path"],
                        "mode": "still",
                    }

                seg_entry: dict[str, Any] = {
                    "id": seg_id,
                    "theme": "blue",
                    "scene_id": sc_id,
                    "shot_kind": kind,
                    "visual": visual_dict,
                    "speaking": True,
                    "presenter_id": spk_char["bank_pair_id"],
                    "narration_text": text,
                    "voice": {"name": str(spk_char["voice_id"])},
                    "music_bed": {"source": scene_music_rel[sc_id], "gain_db": gain_db},
                    "still_fallback": used_fallback,
                }
                segments.append(seg_entry)
            else:
                # Motion shot by default; still-with-drift ONLY on failure or explicit still mode
                planned_still = str(sh.get("visual_mode") or "motion").lower() == "still"
                shot_mp4 = shots_dir / f"{safe_filename(sh_id)}.mp4"
                if planned_still:
                    used_fallback = True
                    fallback_reason = "Planned as still in Movie Plan"
                    still_png = shots_dir / f"{safe_filename(sh_id)}_still.png"
                    render_still_fallback_plate(sc, sh, still_png, width=width, height=height)
                    visual_dict = {
                        "source": still_png.relative_to(compiled_dir).as_posix(),
                        "mode": "still",
                    }
                    still_fallbacks.append(
                        {
                            "scene_id": sc_id,
                            "shot_id": sh_id,
                            "segment_id": seg_id,
                            "reason": fallback_reason,
                        }
                    )
                else:
                    try:
                        shot_ref_abs: Path | None = None
                        for oc_id in on_cam:
                            if oc_id in character_references:
                                shot_ref_abs = compiled_dir / character_references[oc_id]["reference_path"]
                                break
                        generate_motion_shot_clip(
                            sc,
                            sh,
                            shot_mp4,
                            width=width,
                            height=height,
                            fps=min(fps, 15),
                            duration=clip_dur,
                            motion_backend=motion_backend,
                            fail_motion_shots=fail_motion_shots,
                            character_ref_image=shot_ref_abs,
                        )
                        visual_dict = {
                            "source": shot_mp4.relative_to(compiled_dir).as_posix(),
                            "mode": "loop",
                        }
                        motion_actual_count += 1
                    except MotionGenerationError as exc:
                        used_fallback = True
                        fallback_reason = str(exc)
                        still_png = shots_dir / f"{safe_filename(sh_id)}_fallback.png"
                        render_still_fallback_plate(sc, sh, still_png, width=width, height=height)
                        visual_dict = {
                            "source": still_png.relative_to(compiled_dir).as_posix(),
                            "mode": "still",
                        }
                        still_fallbacks.append(
                            {
                                "scene_id": sc_id,
                                "shot_id": sh_id,
                                "segment_id": seg_id,
                                "reason": fallback_reason,
                            }
                        )

                seg_entry = {
                    "id": seg_id,
                    "theme": "blue",
                    "scene_id": sc_id,
                    "shot_kind": kind,
                    "visual": visual_dict,
                    "narration_text": text,
                    "voice": {"name": str(spk_char["voice_id"])},
                    "music_bed": {"source": scene_music_rel[sc_id], "gain_db": gain_db},
                    "still_fallback": used_fallback,
                }
                if used_fallback:
                    seg_entry["visual_treatment"] = {
                        "crop": "full",
                        "zoom": {"mode": "push_in", "rate": 0.10},
                        "speed": 1.0,
                        "mirror": False,
                    }
                segments.append(seg_entry)

    # 3. End Credits Card generated from the cast list
    credit_lines = ["CREDITS", plan["title"]]
    for c in plan["characters"]:
        role_lbl = str(c.get("role", "cast")).replace("_", " ").title()
        pair_lbl = c.get("bank_pair_id") or "voice-only"
        credit_lines.append(f"{c['name']} ({role_lbl}) — {pair_lbl}")
    credits_png = cards_dir / "seg_99_credits.png"
    render_full_card_still(
        lines=credit_lines[:4],
        theme="amber",
        out_path=credits_png,
        subtitle=" | ".join(credit_lines[4:6]) if len(credit_lines) > 4 else plan["title"],
        badge="END CREDITS",
        canvas_width=width,
        canvas_height=height,
        fonts=fonts,
    )
    last_scene = plan["scenes"][-1]
    segments.append(
        {
            "id": "seg_99_credits",
            "theme": "amber",
            "scene_id": "credits",
            "shot_kind": "credits_card",
            "visual": {
                "source": credits_png.relative_to(compiled_dir).as_posix(),
                "mode": "still",
            },
            "visual_treatment": {"crop": "full", "zoom": {"mode": "pull_out", "rate": 0.05}, "speed": 1.0, "mirror": False},
            "narration_text": f"End of {plan['title']}.",
            "voice": {"name": narrator_voice},
            "music_bed": {
                "source": scene_music_rel[last_scene["id"]],
                "gain_db": float((last_scene.get("music_intent") or {}).get("gain_db", -22.0)),
            },
            "still_fallback": False,
        }
    )

    movie_meta: dict[str, Any] = {
        "schema": MOVIE_PLAN_SCHEMA,
        "title": plan["title"],
        "logline": plan["logline"],
        "premise": plan["premise"],
        "tier": plan["tier"],
        "tone": plan["tone"],
        "aspect": plan["aspect"],
        "approved_by": status_data.get("approved_by"),
        "approved_at": status_data.get("approved_at"),
        "plan_estimate": plan["generation_estimate"],
        "compile_actuals": {
            "act_count": len(plan["acts"]),
            "scene_count": len(plan["scenes"]),
            "shot_count": sum(len(sc["shots"]) for sc in plan["scenes"]),
            "motion_shot_count": motion_actual_count,
            "still_fallback_count": len(still_fallbacks),
            "speaking_shot_count": speaking_actual_count,
            "dialogue_lines_by_character": dialogue_lines_actual,
            "total_segments": len(segments),
        },
        "still_fallbacks": still_fallbacks,
        "still_fallback_count": len(still_fallbacks),
        "uncast_or_voice_only": uncast_or_voice_only,
        "character_references": character_references,
        "stages": {
            "story": "ok",
            "casting": "ok",
            "visuals": "ok_with_fallbacks" if still_fallbacks else "ok",
            "audio": "configured",
            "assembly": "compiled",
        },
    }

    gen_provider = str(req_data.get("provider") or plan.get("_provider") or "unknown")
    gen_model = str(req_data.get("model") or plan.get("_model") or "unknown")
    gen_style = normalize_video_style_value(req_data.get("style")) or DEFAULT_VIDEO_STYLE
    project_payload: dict[str, Any] = {
        "title": plan["title"],
        "style": gen_style,
        "width": width,
        "height": height,
        "fps": int(fps),
        "gap_seconds": DEFAULT_GAP_SECONDS,
        "crossfade": False,
        "web_max_mb": 20.0,
        "voice": {"name": narrator_voice},
        "generation": {
            "provider": gen_provider,
            "model": gen_model,
            "is_mock": gen_provider.lower() == "mock",
            "style": gen_style,
        },
        "movie": movie_meta,
        "segments": segments,
    }
    if tts_cmd:
        project_payload["tts_cmd"] = tts_cmd

    project_path = compiled_dir / "project.json"
    _atomic_write_json(project_path, project_payload)

    compile_report_path = compiled_dir / "compile-report.json"
    _atomic_write_json(
        compile_report_path,
        {
            "tool_version": __version__,
            "compiled_at_utc": _utc_now_iso(),
            "kind": "movie",
            "draft_dir": str(resolved_draft),
            "project_path": str(project_path),
            "segment_count": len(segments),
            "movie": movie_meta,
        },
    )

    return MovieCompileResult(
        draft_dir=resolved_draft,
        out_dir=compiled_dir,
        project_path=project_path,
        compile_report_path=compile_report_path,
        segment_count=len(segments),
        still_fallbacks=tuple(still_fallbacks),
        character_references=character_references,
    )
