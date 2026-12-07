"""Voice & Avatar Bank + SQLite Character Registry (CutForge v2.1 / v2.2).

SQLite (`bank/bank.db`, stdlib sqlite3 only) is the system of record.
JSON (`bank/bank.example.json` / exported `bank/bank.json`) is import/export only.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .media import FFmpegError, VerificationError, probe_duration, probe_media, run_ffmpeg
from .narration import TTSError, _run_tts
from .schema import DEFAULT_TTS_CMD


SCHEMA_VERSION = "1"
VALID_GENDERS: tuple[str, ...] = ("male", "female")
VALID_LANES: tuple[str, ...] = ("training", "reel", "short", "behind-the-mask")
VALID_LIFECYCLE_STATUSES: tuple[str, ...] = ("active", "retired")

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
ACCENT_TAG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})*(?:-slight)?$")

VOICE_PROBE_LINE = "CutForge voice reachability verification."

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS bank_meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
  id             TEXT PRIMARY KEY,
  name           TEXT NOT NULL COLLATE NOCASE UNIQUE,
  gender         TEXT NOT NULL CHECK (gender IN ('male','female')),
  avatar_kind    TEXT NOT NULL,
  voice_provider TEXT,
  voice_id       TEXT,
  voice_name     TEXT,
  voice_gender   TEXT CHECK (voice_gender IN ('male','female')),
  accent_text    TEXT,
  accent_tag     TEXT,
  canon          INTEGER NOT NULL DEFAULT 0 CHECK (canon IN (0,1)),
  status         TEXT NOT NULL DEFAULT 'active'
                 CHECK (status IN ('active','retired')),
  seed_note      TEXT,
  created_at     TEXT NOT NULL,
  updated_at     TEXT NOT NULL,
  CHECK (voice_id IS NULL OR voice_gender IS NOT NULL),
  CHECK (voice_id IS NULL OR voice_gender = gender)
);

CREATE TABLE IF NOT EXISTS character_assets (
  character_id TEXT NOT NULL REFERENCES characters(id),
  angle        TEXT NOT NULL,
  path         TEXT NOT NULL,
  PRIMARY KEY (character_id, angle)
);

CREATE TABLE IF NOT EXISTS character_lanes (
  character_id TEXT NOT NULL REFERENCES characters(id),
  lane         TEXT NOT NULL
               CHECK (lane IN ('training','reel','short','behind-the-mask')),
  PRIMARY KEY (character_id, lane)
);

CREATE TABLE IF NOT EXISTS character_rules (
  character_id TEXT NOT NULL REFERENCES characters(id),
  seq          INTEGER NOT NULL,
  rule         TEXT NOT NULL,
  PRIMARY KEY (character_id, seq)
);

CREATE TABLE IF NOT EXISTS character_fallbacks (
  character_id TEXT NOT NULL REFERENCES characters(id),
  seq          INTEGER NOT NULL,
  voice_id     TEXT NOT NULL,
  voice_name   TEXT,
  scope        TEXT NOT NULL DEFAULT 'all-lanes',
  approved_by  TEXT,
  approved_on  TEXT,
  note         TEXT,
  PRIMARY KEY (character_id, seq)
);
"""


class BankError(RuntimeError):
    """Base error for Voice & Avatar Bank operations."""


class BankNotFoundError(BankError):
    """Raised when bank/bank.db does not exist."""


class BankValidationError(BankError):
    """Raised when character registration, import, or check fails validation."""


class BankHoldError(BankError):
    """Raised when production must hold (e.g. primary voice down with no approved fallback)."""


@dataclass(frozen=True)
class FallbackRecord:
    seq: int
    voice_id: str
    voice_name: str | None = None
    scope: str = "all-lanes"
    approved_by: str | None = None
    approved_on: str | None = None
    note: str | None = None

    @property
    def is_approved(self) -> bool:
        return bool(
            self.approved_by
            and self.approved_by.strip()
            and self.approved_on
            and self.approved_on.strip()
        )

    def covers_lane(self, lane: str | None) -> bool:
        if not self.is_approved:
            return False
        if not lane:
            return True
        scope_clean = (self.scope or "all-lanes").strip().lower()
        if scope_clean in ("all", "all-lanes", "*"):
            return True
        allowed = {tok.strip().lower() for tok in scope_clean.split(",") if tok.strip()}
        return lane.strip().lower() in allowed


@dataclass(frozen=True)
class CharacterRecord:
    id: str
    name: str
    gender: str
    avatar_kind: str
    voice_provider: str | None
    voice_id: str | None
    voice_name: str | None
    voice_gender: str | None
    accent_text: str | None
    accent_tag: str | None
    canon: bool
    status: str  # "active" | "retired"
    seed_note: str | None
    created_at: str
    updated_at: str
    assets: dict[str, str] = field(default_factory=dict)
    lanes: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    fallbacks: tuple[FallbackRecord, ...] = ()

    def to_pair_dict(self) -> dict[str, Any]:
        """Serialize to the canonical v2.1/v2.2 JSON registry pair shape."""
        voice_obj: dict[str, Any] = {
            "primary": self.voice_id,
            "primary_name": self.voice_name,
            "gender": self.voice_gender,
            "provider": self.voice_provider,
            "accent": self.accent_text,
            "accent_tag": self.accent_tag,
            "fallbacks": [
                {
                    "voice": fb.voice_id,
                    "voice_name": fb.voice_name,
                    "scope": fb.scope,
                    "approved_by": fb.approved_by,
                    "approved_on": fb.approved_on,
                    "note": fb.note,
                }
                for fb in self.fallbacks
            ],
        }
        status_out = "retired" if self.status == "retired" else (self.seed_note or "active")
        return {
            "id": self.id,
            "name": self.name,
            "lanes": list(self.lanes),
            "gender": self.gender,
            "canon": self.canon,
            "voice": voice_obj,
            "avatar": {
                "kind": self.avatar_kind,
                "assets": dict(self.assets),
                "rules": list(self.rules),
            },
            "status": status_out,
        }


@dataclass(frozen=True)
class VoiceCheckResult:
    voice_id: str
    reachable: bool
    error: str | None = None


@dataclass(frozen=True)
class CharacterCheckOutcome:
    character_id: str
    name: str
    lifecycle: str
    readiness: str  # "ready", "incomplete", "uncast", "voice_unavailable", "error"
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    active_voice: str | None
    fallback_used: FallbackRecord | None
    extracted_frames: tuple[str, ...]
    voice_chain: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ResolvedPresenter:
    character: CharacterRecord
    voice_id: str
    fallback_used: FallbackRecord | None
    readiness: str
    warnings: tuple[str, ...]
    resolved_assets: dict[str, Path]
    db_path: Path


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_bank_db_path(
    db_path: Path | None = None,
    *,
    search_roots: Sequence[Path] = (),
    require_exists: bool = False,
) -> Path:
    """Resolve `bank/bank.db` path. Never falls back to JSON."""
    if db_path is not None:
        resolved = db_path.resolve()
        if require_exists and not resolved.is_file():
            raise BankNotFoundError(
                f"Bank database not found at {resolved}. "
                "Run 'cutforge bank import bank/bank.example.json' to initialize the Character Registry."
            )
        return resolved

    env_db = os.environ.get("CUTFORGE_BANK_DB")
    if env_db:
        resolved = Path(env_db).resolve()
        if require_exists and not resolved.is_file():
            raise BankNotFoundError(
                f"Bank database not found at {resolved} (from CUTFORGE_BANK_DB). "
                "Run 'cutforge bank import bank/bank.example.json' to initialize the Character Registry."
            )
        return resolved

    candidates: list[Path] = []
    for root in search_roots:
        r = root.resolve()
        candidates.append(r / "bank" / "bank.db")
        if r.parent != r:
            candidates.append(r.parent / "bank" / "bank.db")
    cwd_default = (Path.cwd() / "bank" / "bank.db").resolve()
    candidates.append(cwd_default)

    for cand in candidates:
        if cand.is_file():
            return cand

    if require_exists:
        raise BankNotFoundError(
            f"Bank database not found (expected {candidates[0]}). "
            "Run 'cutforge bank import bank/bank.example.json' to initialize the Character Registry. "
            "JSON registries are import/export only and are never read directly by generate/compile."
        )
    return cwd_default


def default_asset_root(db_path: Path) -> Path:
    """Resolve the project root relative to `bank/bank.db` (i.e. parent of `bank/`)."""
    resolved = db_path.resolve()
    if resolved.parent.name.lower() == "bank":
        return resolved.parent.parent
    return resolved.parent


def default_check_frames_dir(db_path: Path) -> Path:
    return db_path.resolve().parent / "check-frames"


def extract_voice_provider(voice_id: str | None) -> str | None:
    if not voice_id or ":" not in voice_id:
        return None
    prefix = voice_id.split(":", 1)[0].strip()
    return prefix or None


def derive_accent_tag(accent_text: str | None) -> str | None:
    """Derive a normalized lowercase BCP-47-style accent tag from free-text accent description."""
    if not accent_text or not accent_text.strip():
        return None
    low = accent_text.strip().lower()
    slight = "slight" in low or "mild" in low or "light" in low
    tag = "en"
    if any(k in low for k in ("american", "u.s.", "us english", "general american")):
        tag = "en-us"
    elif any(k in low for k in ("british", "uk", "london", "received pronunciation", "rp")):
        tag = "en-gb"
    elif "australian" in low or "aussie" in low:
        tag = "en-au"
    elif "canadian" in low:
        tag = "en-ca"
    elif "irish" in low:
        tag = "en-ie"
    elif "scottish" in low:
        tag = "en-scotland"
    elif "indian" in low:
        tag = "en-in"
    elif "new zealand" in low:
        tag = "en-nz"
    elif "south african" in low:
        tag = "en-za"
    elif ACCENT_TAG_RE.match(low):
        return low

    if slight and not tag.endswith("-slight"):
        tag = f"{tag}-slight"
    return tag


def normalize_accent(accent_text: str | None, accent_tag: str | None) -> tuple[str | None, str | None, list[str]]:
    errors: list[str] = []
    txt = accent_text.strip() if isinstance(accent_text, str) and accent_text.strip() else None
    tag: str | None = None
    if accent_tag is not None:
        if not isinstance(accent_tag, str) or not accent_tag.strip():
            errors.append("accent_tag must be a non-empty string if provided.")
        else:
            cand = accent_tag.strip()
            if not ACCENT_TAG_RE.match(cand):
                errors.append(
                    f"Invalid accent_tag {cand!r}; must be lowercase BCP-47-style "
                    "(e.g. 'en-us', 'en-gb', optional '-slight' suffix)."
                )
            else:
                tag = cand
    elif txt is not None:
        tag = derive_accent_tag(txt)
    return txt, tag, errors


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(SCHEMA_DDL)
    conn.execute(
        "INSERT OR IGNORE INTO bank_meta (key, value) VALUES ('schema_version', ?);",
        (SCHEMA_VERSION,),
    )
    conn.commit()
    return conn


def _resolve_asset_path(raw_path: str, asset_root: Path, extra_roots: Sequence[Path] = ()) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    for base in (asset_root, *extra_roots):
        cand = (base / p).resolve()
        if cand.exists():
            return cand
    return (asset_root / p).resolve()


def _probe_asset_file(raw_path: str, angle: str, asset_root: Path, extra_roots: Sequence[Path] = ()) -> tuple[Path | None, str | None]:
    resolved = _resolve_asset_path(raw_path, asset_root, extra_roots)
    if not resolved.is_file():
        return None, f"Asset '{angle}' file not found: {raw_path} (resolved: {resolved})"
    try:
        info = probe_media(resolved)
    except FFmpegError as exc:
        return None, f"Asset '{angle}' failed media probe ({raw_path}): {exc}"
    if not info.has_video:
        return None, f"Asset '{angle}' has no video/image stream ({raw_path})."
    if not info.is_image and (info.duration is None or info.duration <= 0):
        return None, f"Asset '{angle}' clip has invalid or missing duration ({raw_path})."
    return resolved, None


def probe_voice_reachable(
    voice_id: str,
    *,
    tts_cmd: str | None = None,
    speed: int = 100,
) -> VoiceCheckResult:
    """Synthesize one short test line via the existing narration/TTS command template and probe it."""
    cmd_template = tts_cmd or os.environ.get("CUTFORGE_TTS_CMD") or DEFAULT_TTS_CMD
    with tempfile.TemporaryDirectory(prefix="cutforge_vprobe_") as td:
        out_wav = Path(td) / "probe.wav"
        try:
            _run_tts(
                tts_cmd_template=cmd_template,
                text=VOICE_PROBE_LINE,
                voice_name=voice_id,
                voice_speed=speed,
                out_path=out_wav,
            )
            dur = probe_duration(out_wav)
            if dur <= 0:
                return VoiceCheckResult(voice_id=voice_id, reachable=False, error="Probed TTS output duration <= 0s.")
            return VoiceCheckResult(voice_id=voice_id, reachable=True, error=None)
        except (TTSError, FFmpegError, VerificationError, OSError) as exc:
            return VoiceCheckResult(voice_id=voice_id, reachable=False, error=str(exc))


def _load_character_from_conn(conn: sqlite3.Connection, char_id: str) -> CharacterRecord | None:
    row = conn.execute("SELECT * FROM characters WHERE id = ?;", (char_id,)).fetchone()
    if row is None:
        return None

    assets = {
        r["angle"]: r["path"]
        for r in conn.execute(
            "SELECT angle, path FROM character_assets WHERE character_id = ? ORDER BY angle;",
            (char_id,),
        ).fetchall()
    }
    lanes = tuple(
        r["lane"]
        for r in conn.execute(
            "SELECT lane FROM character_lanes WHERE character_id = ? ORDER BY lane;",
            (char_id,),
        ).fetchall()
    )
    rules = tuple(
        r["rule"]
        for r in conn.execute(
            "SELECT rule FROM character_rules WHERE character_id = ? ORDER BY seq;",
            (char_id,),
        ).fetchall()
    )
    fallbacks = tuple(
        FallbackRecord(
            seq=int(r["seq"]),
            voice_id=r["voice_id"],
            voice_name=r["voice_name"],
            scope=r["scope"],
            approved_by=r["approved_by"],
            approved_on=r["approved_on"],
            note=r["note"],
        )
        for r in conn.execute(
            "SELECT * FROM character_fallbacks WHERE character_id = ? ORDER BY seq;",
            (char_id,),
        ).fetchall()
    )
    return CharacterRecord(
        id=row["id"],
        name=row["name"],
        gender=row["gender"],
        avatar_kind=row["avatar_kind"],
        voice_provider=row["voice_provider"],
        voice_id=row["voice_id"],
        voice_name=row["voice_name"],
        voice_gender=row["voice_gender"],
        accent_text=row["accent_text"],
        accent_tag=row["accent_tag"],
        canon=bool(row["canon"]),
        status=row["status"],
        seed_note=row["seed_note"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        assets=assets,
        lanes=lanes,
        rules=rules,
        fallbacks=fallbacks,
    )


def _normalize_pair_input(
    raw: dict[str, Any],
    *,
    is_import: bool = False,
    canon_flag: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Parse and validate structural fields of a character/pair dict."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return {}, ["Character entry must be a JSON object."]

    cid = raw.get("id")
    if not isinstance(cid, str) or not cid.strip():
        errors.append("Missing or empty character 'id'.")
        cid_val = ""
    else:
        cid_val = cid.strip()
        if not SLUG_RE.match(cid_val):
            errors.append(f"Invalid character id {cid_val!r}; must be a lowercase slug (e.g. 'presenter-alex').")

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("Missing or empty character 'name'.")
        name_val = ""
    else:
        name_val = name.strip()

    gender = raw.get("gender")
    if not isinstance(gender, str) or gender.strip().lower() not in VALID_GENDERS:
        errors.append(f"Invalid character 'gender' {gender!r}; must be 'male' or 'female'.")
        gender_val = ""
    else:
        gender_val = gender.strip().lower()

    raw_lanes = raw.get("lanes")
    lanes_list: list[str] = []
    if not isinstance(raw_lanes, list) or len(raw_lanes) == 0:
        errors.append("'lanes' must be a non-empty array.")
    else:
        for ln in raw_lanes:
            if not isinstance(ln, str) or ln.strip() not in VALID_LANES:
                errors.append(f"Invalid lane {ln!r}; expected one of: {', '.join(VALID_LANES)}.")
            else:
                if ln.strip() not in lanes_list:
                    lanes_list.append(ln.strip())

    # Avatar
    raw_avatar = raw.get("avatar")
    if not isinstance(raw_avatar, dict):
        errors.append("Missing or invalid 'avatar' object.")
        avatar_kind = ""
        assets: dict[str, str] = {}
        rules: list[str] = []
    else:
        ak = raw_avatar.get("kind")
        if not isinstance(ak, str) or not ak.strip():
            errors.append("Missing or empty 'avatar.kind'.")
            avatar_kind = ""
        else:
            avatar_kind = ak.strip()

        raw_assets = raw_avatar.get("assets", {})
        assets = {}
        if raw_assets is None:
            raw_assets = {}
        if not isinstance(raw_assets, dict):
            errors.append("'avatar.assets' must be an object mapping angle -> path.")
        else:
            for angle, pth in raw_assets.items():
                if not isinstance(angle, str) or not angle.strip():
                    errors.append("Asset angle key must be a non-empty string.")
                elif not isinstance(pth, str) or not pth.strip():
                    errors.append(f"Asset path for angle {angle!r} must be a non-empty string.")
                else:
                    assets[angle.strip()] = pth.strip()

        raw_rules = raw_avatar.get("rules", [])
        rules = []
        if raw_rules is None:
            raw_rules = []
        if not isinstance(raw_rules, list):
            errors.append("'avatar.rules' must be an array of strings.")
        else:
            for r in raw_rules:
                if not isinstance(r, str) or not r.strip():
                    errors.append("Each entry in 'avatar.rules' must be a non-empty string.")
                else:
                    rules.append(r.strip())

    # Voice
    raw_voice = raw.get("voice") or {}
    if not isinstance(raw_voice, dict):
        errors.append("'voice' must be an object.")
        raw_voice = {}

    voice_id_raw = raw_voice.get("primary")
    voice_id: str | None = None
    if voice_id_raw is not None:
        if not isinstance(voice_id_raw, str):
            errors.append("'voice.primary' must be a string or null.")
        else:
            cleaned_vid = voice_id_raw.strip()
            # Never store TO CONFIRM placeholders as a real voice id
            if cleaned_vid and "to confirm" not in cleaned_vid.lower():
                voice_id = cleaned_vid

    voice_name_raw = raw_voice.get("primary_name")
    voice_name = voice_name_raw.strip() if isinstance(voice_name_raw, str) and voice_name_raw.strip() else None

    voice_provider_raw = raw_voice.get("provider")
    voice_provider: str | None = None
    if voice_id is not None:
        voice_provider = (
            voice_provider_raw.strip()
            if isinstance(voice_provider_raw, str) and voice_provider_raw.strip()
            else extract_voice_provider(voice_id)
        )

    vg_raw = raw_voice.get("gender")
    voice_gender: str | None = None
    if vg_raw is not None:
        if not isinstance(vg_raw, str) or vg_raw.strip().lower() not in VALID_GENDERS:
            errors.append(f"Invalid 'voice.gender' {vg_raw!r}; must be 'male' or 'female'.")
        else:
            voice_gender = vg_raw.strip().lower()

    # Gender consistency: whenever voice_id is set, voice_gender is required and must match gender
    if voice_id is not None:
        if voice_gender is None:
            errors.append(
                f"Character '{cid_val}': 'voice.gender' (--voice-gender) is required whenever a voice id ({voice_id!r}) is supplied."
            )
        elif gender_val and voice_gender != gender_val:
            errors.append(
                f"Gender mismatch for character '{cid_val}': character gender is '{gender_val}' "
                f"but voice_gender is '{voice_gender}'."
            )
    elif voice_gender is not None and gender_val and voice_gender != gender_val:
        errors.append(
            f"Gender mismatch for character '{cid_val}': character gender is '{gender_val}' "
            f"but voice_gender is '{voice_gender}'."
        )

    accent_text, accent_tag, acc_errs = normalize_accent(raw_voice.get("accent"), raw_voice.get("accent_tag"))
    errors.extend(acc_errs)

    # Fallbacks
    raw_fbs = raw_voice.get("fallbacks", [])
    fallbacks: list[FallbackRecord] = []
    if raw_fbs is None:
        raw_fbs = []
    if not isinstance(raw_fbs, list):
        errors.append("'voice.fallbacks' must be an array.")
    else:
        for seq_idx, fb_raw in enumerate(raw_fbs, start=1):
            if not isinstance(fb_raw, dict):
                errors.append(f"voice.fallbacks[{seq_idx - 1}] must be an object.")
                continue
            fb_vid = fb_raw.get("voice") or fb_raw.get("voice_id")
            if not isinstance(fb_vid, str) or not fb_vid.strip():
                errors.append(f"voice.fallbacks[{seq_idx - 1}].voice must be a non-empty string.")
                continue
            fb_vname = fb_raw.get("voice_name")
            fb_scope = str(fb_raw.get("scope") or "all-lanes").strip() or "all-lanes"
            fb_by = fb_raw.get("approved_by")
            fb_on = fb_raw.get("approved_on")
            fb_note = fb_raw.get("note")

            by_clean = fb_by.strip() if isinstance(fb_by, str) and fb_by.strip() else None
            on_clean = fb_on.strip() if isinstance(fb_on, str) and fb_on.strip() else None
            if (by_clean is None) != (on_clean is None):
                errors.append(
                    f"voice.fallbacks[{seq_idx - 1}] ({fb_vid}): approval requires BOTH 'approved_by' and 'approved_on'."
                )
            # Explicit active flag without approval is a hard error (v2.1 fallback discipline / Test 20)
            marked_active = fb_raw.get("active") is True or str(fb_raw.get("status") or "").strip().lower() == "active"
            if marked_active and not (by_clean and on_clean):
                errors.append(
                    f"Fallback '{fb_vid}' is marked active without human approval "
                    "(both 'approved_by' and 'approved_on' are required)."
                )

            fallbacks.append(
                FallbackRecord(
                    seq=seq_idx,
                    voice_id=fb_vid.strip(),
                    voice_name=fb_vname.strip() if isinstance(fb_vname, str) and fb_vname.strip() else None,
                    scope=fb_scope,
                    approved_by=by_clean,
                    approved_on=on_clean,
                    note=fb_note.strip() if isinstance(fb_note, str) and fb_note.strip() else None,
                )
            )

    # Canon gate
    raw_canon = raw.get("canon")
    if raw_canon is not None and not isinstance(raw_canon, bool):
        errors.append("'canon' must be a boolean if provided.")
        raw_canon = None

    if is_import:
        if canon_flag is not None:
            canon_val = bool(canon_flag)
        elif raw_canon is not None:
            canon_val = bool(raw_canon)
        else:
            canon_val = "behind-the-mask" in lanes_list
    else:
        canon_val = bool(canon_flag) if canon_flag is not None else bool(raw_canon)
        if "behind-the-mask" in lanes_list and not canon_val:
            errors.append(
                "Canon gate: lane 'behind-the-mask' requires explicit --canon (or \"canon\": true in file). "
                "Show canon is deliberate, never a default."
            )

    # Lifecycle status & seed note
    raw_status = raw.get("status")
    seed_note: str | None = None
    lifecycle = "active"
    if isinstance(raw_status, str) and raw_status.strip():
        st_clean = raw_status.strip()
        if st_clean.lower() == "retired":
            lifecycle = "retired"
            if is_import:
                seed_note = raw.get("seed_note") if isinstance(raw.get("seed_note"), str) else None
        else:
            lifecycle = "active"
            if is_import and st_clean.lower() != "active":
                seed_note = st_clean
    if isinstance(raw.get("seed_note"), str) and raw["seed_note"].strip():
        seed_note = raw["seed_note"].strip()

    normalized = {
        "id": cid_val,
        "name": name_val,
        "gender": gender_val,
        "avatar_kind": avatar_kind,
        "voice_provider": voice_provider,
        "voice_id": voice_id,
        "voice_name": voice_name,
        "voice_gender": voice_gender,
        "accent_text": accent_text,
        "accent_tag": accent_tag,
        "canon": canon_val,
        "status": lifecycle,
        "seed_note": seed_note,
        "assets": assets,
        "lanes": lanes_list,
        "rules": rules,
        "fallbacks": fallbacks,
    }
    return normalized, errors


def _cross_check_voice_gender(
    conn: sqlite3.Connection,
    voice_id: str,
    voice_gender: str,
    *,
    exclude_char_id: str | None = None,
) -> str | None:
    if exclude_char_id:
        row = conn.execute(
            "SELECT id, voice_gender FROM characters WHERE voice_id = ? AND voice_gender IS NOT NULL AND id != ? LIMIT 1;",
            (voice_id, exclude_char_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id, voice_gender FROM characters WHERE voice_id = ? AND voice_gender IS NOT NULL LIMIT 1;",
            (voice_id,),
        ).fetchone()
    if row is not None and row["voice_gender"] != voice_gender:
        return (
            f"Voice gender conflict: voice_id '{voice_id}' is already registered as "
            f"'{row['voice_gender']}' on character '{row['id']}', cannot register as '{voice_gender}'."
        )
    return None


def _write_character_rows(
    conn: sqlite3.Connection,
    norm: dict[str, Any],
    *,
    replace_existing: bool = False,
) -> None:
    now = _utc_now_iso()
    cid = norm["id"]
    created_at = now
    if replace_existing:
        prev = conn.execute("SELECT created_at FROM characters WHERE id = ?;", (cid,)).fetchone()
        if prev is not None:
            created_at = prev["created_at"]
        conn.execute("DELETE FROM character_assets WHERE character_id = ?;", (cid,))
        conn.execute("DELETE FROM character_lanes WHERE character_id = ?;", (cid,))
        conn.execute("DELETE FROM character_rules WHERE character_id = ?;", (cid,))
        conn.execute("DELETE FROM character_fallbacks WHERE character_id = ?;", (cid,))
        conn.execute("DELETE FROM characters WHERE id = ?;", (cid,))

    conn.execute(
        """
        INSERT INTO characters (
          id, name, gender, avatar_kind,
          voice_provider, voice_id, voice_name, voice_gender,
          accent_text, accent_tag, canon, status, seed_note,
          created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            cid,
            norm["name"],
            norm["gender"],
            norm["avatar_kind"],
            norm["voice_provider"],
            norm["voice_id"],
            norm["voice_name"],
            norm["voice_gender"],
            norm["accent_text"],
            norm["accent_tag"],
            1 if norm["canon"] else 0,
            norm["status"],
            norm["seed_note"],
            created_at,
            now,
        ),
    )
    for angle, path in norm["assets"].items():
        conn.execute(
            "INSERT INTO character_assets (character_id, angle, path) VALUES (?, ?, ?);",
            (cid, angle, path),
        )
    for lane in norm["lanes"]:
        conn.execute(
            "INSERT INTO character_lanes (character_id, lane) VALUES (?, ?);",
            (cid, lane),
        )
    for seq_idx, rule in enumerate(norm["rules"], start=1):
        conn.execute(
            "INSERT INTO character_rules (character_id, seq, rule) VALUES (?, ?, ?);",
            (cid, seq_idx, rule),
        )
    for fb in norm["fallbacks"]:
        conn.execute(
            """
            INSERT INTO character_fallbacks (
              character_id, seq, voice_id, voice_name, scope, approved_by, approved_on, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                cid,
                fb.seq,
                fb.voice_id,
                fb.voice_name,
                fb.scope,
                fb.approved_by,
                fb.approved_on,
                fb.note,
            ),
        )


def add_character(
    raw_pair: dict[str, Any],
    *,
    db_path: Path | None = None,
    asset_root: Path | None = None,
    extra_asset_roots: Sequence[Path] = (),
    tts_cmd: str | None = None,
    canon_flag: bool | None = None,
) -> tuple[CharacterRecord, list[str]]:
    """Validate and register a single character atomically in SQLite.

    Any validation error aborts with BankValidationError and writes NOTHING.
    Returns (CharacterRecord, notices/warnings).
    """
    resolved_db = resolve_bank_db_path(db_path)
    root = asset_root.resolve() if asset_root is not None else default_asset_root(resolved_db)

    norm, errors = _normalize_pair_input(raw_pair, is_import=False, canon_flag=canon_flag)
    notices: list[str] = []

    conn = _connect(resolved_db)
    try:
        # 1. Identity uniqueness (including retired records)
        if norm.get("id"):
            dup_id = conn.execute("SELECT id, status FROM characters WHERE id = ?;", (norm["id"],)).fetchone()
            if dup_id is not None:
                errors.append(
                    f"Duplicate character id '{norm['id']}' (already exists with status '{dup_id['status']}'; ids are never recycled)."
                )
        if norm.get("name"):
            dup_name = conn.execute(
                "SELECT id, name FROM characters WHERE name = ? COLLATE NOCASE;",
                (norm["name"],),
            ).fetchone()
            if dup_name is not None:
                errors.append(
                    f"Duplicate display name {norm['name']!r} (already used by character '{dup_name['id']}')."
                )

        # 2. Cross-record voice gender consistency
        if norm.get("voice_id") and norm.get("voice_gender"):
            cross_err = _cross_check_voice_gender(conn, norm["voice_id"], norm["voice_gender"])
            if cross_err:
                errors.append(cross_err)

        # 3. Avatar assets existence & media probe
        if norm.get("avatar_kind") and norm["avatar_kind"] != "none" and not norm.get("assets"):
            errors.append(
                f"Character '{norm.get('id')}' with avatar_kind={norm['avatar_kind']!r} must declare at least one asset "
                "(only avatar_kind='none' may declare zero assets)."
            )
        for angle, pth in (norm.get("assets") or {}).items():
            _, probe_err = _probe_asset_file(pth, angle, root, extra_asset_roots)
            if probe_err:
                errors.append(probe_err)

        # 4. Voice reachability (primary + fallbacks) via existing TTS template
        if norm.get("voice_id"):
            vc = probe_voice_reachable(norm["voice_id"], tts_cmd=tts_cmd)
            if not vc.reachable:
                errors.append(f"Primary voice '{norm['voice_id']}' failed TTS reachability probe: {vc.error}")
        else:
            notices.append(
                f"Character '{norm.get('id')}' registered uncast (voice_id is NULL); "
                "run `cutforge bank set-voice` before selecting for production."
            )

        for fb in norm.get("fallbacks") or []:
            fc = probe_voice_reachable(fb.voice_id, tts_cmd=tts_cmd)
            if not fc.reachable:
                errors.append(f"Fallback voice '{fb.voice_id}' failed TTS reachability probe: {fc.error}")
            if not fb.is_approved:
                notices.append(
                    f"Fallback #{fb.seq} '{fb.voice_id}' recorded as INERT (unapproved — no approved_by/approved_on)."
                )

        if norm.get("accent_text") and norm.get("accent_tag"):
            notices.append(f"Accent normalized: {norm['accent_text']!r} -> tag '{norm['accent_tag']}'.")

        if errors:
            raise BankValidationError(
                "Character registration rejected (nothing written):\n  - " + "\n  - ".join(errors)
            )

        with conn:
            _write_character_rows(conn, norm, replace_existing=False)

        record = _load_character_from_conn(conn, norm["id"])
        assert record is not None
        return record, notices
    finally:
        conn.close()


def set_character_voice(
    char_id: str,
    *,
    voice_id: str,
    voice_gender: str,
    voice_name: str | None = None,
    db_path: Path | None = None,
    tts_cmd: str | None = None,
) -> CharacterRecord:
    """Validate and set/replace a character's primary voice in SQLite."""
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, char_id)
        if rec is None:
            raise BankError(f"Character '{char_id}' not found in bank.")

        errors: list[str] = []
        vid = voice_id.strip() if isinstance(voice_id, str) else ""
        if not vid or "to confirm" in vid.lower():
            errors.append("A valid concrete voice_id is required (never a TO CONFIRM placeholder).")

        vg = voice_gender.strip().lower() if isinstance(voice_gender, str) else ""
        if vg not in VALID_GENDERS:
            errors.append(f"Invalid voice_gender {voice_gender!r}; must be 'male' or 'female'.")
        elif vg != rec.gender:
            errors.append(
                f"Gender mismatch for '{char_id}': character gender is '{rec.gender}' "
                f"but voice_gender is '{vg}'."
            )

        if vid and vg in VALID_GENDERS:
            cross_err = _cross_check_voice_gender(conn, vid, vg, exclude_char_id=char_id)
            if cross_err:
                errors.append(cross_err)

        if vid and not errors:
            vc = probe_voice_reachable(vid, tts_cmd=tts_cmd)
            if not vc.reachable:
                errors.append(f"Voice '{vid}' failed TTS reachability probe: {vc.error}")

        if errors:
            raise BankValidationError("set-voice rejected:\n  - " + "\n  - ".join(errors))

        now = _utc_now_iso()
        new_vname = voice_name.strip() if isinstance(voice_name, str) and voice_name.strip() else rec.voice_name
        with conn:
            conn.execute(
                """
                UPDATE characters
                SET voice_provider = ?, voice_id = ?, voice_name = ?, voice_gender = ?, updated_at = ?
                WHERE id = ?;
                """,
                (extract_voice_provider(vid), vid, new_vname, vg, now, char_id),
            )
        updated = _load_character_from_conn(conn, char_id)
        assert updated is not None
        return updated
    finally:
        conn.close()


def retire_character(char_id: str, *, db_path: Path | None = None) -> CharacterRecord:
    """Mark a character retired (kept in DB for audit, never selectable)."""
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, char_id)
        if rec is None:
            raise BankError(f"Character '{char_id}' not found in bank.")
        now = _utc_now_iso()
        with conn:
            conn.execute(
                "UPDATE characters SET status = 'retired', updated_at = ? WHERE id = ?;",
                (now, char_id),
            )
        updated = _load_character_from_conn(conn, char_id)
        assert updated is not None
        return updated
    finally:
        conn.close()


def get_character(char_id: str, *, db_path: Path | None = None) -> CharacterRecord:
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, char_id)
        if rec is None:
            raise BankError(f"Character '{char_id}' not found in bank.")
        return rec
    finally:
        conn.close()


def _compute_quick_readiness(
    conn: sqlite3.Connection,
    rec: CharacterRecord,
    asset_root: Path,
) -> str:
    """Return computed readiness from last `bank check` or lightweight inspection."""
    meta_row = conn.execute(
        "SELECT value FROM bank_meta WHERE key = ?;",
        (f"last_check:{rec.id}",),
    ).fetchone()
    if meta_row is not None:
        try:
            data = json.loads(meta_row["value"])
            if data.get("updated_at") == rec.updated_at and isinstance(data.get("readiness"), str):
                return data["readiness"]
        except json.JSONDecodeError:
            pass
    if rec.voice_id is None:
        return "uncast"
    if rec.avatar_kind != "none":
        if not rec.assets:
            return "incomplete"
        for pth in rec.assets.values():
            if not _resolve_asset_path(pth, asset_root).is_file():
                return "incomplete"
    return "complete"


def list_characters(
    *,
    db_path: Path | None = None,
    include_retired: bool = False,
    asset_root: Path | None = None,
) -> list[tuple[CharacterRecord, str]]:
    """List characters from SQLite with their computed readiness."""
    resolved_db = resolve_bank_db_path(db_path)
    root = asset_root.resolve() if asset_root is not None else default_asset_root(resolved_db)
    conn = _connect(resolved_db)
    try:
        if include_retired:
            rows = conn.execute("SELECT id FROM characters ORDER BY canon DESC, id;").fetchall()
        else:
            rows = conn.execute(
                "SELECT id FROM characters WHERE status = 'active' ORDER BY canon DESC, id;"
            ).fetchall()
        result: list[tuple[CharacterRecord, str]] = []
        for r in rows:
            rec = _load_character_from_conn(conn, r["id"])
            if rec is not None:
                readiness = _compute_quick_readiness(conn, rec, root)
                result.append((rec, readiness))
        return result
    finally:
        conn.close()


def export_registry(
    out_path: Path,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Export the full DB (including retired records) to the canonical JSON registry format."""
    resolved_db = resolve_bank_db_path(db_path)
    conn = _connect(resolved_db)
    try:
        rows = conn.execute("SELECT id FROM characters ORDER BY canon DESC, id;").fetchall()
        pairs: list[dict[str, Any]] = []
        for r in rows:
            rec = _load_character_from_conn(conn, r["id"])
            if rec is not None:
                pairs.append(rec.to_pair_dict())
    finally:
        conn.close()

    payload = {"version": 1, "pairs": pairs}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{out_path}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return payload


@dataclass(frozen=True)
class ImportReport:
    imported_ids: tuple[str, ...]
    updated_ids: tuple[str, ...]
    skipped_errors: tuple[str, ...]
    warnings: tuple[str, ...]


def import_registry(
    registry_path: Path,
    *,
    db_path: Path | None = None,
    update: bool = False,
    asset_root: Path | None = None,
    tts_cmd: str | None = None,
    probe_tts: bool = False,
) -> ImportReport:
    """Import a JSON registry (`{"version": 1, "pairs": [...]}`) into SQLite.

    Asset existence and TTS probes are reported as warnings (never blockers).
    Duplicates and hard validation errors are rejected per-pair while the rest imports.
    """
    resolved_reg = registry_path.resolve()
    if not resolved_reg.is_file():
        raise BankError(f"Registry file not found: {resolved_reg}")
    try:
        data = json.loads(resolved_reg.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BankError(f"Invalid JSON in registry {resolved_reg}: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("pairs"), list):
        raise BankError(f"Registry {resolved_reg} must be an object with a 'pairs' array.")

    resolved_db = resolve_bank_db_path(db_path)
    root = asset_root.resolve() if asset_root is not None else default_asset_root(resolved_db)

    imported: list[str] = []
    updated: list[str] = []
    skipped_errors: list[str] = []
    warnings: list[str] = []

    conn = _connect(resolved_db)
    try:
        for idx, raw_pair in enumerate(data["pairs"]):
            norm, errs = _normalize_pair_input(raw_pair, is_import=True)
            cid = norm.get("id") or f"pairs[{idx}]"

            if errs:
                skipped_errors.append(f"{cid}: " + "; ".join(errs))
                continue

            existing_id = conn.execute("SELECT id FROM characters WHERE id = ?;", (cid,)).fetchone()
            existing_name = conn.execute(
                "SELECT id FROM characters WHERE name = ? COLLATE NOCASE AND id != ?;",
                (norm["name"], cid),
            ).fetchone()

            if existing_name is not None:
                skipped_errors.append(
                    f"{cid}: duplicate display name {norm['name']!r} already used by '{existing_name['id']}'."
                )
                continue

            if existing_id is not None and not update:
                skipped_errors.append(f"{cid}: duplicate character id already exists (use --update to replace).")
                continue

            if norm["voice_id"] and norm["voice_gender"]:
                cross_err = _cross_check_voice_gender(
                    conn,
                    norm["voice_id"],
                    norm["voice_gender"],
                    exclude_char_id=cid if update else None,
                )
                if cross_err:
                    skipped_errors.append(f"{cid}: {cross_err}")
                    continue

            # Import-only relaxation: asset existence and TTS probe are warnings, not blockers
            for angle, pth in norm["assets"].items():
                _, probe_err = _probe_asset_file(pth, angle, root, (resolved_reg.parent,))
                if probe_err:
                    warnings.append(f"{cid}: {probe_err} (imported as incomplete)")

            if probe_tts and norm["voice_id"]:
                vc = probe_voice_reachable(norm["voice_id"], tts_cmd=tts_cmd)
                if not vc.reachable:
                    warnings.append(f"{cid}: voice '{norm['voice_id']}' unreachable during import: {vc.error}")

            with conn:
                _write_character_rows(conn, norm, replace_existing=(existing_id is not None and update))

            if existing_id is not None and update:
                updated.append(cid)
            else:
                imported.append(cid)

        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO bank_meta (key, value) VALUES ('seed_source', ?);",
                (str(resolved_reg),),
            )
    finally:
        conn.close()

    return ImportReport(
        imported_ids=tuple(imported),
        updated_ids=tuple(updated),
        skipped_errors=tuple(skipped_errors),
        warnings=tuple(warnings),
    )


def _extract_check_frame(media_path: Path, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = Path(f"{out_png}.tmp.png")
    run_ffmpeg(
        [
            "-i",
            str(media_path),
            "-frames:v",
            "1",
            "-f",
            "image2",
            str(tmp_png),
        ],
        description=f"extract bank check frame for {media_path.name}",
    )
    if not tmp_png.is_file() or tmp_png.stat().st_size == 0:
        raise VerificationError(f"Empty check frame generated for {media_path}")
    os.replace(tmp_png, out_png)
    return out_png


def check_bank(
    *,
    db_path: Path | None = None,
    character_id: str | None = None,
    asset_root: Path | None = None,
    check_frames_dir: Path | None = None,
    tts_cmd: str | None = None,
    lane: str | None = None,
    include_retired: bool = False,
) -> list[CharacterCheckOutcome]:
    """Run full asset probe, TTS chain check, and check-frame extraction over DB records."""
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    root = asset_root.resolve() if asset_root is not None else default_asset_root(resolved_db)
    frames_root = check_frames_dir.resolve() if check_frames_dir is not None else default_check_frames_dir(resolved_db)

    conn = _connect(resolved_db)
    try:
        if character_id is not None:
            rec = _load_character_from_conn(conn, character_id)
            if rec is None:
                raise BankError(f"Character '{character_id}' not found in bank.")
            records = [rec]
        else:
            q = "SELECT id FROM characters ORDER BY canon DESC, id;" if include_retired else (
                "SELECT id FROM characters WHERE status = 'active' ORDER BY canon DESC, id;"
            )
            records = [
                r_obj
                for r in conn.execute(q).fetchall()
                if (r_obj := _load_character_from_conn(conn, r["id"])) is not None
            ]

        outcomes: list[CharacterCheckOutcome] = []
        for rec in records:
            errors: list[str] = []
            warnings: list[str] = []
            extracted: list[str] = []
            voice_chain: list[dict[str, Any]] = []
            active_voice: str | None = None
            fallback_used: FallbackRecord | None = None

            # 1. Cross-record gender consistency
            if rec.voice_id and rec.voice_gender:
                if rec.voice_gender != rec.gender:
                    errors.append(f"Gender mismatch: character '{rec.gender}' vs voice '{rec.voice_gender}'.")
                cross_err = _cross_check_voice_gender(conn, rec.voice_id, rec.voice_gender, exclude_char_id=rec.id)
                if cross_err:
                    errors.append(cross_err)

            # 2. Asset probes + same-person check-frame extraction
            assets_ok = True
            if rec.avatar_kind != "none" and not rec.assets:
                assets_ok = False
                errors.append(f"No avatar assets declared for avatar_kind='{rec.avatar_kind}'.")
            for angle, pth in rec.assets.items():
                resolved_asset, probe_err = _probe_asset_file(pth, angle, root)
                if probe_err or resolved_asset is None:
                    assets_ok = False
                    errors.append(probe_err or f"Asset '{angle}' missing.")
                    continue
                frame_out = frames_root / rec.id / f"{angle}.png"
                try:
                    _extract_check_frame(resolved_asset, frame_out)
                    extracted.append(str(frame_out))
                except (FFmpegError, VerificationError) as exc:
                    assets_ok = False
                    errors.append(f"Frame extraction failed for angle '{angle}': {exc}")

            # 3. TTS reachability chain: primary, then approved fallbacks
            if rec.voice_id is None:
                warnings.append("No primary voice cast yet (voice_id is NULL).")
            else:
                prim_res = probe_voice_reachable(rec.voice_id, tts_cmd=tts_cmd)
                voice_chain.append(
                    {
                        "role": "primary",
                        "voice_id": rec.voice_id,
                        "reachable": prim_res.reachable,
                        "error": prim_res.error,
                    }
                )
                if prim_res.reachable:
                    active_voice = rec.voice_id
                else:
                    warnings.append(f"Primary voice '{rec.voice_id}' unreachable: {prim_res.error}")

                for fb in rec.fallbacks:
                    if not fb.is_approved:
                        voice_chain.append(
                            {
                                "role": f"fallback#{fb.seq}",
                                "voice_id": fb.voice_id,
                                "approved": False,
                                "reachable": None,
                                "status": "inert_unapproved",
                            }
                        )
                        continue
                    if lane and not fb.covers_lane(lane):
                        voice_chain.append(
                            {
                                "role": f"fallback#{fb.seq}",
                                "voice_id": fb.voice_id,
                                "approved": True,
                                "scope": fb.scope,
                                "reachable": None,
                                "status": "out_of_scope",
                            }
                        )
                        continue
                    fb_res = probe_voice_reachable(fb.voice_id, tts_cmd=tts_cmd)
                    voice_chain.append(
                        {
                            "role": f"fallback#{fb.seq}",
                            "voice_id": fb.voice_id,
                            "approved": True,
                            "approved_by": fb.approved_by,
                            "approved_on": fb.approved_on,
                            "scope": fb.scope,
                            "reachable": fb_res.reachable,
                            "error": fb_res.error,
                        }
                    )
                    if active_voice is None and fb_res.reachable:
                        active_voice = fb.voice_id
                        fallback_used = fb

                if active_voice is None:
                    errors.append(
                        f"Voice chain unavailable for '{rec.id}': primary '{rec.voice_id}' unreachable "
                        "and no approved fallback voice is reachable."
                    )

            # 4. Computed readiness (never stored in characters.status)
            if rec.voice_id is None:
                readiness = "uncast"
            elif not assets_ok:
                readiness = "incomplete"
            elif active_voice is None:
                readiness = "voice_unavailable"
            elif errors:
                readiness = "error"
            else:
                readiness = "ready"

            # Record last check outcome in bank_meta for `bank list` display
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO bank_meta (key, value) VALUES (?, ?);",
                    (
                        f"last_check:{rec.id}",
                        json.dumps(
                            {
                                "readiness": readiness,
                                "checked_at": _utc_now_iso(),
                                "updated_at": rec.updated_at,
                                "active_voice": active_voice,
                                "frames": extracted,
                            }
                        ),
                    ),
                )

            outcomes.append(
                CharacterCheckOutcome(
                    character_id=rec.id,
                    name=rec.name,
                    lifecycle=rec.status,
                    readiness=readiness,
                    errors=tuple(errors),
                    warnings=tuple(warnings),
                    active_voice=active_voice,
                    fallback_used=fallback_used,
                    extracted_frames=tuple(extracted),
                    voice_chain=tuple(voice_chain),
                )
            )
        return outcomes
    finally:
        conn.close()


def validate_registry_json(
    registry_path: Path,
    *,
    asset_root: Path | None = None,
    require_assets: bool = False,
) -> tuple[list[str], list[str]]:
    """Validate a JSON registry file or single pair file (useful for auditing/pre-import checks)."""
    resolved = registry_path.resolve()
    if not resolved.is_file():
        return [f"File not found: {resolved}"], []
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON in {resolved}: {exc}"], []

    pairs = data.get("pairs") if isinstance(data, dict) and isinstance(data.get("pairs"), list) else [data]
    root = asset_root.resolve() if asset_root is not None else resolved.parent.parent
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    voice_genders: dict[str, tuple[str, str]] = {}

    for idx, raw_pair in enumerate(pairs):
        norm, p_errs = _normalize_pair_input(raw_pair, is_import=True)
        cid = norm.get("id") or f"pairs[{idx}]"
        for e in p_errs:
            errors.append(f"{cid}: {e}")
        if norm.get("id"):
            if norm["id"] in seen_ids:
                errors.append(f"{cid}: duplicate id in registry.")
            seen_ids.add(norm["id"])
        if norm.get("name"):
            nm_low = norm["name"].lower()
            if nm_low in seen_names:
                errors.append(f"{cid}: duplicate display name {norm['name']!r}.")
            seen_names.add(nm_low)
        if norm.get("voice_id") and norm.get("voice_gender"):
            prev = voice_genders.get(norm["voice_id"])
            if prev and prev[1] != norm["voice_gender"]:
                errors.append(
                    f"{cid}: voice_id '{norm['voice_id']}' gender '{norm['voice_gender']}' "
                    f"conflicts with '{prev[0]}' ('{prev[1]}')."
                )
            else:
                voice_genders[norm["voice_id"]] = (cid, norm["voice_gender"])

        for angle, pth in (norm.get("assets") or {}).items():
            _, probe_err = _probe_asset_file(pth, angle, root, (resolved.parent,))
            if probe_err:
                if require_assets:
                    errors.append(f"{cid}: {probe_err}")
                else:
                    warnings.append(f"{cid}: {probe_err}")

    return errors, warnings


def resolve_presenter_from_db(
    presenter_id: str,
    *,
    lane: str | None = None,
    db_path: Path | None = None,
    search_roots: Sequence[Path] = (),
    asset_root: Path | None = None,
    tts_cmd: str | None = None,
    check_tts: bool = True,
) -> ResolvedPresenter:
    """Resolve and validate a banked presenter strictly from SQLite `bank/bank.db`.

    Enforces:
      - DB must exist (never falls back to JSON)
      - Retired character -> refused with clear "retired" error
      - Uncast / incomplete character (missing/unprobeable asset) -> refused
      - Fallback discipline: if primary voice is unreachable, only an approved fallback
        covering `lane` may be used; otherwise production HOLDS (BankHoldError).
      - Warns when pair is non-ready (e.g. check-frames not yet extracted).
    """
    resolved_db = resolve_bank_db_path(db_path, search_roots=search_roots, require_exists=True)
    root = asset_root.resolve() if asset_root is not None else default_asset_root(resolved_db)
    frames_root = default_check_frames_dir(resolved_db)

    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, presenter_id)
        if rec is None:
            raise BankError(
                f"Presenter '{presenter_id}' not found in bank database ({resolved_db}). "
                "Register it with `cutforge bank add-character` or import a registry first."
            )

        if rec.status == "retired":
            raise BankError(
                f"Presenter '{presenter_id}' ({rec.name}) is retired and cannot be selected for production."
            )

        if rec.voice_id is None:
            raise BankValidationError(
                f"Presenter '{presenter_id}' ({rec.name}) is incomplete (uncast: voice_id is NULL). "
                f"Complete casting with `cutforge bank set-voice {presenter_id} --voice ... --voice-gender {rec.gender}`."
            )

        if rec.voice_gender != rec.gender:
            raise BankValidationError(
                f"Presenter '{presenter_id}' has mismatched gender ('{rec.gender}') and voice_gender ('{rec.voice_gender}')."
            )

        # Verify lane compatibility (warn if outside declared lanes)
        warnings: list[str] = []
        if lane and rec.lanes and lane not in rec.lanes:
            warnings.append(
                f"Presenter '{presenter_id}' is cast for lanes {list(rec.lanes)}, used in lane '{lane}'."
            )

        # Verify assets exist and probe valid (refuse incomplete pairs)
        resolved_assets: dict[str, Path] = {}
        if rec.avatar_kind != "none" and not rec.assets:
            raise BankValidationError(
                f"Presenter '{presenter_id}' is incomplete: avatar_kind='{rec.avatar_kind}' has zero assets."
            )
        for angle, pth in rec.assets.items():
            resolved_asset, probe_err = _probe_asset_file(pth, angle, root, search_roots)
            if probe_err or resolved_asset is None:
                raise BankValidationError(
                    f"Presenter '{presenter_id}' is incomplete: {probe_err}"
                )
            resolved_assets[angle] = resolved_asset

        # Voice reachability + fallback discipline
        selected_voice = rec.voice_id
        fallback_used: FallbackRecord | None = None

        if check_tts:
            prim = probe_voice_reachable(rec.voice_id, tts_cmd=tts_cmd)
            if not prim.reachable:
                # Primary voice is down -> search approved fallbacks covering lane
                approved_attempted: list[str] = []
                inert_count = 0
                for fb in rec.fallbacks:
                    if not fb.is_approved:
                        inert_count += 1
                        continue
                    if not fb.covers_lane(lane):
                        continue
                    approved_attempted.append(fb.voice_id)
                    fb_res = probe_voice_reachable(fb.voice_id, tts_cmd=tts_cmd)
                    if fb_res.reachable:
                        selected_voice = fb.voice_id
                        fallback_used = fb
                        warnings.append(
                            f"Primary voice '{rec.voice_id}' unreachable; using approved fallback "
                            f"'{fb.voice_id}' (approved by {fb.approved_by} on {fb.approved_on}, scope={fb.scope})."
                        )
                        break

                if fallback_used is None:
                    detail = (
                        f"Checked approved fallback(s) {approved_attempted}, none reachable."
                        if approved_attempted
                        else f"No approved fallback voice on record for lane '{lane or 'any'}' "
                        f"({inert_count} unapproved/inert fallback(s) ignored — silent voice swaps are prohibited)."
                    )
                    raise BankHoldError(
                        f"PRODUCTION HOLD for presenter '{presenter_id}': primary voice '{rec.voice_id}' "
                        f"is unreachable ({prim.error}). {detail}"
                    )

        # Check readiness: ready requires check-frames extracted for every visual angle
        all_frames_present = all(
            (frames_root / rec.id / f"{angle}.png").is_file()
            for angle in rec.assets
        )
        readiness = "ready" if all_frames_present else "complete"
        if readiness != "ready":
            warnings.append(
                f"Presenter '{presenter_id}' is not yet 'ready' (check-frames not extracted); "
                f"run `cutforge bank check --id {presenter_id}` for same-person frame verification."
            )

        return ResolvedPresenter(
            character=rec,
            voice_id=selected_voice,
            fallback_used=fallback_used,
            readiness=readiness,
            warnings=tuple(warnings),
            resolved_assets=resolved_assets,
            db_path=resolved_db,
        )
    finally:
        conn.close()


def format_character_detail(rec: CharacterRecord, *, readiness: str | None = None) -> str:
    """Human-readable detail view for `cutforge bank show <id>`."""
    lines = [
        f"Character: {rec.name} ({rec.id})",
        "=" * 64,
        f"Lifecycle:      {rec.status}" + (f"  [readiness: {readiness}]" if readiness else ""),
        f"Canon:          {'YES (show canon)' if rec.canon else 'no'}",
        f"Gender:         {rec.gender}",
        f"Lanes:          {', '.join(rec.lanes)}",
        f"Avatar kind:    {rec.avatar_kind}",
        f"Voice ID:       {rec.voice_id or '(UNCAST — NULL)'}",
        f"Voice name:     {rec.voice_name or '(none)'}",
        f"Voice provider: {rec.voice_provider or '(none)'}",
        f"Voice gender:   {rec.voice_gender or '(none)'}",
        f"Accent:         {rec.accent_text or '(none)'}" + (f"  [tag: {rec.accent_tag}]" if rec.accent_tag else ""),
        f"Created (UTC):  {rec.created_at}",
        f"Updated (UTC):  {rec.updated_at}",
    ]
    if rec.seed_note:
        lines.append(f"Seed note:      {rec.seed_note}")

    lines.append("")
    lines.append("Assets:")
    if rec.assets:
        for angle, pth in rec.assets.items():
            lines.append(f"  - {angle}: {pth}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Rules:")
    if rec.rules:
        for idx, rule in enumerate(rec.rules, start=1):
            lines.append(f"  {idx}. {rule}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Fallback Chain:")
    if rec.fallbacks:
        for fb in rec.fallbacks:
            approval = (
                f"APPROVED by {fb.approved_by} on {fb.approved_on} (scope: {fb.scope})"
                if fb.is_approved
                else f"INERT (unapproved; scope: {fb.scope})"
            )
            note_part = f" — {fb.note}" if fb.note else ""
            lines.append(f"  {fb.seq}. {fb.voice_id} ({fb.voice_name or 'unnamed'}) | {approval}{note_part}")
    else:
        lines.append("  (none)")

    return "\n".join(lines) + "\n"
