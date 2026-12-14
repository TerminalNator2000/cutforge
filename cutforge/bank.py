"""Voice & Avatar Bank + SQLite Character Registry (CutForge v2.1 / v2.2).

SQLite (`bank/bank.db`, stdlib sqlite3 only) is the system of record.
JSON (`bank/bank.example.json` / exported `bank/bank.json`) is import/export only.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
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
  voice_verified INTEGER NOT NULL DEFAULT 1 CHECK (voice_verified IN (0,1)),
  role_notes     TEXT,
  mouth_box      TEXT,
  mask_frozen    INTEGER NOT NULL DEFAULT 0 CHECK (mask_frozen IN (0,1)),
  performance_profile TEXT CHECK (performance_profile IS NULL OR performance_profile IN ('full','printed-mask','covered-mouth')),
  source_kind    TEXT,
  source_clip_name TEXT,
  source_clip_sha256 TEXT,
  voice_ref_path TEXT,
  voice_ref_duration REAL,
  voice_ref_loudness_lufs REAL,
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

CREATE TABLE IF NOT EXISTS character_designations (
  character_name TEXT PRIMARY KEY COLLATE NOCASE,
  pair_id        TEXT NOT NULL REFERENCES characters(id),
  designated_on  TEXT NOT NULL,
  reason         TEXT NOT NULL,
  designated_by  TEXT NOT NULL DEFAULT 'owner'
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


class ModelLockError(BankError):
    """Raised when a build selects a non-designated pair/variant for a model-locked character."""


@dataclass(frozen=True)
class DesignationRecord:
    character_name: str
    pair_id: str
    designated_on: str
    reason: str
    designated_by: str = "owner"

    def to_dict(self) -> dict[str, str]:
        return {
            "character_name": self.character_name,
            "pair_id": self.pair_id,
            "designated_on": self.designated_on,
            "reason": self.reason,
            "designated_by": self.designated_by,
        }


@dataclass(frozen=True)
class AssetIntegrityItem:
    role: str
    declared_path: str
    resolved_path: str
    present: bool
    size_bytes: int
    status: str  # "PRESENT" | "MISSING" | "EMPTY" | "UNREADABLE"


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
    voice_verified: bool = True
    role_notes: str | None = None
    mouth_box: tuple[float, float, float, float] | None = None
    mask_frozen: bool = False
    # v2.16 WS2: presenter performance profile ("full" | "printed-mask" |
    # "covered-mouth"); None = no profile (legacy rendering path).
    performance_profile: str | None = None
    source_kind: str | None = None  # "clip" | "audio" | None
    source_clip_name: str | None = None
    source_clip_sha256: str | None = None
    voice_ref_path: str | None = None
    voice_ref_duration: float | None = None
    voice_ref_loudness_lufs: float | None = None

    def to_pair_dict(self) -> dict[str, Any]:
        """Serialize to the canonical v2.1/v2.2/v2.6/v2.7/v2.9 JSON registry pair shape."""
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
        if self.voice_id is not None and not self.voice_verified:
            voice_obj["verified"] = False
        if self.voice_ref_path:
            voice_obj["reference_sample"] = {
                "path": self.voice_ref_path,
                "duration_seconds": self.voice_ref_duration,
                "loudness_lufs": self.voice_ref_loudness_lufs,
            }
        avatar_obj: dict[str, Any] = {
            "kind": self.avatar_kind,
            "assets": dict(self.assets),
            "rules": list(self.rules),
        }
        if self.mouth_box is not None:
            mx, my, mw, mh = self.mouth_box
            avatar_obj["mouth_box"] = {
                "x": round(float(mx), 6),
                "y": round(float(my), 6),
                "w": round(float(mw), 6),
                "h": round(float(mh), 6),
            }
        if self.mask_frozen:
            avatar_obj["mask_frozen"] = True
        if self.performance_profile:
            avatar_obj["performance_profile"] = self.performance_profile
        status_out = "retired" if self.status == "retired" else (self.seed_note or "active")
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "lanes": list(self.lanes),
            "gender": self.gender,
            "canon": self.canon,
            "voice": voice_obj,
            "avatar": avatar_obj,
            "status": status_out,
        }
        if self.role_notes:
            out["notes"] = self.role_notes
        if self.source_kind:
            out["source"] = self.source_kind
            prov: dict[str, Any] = {"source": self.source_kind}
            if self.source_clip_name:
                prov["filename"] = self.source_clip_name
            if self.source_clip_sha256:
                prov["sha256"] = self.source_clip_sha256
            out["provenance"] = prov
        return out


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
    completeness: str = "COMPLETE"  # "COMPLETE" | "INCOMPLETE"
    missing_pieces: tuple[str, ...] = ()
    asset_integrity: tuple[AssetIntegrityItem, ...] = ()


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


@dataclass(frozen=True)
class SeedReport:
    seed_path: Path
    db_path: Path
    was_empty: bool
    added_ids: tuple[str, ...]
    preserved_ids: tuple[str, ...]
    skipped_errors: tuple[str, ...]


def canonical_seed_path() -> Path:
    """Resolve the single canonical `bank/bank.example.json` seed file."""
    if getattr(sys, "frozen", False):
        exe_seed = Path(sys.executable).resolve().parent / "bank" / "bank.example.json"
        if exe_seed.is_file():
            return exe_seed
    repo_seed = Path(__file__).resolve().parent.parent / "bank" / "bank.example.json"
    if repo_seed.is_file():
        return repo_seed
    return (Path.cwd() / "bank" / "bank.example.json").resolve()


def seed_registry_safe(
    db_path: Path,
    seed_path: Path | None = None,
    *,
    add_missing_on_upgrade: bool = True,
) -> SeedReport:
    """Initialize an empty registry from the canonical seed or add only missing IDs on upgrade.

    Protection guarantee:
      - NEVER deletes any existing pair.
      - NEVER modifies or overwrites any existing pair (edits and user additions stay untouched).
      - When the registry is empty, imports all valid pairs from `seed_path`.
      - When the registry is populated and `add_missing_on_upgrade=True`, inserts ONLY pairs
        from `seed_path` whose `id` is absent from the registry.
    """
    resolved_seed = (seed_path or canonical_seed_path()).resolve()
    resolved_db = db_path.resolve()
    if not resolved_seed.is_file():
        raise BankError(f"Canonical seed file not found: {resolved_seed}")
    try:
        data = json.loads(resolved_seed.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BankError(f"Invalid JSON in canonical seed {resolved_seed}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("pairs"), list):
        raise BankError(f"Canonical seed {resolved_seed} must be an object with a 'pairs' array.")

    conn = _connect(resolved_db)
    added: list[str] = []
    skipped_errors: list[str] = []
    try:
        existing_rows = conn.execute("SELECT id FROM characters ORDER BY canon DESC, id;").fetchall()
        preserved_ids = tuple(str(r["id"]) for r in existing_rows)
        was_empty = len(preserved_ids) == 0

        if was_empty or add_missing_on_upgrade:
            existing_id_set = set(preserved_ids)
            for idx, raw_pair in enumerate(data["pairs"]):
                norm, errs = _normalize_pair_input(raw_pair, is_import=True)
                cid = norm.get("id") or f"pairs[{idx}]"
                if errs:
                    skipped_errors.append(f"{cid}: " + "; ".join(errs))
                    continue
                if cid in existing_id_set:
                    # Strictly preserve existing pair untouched
                    continue
                dup_name = conn.execute(
                    "SELECT id FROM characters WHERE name = ? COLLATE NOCASE;",
                    (norm["name"],),
                ).fetchone()
                if dup_name is not None:
                    skipped_errors.append(
                        f"{cid}: display name {norm['name']!r} already used by '{dup_name['id']}'."
                    )
                    continue
                if norm["voice_id"] and norm["voice_gender"]:
                    cross_err = _cross_check_voice_gender(conn, norm["voice_id"], norm["voice_gender"])
                    if cross_err:
                        skipped_errors.append(f"{cid}: {cross_err}")
                        continue
                with conn:
                    _write_character_rows(conn, norm, replace_existing=False)
                existing_id_set.add(cid)
                added.append(cid)

            if was_empty or added:
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO bank_meta (key, value) VALUES ('seed_source', ?);",
                        (str(resolved_seed),),
                    )
            # Safely seed absent character designations without ever overwriting existing ones
            _import_designations_from_payload(conn, data, overwrite=False)
    finally:
        conn.close()

    return SeedReport(
        seed_path=resolved_seed,
        db_path=resolved_db,
        was_empty=was_empty,
        added_ids=tuple(added),
        preserved_ids=preserved_ids,
        skipped_errors=tuple(skipped_errors),
    )


def ensure_bank_initialized(
    *,
    db_path: Path | None = None,
    seed_path: Path | None = None,
    add_missing_on_upgrade: bool = True,
) -> Path:
    """Ensure the bank DB exists and is safely seeded without overwriting existing pairs."""
    resolved_db = resolve_bank_db_path(db_path)
    resolved_seed = (seed_path or canonical_seed_path()).resolve()
    if resolved_seed.is_file():
        seed_registry_safe(resolved_db, resolved_seed, add_missing_on_upgrade=add_missing_on_upgrade)
    else:
        conn = _connect(resolved_db)
        conn.close()
    return resolved_db


def ensure_frozen_bank_initialized() -> Path | None:
    """In a packaged frozen build, safely seed bank/bank.db next to the exe without overwriting existing pairs."""
    if not getattr(sys, "frozen", False):
        return None
    exe_dir = Path(sys.executable).resolve().parent
    exe_db = exe_dir / "bank" / "bank.db"
    exe_seed = exe_dir / "bank" / "bank.example.json"
    if exe_seed.is_file():
        try:
            seed_registry_safe(exe_db, exe_seed, add_missing_on_upgrade=True)
            if exe_db.is_file():
                return exe_db
        except Exception:
            pass
    return exe_db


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

    frozen_db = ensure_frozen_bank_initialized()
    if frozen_db is not None:
        candidates.append(frozen_db.resolve())

    for cand in candidates:
        if cand.is_file():
            return cand

    if require_exists:
        raise BankNotFoundError(
            f"Bank database not found (expected {candidates[0]}). "
            "Run 'cutforge bank import bank/bank.example.json' to initialize the Character Registry. "
            "JSON registries are import/export only and are never read directly by generate/compile."
        )
    return frozen_db.resolve() if frozen_db is not None else cwd_default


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
    # Non-destructive schema migration for pre-v2.6 databases
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(characters);").fetchall()}
    if "voice_verified" not in cols:
        conn.execute(
            "ALTER TABLE characters ADD COLUMN voice_verified INTEGER NOT NULL DEFAULT 1 CHECK (voice_verified IN (0,1));"
        )
    if "role_notes" not in cols:
        conn.execute("ALTER TABLE characters ADD COLUMN role_notes TEXT;")
    if "mouth_box" not in cols:
        conn.execute("ALTER TABLE characters ADD COLUMN mouth_box TEXT;")
    if "mask_frozen" not in cols:
        conn.execute(
            "ALTER TABLE characters ADD COLUMN mask_frozen INTEGER NOT NULL DEFAULT 0 CHECK (mask_frozen IN (0,1));"
        )
    if "performance_profile" not in cols:
        conn.execute(
            "ALTER TABLE characters ADD COLUMN performance_profile TEXT "
            "CHECK (performance_profile IS NULL OR performance_profile IN ('full','printed-mask','covered-mouth'));"
        )
    if "source_kind" not in cols:
        conn.execute("ALTER TABLE characters ADD COLUMN source_kind TEXT;")
    if "source_clip_name" not in cols:
        conn.execute("ALTER TABLE characters ADD COLUMN source_clip_name TEXT;")
    if "source_clip_sha256" not in cols:
        conn.execute("ALTER TABLE characters ADD COLUMN source_clip_sha256 TEXT;")
    if "voice_ref_path" not in cols:
        conn.execute("ALTER TABLE characters ADD COLUMN voice_ref_path TEXT;")
    if "voice_ref_duration" not in cols:
        conn.execute("ALTER TABLE characters ADD COLUMN voice_ref_duration REAL;")
    if "voice_ref_loudness_lufs" not in cols:
        conn.execute("ALTER TABLE characters ADD COLUMN voice_ref_loudness_lufs REAL;")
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
        if resolved.stat().st_size <= 0:
            return None, f"Asset '{angle}' file is empty (0 bytes): {raw_path} (resolved: {resolved})"
    except OSError as exc:
        return None, f"Asset '{angle}' cannot be stat'd ({raw_path}): {exc}"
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


# v2.16 WS2: presenter performance profiles. "full" = mouth animation + performance
# motion; "printed-mask" = head/body motion with a frozen printed mouth zone;
# "covered-mouth" = performance above a warp-locked mask only, mouth never animated.
PERFORMANCE_PROFILES: tuple[str, ...] = ("full", "printed-mask", "covered-mouth")


def parse_performance_profile(raw: Any) -> str:
    """Validate a performance profile name; returns the canonical string."""
    if not isinstance(raw, str) or raw.strip().lower() not in PERFORMANCE_PROFILES:
        raise BankValidationError(
            f"Invalid performance_profile {raw!r}; expected one of: {', '.join(PERFORMANCE_PROFILES)}."
        )
    return raw.strip().lower()


def parse_mouth_box(raw: Any) -> tuple[float, float, float, float]:
    """Parse and validate a relative mouth box (x, y, w, h) in [0.0, 1.0].

    Accepts:
      - string 'x,y,w,h' (e.g. '0.42,0.58,0.16,0.08')
      - dict {'x': ..., 'y': ..., 'w': ..., 'h': ...}
      - 4-element list/tuple [x, y, w, h]
    """
    vals: tuple[Any, Any, Any, Any]
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.strip().split(",")]
        if len(parts) != 4:
            raise BankValidationError(
                f"Invalid mouth_box {raw!r}; expected four comma-separated relative coordinates 'x,y,w,h' in [0, 1]."
            )
        vals = (parts[0], parts[1], parts[2], parts[3])
    elif isinstance(raw, dict):
        if not all(k in raw for k in ("x", "y", "w", "h")):
            raise BankValidationError(
                f"Invalid mouth_box {raw!r}; object must contain keys 'x', 'y', 'w', 'h'."
            )
        vals = (raw["x"], raw["y"], raw["w"], raw["h"])
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        vals = (raw[0], raw[1], raw[2], raw[3])
    else:
        raise BankValidationError(
            f"Invalid mouth_box {raw!r}; expected 'x,y,w,h', [x, y, w, h], or {{x, y, w, h}}."
        )

    try:
        x, y, w, h = (float(v) for v in vals)
    except (TypeError, ValueError) as exc:
        raise BankValidationError(f"mouth_box coordinates must be numeric (got {raw!r}).") from exc

    if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0):
        raise BankValidationError(f"mouth_box origin (x={x}, y={y}) must satisfy 0.0 <= x,y < 1.0.")
    if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise BankValidationError(f"mouth_box size (w={w}, h={h}) must satisfy 0.0 < w,h <= 1.0.")
    if x + w > 1.0 + 1e-6 or y + h > 1.0 + 1e-6:
        raise BankValidationError(
            f"mouth_box ({x},{y},{w},{h}) extends past normalized frame bounds (x+w <= 1.0, y+h <= 1.0)."
        )
    return (round(x, 6), round(y, 6), round(w, 6), round(h, 6))


def _serialize_mouth_box_db(box: tuple[float, float, float, float] | None) -> str | None:
    if box is None:
        return None
    x, y, w, h = box
    return json.dumps({"x": round(float(x), 6), "y": round(float(y), 6), "w": round(float(w), 6), "h": round(float(h), 6)})


def _deserialize_mouth_box_db(raw: str | None) -> tuple[float, float, float, float] | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return parse_mouth_box(json.loads(raw))
    except (json.JSONDecodeError, BankValidationError):
        return None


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
        voice_verified=bool(row["voice_verified"]) if "voice_verified" in row.keys() else True,
        role_notes=row["role_notes"] if "role_notes" in row.keys() else None,
        mouth_box=_deserialize_mouth_box_db(row["mouth_box"]) if "mouth_box" in row.keys() else None,
        mask_frozen=bool(row["mask_frozen"]) if "mask_frozen" in row.keys() else False,
        performance_profile=(row["performance_profile"] if "performance_profile" in row.keys() else None),
        source_kind=row["source_kind"] if "source_kind" in row.keys() else None,
        source_clip_name=row["source_clip_name"] if "source_clip_name" in row.keys() else None,
        source_clip_sha256=row["source_clip_sha256"] if "source_clip_sha256" in row.keys() else None,
        voice_ref_path=row["voice_ref_path"] if "voice_ref_path" in row.keys() else None,
        voice_ref_duration=float(row["voice_ref_duration"]) if ("voice_ref_duration" in row.keys() and row["voice_ref_duration"] is not None) else None,
        voice_ref_loudness_lufs=float(row["voice_ref_loudness_lufs"]) if ("voice_ref_loudness_lufs" in row.keys() and row["voice_ref_loudness_lufs"] is not None) else None,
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
        mouth_box = None
        mask_frozen = False
        performance_profile = None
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

        mouth_box: tuple[float, float, float, float] | None = None
        raw_mb = raw_avatar.get("mouth_box") if raw_avatar.get("mouth_box") is not None else raw.get("mouth_box")
        if raw_mb is not None:
            try:
                mouth_box = parse_mouth_box(raw_mb)
            except BankValidationError as exc:
                errors.append(str(exc))

        raw_mf = raw_avatar.get("mask_frozen") if "mask_frozen" in raw_avatar else raw.get("mask_frozen")
        if raw_mf is None:
            mask_frozen = False
        elif isinstance(raw_mf, bool):
            mask_frozen = raw_mf
        else:
            errors.append("'mask_frozen' must be a boolean if provided.")
            mask_frozen = False

        performance_profile: str | None = None
        raw_pp = (
            raw_avatar.get("performance_profile")
            if raw_avatar.get("performance_profile") is not None
            else raw.get("performance_profile")
        )
        if raw_pp is not None:
            try:
                performance_profile = parse_performance_profile(raw_pp)
            except BankValidationError as exc:
                errors.append(str(exc))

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

    raw_verified = raw_voice.get("verified")
    if raw_verified is None:
        voice_verified = voice_id is not None
    elif isinstance(raw_verified, bool):
        voice_verified = raw_verified if voice_id is not None else False
    else:
        errors.append("'voice.verified' must be a boolean if provided.")
        voice_verified = False

    raw_notes = raw.get("notes") if raw.get("notes") is not None else raw.get("role_notes")
    role_notes = raw_notes.strip() if isinstance(raw_notes, str) and raw_notes.strip() else None

    raw_prov = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}
    src_kind = raw.get("source") or raw_prov.get("source")
    source_kind_val = str(src_kind).strip() if isinstance(src_kind, str) and src_kind.strip() else None
    src_fname = raw_prov.get("filename")
    source_clip_name_val = str(src_fname).strip() if isinstance(src_fname, str) and src_fname.strip() else None
    src_sha = raw_prov.get("sha256")
    source_clip_sha_val = str(src_sha).strip() if isinstance(src_sha, str) and src_sha.strip() else None

    raw_vref = raw_voice.get("reference_sample") if isinstance(raw_voice.get("reference_sample"), dict) else {}
    vref_p = raw_vref.get("path")
    voice_ref_path_val = str(vref_p).strip() if isinstance(vref_p, str) and vref_p.strip() else None
    vref_dur = raw_vref.get("duration_seconds")
    voice_ref_dur_val = float(vref_dur) if isinstance(vref_dur, (int, float)) and not isinstance(vref_dur, bool) else None
    vref_lufs = raw_vref.get("loudness_lufs")
    voice_ref_lufs_val = float(vref_lufs) if isinstance(vref_lufs, (int, float)) and not isinstance(vref_lufs, bool) else None

    normalized = {
        "id": cid_val,
        "name": name_val,
        "gender": gender_val,
        "avatar_kind": avatar_kind,
        "voice_provider": voice_provider,
        "voice_id": voice_id,
        "voice_name": voice_name,
        "voice_gender": voice_gender,
        "voice_verified": voice_verified,
        "accent_text": accent_text,
        "accent_tag": accent_tag,
        "canon": canon_val,
        "status": lifecycle,
        "seed_note": seed_note,
        "role_notes": role_notes,
        "mouth_box": mouth_box,
        "mask_frozen": mask_frozen,
        "performance_profile": performance_profile,
        "source_kind": source_kind_val,
        "source_clip_name": source_clip_name_val,
        "source_clip_sha256": source_clip_sha_val,
        "voice_ref_path": voice_ref_path_val,
        "voice_ref_duration": voice_ref_dur_val,
        "voice_ref_loudness_lufs": voice_ref_lufs_val,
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
          voice_verified, role_notes, mouth_box, mask_frozen, performance_profile,
          source_kind, source_clip_name, source_clip_sha256,
          voice_ref_path, voice_ref_duration, voice_ref_loudness_lufs,
          created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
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
            1 if norm.get("voice_verified", norm["voice_id"] is not None) else 0,
            norm.get("role_notes"),
            _serialize_mouth_box_db(norm.get("mouth_box")),
            1 if norm.get("mask_frozen", False) else 0,
            norm.get("performance_profile"),
            norm.get("source_kind"),
            norm.get("source_clip_name"),
            norm.get("source_clip_sha256"),
            norm.get("voice_ref_path"),
            norm.get("voice_ref_duration"),
            norm.get("voice_ref_loudness_lufs"),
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
                SET voice_provider = ?, voice_id = ?, voice_name = ?, voice_gender = ?, voice_verified = 1, updated_at = ?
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


def compute_pair_completeness(
    rec: CharacterRecord,
    asset_root: Path,
) -> dict[str, Any]:
    """Compute canonical COMPLETE / INCOMPLETE status and named missing pieces for a pair.

    A pair is COMPLETE only when:
      1. A confirmed/verified voice is present (`voice_id is not None` and `voice_verified is True`), AND
      2. A verified avatar asset exists on disk (or `avatar_kind == 'none'` for narration-only pairs).
    """
    missing: list[str] = []

    if rec.voice_id is None:
        if rec.voice_ref_path and _resolve_asset_path(rec.voice_ref_path, asset_root).is_file():
            voice_state = "reference_sample"
        else:
            voice_state = "to_confirm"
            missing.append("voice (TO CONFIRM)")
    elif not rec.voice_verified:
        voice_state = "unverified"
        missing.append("voice (UNVERIFIED)")
    else:
        voice_state = "confirmed"

    seed_note_low = (rec.seed_note or "").lower()
    if rec.avatar_kind == "none":
        avatar_state = "none"
    elif rec.avatar_kind == "to_cast" or not rec.assets:
        avatar_state = "to_cast"
        missing.append("avatar (TO CAST)")
    else:
        all_exist = all(_resolve_asset_path(pth, asset_root).is_file() for pth in rec.assets.values())
        if all_exist:
            avatar_state = "verified"
        elif "to cast" in seed_note_low:
            avatar_state = "to_cast"
            missing.append("avatar (TO CAST)")
        else:
            avatar_state = "missing_asset"
            missing.append("avatar (asset missing)")

    complete = len(missing) == 0
    return {
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "complete": complete,
        "missing": missing,
        "voice_state": voice_state,
        "avatar_state": avatar_state,
    }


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
    comp = compute_pair_completeness(rec, asset_root)
    if comp["voice_state"] == "to_confirm":
        return "uncast"
    if not comp["complete"]:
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


def _load_designations_from_conn(conn: sqlite3.Connection) -> list[DesignationRecord]:
    rows = conn.execute(
        "SELECT character_name, pair_id, designated_on, reason, designated_by "
        "FROM character_designations ORDER BY character_name COLLATE NOCASE;"
    ).fetchall()
    return [
        DesignationRecord(
            character_name=str(r["character_name"]),
            pair_id=str(r["pair_id"]),
            designated_on=str(r["designated_on"]),
            reason=str(r["reason"]),
            designated_by=str(r["designated_by"] or "owner"),
        )
        for r in rows
    ]


def _import_designations_from_payload(
    conn: sqlite3.Connection,
    data: dict[str, Any],
    *,
    overwrite: bool = False,
) -> list[str]:
    raw_list = data.get("designations")
    if not isinstance(raw_list, list):
        return []
    imported: list[str] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        cname = str(item.get("character_name") or "").strip()
        pid = str(item.get("pair_id") or "").strip()
        on = str(item.get("designated_on") or _utc_now_iso()[:10]).strip()
        reason = str(item.get("reason") or "Seeded canonical designation").strip()
        by = str(item.get("designated_by") or "owner").strip()
        if not cname or not pid:
            continue
        exists_pair = conn.execute("SELECT id FROM characters WHERE id = ?;", (pid,)).fetchone()
        if exists_pair is None:
            continue
        sql = (
            "INSERT OR REPLACE INTO character_designations (character_name, pair_id, designated_on, reason, designated_by) "
            "VALUES (?, ?, ?, ?, ?);"
            if overwrite
            else "INSERT OR IGNORE INTO character_designations (character_name, pair_id, designated_on, reason, designated_by) "
            "VALUES (?, ?, ?, ?, ?);"
        )
        with conn:
            cur = conn.execute(sql, (cname, pid, on, reason, by))
            if cur.rowcount > 0:
                imported.append(cname)
    return imported


def export_registry(
    out_path: Path,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Export the full DB (including retired records & designations) to the canonical JSON registry format."""
    resolved_db = resolve_bank_db_path(db_path)
    conn = _connect(resolved_db)
    try:
        rows = conn.execute("SELECT id FROM characters ORDER BY canon DESC, id;").fetchall()
        pairs: list[dict[str, Any]] = []
        for r in rows:
            rec = _load_character_from_conn(conn, r["id"])
            if rec is not None:
                pairs.append(rec.to_pair_dict())
        designations = [d.to_dict() for d in _load_designations_from_conn(conn)]
    finally:
        conn.close()

    payload: dict[str, Any] = {"version": 1, "pairs": pairs}
    if designations:
        payload["designations"] = designations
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
        _import_designations_from_payload(conn, data, overwrite=update)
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

            # 2. Asset probes + per-pair integrity record + same-person check-frame extraction
            assets_ok = True
            missing_pieces: list[str] = []
            integrity_items: list[AssetIntegrityItem] = []
            if rec.avatar_kind == "to_cast":
                assets_ok = False
                missing_pieces.append("avatar (TO CAST)")
                warnings.append("INCOMPLETE: avatar is TO CAST (record from webcam or upload an image to complete).")
            elif rec.avatar_kind != "none" and not rec.assets:
                assets_ok = False
                missing_pieces.append("avatar (TO CAST)")
                errors.append(f"No avatar assets declared for avatar_kind='{rec.avatar_kind}'.")
            for angle, pth in rec.assets.items():
                resolved_cand = _resolve_asset_path(pth, root)
                exists_on_disk = resolved_cand.is_file()
                size_b = int(resolved_cand.stat().st_size) if exists_on_disk else 0
                resolved_asset, probe_err = _probe_asset_file(pth, angle, root)
                if probe_err or resolved_asset is None:
                    assets_ok = False
                    st_lbl = "MISSING" if not exists_on_disk else ("EMPTY" if size_b <= 0 else "UNREADABLE")
                    integrity_items.append(
                        AssetIntegrityItem(
                            role=f"avatar:{angle}",
                            declared_path=pth,
                            resolved_path=str(resolved_cand),
                            present=False,
                            size_bytes=size_b,
                            status=st_lbl,
                        )
                    )
                    if "to cast" in (rec.seed_note or "").lower():
                        if "avatar (TO CAST)" not in missing_pieces:
                            missing_pieces.append("avatar (TO CAST)")
                    elif "avatar (asset missing)" not in missing_pieces:
                        missing_pieces.append("avatar (asset missing)")
                    errors.append(probe_err or f"Asset '{angle}' missing: {pth}")
                    continue
                frame_out = frames_root / rec.id / f"{angle}.png"
                try:
                    _extract_check_frame(resolved_asset, frame_out)
                    extracted.append(str(frame_out))
                    integrity_items.append(
                        AssetIntegrityItem(
                            role=f"avatar:{angle}",
                            declared_path=pth,
                            resolved_path=str(resolved_asset),
                            present=True,
                            size_bytes=int(resolved_asset.stat().st_size),
                            status="PRESENT",
                        )
                    )
                except (FFmpegError, VerificationError) as exc:
                    assets_ok = False
                    integrity_items.append(
                        AssetIntegrityItem(
                            role=f"avatar:{angle}",
                            declared_path=pth,
                            resolved_path=str(resolved_asset),
                            present=False,
                            size_bytes=size_b,
                            status="UNREADABLE",
                        )
                    )
                    if "avatar (unreadable)" not in missing_pieces:
                        missing_pieces.append("avatar (unreadable)")
                    errors.append(f"Frame extraction failed for angle '{angle}': {exc}")

            # 2b. Verify voice_ref_path (if registered) actually exists on disk and is non-empty
            if rec.voice_ref_path:
                vref_cand = _resolve_asset_path(rec.voice_ref_path, root)
                vref_exists = vref_cand.is_file()
                vref_size = int(vref_cand.stat().st_size) if vref_exists else 0
                if not vref_exists or vref_size <= 0:
                    assets_ok = False
                    vref_st = "MISSING" if not vref_exists else "EMPTY"
                    integrity_items.append(
                        AssetIntegrityItem(
                            role="voice_ref",
                            declared_path=rec.voice_ref_path,
                            resolved_path=str(vref_cand),
                            present=False,
                            size_bytes=vref_size,
                            status=vref_st,
                        )
                    )
                    if "voice_ref (asset missing)" not in missing_pieces:
                        missing_pieces.append("voice_ref (asset missing)")
                    errors.append(
                        f"Referenced voice_ref asset for '{rec.id}' is {vref_st.lower()}: "
                        f"{rec.voice_ref_path} (resolved: {vref_cand})"
                    )
                else:
                    integrity_items.append(
                        AssetIntegrityItem(
                            role="voice_ref",
                            declared_path=rec.voice_ref_path,
                            resolved_path=str(vref_cand),
                            present=True,
                            size_bytes=vref_size,
                            status="PRESENT",
                        )
                    )

            # 3. TTS reachability chain: primary, then approved fallbacks
            if rec.voice_id is None:
                missing_pieces.append("voice (TO CONFIRM)")
                warnings.append("No primary voice cast yet (voice TO CONFIRM — voice_id is NULL).")
            elif not rec.voice_verified:
                missing_pieces.append("voice (UNVERIFIED)")
                warnings.append(
                    f"Voice '{rec.voice_id}' is UNVERIFIED — run test synthesis or confirm in the Bank UI before production."
                )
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

            # 4. Computed readiness & completeness (NEVER READY over a missing asset file!)
            if not assets_ok:
                readiness = "incomplete"
            elif rec.voice_id is None:
                readiness = "uncast"
            elif not rec.voice_verified:
                readiness = "incomplete"
            elif active_voice is None:
                readiness = "voice_unavailable"
            elif errors:
                readiness = "error"
            else:
                readiness = "ready"

            completeness = "COMPLETE" if (assets_ok and not missing_pieces and readiness == "ready") else "INCOMPLETE"

            # Record last check outcome in bank_meta for `bank list` display
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO bank_meta (key, value) VALUES (?, ?);",
                    (
                        f"last_check:{rec.id}",
                        json.dumps(
                            {
                                "readiness": readiness,
                                "completeness": completeness,
                                "missing_pieces": missing_pieces,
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
                    completeness=completeness,
                    missing_pieces=tuple(missing_pieces),
                    asset_integrity=tuple(integrity_items),
                )
            )
        return outcomes
    finally:
        conn.close()


def format_bank_integrity_table(outcomes: Sequence[CharacterCheckOutcome]) -> str:
    """Format a per-pair asset integrity table for `cutforge bank check`."""
    lines = [
        "Bank Integrity Table",
        "-" * 106,
        f"{'Pair':<28} {'Asset':<14} {'Path':<38} {'Status':<10} {'Verdict'}",
        "-" * 106,
    ]
    for oc in outcomes:
        pair_col = f"{oc.character_id}"
        verdict = f"{oc.completeness} ({oc.readiness.upper()})"
        if not oc.asset_integrity:
            lines.append(f"{pair_col:<28} {'(none)':<14} {'-':<38} {'NONE':<10} {verdict}")
            continue
        for idx, item in enumerate(oc.asset_integrity):
            p_disp = pair_col if idx == 0 else ""
            v_disp = verdict if idx == 0 else ""
            path_disp = item.declared_path if len(item.declared_path) <= 38 else ("..." + item.declared_path[-35:])
            lines.append(f"{p_disp:<28} {item.role:<14} {path_disp:<38} {item.status:<10} {v_disp}")
    lines.append("-" * 106)
    return "\n".join(lines)


def designate_character_model(
    character_name: str,
    pair_id: str,
    *,
    reason: str,
    designated_on: str | None = None,
    designated_by: str = "owner",
    db_path: Path | None = None,
) -> DesignationRecord:
    """Designate one active bank pair as THE canonical model for a named character."""
    clean_char = (character_name or "").strip()
    clean_pair = (pair_id or "").strip()
    clean_reason = (reason or "").strip()
    if not clean_char:
        raise BankValidationError("Character name is required for `bank designate`.")
    if not clean_pair:
        raise BankValidationError("Pair ID is required for `bank designate`.")
    if not clean_reason:
        raise BankValidationError("A non-empty --reason is required for `bank designate`.")

    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    on_str = (designated_on or _utc_now_iso()[:10]).strip()
    by_str = (designated_by or "owner").strip()

    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, clean_pair)
        if rec is None:
            raise BankError(f"Cannot designate unknown bank pair '{clean_pair}' for '{clean_char}'.")
        if rec.status != "active":
            raise BankValidationError(
                f"Cannot designate retired bank pair '{clean_pair}' ({rec.name}) for '{clean_char}'. "
                "Only active pairs may be designated as a canonical character model."
            )
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO character_designations "
                "(character_name, pair_id, designated_on, reason, designated_by) "
                "VALUES (?, ?, ?, ?, ?);",
                (clean_char, clean_pair, on_str, clean_reason, by_str),
            )
        return DesignationRecord(
            character_name=clean_char,
            pair_id=clean_pair,
            designated_on=on_str,
            reason=clean_reason,
            designated_by=by_str,
        )
    finally:
        conn.close()


def list_designations(*, db_path: Path | None = None) -> list[DesignationRecord]:
    """List all active designated-model locks in bank/bank.db."""
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        return _load_designations_from_conn(conn)
    finally:
        conn.close()


def get_designation(character_name: str, *, db_path: Path | None = None) -> DesignationRecord | None:
    """Return the DesignationRecord for `character_name` (case-insensitive), or None."""
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        row = conn.execute(
            "SELECT character_name, pair_id, designated_on, reason, designated_by "
            "FROM character_designations WHERE character_name = ? COLLATE NOCASE;",
            (character_name.strip(),),
        ).fetchone()
        if row is None:
            return None
        return DesignationRecord(
            character_name=str(row["character_name"]),
            pair_id=str(row["pair_id"]),
            designated_on=str(row["designated_on"]),
            reason=str(row["reason"]),
            designated_by=str(row["designated_by"] or "owner"),
        )
    finally:
        conn.close()


def _slug_tokens(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").strip().lower()).strip("-")


def enforce_designated_model_lock(
    pair_id: str,
    *,
    character_name: str | None = None,
    db_path: Path | None = None,
    search_roots: Sequence[Path] = (),
) -> None:
    """Refuse any build selecting a non-designated pair/variant for a model-locked character.

    Checks both explicit `character_name` (when declared on a project/segment) AND implicit
    character identity inferred from the attempted pair's name or slug. Undesignated characters
    are completely unaffected.
    """
    try:
        resolved_db = resolve_bank_db_path(db_path, search_roots=search_roots, require_exists=True)
    except BankNotFoundError:
        return

    conn = _connect(resolved_db)
    try:
        designations = _load_designations_from_conn(conn)
        if not designations:
            return

        clean_pair = (pair_id or "").strip()
        clean_char = (character_name or "").strip()

        # 1. Explicit character declaration check (project/segment `character`)
        if clean_char:
            char_low = clean_char.lower()
            char_slug = _slug_tokens(clean_char)
            for des in designations:
                des_low = des.character_name.lower()
                des_slug = _slug_tokens(des.character_name)
                if char_low == des_low or (char_slug and char_slug == des_slug):
                    if clean_pair != des.pair_id:
                        raise ModelLockError(
                            f"Designated-model lock REFUSED build for character '{des.character_name}': "
                            f"designated pair is '{des.pair_id}' (designated {des.designated_on}: {des.reason}), "
                            f"attempted pair was '{clean_pair}'. "
                            f"To change the canonical model, run `cutforge bank designate \"{des.character_name}\" {clean_pair} --reason \"...\"`."
                        )
                    return

        # 2. Implicit variant check: inspect the attempted pair's display name / slug against locked characters
        rec = _load_character_from_conn(conn, clean_pair)
        rec_name_low = rec.name.lower() if rec is not None else ""
        pair_slug = _slug_tokens(clean_pair)
        for des in designations:
            if clean_pair == des.pair_id:
                continue
            des_low = des.character_name.lower()
            des_slug = _slug_tokens(des.character_name)
            name_matches = bool(rec_name_low and des_low in rec_name_low)
            slug_matches = bool(des_slug and len(des_slug) >= 5 and des_slug in pair_slug)
            if name_matches or slug_matches:
                raise ModelLockError(
                    f"Designated-model lock REFUSED build for character '{des.character_name}': "
                    f"designated pair is '{des.pair_id}' (designated {des.designated_on}: {des.reason}), "
                    f"attempted pair was '{clean_pair}'"
                    f"{f' ({rec.name})' if rec is not None else ''}. "
                    f"To change the canonical model, run `cutforge bank designate \"{des.character_name}\" {clean_pair} --reason \"...\"`."
                )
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
    character_name: str | None = None,
    db_path: Path | None = None,
    search_roots: Sequence[Path] = (),
    asset_root: Path | None = None,
    tts_cmd: str | None = None,
    check_tts: bool = True,
) -> ResolvedPresenter:
    """Resolve and validate a banked presenter strictly from SQLite `bank/bank.db`.

    Enforces:
      - DB must exist (never falls back to JSON)
      - Designated-model lock (v2.13): refuses substitute pairs for locked characters
      - Retired character -> refused with clear "retired" error
      - Uncast / incomplete character (missing/unprobeable asset) -> refused
      - Fallback discipline: if primary voice is unreachable, only an approved fallback
        covering `lane` may be used; otherwise production HOLDS (BankHoldError).
      - Warns when pair is non-ready (e.g. check-frames not yet extracted).
    """
    resolved_db = resolve_bank_db_path(db_path, search_roots=search_roots, require_exists=True)
    enforce_designated_model_lock(
        presenter_id,
        character_name=character_name,
        db_path=resolved_db,
        search_roots=search_roots,
    )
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

        if not rec.voice_verified:
            raise BankValidationError(
                f"Presenter '{presenter_id}' ({rec.name}) is incomplete: voice '{rec.voice_id}' is UNVERIFIED. "
                "Verify it via test synthesis or explicit confirmation in the Bank UI before production."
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
        if rec.avatar_kind == "to_cast":
            raise BankValidationError(
                f"Presenter '{presenter_id}' ({rec.name}) is incomplete: avatar is TO CAST."
            )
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
        f"Mouth box:      {','.join(f'{v:g}' for v in rec.mouth_box) if rec.mouth_box else '(not set)'}",
        f"Mask frozen:    {'YES (exempt from speaking-shot motion check)' if rec.mask_frozen else 'no'}",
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


# ---------------------------------------------------------------------------
# v2.6 UI Character Management (Catalog, Upsert, Voice Verify, Safe Delete)
# ---------------------------------------------------------------------------


def slugify_character_id(name: str, existing_ids: set[str] | None = None) -> str:
    """Derive a clean, unique lowercase slug id from a character display name."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    base = cleaned or "character"
    if not base.startswith(("presenter-", "btm-", "narration-", "promo-")):
        base = f"presenter-{base}"
    if existing_ids is None or base not in existing_ids:
        return base
    idx = 2
    while f"{base}-{idx}" in existing_ids:
        idx += 1
    return f"{base}-{idx}"


def list_known_voice_catalog(
    *,
    db_path: Path | None = None,
    seed_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Build the app's known verified voice catalog from DB records and canonical seed."""
    catalog: dict[str, dict[str, Any]] = {}

    def _add(
        voice_id: str | None,
        *,
        voice_name: str | None,
        gender: str | None,
        provider: str | None,
        accent: str | None,
        accent_tag: str | None,
        source: str,
    ) -> None:
        if not voice_id or "to confirm" in voice_id.lower():
            return
        if voice_id in catalog:
            return
        catalog[voice_id] = {
            "voice_id": voice_id,
            "voice_name": voice_name or voice_id,
            "gender": gender,
            "provider": provider or extract_voice_provider(voice_id),
            "accent": accent,
            "accent_tag": accent_tag,
            "source": source,
        }

    # 1. Verified voices already in the SQLite registry
    try:
        resolved_db = resolve_bank_db_path(db_path)
        if resolved_db.is_file():
            conn = _connect(resolved_db)
            try:
                rows = conn.execute(
                    """
                    SELECT voice_id, voice_name, voice_gender, voice_provider, accent_text, accent_tag
                    FROM characters
                    WHERE voice_id IS NOT NULL AND voice_verified = 1
                    ORDER BY canon DESC, id;
                    """
                ).fetchall()
                for r in rows:
                    _add(
                        r["voice_id"],
                        voice_name=r["voice_name"],
                        gender=r["voice_gender"],
                        provider=r["voice_provider"],
                        accent=r["accent_text"],
                        accent_tag=r["accent_tag"],
                        source="registry",
                    )
            finally:
                conn.close()
    except BankError:
        pass

    # 2. Verified voices in the canonical seed JSON
    s_path = (seed_path or canonical_seed_path()).resolve()
    if s_path.is_file():
        try:
            seed_data = json.loads(s_path.read_text(encoding="utf-8"))
            for p in seed_data.get("pairs") or []:
                v = p.get("voice") or {}
                if isinstance(v, dict) and isinstance(v.get("primary"), str) and v.get("verified", True):
                    _add(
                        v["primary"],
                        voice_name=v.get("primary_name"),
                        gender=v.get("gender") or p.get("gender"),
                        provider=v.get("provider"),
                        accent=v.get("accent"),
                        accent_tag=v.get("accent_tag"),
                        source="seed",
                    )
        except (OSError, json.JSONDecodeError):
            pass

    return list(catalog.values())


def upsert_character_from_ui(
    *,
    name: str,
    gender: str,
    lanes: Sequence[str],
    role_notes: str | None = None,
    rules: Sequence[str] | None = None,
    accent: str | None = None,
    accent_tag: str | None = None,
    canon: bool = False,
    voice_mode: str = "to_confirm",  # "to_confirm" | "catalog" | "manual"
    voice_id: str | None = None,
    voice_name: str | None = None,
    avatar_mode: str = "to_cast",  # "to_cast" | "upload" | "webcam_frame" | "webcam_take" | "none" | "keep"
    avatar_kind: str | None = None,
    avatar_assets: dict[str, str] | None = None,
    mouth_box: Any = None,
    clear_mouth_box: bool = False,
    mask_frozen: bool | None = None,
    char_id: str | None = None,
    db_path: Path | None = None,
    asset_root: Path | None = None,
    seed_path: Path | None = None,
) -> tuple[CharacterRecord, dict[str, Any]]:
    """Create or update ONE locked character pair from the Bank UI with strict bank guardrails.

    Voice guardrails:
      - `to_confirm`: stores `voice_id = None`, `voice_verified = False` (INCOMPLETE).
      - `catalog`: `voice_id` must exist in `list_known_voice_catalog`; stores `voice_verified = True`.
      - `manual`: stores `voice_id` flagged `voice_verified = False` (UNVERIFIED -> INCOMPLETE)
        until verified via `verify_character_voice` (test synthesis or explicit UI confirm).
    Avatar guardrails:
      - `to_cast`: stores `avatar_kind = "to_cast"`, `assets = {}` (INCOMPLETE).
      - `upload` / `webcam_frame` / `webcam_take`: validates and probes every asset file on disk.
    """
    resolved_db = resolve_bank_db_path(db_path)
    root = asset_root.resolve() if asset_root is not None else default_asset_root(resolved_db)

    clean_name = (name or "").strip()
    if not clean_name:
        raise BankValidationError("Character name is required.")

    clean_gender = (gender or "").strip().lower()
    if clean_gender not in VALID_GENDERS:
        raise BankValidationError(f"Invalid gender {gender!r}; must be 'male' or 'female'.")

    lanes_clean: list[str] = []
    for ln in lanes or []:
        tok = str(ln).strip()
        if tok not in VALID_LANES:
            raise BankValidationError(f"Invalid lane {tok!r}; expected one of: {', '.join(VALID_LANES)}.")
        if tok not in lanes_clean:
            lanes_clean.append(tok)
    if not lanes_clean:
        lanes_clean = ["training", "reel"]

    if "behind-the-mask" in lanes_clean and not canon:
        raise BankValidationError(
            "Canon gate: lane 'behind-the-mask' requires explicit canon confirmation."
        )

    v_mode = (voice_mode or "to_confirm").strip().lower()
    if v_mode not in ("to_confirm", "catalog", "manual", "keep"):
        raise BankValidationError(f"Invalid voice_mode {voice_mode!r}.")

    a_mode = (avatar_mode or "to_cast").strip().lower()
    if a_mode not in ("to_cast", "upload", "webcam_frame", "webcam_take", "none", "keep"):
        raise BankValidationError(f"Invalid avatar_mode {avatar_mode!r}.")

    acc_txt, acc_tag, acc_errs = normalize_accent(accent, accent_tag)
    if acc_errs:
        raise BankValidationError("; ".join(acc_errs))

    catalog_by_id = {
        entry["voice_id"]: entry
        for entry in list_known_voice_catalog(db_path=resolved_db, seed_path=seed_path)
    }

    conn = _connect(resolved_db)
    try:
        existing_rec: CharacterRecord | None = None
        if char_id:
            cid = char_id.strip()
            existing_rec = _load_character_from_conn(conn, cid)
            if existing_rec is None:
                if not SLUG_RE.match(cid):
                    raise BankValidationError(f"Invalid character id {cid!r}; must be a lowercase slug.")
        else:
            existing_ids = {str(r["id"]) for r in conn.execute("SELECT id FROM characters;").fetchall()}
            cid = slugify_character_id(clean_name, existing_ids)

        is_edit = existing_rec is not None

        # Check duplicate display name
        dup_name = conn.execute(
            "SELECT id FROM characters WHERE name = ? COLLATE NOCASE AND id != ?;",
            (clean_name, cid),
        ).fetchone()
        if dup_name is not None:
            raise BankValidationError(
                f"Duplicate display name {clean_name!r} (already used by character '{dup_name['id']}')."
            )

        # Resolve voice fields strictly according to bank guardrails
        eff_vid: str | None = None
        eff_vname: str | None = None
        eff_vgender: str | None = None
        eff_vprovider: str | None = None
        eff_vverified: bool = False

        if v_mode == "keep" and existing_rec is not None:
            eff_vid = existing_rec.voice_id
            eff_vname = existing_rec.voice_name
            eff_vgender = existing_rec.voice_gender
            eff_vprovider = existing_rec.voice_provider
            eff_vverified = existing_rec.voice_verified
            if eff_vid is not None and eff_vgender != clean_gender:
                raise BankValidationError(
                    f"Gender mismatch: character gender is '{clean_gender}' but voice gender is '{eff_vgender}'."
                )
        elif v_mode == "to_confirm":
            eff_vid = None
            eff_vname = (voice_name or "").strip() or f"{clean_name} — voice TO CONFIRM"
            eff_vgender = None
            eff_vprovider = None
            eff_vverified = False
        elif v_mode == "catalog":
            vid_clean = (voice_id or "").strip()
            if not vid_clean or vid_clean not in catalog_by_id:
                raise BankValidationError(
                    f"Voice '{vid_clean}' is not in the known voice catalog. "
                    "Choose a catalog voice, leave as TO CONFIRM, or enter manually as UNVERIFIED."
                )
            cat_entry = catalog_by_id[vid_clean]
            cat_gender = cat_entry.get("gender")
            if cat_gender and cat_gender != clean_gender:
                raise BankValidationError(
                    f"Gender mismatch: character gender is '{clean_gender}' but catalog voice '{vid_clean}' is '{cat_gender}'."
                )
            cross_err = _cross_check_voice_gender(
                conn, vid_clean, clean_gender, exclude_char_id=cid if is_edit else None
            )
            if cross_err:
                raise BankValidationError(cross_err)
            eff_vid = vid_clean
            eff_vname = (voice_name or "").strip() or cat_entry.get("voice_name") or vid_clean
            eff_vgender = clean_gender
            eff_vprovider = cat_entry.get("provider") or extract_voice_provider(vid_clean)
            eff_vverified = True
        elif v_mode == "manual":
            vid_clean = (voice_id or "").strip()
            if not vid_clean or "to confirm" in vid_clean.lower():
                raise BankValidationError(
                    "Enter a concrete voice ID for manual entry, or select 'Leave as TO CONFIRM'."
                )
            cross_err = _cross_check_voice_gender(
                conn, vid_clean, clean_gender, exclude_char_id=cid if is_edit else None
            )
            if cross_err:
                raise BankValidationError(cross_err)
            eff_vid = vid_clean
            eff_vname = (voice_name or "").strip() or f"{vid_clean} (UNVERIFIED)"
            eff_vgender = clean_gender
            eff_vprovider = extract_voice_provider(vid_clean)
            # CRITICAL GUARDRAIL: a manually entered voice ID is NEVER accepted as confirmed on save!
            eff_vverified = False

        # Resolve avatar fields
        eff_assets: dict[str, str] = {}
        eff_avatar_kind = (avatar_kind or "").strip()
        if a_mode == "keep" and existing_rec is not None:
            eff_avatar_kind = eff_avatar_kind or existing_rec.avatar_kind
            eff_assets = dict(existing_rec.assets)
        elif a_mode == "to_cast":
            eff_avatar_kind = "to_cast"
            eff_assets = {}
        elif a_mode == "none":
            eff_avatar_kind = "none"
            eff_assets = {}
        else:
            eff_avatar_kind = eff_avatar_kind or (
                existing_rec.avatar_kind
                if existing_rec and existing_rec.avatar_kind not in ("to_cast", "none")
                else "presenter"
            )
            raw_assets = avatar_assets or {}
            if not raw_assets:
                raise BankValidationError(
                    "Provide an avatar image/take file, or choose 'Leave as TO CAST'."
                )
            for angle, pth in raw_assets.items():
                _, probe_err = _probe_asset_file(pth, angle, root)
                if probe_err:
                    raise BankValidationError(probe_err)
                eff_assets[str(angle).strip()] = str(pth).strip()

        clean_notes = role_notes.strip() if isinstance(role_notes, str) and role_notes.strip() else None
        if rules is not None:
            eff_rules = [str(r).strip() for r in rules if isinstance(r, str) and str(r).strip()]
        elif existing_rec is not None:
            eff_rules = list(existing_rec.rules)
        elif clean_notes:
            eff_rules = [clean_notes]
        else:
            eff_rules = []

        if clear_mouth_box:
            eff_mouth_box: tuple[float, float, float, float] | None = None
        elif mouth_box is not None and (not isinstance(mouth_box, str) or mouth_box.strip()):
            eff_mouth_box = parse_mouth_box(mouth_box)
        else:
            eff_mouth_box = existing_rec.mouth_box if existing_rec is not None else None

        eff_mask_frozen = bool(mask_frozen) if mask_frozen is not None else (
            existing_rec.mask_frozen if existing_rec is not None else False
        )

        norm = {
            "id": cid,
            "name": clean_name,
            "gender": clean_gender,
            "avatar_kind": eff_avatar_kind,
            "voice_provider": eff_vprovider,
            "voice_id": eff_vid,
            "voice_name": eff_vname,
            "voice_gender": eff_vgender,
            "voice_verified": eff_vverified,
            "accent_text": acc_txt if acc_txt is not None else (existing_rec.accent_text if existing_rec else None),
            "accent_tag": acc_tag if acc_tag is not None else (existing_rec.accent_tag if existing_rec else None),
            "canon": bool(canon),
            "status": existing_rec.status if existing_rec else "active",
            "seed_note": existing_rec.seed_note if existing_rec else None,
            "role_notes": clean_notes,
            "mouth_box": eff_mouth_box,
            "mask_frozen": eff_mask_frozen,
            "assets": eff_assets,
            "lanes": lanes_clean,
            "rules": eff_rules,
            "fallbacks": list(existing_rec.fallbacks) if existing_rec else [],
        }

        with conn:
            _write_character_rows(conn, norm, replace_existing=is_edit)
            conn.execute("DELETE FROM bank_meta WHERE key = ?;", (f"last_check:{cid}",))

        saved = _load_character_from_conn(conn, cid)
        assert saved is not None
        comp = compute_pair_completeness(saved, root)
        return saved, comp
    finally:
        conn.close()


def verify_character_voice(
    char_id: str,
    *,
    db_path: Path | None = None,
    asset_root: Path | None = None,
    tts_cmd: str | None = None,
    explicit_confirm: bool = False,
) -> tuple[CharacterRecord, dict[str, Any]]:
    """Verify an UNVERIFIED voice via TTS synthesis probe or explicit user UI confirmation."""
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    root = asset_root.resolve() if asset_root is not None else default_asset_root(resolved_db)
    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, char_id)
        if rec is None:
            raise BankError(f"Character '{char_id}' not found in bank.")
        if rec.voice_id is None:
            raise BankValidationError(
                f"Character '{char_id}' has no voice ID set (voice is TO CONFIRM)."
            )
        if not explicit_confirm:
            vc = probe_voice_reachable(rec.voice_id, tts_cmd=tts_cmd)
            if not vc.reachable:
                raise BankValidationError(
                    f"Voice '{rec.voice_id}' failed test synthesis verification: {vc.error}"
                )
        now = _utc_now_iso()
        clean_vname = rec.voice_name
        if clean_vname and clean_vname.endswith(" (UNVERIFIED)"):
            clean_vname = clean_vname[: -len(" (UNVERIFIED)")]
        with conn:
            conn.execute(
                "UPDATE characters SET voice_verified = 1, voice_name = ?, updated_at = ? WHERE id = ?;",
                (clean_vname, now, char_id),
            )
            conn.execute("DELETE FROM bank_meta WHERE key = ?;", (f"last_check:{char_id}",))
        updated = _load_character_from_conn(conn, char_id)
        assert updated is not None
        return updated, compute_pair_completeness(updated, root)
    finally:
        conn.close()


def find_projects_referencing_character(
    char_id: str,
    search_roots: Sequence[Path],
) -> list[str]:
    """Return paths of any CutForge projects or drafts referencing `char_id`."""
    cid = char_id.strip()
    if not cid:
        return []
    asset_marker = f"bank/assets/{cid}/"
    referenced: list[str] = []
    seen_files: set[Path] = set()

    def _scan_obj(obj: Any) -> bool:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("presenter_id", "character_id") and isinstance(v, str) and v.strip() == cid:
                    return True
                if _scan_obj(v):
                    return True
        elif isinstance(obj, list):
            for item in obj:
                if _scan_obj(item):
                    return True
        elif isinstance(obj, str):
            if asset_marker in obj.replace("\\", "/"):
                return True
        return False

    skip_names = {"takes.json", "bank.example.json", "bank.json"}
    for root in search_roots:
        r = Path(root).resolve()
        if not r.exists():
            continue
        candidates = [r] if r.is_file() else list(r.rglob("*.json"))
        for cand in sorted(candidates):
            if cand in seen_files or not cand.is_file():
                continue
            seen_files.add(cand)
            if cand.name in skip_names or cand.name.endswith((".capture.json", ".schema.json", ".timings.json")):
                continue
            if any(part in (".git", "__pycache__", "node_modules") or part.endswith(".cache") for part in cand.parts):
                continue
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            # Only consider project / draft / request files (not bank export snapshots)
            is_project_like = (
                isinstance(raw.get("segments"), list)
                or isinstance(raw.get("presenter_id"), str)
                or isinstance(raw.get("template"), str)
                or isinstance(raw.get("chapters"), list)
            )
            if is_project_like and _scan_obj(raw):
                referenced.append(str(cand))
    return referenced


def delete_character(
    char_id: str,
    *,
    db_path: Path | None = None,
    confirmed: bool = False,
    project_search_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Delete a character pair ONLY with explicit confirmation and ZERO referencing projects."""
    if not confirmed:
        raise BankValidationError(
            f"Deleting character '{char_id}' requires explicit confirmation (confirmed=true)."
        )
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, char_id)
        if rec is None:
            raise BankError(f"Character '{char_id}' not found in bank.")

        refs = find_projects_referencing_character(char_id, project_search_roots)
        if refs:
            ref_list = ", ".join(Path(p).name for p in refs[:3])
            raise BankValidationError(
                f"Cannot delete character '{char_id}' ({rec.name}): referenced by existing project(s): {ref_list}. "
                "Retire the character instead or remove the project reference first."
            )

        with conn:
            conn.execute("DELETE FROM character_assets WHERE character_id = ?;", (char_id,))
            conn.execute("DELETE FROM character_lanes WHERE character_id = ?;", (char_id,))
            conn.execute("DELETE FROM character_rules WHERE character_id = ?;", (char_id,))
            conn.execute("DELETE FROM character_fallbacks WHERE character_id = ?;", (char_id,))
            conn.execute("DELETE FROM bank_meta WHERE key = ?;", (f"last_check:{char_id}",))
            conn.execute("DELETE FROM characters WHERE id = ?;", (char_id,))

        return {"deleted": True, "id": rec.id, "name": rec.name}
    finally:
        conn.close()


def set_character_mouth_box(
    char_id: str,
    mouth_box: Any,
    *,
    db_path: Path | None = None,
) -> CharacterRecord:
    """Validate and persist a relative mouth box (x, y, w, h) on an existing bank character."""
    box = parse_mouth_box(mouth_box)
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, char_id)
        if rec is None:
            raise BankError(f"Character '{char_id}' not found in bank.")
        now = _utc_now_iso()
        with conn:
            conn.execute(
                "UPDATE characters SET mouth_box = ?, updated_at = ? WHERE id = ?;",
                (_serialize_mouth_box_db(box), now, char_id),
            )
        updated = _load_character_from_conn(conn, char_id)
        assert updated is not None
        return updated
    finally:
        conn.close()


def set_character_mask_frozen(
    char_id: str,
    mask_frozen: bool,
    *,
    db_path: Path | None = None,
) -> CharacterRecord:
    """Set or clear the `mask_frozen` flag on an existing bank character."""
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, char_id)
        if rec is None:
            raise BankError(f"Character '{char_id}' not found in bank.")
        now = _utc_now_iso()
        with conn:
            conn.execute(
                "UPDATE characters SET mask_frozen = ?, updated_at = ? WHERE id = ?;",
                (1 if mask_frozen else 0, now, char_id),
            )
        updated = _load_character_from_conn(conn, char_id)
        assert updated is not None
        return updated
    finally:
        conn.close()


def set_character_performance_profile(
    char_id: str,
    profile: str | None,
    *,
    db_path: Path | None = None,
) -> CharacterRecord:
    """Set (or clear, with None) the v2.16 performance profile on an existing character."""
    value = parse_performance_profile(profile) if profile is not None else None
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    conn = _connect(resolved_db)
    try:
        rec = _load_character_from_conn(conn, char_id)
        if rec is None:
            raise BankError(f"Character '{char_id}' not found in bank.")
        now = _utc_now_iso()
        with conn:
            conn.execute(
                "UPDATE characters SET performance_profile = ?, updated_at = ? WHERE id = ?;",
                (value, now, char_id),
            )
        updated = _load_character_from_conn(conn, char_id)
        assert updated is not None
        return updated
    finally:
        conn.close()
