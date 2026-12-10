"""Backend controller for CutForge's Bank View & Add Avatar/Character UI (v2.6.0).

Strictly local, stdlib + Pillow only. Reuses the single `cutforge/capture.py`
CaptureSession / TakeRegistry engine for webcam recording inside Add Character,
storing character assets under `<asset_root>/bank/assets/<character_id>/` so
pairs are portable across projects and require no project to be open.
"""

from __future__ import annotations

import base64
import io
import os
import re
import shutil
import sys
import threading
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image, UnidentifiedImageError

from .bank import (
    BankError,
    BankValidationError,
    CharacterRecord,
    VALID_LANES,
    canonical_seed_path,
    check_bank,
    compute_pair_completeness,
    default_asset_root,
    delete_character as bank_delete_character,
    get_character,
    list_characters,
    list_known_voice_catalog,
    resolve_bank_db_path,
    retire_character as bank_retire_character,
    seed_registry_safe,
    slugify_character_id,
    upsert_character_from_ui,
    verify_character_voice,
)
from .capture import (
    CaptureError,
    CaptureResult,
    CaptureSession,
    DEFAULT_CAPTURE_FPS,
    DEFAULT_CAPTURE_HEIGHT,
    DEFAULT_CAPTURE_WIDTH,
    TakeRegistry,
    finalize_capture_session,
    grab_take_frame,
    start_capture_session,
)
from .bank_clip import (
    ClipAudioError,
    ClipFaceNotFoundError,
    bank_from_video_clip,
    bank_voice_from_audio,
    export_bank_backup,
    extract_face_candidates,
    import_bank_backup,
)
from .media import FFmpegError, probe_media
from .preview_export import PreviewAccessError, PreviewNotFoundError


SAFE_TARGET_RE = re.compile(r"^[a-z0-9_][a-z0-9_-]{0,80}$", re.IGNORECASE)
MAX_UPLOAD_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB


def _parse_res(res_str: str | None) -> tuple[int, int]:
    if not res_str:
        return DEFAULT_CAPTURE_WIDTH, DEFAULT_CAPTURE_HEIGHT
    parts = str(res_str).lower().split("x")
    if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
        raise CaptureError(f"Invalid resolution {res_str!r}; expected WxH (e.g. 1920x1080).")
    w, h = int(parts[0].strip()), int(parts[1].strip())
    if w <= 0 or h <= 0:
        raise CaptureError("Resolution width and height must be positive integers.")
    return w, h


def _sanitize_target_id(target_id: str | None) -> str:
    raw = (target_id or "").strip()
    if not raw:
        return f"_draft_{uuid.uuid4().hex[:10]}"
    if not SAFE_TARGET_RE.match(raw) or ".." in raw:
        raise BankValidationError(f"Invalid character/draft target id {target_id!r}.")
    return raw


class BankUIController:
    """Stateful backend bridging the Studio UI Bank tab to `cutforge/bank.py` & `cutforge/capture.py`."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        seed_path: Path | None = None,
        workspace_dir: Path | None = None,
        tts_cmd: str | None = None,
        start_session_fn: Callable[..., CaptureSession] = start_capture_session,
        finalize_session_fn: Callable[..., CaptureResult] = finalize_capture_session,
        auto_seed: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.workspace_dir = (workspace_dir or Path.cwd()).resolve()
        self.tts_cmd = tts_cmd
        self._start_session = start_session_fn
        self._finalize_session = finalize_session_fn
        self.seed_path = (seed_path or canonical_seed_path()).resolve()

        if db_path is not None:
            self.db_path = db_path.resolve()
        elif os.environ.get("CUTFORGE_BANK_DB"):
            self.db_path = resolve_bank_db_path(None)
        elif getattr(sys, "frozen", False):
            self.db_path = resolve_bank_db_path(None)
        else:
            self.db_path = (self.workspace_dir / "bank" / "bank.db").resolve()

        self.asset_root = default_asset_root(self.db_path)
        self.assets_base_dir = (self.asset_root / "bank" / "assets").resolve()

        self.active_session: Any | None = None
        self.active_target_id: str | None = None
        self.last_error: str | None = None

        if auto_seed and self.seed_path.is_file():
            seed_registry_safe(self.db_path, self.seed_path, add_missing_on_upgrade=True)

    # --- Helpers ---

    def _asset_url_for_rel(self, rel_path: str | None) -> str | None:
        if not rel_path:
            return None
        resolved = (self.asset_root / rel_path).resolve()
        if not resolved.is_file():
            return None
        try:
            sub = resolved.relative_to(self.assets_base_dir).as_posix()
        except ValueError:
            return None
        return f"/api/bank/asset?path={urllib.parse.quote(sub, safe='/')}"

    def _serialize_pair(self, rec: CharacterRecord, readiness: str) -> dict[str, Any]:
        comp = compute_pair_completeness(rec, self.asset_root)
        front_rel = rec.assets.get("front") or (next(iter(rec.assets.values())) if rec.assets else None)
        avatar_url = self._asset_url_for_rel(front_rel)
        avatar_is_video = bool(front_rel and Path(front_rel).suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"))
        return {
            "id": rec.id,
            "name": rec.name,
            "gender": rec.gender,
            "lanes": list(rec.lanes),
            "canon": rec.canon,
            "status": rec.status,
            "readiness": readiness,
            "completeness": comp["status"],
            "complete": comp["complete"],
            "missing_pieces": list(comp["missing"]),
            "voice_state": comp["voice_state"],
            "avatar_state": comp["avatar_state"],
            "voice_id": rec.voice_id,
            "voice_name": rec.voice_name,
            "voice_gender": rec.voice_gender,
            "voice_provider": rec.voice_provider,
            "voice_verified": rec.voice_verified,
            "accent_text": rec.accent_text,
            "accent_tag": rec.accent_tag,
            "avatar_kind": rec.avatar_kind,
            "mouth_box": (
                {
                    "x": rec.mouth_box[0],
                    "y": rec.mouth_box[1],
                    "w": rec.mouth_box[2],
                    "h": rec.mouth_box[3],
                }
                if rec.mouth_box is not None
                else None
            ),
            "mask_frozen": rec.mask_frozen,
            "source_kind": rec.source_kind,
            "source_clip_name": rec.source_clip_name,
            "source_clip_sha256": rec.source_clip_sha256,
            "voice_ref_path": rec.voice_ref_path,
            "voice_ref_duration": rec.voice_ref_duration,
            "voice_ref_loudness_lufs": rec.voice_ref_loudness_lufs,
            "assets": dict(rec.assets),
            "avatar_url": avatar_url,
            "avatar_is_video": avatar_is_video,
            "role_notes": rec.role_notes,
            "rules": list(rec.rules),
            "seed_note": rec.seed_note,
            "fallbacks": [
                {
                    "seq": fb.seq,
                    "voice_id": fb.voice_id,
                    "voice_name": fb.voice_name,
                    "scope": fb.scope,
                    "approved": fb.is_approved,
                    "approved_by": fb.approved_by,
                    "approved_on": fb.approved_on,
                    "note": fb.note,
                }
                for fb in rec.fallbacks
            ],
            "created_at": rec.created_at,
            "updated_at": rec.updated_at,
        }

    # --- Bank view & catalog ---

    def get_bank_view(self, *, include_retired: bool = False) -> dict[str, Any]:
        with self._lock:
            entries = list_characters(
                db_path=self.db_path,
                include_retired=include_retired,
                asset_root=self.asset_root,
            )
            pairs = [self._serialize_pair(rec, readiness) for rec, readiness in entries]
            complete_count = sum(1 for p in pairs if p["complete"])
            incomplete_count = len(pairs) - complete_count
            catalog = list_known_voice_catalog(db_path=self.db_path, seed_path=self.seed_path)
            active_rec = None
            if self.active_session is not None:
                active_rec = {
                    "target_id": self.active_target_id,
                    "take_id": getattr(self.active_session, "take_id", None),
                    "elapsed_seconds": round(float(getattr(self.active_session, "elapsed_seconds", 0.0)), 2),
                }
            return {
                "db_path": str(self.db_path),
                "seed_path": str(self.seed_path),
                "pair_count": len(pairs),
                "complete_count": complete_count,
                "incomplete_count": incomplete_count,
                "pairs": pairs,
                "voice_catalog": catalog,
                "valid_lanes": list(VALID_LANES),
                "recording": self.active_session is not None,
                "active_recording": active_rec,
                "last_error": self.last_error,
            }

    # --- Avatar upload (disk image -> portable character asset) ---

    def upload_avatar_image(
        self,
        *,
        target_id: str | None = None,
        filename: str = "avatar.png",
        data_b64: str = "",
    ) -> dict[str, Any]:
        clean_target = _sanitize_target_id(target_id)
        if not data_b64 or not isinstance(data_b64, str):
            raise BankValidationError("No image data received.")
        raw_b64 = data_b64.split(",", 1)[1] if "," in data_b64 and data_b64.startswith("data:") else data_b64
        try:
            raw_bytes = base64.b64decode(raw_b64, validate=False)
        except Exception as exc:
            raise BankValidationError(f"Invalid base64 image payload: {exc}") from exc
        if not raw_bytes:
            raise BankValidationError("Uploaded image file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_IMAGE_BYTES:
            raise BankValidationError("Uploaded avatar image exceeds 25 MB limit.")

        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.load()
                rgb = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
                w, h = rgb.size
                out_dir = self.assets_base_dir / clean_target
                out_dir.mkdir(parents=True, exist_ok=True)
                out_png = out_dir / "front.png"
                tmp_png = Path(f"{out_png}.tmp.png")
                rgb.save(tmp_png, format="PNG")
                os.replace(tmp_png, out_png)
        except (UnidentifiedImageError, OSError) as exc:
            raise BankValidationError(f"Uploaded file '{filename}' is not a valid image: {exc}") from exc

        rel = out_png.relative_to(self.asset_root).as_posix()
        return {
            "target_id": clean_target,
            "relative_path": rel,
            "asset_url": self._asset_url_for_rel(rel),
            "width": w,
            "height": h,
        }

    # --- Character-scoped webcam capture (reuses ONE Capture engine, NO project required) ---

    def _takes_dir_for(self, target_id: str) -> Path:
        clean = _sanitize_target_id(target_id)
        return self.assets_base_dir / clean / "takes"

    def list_character_takes(self, target_id: str) -> list[dict[str, Any]]:
        clean = _sanitize_target_id(target_id)
        takes_dir = self._takes_dir_for(clean)
        if not takes_dir.is_dir():
            return []
        takes = TakeRegistry(clips_dir=takes_dir, base_dir=self.asset_root).list_takes()
        enriched: list[dict[str, Any]] = []
        for t in takes:
            row = dict(t)
            row["video_url"] = self._asset_url_for_rel(t.get("relative_path"))
            row["thumb_url"] = self._asset_url_for_rel(t.get("thumbnail_rel"))
            enriched.append(row)
        return enriched

    def start_character_recording(
        self,
        *,
        target_id: str | None = None,
        camera: str | int | None = None,
        mic: str | int | None = None,
        resolution: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int = DEFAULT_CAPTURE_FPS,
        test_source: bool = False,
        retake_of: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.active_session is not None:
                raise CaptureError("A character webcam recording is already in progress. Stop it first.")
            clean_target = _sanitize_target_id(target_id)
            takes_dir = self._takes_dir_for(clean_target)
            takes_dir.mkdir(parents=True, exist_ok=True)

            if width is not None and height is not None:
                w, h = int(width), int(height)
            else:
                w, h = _parse_res(resolution)

            if retake_of:
                # Non-destructive retake: flag superseded, preserve file on disk
                TakeRegistry(clips_dir=takes_dir, base_dir=self.asset_root).supersede_take(retake_of)

            try:
                session = self._start_session(
                    project_path=None,
                    clips_dir=takes_dir,
                    base_dir=self.asset_root,
                    camera_selector=camera,
                    mic_selector=mic,
                    width=w,
                    height=h,
                    fps=int(fps),
                    test_source=bool(test_source),
                    retake_of=retake_of,
                )
            except Exception as exc:
                self.last_error = str(exc)
                raise

            self.active_session = session
            self.active_target_id = clean_target
            self.last_error = None
            return {
                "recording": True,
                "target_id": clean_target,
                "take_id": getattr(session, "take_id", None),
                "relative_path": getattr(session, "relative_path", None),
                "camera": getattr(session, "cam_label", None),
                "microphone": getattr(session, "mic_label", None),
            }

    def stop_character_recording(self, *, interrupted: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.active_session is None:
                return {"recording": False, "finalized": False, "target_id": self.active_target_id}
            session = self.active_session
            target_id = self.active_target_id or "_draft"
            self.active_session = None
            self.active_target_id = None
            try:
                result = self._finalize_session(session, interrupted=interrupted)
            except Exception as exc:
                self.last_error = str(exc)
                raise

            rel = result.relative_path
            if not rel and result.output_path is not None:
                try:
                    rel = result.output_path.resolve().relative_to(self.asset_root).as_posix()
                except ValueError:
                    rel = result.output_path.name
            take_id = result.output_path.stem
            takes = self.list_character_takes(target_id)
            return {
                "recording": False,
                "finalized": True,
                "target_id": target_id,
                "take_id": take_id,
                "relative_path": rel,
                "video_url": self._asset_url_for_rel(rel),
                "duration": result.provenance.actual_duration,
                "width": result.provenance.actual_width,
                "height": result.provenance.actual_height,
                "takes": takes,
            }

    def grab_character_avatar_frame(
        self,
        *,
        target_id: str,
        take_id: str,
        timestamp_seconds: float = 0.0,
    ) -> dict[str, Any]:
        clean_target = _sanitize_target_id(target_id)
        clean_take = (take_id or "").strip()
        if not re.match(r"^take-\d+$", clean_take):
            raise CaptureError(f"Invalid take id {take_id!r}.")
        mp4 = self._takes_dir_for(clean_target) / f"{clean_take}.mp4"
        if not mp4.is_file():
            raise CaptureError(f"Recorded take '{clean_take}' not found for target '{clean_target}'.")

        out_png = self.assets_base_dir / clean_target / "front.png"
        grab_take_frame(mp4, float(timestamp_seconds), out_png)
        rel = out_png.relative_to(self.asset_root).as_posix()
        return {
            "target_id": clean_target,
            "take_id": clean_take,
            "timestamp_seconds": round(float(timestamp_seconds), 3),
            "relative_path": rel,
            "asset_url": self._asset_url_for_rel(rel),
            "is_video": False,
        }

    def use_character_take_as_avatar(
        self,
        *,
        target_id: str,
        take_id: str,
    ) -> dict[str, Any]:
        clean_target = _sanitize_target_id(target_id)
        clean_take = (take_id or "").strip()
        if not re.match(r"^take-\d+$", clean_take):
            raise CaptureError(f"Invalid take id {take_id!r}.")
        mp4 = self._takes_dir_for(clean_target) / f"{clean_take}.mp4"
        if not mp4.is_file():
            raise CaptureError(f"Recorded take '{clean_take}' not found for target '{clean_target}'.")
        try:
            info = probe_media(mp4)
            if not info.has_video:
                raise CaptureError(f"Take '{clean_take}' has no video stream.")
        except FFmpegError as exc:
            raise CaptureError(f"Take '{clean_take}' failed media probe: {exc}") from exc

        rel = mp4.relative_to(self.asset_root).as_posix()
        return {
            "target_id": clean_target,
            "take_id": clean_take,
            "relative_path": rel,
            "asset_url": self._asset_url_for_rel(rel),
            "is_video": True,
        }

    # --- Promote staged draft assets into final character folder ---

    def _promote_staged_asset(
        self,
        raw_rel_path: str,
        final_char_id: str,
        *,
        draft_target_id: str | None = None,
    ) -> str:
        """If an avatar asset lives under `_draft_*`, move/copy it into `bank/assets/<final_char_id>/`."""
        norm_rel = raw_rel_path.replace("\\", "/").strip()
        if not norm_rel:
            return norm_rel
        src_abs = (self.asset_root / norm_rel).resolve()
        if not src_abs.is_file():
            return norm_rel

        final_dir = (self.assets_base_dir / final_char_id).resolve()
        try:
            src_abs.relative_to(final_dir)
            # Already inside the character's permanent assets folder
            return src_abs.relative_to(self.asset_root).as_posix()
        except ValueError:
            pass

        final_dir.mkdir(parents=True, exist_ok=True)
        # If there is a staging draft dir with recorded takes, preserve those takes inside the character folder too
        if draft_target_id and draft_target_id.startswith("_draft_") and SAFE_TARGET_RE.match(draft_target_id):
            draft_dir = (self.assets_base_dir / draft_target_id).resolve()
            draft_takes = draft_dir / "takes"
            if draft_takes.is_dir():
                dest_takes = final_dir / "takes"
                shutil.copytree(draft_takes, dest_takes, dirs_exist_ok=True)

        ext = src_abs.suffix.lower() or ".png"
        dest_file = final_dir / f"front{ext}"
        shutil.copyfile(src_abs, dest_file)
        return dest_file.relative_to(self.asset_root).as_posix()

    # --- Save / Edit / Verify / Check / Delete / Export ---

    def save_character(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not isinstance(payload, dict):
                raise BankValidationError("Invalid character payload.")

            name = str(payload.get("name") or "").strip()
            gender = str(payload.get("gender") or "female").strip().lower()
            lanes_raw = payload.get("lanes")
            if isinstance(lanes_raw, str):
                lanes = [x.strip() for x in lanes_raw.split(",") if x.strip()]
            elif isinstance(lanes_raw, list):
                lanes = [str(x).strip() for x in lanes_raw if str(x).strip()]
            else:
                lanes = ["training", "reel"]

            char_id_raw = payload.get("id")
            char_id = str(char_id_raw).strip() if isinstance(char_id_raw, str) and char_id_raw.strip() else None

            # Determine final character ID up front so staged assets can be placed in bank/assets/<final_id>/
            if char_id is None:
                existing = {rec.id for rec, _ in list_characters(db_path=self.db_path, include_retired=True)}
                target_char_id = slugify_character_id(name, existing)
            else:
                target_char_id = char_id

            avatar_mode = str(payload.get("avatar_mode") or "to_cast").strip().lower()
            avatar_asset_path = payload.get("avatar_asset_path")
            draft_target_id = payload.get("draft_target_id")
            avatar_assets: dict[str, str] | None = None
            if avatar_mode in ("upload", "webcam_frame", "webcam_take"):
                if not isinstance(avatar_asset_path, str) or not avatar_asset_path.strip():
                    raise BankValidationError(
                        "Record a take and pick a frame/video, upload an image, or choose 'Leave as TO CAST'."
                    )
                promoted = self._promote_staged_asset(
                    avatar_asset_path,
                    target_char_id,
                    draft_target_id=str(draft_target_id) if isinstance(draft_target_id, str) else None,
                )
                avatar_assets = {"front": promoted}

            raw_rules = payload.get("rules")
            rules: list[str] | None = None
            if isinstance(raw_rules, list):
                rules = [str(r).strip() for r in raw_rules if str(r).strip()]
            elif isinstance(raw_rules, str) and raw_rules.strip():
                rules = [ln.strip() for ln in raw_rules.splitlines() if ln.strip()]

            rec, comp = upsert_character_from_ui(
                name=name,
                gender=gender,
                lanes=lanes,
                role_notes=payload.get("role_notes"),
                rules=rules,
                accent=payload.get("accent"),
                accent_tag=payload.get("accent_tag"),
                canon=bool(payload.get("canon", False)),
                voice_mode=str(payload.get("voice_mode") or "to_confirm"),
                voice_id=payload.get("voice_id"),
                voice_name=payload.get("voice_name"),
                avatar_mode=avatar_mode,
                avatar_kind=payload.get("avatar_kind"),
                avatar_assets=avatar_assets,
                mouth_box=payload.get("mouth_box"),
                clear_mouth_box=bool(payload.get("clear_mouth_box", False)),
                mask_frozen=payload.get("mask_frozen") if "mask_frozen" in payload else None,
                char_id=target_char_id,
                db_path=self.db_path,
                asset_root=self.asset_root,
                seed_path=self.seed_path,
            )

            # Clean up temporary staging folder if promoted successfully
            if isinstance(draft_target_id, str) and draft_target_id.startswith("_draft_") and SAFE_TARGET_RE.match(draft_target_id):
                draft_dir = (self.assets_base_dir / draft_target_id).resolve()
                if draft_dir.is_dir():
                    shutil.rmtree(draft_dir, ignore_errors=True)

            readiness = "complete" if comp["complete"] else ("uncast" if comp["voice_state"] == "to_confirm" else "incomplete")
            return {
                "pair": self._serialize_pair(rec, readiness),
                "completeness": comp,
                "bank": self.get_bank_view(),
            }

    def verify_voice(
        self,
        char_id: str,
        *,
        method: str = "test_tts",
        tts_cmd: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            meth = (method or "test_tts").strip().lower()
            if meth not in ("test_tts", "explicit_confirm"):
                raise BankValidationError(f"Invalid verification method {method!r}.")
            rec, comp = verify_character_voice(
                char_id,
                db_path=self.db_path,
                asset_root=self.asset_root,
                tts_cmd=tts_cmd or self.tts_cmd,
                explicit_confirm=(meth == "explicit_confirm"),
            )
            readiness = "complete" if comp["complete"] else "incomplete"
            return {
                "pair": self._serialize_pair(rec, readiness),
                "completeness": comp,
                "bank": self.get_bank_view(),
            }

    def run_bank_check(
        self,
        *,
        char_id: str | None = None,
        tts_cmd: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            outcomes = check_bank(
                db_path=self.db_path,
                character_id=char_id,
                asset_root=self.asset_root,
                tts_cmd=tts_cmd or self.tts_cmd,
            )
            return {
                "outcomes": [
                    {
                        "id": oc.character_id,
                        "name": oc.name,
                        "lifecycle": oc.lifecycle,
                        "readiness": oc.readiness,
                        "completeness": oc.completeness,
                        "missing_pieces": list(oc.missing_pieces),
                        "active_voice": oc.active_voice,
                        "warnings": list(oc.warnings),
                        "errors": list(oc.errors),
                    }
                    for oc in outcomes
                ],
                "bank": self.get_bank_view(),
            }

    def delete_character(
        self,
        char_id: str,
        *,
        confirmed: bool = False,
        extra_search_roots: Sequence[Path] = (),
    ) -> dict[str, Any]:
        with self._lock:
            roots = [self.workspace_dir, *[Path(r) for r in extra_search_roots if r is not None]]
            res = bank_delete_character(
                char_id,
                db_path=self.db_path,
                confirmed=confirmed,
                project_search_roots=roots,
            )
            return {**res, "bank": self.get_bank_view()}

    def retire_character(self, char_id: str) -> dict[str, Any]:
        with self._lock:
            rec = bank_retire_character(char_id, db_path=self.db_path)
            return {"retired": True, "id": rec.id, "bank": self.get_bank_view()}

    def export_bank(self) -> dict[str, Any]:
        with self._lock:
            entries = list_characters(db_path=self.db_path, include_retired=True, asset_root=self.asset_root)
            return {
                "version": 1,
                "pairs": [rec.to_pair_dict() for rec, _ in entries],
            }

    # --- v2.9 Bank from Clip, Voice from Audio & Portable Backup ---

    def analyze_clip_for_bank(self, clip_path: Path | str) -> dict[str, Any]:
        """Step 1 of Bank-from-Clip UI: extract & rank candidate face frames + check audio."""
        resolved = Path(clip_path).expanduser().resolve()
        if not resolved.is_file():
            raise BankValidationError(f"Clip file not found: {resolved}")
        session_id = f"_clip_{uuid.uuid4().hex[:10]}"
        cand_dir = (self.assets_base_dir / session_id).resolve()
        candidates = extract_face_candidates(resolved, cand_dir, max_samples=8, top_k=4)
        if not candidates:
            shutil.rmtree(cand_dir, ignore_errors=True)
            raise ClipFaceNotFoundError(
                f"No usable face frame found in clip '{resolved.name}'. Ensure the character's face is visible."
            )
        info = probe_media(resolved)
        out_cands: list[dict[str, Any]] = []
        for c in candidates:
            rel_under = c.frame_path.resolve().relative_to(self.assets_base_dir.resolve()).as_posix()
            d = c.to_dict()
            d["preview_url"] = f"/api/bank/asset?path={urllib.parse.quote(rel_under, safe='/')}"
            d["rel_under_assets"] = rel_under
            out_cands.append(d)
        return {
            "session_id": session_id,
            "clip_path": str(resolved),
            "clip_name": resolved.name,
            "has_audio": bool(info.has_audio),
            "duration_seconds": info.duration,
            "candidates": out_cands,
        }

    def commit_bank_from_clip(
        self,
        *,
        clip_path: Path | str,
        name: str,
        gender: str = "male",
        char_id: str | None = None,
        lanes: Sequence[str] = ("short", "training"),
        picked_rel_under_assets: str | None = None,
        mouth_box: Any = None,
        role_notes: str | None = None,
    ) -> dict[str, Any]:
        """Step 2 of Bank-from-Clip UI: persist picked face plate, mouth box & trimmed voice ref."""
        with self._lock:
            picked_frame: Path | None = None
            if picked_rel_under_assets:
                picked_frame = self.resolve_asset_file(picked_rel_under_assets)
            res = bank_from_video_clip(
                Path(clip_path),
                name=name,
                gender=gender,
                char_id=char_id,
                lanes=lanes,
                mouth_box=mouth_box,
                picked_frame_path=picked_frame,
                role_notes=role_notes,
                db_path=self.db_path,
            )
            rec = res["character"]
            return {
                "character": self._serialize_pair(rec, "complete" if res["completeness"]["complete"] else "incomplete"),
                "completeness": res["completeness"],
                "voice_missing": res["voice_missing"],
                "voice_ref_duration": res["voice_ref_duration"],
                "voice_ref_loudness_lufs": res["voice_ref_loudness_lufs"],
                "bank": self.get_bank_view(),
            }

    def commit_bank_voice_from_audio(
        self,
        *,
        audio_path: Path | str,
        name: str,
        gender: str = "male",
        char_id: str | None = None,
        lanes: Sequence[str] = ("short", "training"),
        role_notes: str | None = None,
    ) -> dict[str, Any]:
        """Bank a voice-only INCOMPLETE pair from an audio file."""
        with self._lock:
            res = bank_voice_from_audio(
                Path(audio_path),
                name=name,
                gender=gender,
                char_id=char_id,
                lanes=lanes,
                role_notes=role_notes,
                db_path=self.db_path,
            )
            rec = res["character"]
            return {
                "character": self._serialize_pair(rec, "incomplete"),
                "completeness": res["completeness"],
                "voice_ref_duration": res["voice_ref_duration"],
                "voice_ref_loudness_lufs": res["voice_ref_loudness_lufs"],
                "bank": self.get_bank_view(),
            }

    def export_backup_bundle_bytes(self) -> tuple[str, bytes]:
        """Build a portable ZIP backup bundle in memory for direct UI download."""
        import tempfile as _tf

        with self._lock:
            with _tf.TemporaryDirectory(prefix="cutforge_uibkp_") as td:
                zip_p = Path(td) / "cutforge-bank-backup.zip"
                export_bank_backup(zip_p, db_path=self.db_path)
                return zip_p.name, zip_p.read_bytes()

    def import_backup_bundle_bytes(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        """Import an uploaded backup ZIP/JSON adds-only and return updated bank view."""
        import tempfile as _tf

        if not raw_bytes:
            raise BankValidationError("Uploaded backup file is empty.")
        suffix = Path(filename or "backup.zip").suffix.lower() or ".zip"
        with self._lock:
            with _tf.TemporaryDirectory(prefix="cutforge_uiimp_") as td:
                bpath = Path(td) / f"upload{suffix}"
                bpath.write_bytes(raw_bytes)
                res = import_bank_backup(bpath, db_path=self.db_path)
            return {**res, "bank": self.get_bank_view()}

    def resolve_asset_file(self, rel_under_assets: str) -> Path:
        """Safely resolve a file strictly inside `<asset_root>/bank/assets/`."""
        clean = (rel_under_assets or "").strip().replace("\\", "/").lstrip("/")
        if not clean or ".." in Path(clean).parts:
            raise PreviewAccessError("Invalid bank asset path (path traversal refused).")
        base = self.assets_base_dir.resolve()
        candidate = (base / clean).resolve()
        try:
            candidate.relative_to(base)
        except ValueError as exc:
            raise PreviewAccessError("Access outside bank assets directory is refused.") from exc
        if not candidate.is_file():
            raise PreviewNotFoundError(f"Bank asset not found: {clean}")
        return candidate
