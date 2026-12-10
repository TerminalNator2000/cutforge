"""Bank-from-Clip, Bank-Voice-from-Audio & Portable Bank Registry Backup (CutForge v2.9.0).

Pure Python stdlib + Pillow + ffmpeg — zero model downloads, zero external services.

Honesty contract:
- "Bank from clip" extracts reference assets (ranked face frame plate, mouth box,
  and trimmed voice reference WAV with measured duration & loudness) for generation
  and speaking shots. It does NOT fine-tune or train any AI model.
- Faceless clips refuse and create NO pair.
- Silent clips (no usable speech audio) bank face-only as INCOMPLETE — voice missing.
- Audio-only sources bank voice-only as INCOMPLETE — face/avatar missing.
- Bank backup import is strictly ADDS-ONLY (never overwrites existing pair IDs).
"""

from __future__ import annotations

import array
import json
import math
import os
import shutil
import tempfile
import wave
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from . import __version__
from .bank import (
    BankError,
    BankValidationError,
    CharacterRecord,
    _connect,
    _cross_check_voice_gender,
    _load_character_from_conn,
    _normalize_pair_input,
    _resolve_asset_path,
    _write_character_rows,
    compute_pair_completeness,
    default_asset_root,
    export_registry,
    parse_mouth_box,
    resolve_bank_db_path,
    slugify_character_id,
)
from .cache import sha256_file
from .media import FFmpegError, atomic_tmp_path, probe_duration, probe_media, run_ffmpeg


class ClipFaceNotFoundError(BankValidationError):
    """Raised when a video clip contains no usable face frame to bank."""


class ClipAudioError(BankValidationError):
    """Raised when an audio-only source contains no usable speech audio."""


@dataclass(frozen=True)
class FaceCandidate:
    index: int
    timestamp_seconds: float
    frame_path: Path
    score: float
    sharpness: float
    face_size: float
    frontalness: float
    face_box: tuple[float, float, float, float]
    suggested_mouth_box: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "timestamp_seconds": round(self.timestamp_seconds, 3),
            "frame_path": str(self.frame_path),
            "score": round(self.score, 4),
            "sharpness": round(self.sharpness, 4),
            "face_size": round(self.face_size, 4),
            "frontalness": round(self.frontalness, 4),
            "face_box": [round(v, 4) for v in self.face_box],
            "suggested_mouth_box": [round(v, 4) for v in self.suggested_mouth_box],
        }


@dataclass(frozen=True)
class VoiceReferenceResult:
    wav_path: Path
    duration_seconds: float
    loudness_lufs: float
    trimmed_start_seconds: float
    trimmed_end_seconds: float


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_skin_pixel_rgb(r: int, g: int, b: int) -> bool:
    """Offline YCbCr skin-tone chrominance classifier (diverse tones, rejects flat synthetic bars)."""
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    if y < 48.0 or y > 245.0:
        return False
    if not (77.0 <= cb <= 127.0 and 133.0 <= cr <= 173.0):
        return False
    # Reject flat gray/achromatic pixels
    if max(r, g, b) - min(r, g, b) < 12:
        return False
    return True


def score_face_frame(frame_path: Path) -> dict[str, Any] | None:
    """Analyze a single frame offline (Pillow only) for face presence, sharpness & frontalness.

    Returns scoring dict with `face_box` and `suggested_mouth_box`, or None if no usable face.
    """
    with Image.open(frame_path) as im:
        rgb = im.convert("RGB")
        sw, sh = 96, 54
        small = rgb.resize((sw, sh), Image.Resampling.BILINEAR)
        gray = small.convert("L")
        px = small.tobytes()
        gpx = gray.tobytes()

    # Scan portrait zone (exclude extreme borders)
    x_min_z = int(sw * 0.12)
    x_max_z = int(sw * 0.88)
    y_min_z = int(sh * 0.06)
    y_max_z = int(sh * 0.88)

    skin_coords: list[tuple[int, int]] = []
    for y in range(y_min_z, y_max_z):
        row_off = y * sw
        for x in range(x_min_z, x_max_z):
            off = (row_off + x) * 3
            if _is_skin_pixel_rgb(px[off], px[off + 1], px[off + 2]):
                skin_coords.append((x, y))

    zone_area = max(1, (x_max_z - x_min_z) * (y_max_z - y_min_z))
    skin_ratio = len(skin_coords) / float(zone_area)

    # Reject frames with too little face area OR uniform full-screen skin/tan washes
    if skin_ratio < 0.025 or skin_ratio > 0.65:
        return None

    # Robust bounding box using 10th..90th percentiles to reject stray background flecks
    xs = sorted(p[0] for p in skin_coords)
    ys = sorted(p[1] for p in skin_coords)
    n = len(xs)
    bx0 = xs[int(n * 0.08)]
    bx1 = xs[min(n - 1, int(n * 0.92))]
    by0 = ys[int(n * 0.08)]
    by1 = ys[min(n - 1, int(n * 0.92))]
    bw = bx1 - bx0 + 1
    bh = by1 - by0 + 1

    if bw < 6 or bh < 6:
        return None

    # Require reasonable facial compactness (not thin horizontal stripe or scattered noise)
    aspect = bw / float(bh)
    if aspect < 0.35 or aspect > 2.4:
        return None

    box_area = float(bw * bh)
    fill_density = sum(1 for x, y in skin_coords if bx0 <= x <= bx1 and by0 <= y <= by1) / max(1.0, box_area)
    if fill_density < 0.32:
        return None

    # Compute internal grayscale contrast & sharpness inside the detected face box
    # (Rejects featureless blank rectangles with no eyes/nose/mouth structure!)
    vals: list[int] = []
    grad_sum = 0.0
    grad_cnt = 0
    for y in range(by0, by1):
        row_off = y * sw
        next_off = min(sh - 1, y + 1) * sw
        for x in range(bx0, bx1):
            v = gpx[row_off + x]
            vals.append(v)
            vx = gpx[row_off + min(sw - 1, x + 1)]
            vy = gpx[next_off + x]
            grad_sum += abs(v - vx) + abs(v - vy)
            grad_cnt += 1

    if not vals:
        return None
    mean_v = sum(vals) / float(len(vals))
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / float(len(vals)))
    if std_v < 3.5:
        return None

    sharpness = min(1.0, (grad_sum / max(1, grad_cnt)) / 42.0)

    # Frontalness: horizontal left-right mirror symmetry inside face crop + centering
    sym_diff = 0.0
    sym_cnt = 0
    half_w = max(1, bw // 2)
    for y in range(by0, by1 + 1):
        row_off = y * sw
        for dx in range(half_w):
            lv = gpx[row_off + bx0 + dx]
            rv = gpx[row_off + bx1 - dx]
            sym_diff += abs(lv - rv)
            sym_cnt += 1
    sym_score = max(0.0, 1.0 - (sym_diff / max(1, sym_cnt)) / 128.0)

    fx = bx0 / float(sw)
    fy = by0 / float(sh)
    fw = bw / float(sw)
    fh = bh / float(sh)
    face_cx = fx + fw * 0.5
    center_score = max(0.0, 1.0 - abs(face_cx - 0.5) * 1.8)
    frontalness = 0.65 * sym_score + 0.35 * center_score

    # Face size score (ideal portrait head fills ~6%-30% of frame)
    face_area_rel = fw * fh
    size_score = min(1.0, face_area_rel / 0.14)

    total_score = 0.40 * sharpness + 0.30 * size_score + 0.30 * frontalness

    # Suggested mouth box inside lower third of detected face box
    mx = max(0.02, min(0.85, fx + fw * 0.22))
    my = max(0.02, min(0.88, fy + fh * 0.64))
    mw = max(0.08, min(1.0 - mx - 0.01, fw * 0.56))
    mh = max(0.06, min(1.0 - my - 0.01, fh * 0.24))

    return {
        "score": total_score,
        "sharpness": sharpness,
        "face_size": face_area_rel,
        "frontalness": frontalness,
        "face_box": (fx, fy, fw, fh),
        "suggested_mouth_box": (mx, my, mw, mh),
    }


def extract_face_candidates(
    clip_path: Path,
    out_dir: Path,
    *,
    max_samples: int = 8,
    top_k: int = 4,
) -> list[FaceCandidate]:
    """Sample frames across `clip_path`, score offline, and return top ranked face candidates."""
    resolved = clip_path.resolve()
    if not resolved.is_file():
        raise BankValidationError(f"Clip file not found: {resolved}")
    info = probe_media(resolved)
    if not info.has_video:
        raise BankValidationError(f"File '{resolved.name}' has no video stream.")

    out_dir.mkdir(parents=True, exist_ok=True)
    dur = float(info.duration or 0.0)
    if info.is_image or dur <= 0.2:
        timestamps = [0.0]
    else:
        n_samples = max(3, min(int(max_samples), max(3, int(round(dur * 2.0)))))
        start_t = dur * 0.10
        end_t = dur * 0.90
        if n_samples == 1 or end_t <= start_t:
            timestamps = [dur * 0.5]
        else:
            step = (end_t - start_t) / float(n_samples - 1)
            timestamps = [start_t + i * step for i in range(n_samples)]

    scored: list[FaceCandidate] = []
    for idx, ts in enumerate(timestamps):
        frame_png = out_dir / f"cand_{idx:02d}.png"
        try:
            run_ffmpeg(
                [
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(resolved),
                    "-frames:v",
                    "1",
                    "-f",
                    "image2",
                    str(frame_png),
                ],
                description=f"extract candidate frame {idx} at {ts:.2f}s ({resolved.name})",
            )
        except FFmpegError:
            continue
        if not frame_png.is_file() or frame_png.stat().st_size == 0:
            continue
        metrics = score_face_frame(frame_png)
        if metrics is None:
            frame_png.unlink(missing_ok=True)
            continue
        scored.append(
            FaceCandidate(
                index=idx,
                timestamp_seconds=ts,
                frame_path=frame_png,
                score=float(metrics["score"]),
                sharpness=float(metrics["sharpness"]),
                face_size=float(metrics["face_size"]),
                frontalness=float(metrics["frontalness"]),
                face_box=metrics["face_box"],
                suggested_mouth_box=metrics["suggested_mouth_box"],
            )
        )

    scored.sort(key=lambda c: c.score, reverse=True)
    top = scored[: max(1, int(top_k))]
    kept_paths = {c.frame_path for c in top}
    for c in scored[len(top) :]:
        if c.frame_path not in kept_paths:
            c.frame_path.unlink(missing_ok=True)
    return top


def extract_voice_reference(
    media_path: Path,
    out_wav: Path,
    *,
    min_seconds: float = 0.5,
    max_seconds: float = 30.0,
) -> VoiceReferenceResult | None:
    """Extract clean trimmed speech WAV reference from video or audio file; returns None if silent/no audio."""
    resolved = media_path.resolve()
    info = probe_media(resolved)
    if not info.has_audio:
        return None

    with tempfile.TemporaryDirectory(prefix="cutforge_vref_") as td:
        raw_mono = Path(td) / "mono16.wav"
        try:
            run_ffmpeg(
                [
                    "-i",
                    str(resolved),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    "-f",
                    "wav",
                    str(raw_mono),
                ],
                description=f"extract mono PCM for voice reference ({resolved.name})",
            )
        except FFmpegError:
            return None

        if not raw_mono.is_file() or raw_mono.stat().st_size <= 44:
            return None

        with wave.open(str(raw_mono), "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw_bytes = wf.readframes(n_frames)

        if sr <= 0 or n_frames <= 0:
            return None

        samples = array.array("h")
        samples.frombytes(raw_bytes)
        win_len = max(1, int(round(sr * 0.05)))  # 50ms windows
        n_wins = max(1, len(samples) // win_len)
        win_rms: list[float] = []
        for wi in range(n_wins):
            s0 = wi * win_len
            s1 = min(len(samples), s0 + win_len)
            acc = 0.0
            for v in samples[s0:s1]:
                acc += float(v) * float(v)
            win_rms.append(math.sqrt(acc / float(max(1, s1 - s0))) / 32768.0)

        peak_rms = max(win_rms) if win_rms else 0.0
        # Reject digital silence or faint room noise
        if peak_rms < 0.012:
            return None

        thresh = max(0.008, peak_rms * 0.12)
        active = [i for i, r in enumerate(win_rms) if r >= thresh]
        if not active:
            return None

        total_dur = len(samples) / float(sr)
        start_sec = max(0.0, active[0] * 0.05 - 0.12)
        end_sec = min(total_dur, (active[-1] + 1) * 0.05 + 0.12)
        if end_sec - start_sec < min_seconds:
            return None
        if end_sec - start_sec > max_seconds:
            end_sec = start_sec + max_seconds

        # Measure integrated RMS loudness over trimmed window (approx LUFS)
        s0 = max(0, int(round(start_sec * sr)))
        s1 = min(len(samples), int(round(end_sec * sr)))
        seg_samples = samples[s0:s1]
        if not seg_samples:
            return None
        rms_total = math.sqrt(sum(float(v) * float(v) for v in seg_samples) / float(len(seg_samples))) / 32768.0
        loudness_lufs = round(20.0 * math.log10(max(1e-6, rms_total)) - 0.691, 2)

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_wav = atomic_tmp_path(out_wav)
        run_ffmpeg(
            [
                "-ss",
                f"{start_sec:.3f}",
                "-to",
                f"{end_sec:.3f}",
                "-i",
                str(resolved),
                "-vn",
                "-ar",
                "48000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                str(tmp_wav),
            ],
            description=f"trim clean voice reference ({resolved.name})",
        )
        dur_probed = probe_duration(tmp_wav)
        os.replace(tmp_wav, out_wav)

        return VoiceReferenceResult(
            wav_path=out_wav,
            duration_seconds=round(dur_probed, 3),
            loudness_lufs=loudness_lufs,
            trimmed_start_seconds=round(start_sec, 3),
            trimmed_end_seconds=round(end_sec, 3),
        )


def bank_from_video_clip(
    clip_path: Path,
    *,
    name: str,
    gender: str = "male",
    char_id: str | None = None,
    lanes: Sequence[str] = ("short", "training"),
    mouth_box: Any = None,
    picked_frame_path: Path | None = None,
    voice_id: str | None = None,
    voice_name: str | None = None,
    role_notes: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Bank a character/voice pair directly from ONE video clip.

    - Extracts & ranks face frames (refuses with ClipFaceNotFoundError and saves NOTHING if faceless).
    - Stores chosen face frame PNG + confirmed/suggested mouth_box.
    - Extracts & trims clean speech reference WAV with measured duration & loudness.
    - If audio is missing/silent: banks face-only as INCOMPLETE — voice missing.
    - Records provenance: source='clip', filename, sha256.
    """
    resolved_clip = clip_path.resolve()
    if not resolved_clip.is_file():
        raise BankValidationError(f"Video clip not found: {resolved_clip}")

    clean_name = (name or "").strip()
    if not clean_name:
        raise BankValidationError("Character name is required.")
    clean_gender = (gender or "").strip().lower()
    if clean_gender not in ("male", "female"):
        raise BankValidationError(f"Gender must be 'male' or 'female', got {gender!r}.")

    cid = (char_id or "").strip().lower() or slugify_character_id(clean_name)
    resolved_db = resolve_bank_db_path(db_path)
    asset_root = default_asset_root(resolved_db)

    # Check ID / name uniqueness BEFORE writing any asset files
    conn_chk = _connect(resolved_db)
    try:
        if conn_chk.execute("SELECT 1 FROM characters WHERE id = ?;", (cid,)).fetchone() is not None:
            raise BankValidationError(f"Character id '{cid}' already exists in {resolved_db}.")
        if conn_chk.execute("SELECT 1 FROM characters WHERE name = ? COLLATE NOCASE;", (clean_name,)).fetchone() is not None:
            raise BankValidationError(f"Character name {clean_name!r} already exists in {resolved_db}.")
    finally:
        conn_chk.close()

    clip_hash = sha256_file(resolved_clip)

    # 1. Face extraction (must succeed before writing anything to the bank!)
    with tempfile.TemporaryDirectory(prefix="cutforge_clip_cand_") as td:
        cand_dir = Path(td)
        chosen_frame_src: Path
        suggested_mb: tuple[float, float, float, float]

        if picked_frame_path is not None and picked_frame_path.resolve().is_file():
            metrics = score_face_frame(picked_frame_path.resolve())
            if metrics is None:
                raise ClipFaceNotFoundError(
                    f"Selected frame '{picked_frame_path.name}' has no usable face. No pair was created."
                )
            chosen_frame_src = picked_frame_path.resolve()
            suggested_mb = metrics["suggested_mouth_box"]
        else:
            candidates = extract_face_candidates(resolved_clip, cand_dir)
            if not candidates:
                raise ClipFaceNotFoundError(
                    f"No usable face frame found in clip '{resolved_clip.name}'. "
                    "Ensure the character's face is clearly visible and well-lit. No pair was created."
                )
            best = candidates[0]
            chosen_frame_src = best.frame_path
            suggested_mb = best.suggested_mouth_box

        final_mouth_box = parse_mouth_box(mouth_box) if mouth_box is not None else suggested_mb

        # Persist assets under <asset_root>/bank/assets/<cid>/
        char_assets_dir = (asset_root / "bank" / "assets" / cid).resolve()
        char_assets_dir.mkdir(parents=True, exist_ok=True)
        front_png = char_assets_dir / "front.png"
        shutil.copy2(chosen_frame_src, front_png)
        front_rel = front_png.relative_to(asset_root).as_posix()

        # 2. Voice reference extraction (graceful face-only INCOMPLETE on silent/no-audio clips)
        vref_wav = char_assets_dir / "voice_ref.wav"
        vref = extract_voice_reference(resolved_clip, vref_wav)

        voice_ref_rel: str | None = None
        voice_ref_dur: float | None = None
        voice_ref_lufs: float | None = None
        voice_missing = False
        if vref is not None:
            voice_ref_rel = vref.wav_path.relative_to(asset_root).as_posix()
            voice_ref_dur = vref.duration_seconds
            voice_ref_lufs = vref.loudness_lufs
        else:
            voice_missing = True
            vref_wav.unlink(missing_ok=True)

        seed_note = (
            "INCOMPLETE — voice missing (source clip had no usable speech audio)"
            if voice_missing
            else "Banked reference assets (face plate, mouth box, voice reference) from video clip"
        )

        pair_payload: dict[str, Any] = {
            "id": cid,
            "name": clean_name,
            "gender": clean_gender,
            "lanes": list(lanes) if lanes else ["short"],
            "canon": False,
            "voice": {
                "primary": voice_id.strip() if (voice_id and voice_id.strip()) else None,
                "primary_name": voice_name.strip() if (voice_name and voice_name.strip()) else (f"{clean_name} (clip ref)" if vref else None),
                "gender": clean_gender if (voice_id and voice_id.strip()) else None,
                "reference_sample": (
                    {
                        "path": voice_ref_rel,
                        "duration_seconds": voice_ref_dur,
                        "loudness_lufs": voice_ref_lufs,
                    }
                    if voice_ref_rel
                    else None
                ),
            },
            "avatar": {
                "kind": "clip_presenter",
                "assets": {"front": front_rel},
                "mouth_box": {
                    "x": round(final_mouth_box[0], 6),
                    "y": round(final_mouth_box[1], 6),
                    "w": round(final_mouth_box[2], 6),
                    "h": round(final_mouth_box[3], 6),
                },
                "rules": [
                    f"Clip-derived reference assets from {resolved_clip.name} (no model fine-tuning)."
                ],
            },
            "status": "active",
            "seed_note": seed_note,
            "notes": role_notes,
            "source": "clip",
            "provenance": {
                "source": "clip",
                "filename": resolved_clip.name,
                "sha256": clip_hash,
            },
        }
        norm, errs = _normalize_pair_input(pair_payload, is_import=True)
        if errs:
            shutil.rmtree(char_assets_dir, ignore_errors=True)
            raise BankValidationError("Cannot bank from clip:\n  - " + "\n  - ".join(errs))

        conn = _connect(resolved_db)
        try:
            with conn:
                _write_character_rows(conn, norm, replace_existing=False)
            saved = _load_character_from_conn(conn, cid)
            assert saved is not None
        finally:
            conn.close()

    comp = compute_pair_completeness(saved, asset_root)
    return {
        "character": saved,
        "completeness": comp,
        "voice_missing": voice_missing,
        "plate_path": str(front_png),
        "mouth_box": list(final_mouth_box),
        "voice_ref_path": str(vref_wav) if vref is not None else None,
        "voice_ref_duration": voice_ref_dur,
        "voice_ref_loudness_lufs": voice_ref_lufs,
        "source": "clip",
        "source_clip_name": resolved_clip.name,
        "source_clip_sha256": clip_hash,
    }


def bank_voice_from_audio(
    audio_path: Path,
    *,
    name: str,
    gender: str = "male",
    char_id: str | None = None,
    lanes: Sequence[str] = ("short", "training"),
    role_notes: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Bank a voice-only reference pair from an audio file (INCOMPLETE — face/avatar missing)."""
    resolved_audio = audio_path.resolve()
    if not resolved_audio.is_file():
        raise BankValidationError(f"Audio file not found: {resolved_audio}")

    clean_name = (name or "").strip()
    if not clean_name:
        raise BankValidationError("Character name is required.")
    clean_gender = (gender or "").strip().lower()
    if clean_gender not in ("male", "female"):
        raise BankValidationError(f"Gender must be 'male' or 'female', got {gender!r}.")

    cid = (char_id or "").strip().lower() or slugify_character_id(clean_name)
    resolved_db = resolve_bank_db_path(db_path)
    asset_root = default_asset_root(resolved_db)

    conn_chk = _connect(resolved_db)
    try:
        if conn_chk.execute("SELECT 1 FROM characters WHERE id = ?;", (cid,)).fetchone() is not None:
            raise BankValidationError(f"Character id '{cid}' already exists in {resolved_db}.")
        if conn_chk.execute("SELECT 1 FROM characters WHERE name = ? COLLATE NOCASE;", (clean_name,)).fetchone() is not None:
            raise BankValidationError(f"Character name {clean_name!r} already exists in {resolved_db}.")
    finally:
        conn_chk.close()

    audio_hash = sha256_file(resolved_audio)
    char_assets_dir = (asset_root / "bank" / "assets" / cid).resolve()
    vref_wav = char_assets_dir / "voice_ref.wav"
    vref = extract_voice_reference(resolved_audio, vref_wav)
    if vref is None:
        shutil.rmtree(char_assets_dir, ignore_errors=True)
        raise ClipAudioError(
            f"Audio file '{resolved_audio.name}' has no usable speech audio (silent or too short). No pair was created."
        )

    vref_rel = vref.wav_path.relative_to(asset_root).as_posix()
    pair_payload: dict[str, Any] = {
        "id": cid,
        "name": clean_name,
        "gender": clean_gender,
        "lanes": list(lanes) if lanes else ["short"],
        "canon": False,
        "voice": {
            "primary": None,
            "primary_name": f"{clean_name} (audio ref)",
            "gender": None,
            "reference_sample": {
                "path": vref_rel,
                "duration_seconds": vref.duration_seconds,
                "loudness_lufs": vref.loudness_lufs,
            },
        },
        "avatar": {
            "kind": "to_cast",
            "assets": {},
            "rules": [f"Audio-only voice reference from {resolved_audio.name}; face/avatar TO CAST."],
        },
        "status": "active",
        "seed_note": "INCOMPLETE — face/avatar missing (banked from audio only)",
        "notes": role_notes,
        "source": "audio",
        "provenance": {
            "source": "audio",
            "filename": resolved_audio.name,
            "sha256": audio_hash,
        },
    }
    norm, errs = _normalize_pair_input(pair_payload, is_import=True)
    if errs:
        shutil.rmtree(char_assets_dir, ignore_errors=True)
        raise BankValidationError("Cannot bank voice from audio:\n  - " + "\n  - ".join(errs))

    conn = _connect(resolved_db)
    try:
        with conn:
            _write_character_rows(conn, norm, replace_existing=False)
        saved = _load_character_from_conn(conn, cid)
        assert saved is not None
    finally:
        conn.close()

    comp = compute_pair_completeness(saved, asset_root)
    return {
        "character": saved,
        "completeness": comp,
        "voice_ref_path": str(vref_wav),
        "voice_ref_duration": vref.duration_seconds,
        "voice_ref_loudness_lufs": vref.loudness_lufs,
        "source": "audio",
        "source_clip_name": resolved_audio.name,
        "source_clip_sha256": audio_hash,
    }


# ---------------------------------------------------------------------------
# Portable Bank Registry Backup (Export & Adds-Only Import)
# ---------------------------------------------------------------------------

def export_bank_backup(
    out_path: Path,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Export one portable backup bundle (ZIP with registry.json + manifest.json + local assets)."""
    resolved_db = resolve_bank_db_path(db_path, require_exists=True)
    asset_root = default_asset_root(resolved_db)
    target = out_path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cutforge_bank_exp_") as td:
        reg_json = Path(td) / "registry.json"
        export_registry(reg_json, db_path=resolved_db)
        reg_data = json.loads(reg_json.read_text(encoding="utf-8"))
        pairs = reg_data.get("pairs") or []

        manifest_assets: list[dict[str, Any]] = []
        seen_rel: set[str] = set()

        def _record_asset(rel_str: str | None) -> None:
            if not rel_str or not isinstance(rel_str, str):
                return
            rel_norm = rel_str.replace("\\", "/").lstrip("/")
            if rel_norm in seen_rel or ".." in rel_norm.split("/"):
                return
            resolved_a = _resolve_asset_path(rel_str, asset_root)
            if not resolved_a.is_file():
                return
            seen_rel.add(rel_norm)
            manifest_assets.append(
                {
                    "rel_path": rel_norm,
                    "size_bytes": resolved_a.stat().st_size,
                    "sha256": sha256_file(resolved_a),
                    "_abs": str(resolved_a),
                }
            )

        for p in pairs:
            if not isinstance(p, dict):
                continue
            av = p.get("avatar") or {}
            for _angle, ap in (av.get("assets") or {}).items():
                _record_asset(ap)
            vc = p.get("voice") or {}
            ref_s = vc.get("reference_sample")
            if isinstance(ref_s, dict):
                _record_asset(ref_s.get("path"))

        manifest_clean = {
            "schema": "cutforge.bank_backup.v1",
            "tool_version": __version__,
            "exported_at_utc": _utc_now_iso(),
            "pair_count": len(pairs),
            "asset_count": len(manifest_assets),
            "assets": [
                {
                    "rel_path": a["rel_path"],
                    "size_bytes": a["size_bytes"],
                    "sha256": a["sha256"],
                }
                for a in manifest_assets
            ],
        }

        if target.suffix.lower() == ".json":
            bundle_payload = {
                "manifest": manifest_clean,
                "registry": reg_data,
            }
            tmp = atomic_tmp_path(target)
            tmp.write_text(json.dumps(bundle_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, target)
        else:
            tmp_zip = atomic_tmp_path(target)
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                zf.writestr("registry.json", json.dumps(reg_data, indent=2, ensure_ascii=False) + "\n")
                zf.writestr("manifest.json", json.dumps(manifest_clean, indent=2, ensure_ascii=False) + "\n")
                for a in manifest_assets:
                    zf.write(Path(a["_abs"]), arcname="assets/" + a["rel_path"])
            os.replace(tmp_zip, target)

    return {
        "backup_path": str(target),
        "pair_count": len(pairs),
        "asset_count": len(manifest_assets),
        "size_bytes": target.stat().st_size,
    }


def import_bank_backup(
    bundle_path: Path,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Import a portable bank backup bundle ADDS-ONLY (never overwrites existing pair IDs)."""
    resolved_bundle = bundle_path.resolve()
    if not resolved_bundle.is_file():
        raise BankValidationError(f"Bank backup file not found: {resolved_bundle}")

    resolved_db = resolve_bank_db_path(db_path)
    asset_root = default_asset_root(resolved_db)

    reg_data: dict[str, Any]
    manifest: dict[str, Any] | None = None
    restored_assets = 0

    if zipfile.is_zipfile(resolved_bundle):
        with zipfile.ZipFile(resolved_bundle, "r") as zf:
            names = set(zf.namelist())
            if "registry.json" not in names:
                raise BankValidationError(f"Invalid bank backup ZIP (missing registry.json): {resolved_bundle.name}")
            reg_data = json.loads(zf.read("registry.json").decode("utf-8"))
            if "manifest.json" in names:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))

            expected_hashes: dict[str, str] = {}
            if isinstance(manifest, dict):
                for item in manifest.get("assets") or []:
                    if isinstance(item, dict) and item.get("rel_path") and item.get("sha256"):
                        expected_hashes[str(item["rel_path"])] = str(item["sha256"])

            for member in zf.namelist():
                if not member.startswith("assets/") or member.endswith("/"):
                    continue
                rel_p = member[len("assets/") :]
                if ".." in Path(rel_p).parts or Path(rel_p).is_absolute():
                    continue
                dest = (asset_root / rel_p).resolve()
                try:
                    dest.relative_to(asset_root.resolve())
                except ValueError:
                    continue
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                data_bytes = zf.read(member)
                tmp_a = atomic_tmp_path(dest)
                tmp_a.write_bytes(data_bytes)
                if rel_p in expected_hashes:
                    actual_sha = sha256_file(tmp_a)
                    if actual_sha != expected_hashes[rel_p]:
                        tmp_a.unlink(missing_ok=True)
                        raise BankValidationError(
                            f"Asset hash mismatch in backup for '{rel_p}' "
                            f"(expected {expected_hashes[rel_p][:12]}, got {actual_sha[:12]})."
                        )
                os.replace(tmp_a, dest)
                restored_assets += 1
    else:
        raw = json.loads(resolved_bundle.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("registry"), dict):
            reg_data = raw["registry"]
            manifest = raw.get("manifest") if isinstance(raw.get("manifest"), dict) else None
        elif isinstance(raw, dict) and isinstance(raw.get("pairs"), list):
            reg_data = raw
        else:
            raise BankValidationError(f"Unrecognized bank backup format: {resolved_bundle.name}")

    pairs = reg_data.get("pairs")
    if not isinstance(pairs, list):
        raise BankValidationError("Bank backup registry.json is missing a 'pairs' array.")

    conn = _connect(resolved_db)
    added: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    try:
        existing_ids = {str(r["id"]) for r in conn.execute("SELECT id FROM characters;").fetchall()}
        for raw_pair in pairs:
            if not isinstance(raw_pair, dict):
                continue
            norm, p_errs = _normalize_pair_input(raw_pair, is_import=True)
            cid = norm.get("id") or "<missing>"
            if p_errs:
                errors.append(f"{cid}: " + "; ".join(p_errs))
                continue
            if cid in existing_ids:
                # Strictly ADDS-ONLY: never overwrite existing pair IDs!
                skipped.append(cid)
                continue
            dup_name = conn.execute(
                "SELECT id FROM characters WHERE name = ? COLLATE NOCASE;",
                (norm["name"],),
            ).fetchone()
            if dup_name is not None:
                skipped.append(cid)
                continue
            if norm["voice_id"] and norm["voice_gender"]:
                cross_err = _cross_check_voice_gender(conn, norm["voice_id"], norm["voice_gender"])
                if cross_err:
                    errors.append(f"{cid}: {cross_err}")
                    continue
            with conn:
                _write_character_rows(conn, norm, replace_existing=False)
            existing_ids.add(cid)
            added.append(cid)
    finally:
        conn.close()

    return {
        "added": added,
        "skipped": skipped,
        "added_count": len(added),
        "skipped_count": len(skipped),
        "restored_assets": restored_assets,
        "errors": errors,
    }
