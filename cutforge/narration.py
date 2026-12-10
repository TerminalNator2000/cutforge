"""Narration synthesis (pluggable TTS), cut-map phrase slicing, audio treatment, gap joining, and loudnorm."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import __version__
from .cache import sha256_file, sha256_json
from .cutmap import load_timings_file
from .media import (
    FFmpegError,
    VerificationError,
    atomic_tmp_path,
    has_ffmpeg_filter,
    probe_duration,
    run_ffmpeg,
    verify_and_commit,
)
from .schema import ProjectSpec, SegmentSpec, TreatmentSpec


AUDIO_SAMPLE_RATE = 48000
AUDIO_CHANNELS = 2
LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"
SLICE_DURATION_TOLERANCE = 0.5


class TTSError(RuntimeError):
    """Raised when the configured TTS command fails or produces invalid audio."""


@dataclass(frozen=True)
class PreparedNarration:
    segment_id: str
    wav_path: Path
    wav_hash: str
    probed_duration: float
    from_cache: bool


def _atempo_chain(factor: float) -> list[str]:
    """Decompose an arbitrary positive tempo factor into chained ffmpeg atempo filters."""
    if abs(factor - 1.0) < 1e-6:
        return []
    filters: list[str] = []
    remaining = factor
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    filters.append(f"atempo={remaining:.6f}")
    return filters


def build_treatment_filter(treatment: TreatmentSpec) -> str | None:
    """Build ffmpeg audio filter string for pitch/speed treatment."""
    pitch = treatment.pitch
    speed = treatment.speed_pct / 100.0
    if abs(pitch - 1.0) < 1e-6 and abs(speed - 1.0) < 1e-6:
        return None

    parts: list[str] = []
    if abs(pitch - 1.0) >= 1e-6:
        if has_ffmpeg_filter("rubberband"):
            parts.append(f"rubberband=pitch={pitch:.6f}")
            parts.extend(_atempo_chain(speed))
        else:
            print(
                f"[WARN] ffmpeg 'rubberband' filter not available; falling back to asetrate+atempo for pitch={pitch}.",
                file=sys.stderr,
            )
            parts.append(f"asetrate={AUDIO_SAMPLE_RATE}*{pitch:.6f}")
            parts.append(f"aresample={AUDIO_SAMPLE_RATE}")
            parts.extend(_atempo_chain(speed / pitch))
    else:
        parts.extend(_atempo_chain(speed))

    return ",".join(parts) if parts else None


def _run_tts(
    *,
    tts_cmd_template: str,
    text: str,
    voice_name: str,
    voice_speed: int,
    out_path: Path,
) -> None:
    """Run the configured pluggable TTS command template atomically."""
    tmp_path = Path(f"{out_path}.tmp.wav")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()

    tokens = shlex.split(tts_cmd_template, posix=(os.name != "nt"))
    if os.name == "nt":
        # shlex with posix=False keeps outer quotes; strip matching quotes so subprocess finds the executable/paths.
        cleaned_tokens: list[str] = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                cleaned_tokens.append(tok[1:-1])
            else:
                cleaned_tokens.append(tok)
        tokens = cleaned_tokens

    uses_text_placeholder = any("{text}" in tok for tok in tokens)
    cmd = [
        tok.format(
            voice=voice_name,
            speed=voice_speed,
            out=str(tmp_path),
            text=text,
        )
        for tok in tokens
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=None if uses_text_placeholder else text.encode("utf-8"),
            stdin=subprocess.DEVNULL if uses_text_placeholder else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError as exc:
        raise TTSError(f"TTS executable not found for command: {cmd[0]!r}") from exc

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[-800:]
        raise TTSError(f"TTS command failed (exit {proc.returncode}): {err}")

    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
        raise TTSError(f"TTS command did not produce output file: {tmp_path}")

    try:
        probe_duration(tmp_path)
    except (FFmpegError, VerificationError) as exc:
        raise TTSError(f"TTS output failed ffprobe verification ({tmp_path}): {exc}") from exc

    os.replace(tmp_path, out_path)


def prepare_segment_narration(
    project: ProjectSpec,
    segment: SegmentSpec,
    cache_dir: Path,
) -> PreparedNarration:
    """Synthesize, load, or slice a segment's narration, apply treatment, cache, and probe its exact duration."""
    narration_dir = cache_dir / "narration"
    narration_dir.mkdir(parents=True, exist_ok=True)

    slice_bounds: tuple[float, float] | None = None

    # 1. Obtain raw source audio (from TTS, pre-recorded file, or cut-map timings source)
    if segment.narration_text is not None:
        voice_name = segment.voice.name if segment.voice else "default"
        voice_speed = segment.voice.speed if segment.voice else 100
        tts_key = sha256_json(
            {
                "kind": "tts",
                "text": segment.narration_text,
                "voice": voice_name,
                "speed": voice_speed,
                "tts_cmd": project.tts_cmd,
                "tool_version": __version__,
            }
        )[:24]
        raw_audio_path = narration_dir / f"tts_{segment.id}_{tts_key}.wav"
        if not raw_audio_path.exists():
            _run_tts(
                tts_cmd_template=project.tts_cmd,
                text=segment.narration_text,
                voice_name=voice_name,
                voice_speed=voice_speed,
                out_path=raw_audio_path,
            )
        source_hash = sha256_file(raw_audio_path)
    elif segment.timings is not None and segment.phrases is not None:
        t_path = segment.resolve_timings_path(project.base_dir)
        if t_path is None:
            raise FileNotFoundError(f"Timings path missing for segment '{segment.id}'")
        t_resolved = t_path.resolve()
        tf = project.timings_files.get(t_resolved)
        if tf is None:
            tf, tf_issues = load_timings_file(t_resolved)
            if tf is None:
                err_txt = "; ".join(msg for _, _, msg in tf_issues)
                raise VerificationError(f"Cannot load timings file {t_resolved}: {err_txt}")
        raw_audio_path = tf.resolve_audio_path()
        if not raw_audio_path.exists():
            raise FileNotFoundError(
                f"Narration audio referenced by timings '{t_resolved.name}' not found: {raw_audio_path}"
            )
        source_hash = sha256_file(raw_audio_path)
        slice_bounds = tf.span_for_range(segment.phrases[0], segment.phrases[1])
    else:
        src_path = segment.resolve_narration_audio(project.base_dir)
        if src_path is None or not src_path.exists():
            raise FileNotFoundError(f"Narration audio not found for segment '{segment.id}': {src_path}")
        raw_audio_path = src_path
        source_hash = sha256_file(raw_audio_path)

    # Compute expected duration for slice verification (adjusted for audio speed treatment if present)
    expected_slice_dur: float | None = None
    if slice_bounds is not None:
        raw_span = slice_bounds[1] - slice_bounds[0]
        if segment.treatment is not None and abs(segment.treatment.speed_pct - 100.0) >= 1e-6:
            expected_slice_dur = raw_span / (segment.treatment.speed_pct / 100.0)
        else:
            expected_slice_dur = raw_span

    # 2. Standardize to 48kHz stereo PCM WAV + slice (if cut-map) + apply optional audio treatment (cached)
    treatment_dict = (
        {"pitch": segment.treatment.pitch, "speed_pct": segment.treatment.speed_pct}
        if segment.treatment
        else None
    )
    slice_dict = (
        {"start": round(slice_bounds[0], 6), "end": round(slice_bounds[1], 6)}
        if slice_bounds is not None
        else None
    )
    music_bed_path: Path | None = None
    music_bed_dict: dict[str, object] | None = None
    if segment.music_bed is not None:
        mb_path = segment.resolve_music_bed_source(project.base_dir)
        if mb_path is None or not mb_path.exists():
            raise FileNotFoundError(
                f"Music bed audio not found for segment '{segment.id}': {mb_path}"
            )
        music_bed_path = mb_path
        music_bed_dict = {
            "source_hash": sha256_file(mb_path),
            "gain_db": round(segment.music_bed.gain_db, 4),
        }

    prep_payload: dict[str, object] = {
        "kind": "prepared_narration",
        "source_hash": source_hash,
        "slice": slice_dict,
        "treatment": treatment_dict,
        "sample_rate": AUDIO_SAMPLE_RATE,
        "channels": AUDIO_CHANNELS,
        "tool_version": __version__,
    }
    if music_bed_dict is not None:
        prep_payload["music_bed"] = music_bed_dict
    prep_key = sha256_json(prep_payload)[:24]
    prepared_path = narration_dir / f"prep_{segment.id}_{prep_key}.wav"

    from_cache = False
    if prepared_path.exists():
        try:
            dur = probe_duration(prepared_path)
            if expected_slice_dur is None or abs(dur - expected_slice_dur) <= SLICE_DURATION_TOLERANCE:
                return PreparedNarration(
                    segment_id=segment.id,
                    wav_path=prepared_path,
                    wav_hash=sha256_file(prepared_path),
                    probed_duration=dur,
                    from_cache=True,
                )
            prepared_path.unlink(missing_ok=True)
        except (FFmpegError, VerificationError):
            prepared_path.unlink(missing_ok=True)

    tmp_wav = atomic_tmp_path(prepared_path)
    af_parts: list[str] = []
    if slice_bounds is not None:
        af_parts.append(f"atrim=start={slice_bounds[0]:.6f}:end={slice_bounds[1]:.6f}")
        af_parts.append("asetpts=PTS-STARTPTS")
    if segment.treatment is not None:
        t_filter = build_treatment_filter(segment.treatment)
        if t_filter:
            af_parts.append(t_filter)

    if music_bed_path is not None and segment.music_bed is not None:
        voice_chain = ",".join(af_parts) + "," if af_parts else ""
        gain_db = float(segment.music_bed.gain_db)
        fc = (
            f"[0:a]{voice_chain}aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=stereo[v];"
            f"[1:a]aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=stereo,volume={gain_db:.2f}dB[m];"
            f"[v][m]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        args = [
            "-i",
            str(raw_audio_path),
            "-stream_loop",
            "-1",
            "-i",
            str(music_bed_path),
            "-vn",
            "-filter_complex",
            fc,
            "-map",
            "[aout]",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(tmp_wav),
        ]
    else:
        args = ["-i", str(raw_audio_path), "-vn"]
        if af_parts:
            args.extend(["-af", ",".join(af_parts)])
        args.extend(
            [
                "-ar",
                str(AUDIO_SAMPLE_RATE),
                "-ac",
                str(AUDIO_CHANNELS),
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                str(tmp_wav),
            ]
        )
    run_ffmpeg(args, description=f"prepare narration ({segment.id})")

    dur = probe_duration(tmp_wav)
    if expected_slice_dur is not None:
        delta = abs(dur - expected_slice_dur)
        if delta > SLICE_DURATION_TOLERANCE:
            raise VerificationError(
                f"Prepared phrase slice for segment '{segment.id}' probed at {dur:.3f}s, "
                f"expected {expected_slice_dur:.3f}s (±{SLICE_DURATION_TOLERANCE:.2f}s, delta {delta:.3f}s). "
                f"Leaving {tmp_wav.name} on disk."
            )

    os.replace(tmp_wav, prepared_path)
    return PreparedNarration(
        segment_id=segment.id,
        wav_path=prepared_path,
        wav_hash=sha256_file(prepared_path),
        probed_duration=dur,
        from_cache=from_cache,
    )


def build_episode_narration(
    narrations: Sequence[PreparedNarration],
    *,
    gap_seconds: float,
    cache_dir: Path,
) -> tuple[Path, float]:
    """Join all segment narrations with generated silence gaps and loudnorm once.

    Returns (m4a_path, probed_duration).
    """
    if not narrations:
        raise ValueError("Cannot build episode narration with zero segments.")

    ep_key = sha256_json(
        {
            "kind": "episode_narration_loudnorm",
            "segments": [n.wav_hash for n in narrations],
            "gap_seconds": gap_seconds,
            "loudnorm": LOUDNORM_FILTER,
            "tool_version": __version__,
        }
    )[:24]
    out_dir = cache_dir / "narration"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"episode_narration_{ep_key}.m4a"

    expected_duration = sum(n.probed_duration for n in narrations) + max(0, len(narrations) - 1) * gap_seconds

    if out_path.exists():
        try:
            dur = probe_duration(out_path)
            if abs(dur - expected_duration) <= 0.5:
                return out_path, dur
        except (FFmpegError, VerificationError):
            out_path.unlink(missing_ok=True)

    args: list[str] = []
    for n in narrations:
        args.extend(["-i", str(n.wav_path)])

    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    for idx in range(len(narrations)):
        filter_parts.append(
            f"[{idx}:a]aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=stereo[a{idx}]"
        )
        concat_inputs.append(f"[a{idx}]")
        if idx < len(narrations) - 1 and gap_seconds > 0:
            filter_parts.append(
                f"anullsrc=r={AUDIO_SAMPLE_RATE}:cl=stereo:d={gap_seconds:.6f}[g{idx}]"
            )
            concat_inputs.append(f"[g{idx}]")

    if len(concat_inputs) == 1:
        filter_parts.append(f"{concat_inputs[0]}{LOUDNORM_FILTER}[aout]")
    else:
        joined_inputs = "".join(concat_inputs)
        filter_parts.append(
            f"{joined_inputs}concat=n={len(concat_inputs)}:v=0:a=1,{LOUDNORM_FILTER}[aout]"
        )

    tmp_out = atomic_tmp_path(out_path)
    args.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[aout]",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(tmp_out),
        ]
    )
    run_ffmpeg(args, description="join and loudnorm episode narration")
    info = verify_and_commit(
        tmp_out,
        out_path,
        expected_duration=expected_duration,
        tolerance=0.5,
        require_video=False,
        require_audio=True,
    )
    assert info.duration is not None
    return out_path, info.duration
