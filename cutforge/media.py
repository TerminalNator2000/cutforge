"""Safe ffmpeg/ffprobe wrappers, media probing, and atomic output verification."""

from __future__ import annotations

import functools
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg or ffprobe command fails."""

    def __init__(self, message: str, cmd: Sequence[str], returncode: int, stderr: str = "") -> None:
        self.cmd = list(cmd)
        self.returncode = returncode
        self.stderr = stderr
        tail = stderr.strip()[-1200:] if stderr else ""
        full = f"{message} (exit {returncode})"
        if tail:
            full = f"{full}\n--- stderr ---\n{tail}"
        super().__init__(full)


class VerificationError(RuntimeError):
    """Raised when a rendered media file fails probe or constraint verification."""


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    duration: float | None
    size_bytes: int
    has_video: bool
    has_audio: bool
    width: int | None
    height: int | None
    fps: float | None
    video_codec: str | None
    audio_codec: str | None
    is_image: bool


def app_root_dir() -> Path:
    """Return the CutForge installation root (exe directory when frozen, repo root from source)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resolve_binary(name: str) -> str:
    """Resolve a companion binary (e.g. ffmpeg, ffprobe) from the app folder before falling back to PATH."""
    exe_name = f"{name}.exe" if (sys.platform == "win32" and not name.lower().endswith(".exe")) else name
    roots: list[Path] = [app_root_dir()]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    for root in roots:
        for cand in (root / exe_name, root / "bin" / exe_name):
            if cand.is_file():
                return str(cand)
    return name


def run_ffmpeg(
    args: Sequence[str],
    *,
    description: str = "ffmpeg",
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute ffmpeg with -y and stdin closed so it can never hang on prompts."""
    cmd = [resolve_binary("ffmpeg"), "-hide_banner", "-nostdin", "-y", *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise FFmpegError("ffmpeg executable not found on PATH", cmd, 127) from exc

    if proc.returncode != 0:
        raise FFmpegError(f"{description} failed", cmd, proc.returncode, proc.stderr)
    return proc


def run_ffprobe(
    args: Sequence[str],
    *,
    description: str = "ffprobe",
) -> subprocess.CompletedProcess[str]:
    """Execute ffprobe with stdin closed."""
    cmd = [resolve_binary("ffprobe"), "-v", "error", *args]
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise FFmpegError("ffprobe executable not found on PATH", cmd, 127) from exc

    if proc.returncode != 0:
        raise FFmpegError(f"{description} failed", cmd, proc.returncode, proc.stderr)
    return proc


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            if den > 0 and num > 0:
                return num / den
        except ValueError:
            return None
        return None
    try:
        val = float(rate_str)
        return val if val > 0 else None
    except ValueError:
        return None


def _parse_duration(raw: object) -> float | None:
    if raw is None:
        return None
    try:
        val = float(str(raw))
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val) or val <= 0:
        return None
    return val


def probe_media(path: Path) -> MediaInfo:
    """Probe a media file with ffprobe. Fails loudly on unreadable or corrupt files."""
    if not path.exists():
        raise FFmpegError(f"Media file does not exist: {path}", ["ffprobe", str(path)], 2)

    proc = run_ffprobe(
        [
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        description=f"ffprobe {path.name}",
    )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegError(
            f"ffprobe returned invalid JSON for {path}",
            proc.args,
            1,
            proc.stdout,
        ) from exc

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    if not streams:
        raise FFmpegError(f"Media file has no readable streams: {path}", proc.args, 1)

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    format_name = str(fmt.get("format_name") or "").lower()
    image_formats = ("image2", "png_pipe", "jpeg_pipe", "bmp_pipe", "webp_pipe", "mjpeg")
    is_image = (
        video_stream is not None
        and audio_stream is None
        and (
            any(tok in format_name for tok in image_formats)
            or str(video_stream.get("codec_name") or "").lower() in ("png", "mjpeg", "webp", "bmp", "gif")
        )
    )

    duration = _parse_duration(fmt.get("duration"))
    if duration is None:
        for stream in (audio_stream, video_stream):
            if stream:
                duration = _parse_duration(stream.get("duration"))
                if duration is not None:
                    break

    width = int(video_stream["width"]) if video_stream and video_stream.get("width") else None
    height = int(video_stream["height"]) if video_stream and video_stream.get("height") else None
    fps = None
    if video_stream:
        fps = _parse_fps(video_stream.get("avg_frame_rate")) or _parse_fps(video_stream.get("r_frame_rate"))

    size_bytes = path.stat().st_size

    return MediaInfo(
        path=path,
        duration=duration,
        size_bytes=size_bytes,
        has_video=video_stream is not None,
        has_audio=audio_stream is not None,
        width=width,
        height=height,
        fps=fps,
        video_codec=str(video_stream.get("codec_name")) if video_stream else None,
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream else None,
        is_image=is_image,
    )


def probe_duration(path: Path) -> float:
    """Return the exact ffprobe duration in seconds; fail loudly if unavailable."""
    info = probe_media(path)
    if info.duration is None or info.duration <= 0:
        raise VerificationError(f"Could not determine positive media duration for {path}")
    return info.duration


@functools.lru_cache(maxsize=32)
def has_ffmpeg_filter(filter_name: str) -> bool:
    """Check whether the installed ffmpeg binary supports a named filter."""
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-filters"]
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError:
        return False
    if proc.returncode != 0:
        return False
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == filter_name:
            return True
    return False


def atomic_tmp_path(final_path: Path) -> Path:
    """Return the sibling .tmp staging path (e.g. episode.master.mp4.tmp)."""
    return Path(f"{final_path}.tmp")


def verify_and_commit(
    tmp_path: Path,
    final_path: Path,
    *,
    expected_duration: float,
    tolerance: float = 0.5,
    max_bytes: int | None = None,
    require_video: bool = True,
    require_audio: bool = True,
) -> MediaInfo:
    """Probe-verify a temp output file, then atomically rename it to final_path.

    If verification fails, tmp_path is left on disk for inspection and
    VerificationError is raised without modifying final_path.
    """
    try:
        info = probe_media(tmp_path)
    except FFmpegError as exc:
        raise VerificationError(
            f"Probe verification failed for {tmp_path.name} (left on disk; {final_path.name} not updated): {exc}"
        ) from exc

    if require_video and not info.has_video:
        raise VerificationError(
            f"Verification failed for {tmp_path.name}: missing video stream (left on disk)."
        )
    if require_audio and not info.has_audio:
        raise VerificationError(
            f"Verification failed for {tmp_path.name}: missing audio stream (left on disk)."
        )
    if info.duration is None:
        raise VerificationError(
            f"Verification failed for {tmp_path.name}: unreadable duration (left on disk)."
        )

    delta = abs(info.duration - expected_duration)
    if delta > tolerance:
        raise VerificationError(
            f"Duration verification failed for {tmp_path.name}: probed {info.duration:.3f}s, "
            f"expected {expected_duration:.3f}s (±{tolerance:.2f}s, delta {delta:.3f}s). "
            f"Leaving {tmp_path.name} on disk."
        )

    if max_bytes is not None and info.size_bytes > max_bytes:
        raise VerificationError(
            f"Size cap verification failed for {tmp_path.name}: {info.size_bytes} bytes "
            f"exceeds cap of {max_bytes} bytes. Leaving {tmp_path.name} on disk."
        )

    final_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp_path, final_path)
    return MediaInfo(
        path=final_path,
        duration=info.duration,
        size_bytes=info.size_bytes,
        has_video=info.has_video,
        has_audio=info.has_audio,
        width=info.width,
        height=info.height,
        fps=info.fps,
        video_codec=info.video_codec,
        audio_codec=info.audio_codec,
        is_image=info.is_image,
    )


def ffmpeg_concat_escape(path: Path) -> str:
    """Format a filesystem path for an ffmpeg concat demuxer list line."""
    resolved = path.resolve().as_posix()
    escaped = resolved.replace("'", "'\\''")
    return f"file '{escaped}'"
