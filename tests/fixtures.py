"""Synthetic media fixture generators for fast, self-contained CutForge tests."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from PIL import Image, ImageDraw

from cutforge.media import run_ffmpeg


def generate_wav(
    path: Path,
    duration_seconds: float,
    *,
    freq_hz: float = 220.0,
    sample_rate: int = 16000,
    amplitude: float = 0.2,
) -> Path:
    """Generate a deterministic mono 16-bit PCM WAV of exact duration using stdlib only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(round(duration_seconds * sample_rate))
    # Build one period table for speed when generating longer test narrations (e.g. 80s)
    period = max(1, int(round(sample_rate / freq_hz)))
    one_cycle = [
        int(round(32767 * amplitude * math.sin(2.0 * math.pi * i / period)))
        for i in range(period)
    ]
    cycle_bytes = struct.pack(f"<{period}h", *one_cycle)

    full_cycles, rem = divmod(num_frames, period)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Write in chunks of 200 cycles so memory stays tiny and speed is instant
        chunk_cycles = 200
        big_chunk = cycle_bytes * chunk_cycles
        written = 0
        while written + chunk_cycles <= full_cycles:
            wf.writeframesraw(big_chunk)
            written += chunk_cycles
        leftover_cycles = full_cycles - written
        if leftover_cycles > 0:
            wf.writeframesraw(cycle_bytes * leftover_cycles)
        if rem > 0:
            wf.writeframesraw(struct.pack(f"<{rem}h", *one_cycle[:rem]))
    return path


def generate_color_clip(
    path: Path,
    *,
    duration_seconds: float = 2.0,
    color: str = "0x102030",
    width: int = 640,
    height: int = 360,
    fps: int = 30,
) -> Path:
    """Generate a tiny H.264 synthetic test clip using ffmpeg's color source."""
    path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:r={fps}:d={duration_seconds:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(path),
        ],
        description=f"generate synthetic clip {path.name}",
    )
    return path


def generate_still_image(
    path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    bg_rgb: tuple[int, int, int] = (20, 28, 42),
) -> Path:
    """Generate a clean synthetic PNG still image for Ken Burns (`still`) tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(img)
    # Subtle geometric lines in the bottom-right so card region (top-left) stays clean for pixel checks
    draw.rectangle([width // 2, height // 2, width - 80, height - 80], outline=(60, 80, 110), width=4)
    img.save(path, format="PNG")
    return path


def write_mock_tts_script(path: Path) -> Path:
    """Write a tiny stdlib Python mock TTS executable script for testing `--tts-cmd`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    script = """\
import argparse
import math
import os
import struct
import sys
import wave

p = argparse.ArgumentParser()
p.add_argument("--voice", default="default")
p.add_argument("--speed", type=int, default=100)
p.add_argument("--text-stdin", action="store_true")
p.add_argument("--output", required=True)
args = p.parse_args()

# Optional invocation log: when CUTFORGE_MOCK_TTS_LOG is set, append one
# "voice speed" line per invocation (used by the project-voice test).
_log_path = os.environ.get("CUTFORGE_MOCK_TTS_LOG")
if _log_path:
    with open(_log_path, "a", encoding="utf-8") as _lf:
        _lf.write(f"{args.voice} {args.speed}\\n")

text = sys.stdin.read().strip()
words = max(1, len(text.split()))
# Deterministic duration: ~0.45s per word scaled by speed, min 3.0s
dur = max(3.0, (words * 0.45) * (100.0 / max(20, args.speed)))
sr = 16000
n = int(round(dur * sr))
period = 64
cycle = struct.pack(f"<{period}h", *[int(6000 * math.sin(2 * math.pi * i / period)) for i in range(period)])
full, rem = divmod(n, period)
with wave.open(args.output, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframesraw(cycle * full)
    if rem:
        wf.writeframesraw(cycle[:rem * 2])
"""
    path.write_text(script, encoding="utf-8")
    return path
