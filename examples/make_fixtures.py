"""Generate deterministic synthetic fixtures for the shipped CutForge examples.

Run once before building examples/zelle_mini.json or examples/di_reel.json:

    python3 examples/make_fixtures.py
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw

EXAMPLES_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLES_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from cutforge.media import run_ffmpeg as _run_ffmpeg
except ImportError:
    def _run_ffmpeg(args: Sequence[str], *, description: str = "ffmpeg") -> subprocess.CompletedProcess[str]:
        cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", *args]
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
        if proc.returncode != 0:
            raise RuntimeError(f"{description} failed (exit {proc.returncode}):\n{proc.stderr[-800:]}")
        return proc


def generate_wav(
    path: Path,
    duration_seconds: float,
    *,
    freq_hz: float = 220.0,
    sample_rate: int = 16000,
    amplitude: float = 0.2,
) -> Path:
    """Generate a deterministic mono 16-bit PCM WAV of exact duration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(round(duration_seconds * sample_rate))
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
        chunk_cycles = 200
        big_chunk = cycle_bytes * chunk_cycles
        written = 0
        while written + chunk_cycles <= full_cycles:
            wf.writeframesraw(big_chunk)
            written += chunk_cycles
        leftover = full_cycles - written
        if leftover > 0:
            wf.writeframesraw(cycle_bytes * leftover)
        if rem > 0:
            wf.writeframesraw(struct.pack(f"<{rem}h", *one_cycle[:rem]))
    return path


def generate_color_clip(
    path: Path,
    *,
    duration_seconds: float,
    color: str,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    asymmetric_accent: str | None = None,
) -> Path:
    """Generate a small deterministic H.264 clip (optionally with an asymmetric moving bar)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vf_parts = [f"format=yuv420p"]
    if asymmetric_accent:
        # Left-side colored band so crops and mirrors produce visibly distinct framing
        band_w = max(40, width // 4)
        vf_parts.insert(0, f"drawbox=x=0:y=0:w={band_w}:h={height}:color={asymmetric_accent}@0.85:t=fill")
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:r={fps}:d={duration_seconds:.3f}",
            "-vf",
            ",".join(vf_parts),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(path),
        ],
        description=f"generate example clip {path.name}",
    )
    return path


def generate_still_image(
    path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    bg_rgb: tuple[int, int, int] = (18, 26, 38),
) -> Path:
    """Generate a deterministic PNG still for Ken Burns (`still`) mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle([width // 2, height // 2, width - 80, height - 80], outline=(62, 118, 148), width=4)
    img.save(path, format="PNG")
    return path


def build_all_fixtures(base_dir: Path = EXAMPLES_DIR) -> None:
    clips_dir = base_dir / "clips"
    audio_dir = base_dir / "audio"
    clips_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Zelle Mini Episode fixtures (109.20s total: 36 + 0.6 + 36 + 0.6 + 36) ---
    generate_color_clip(clips_dir / "intro_loop.mp4", duration_seconds=4.0, color="0x0e1a24")
    generate_still_image(clips_dir / "timeline_still.png", bg_rgb=(20, 24, 36))
    generate_color_clip(clips_dir / "outro_clip.mp4", duration_seconds=4.0, color="0x12221c")

    generate_wav(audio_dir / "zelle_hook.wav", 36.00, freq_hz=220.0)
    generate_wav(audio_dir / "zelle_facts.wav", 36.00, freq_hz=250.0)
    generate_wav(audio_dir / "zelle_takeaway.wav", 36.00, freq_hz=235.0)

    # --- 2. DI Invitation Reel fixtures (vertical 1080x1920, 25.00s cut-map narration) ---
    generate_color_clip(
        clips_dir / "di_host_main.mp4",
        duration_seconds=10.0,
        color="0x111a28",
        width=1080,
        height=1920,
        asymmetric_accent="0x26647a",
    )
    generate_color_clip(
        clips_dir / "di_broll_studio.mp4",
        duration_seconds=10.0,
        color="0x1b1526",
        width=1080,
        height=1920,
        asymmetric_accent="0x6e4b2a",
    )
    generate_wav(audio_dir / "di_reel_narration.wav", 25.00, freq_hz=260.0)

    timings_payload = {
        "version": 1,
        "audio": "di_reel_narration.wav",
        "phrases": [
            {"start": 0.00, "end": 2.30, "text": "Every headline moves fast,"},
            {"start": 2.30, "end": 4.60, "text": "but most alerts skip the receipts."},
            {"start": 5.00, "end": 7.30, "text": "When banking rails or cloud vendors stumble,"},
            {"start": 7.30, "end": 9.60, "text": "rumors outrun official incident logs."},
            {"start": 10.00, "end": 12.30, "text": "Behind the Mask tracks confirmed filings,"},
            {"start": 12.30, "end": 14.60, "text": "status pages, and verified timelines."},
            {"start": 15.00, "end": 17.30, "text": "No speculation dressed up as certainty,"},
            {"start": 17.30, "end": 19.60, "text": "and every claim labeled clearly on screen."},
            {"start": 20.00, "end": 22.50, "text": "Join the daily briefing tonight,"},
            {"start": 22.50, "end": 25.00, "text": "and keep the signal sharp."},
        ],
    }
    (audio_dir / "di_reel.timings.json").write_text(
        json.dumps(timings_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Generated example fixtures in {clips_dir} and {audio_dir}.")


if __name__ == "__main__":
    build_all_fixtures()
