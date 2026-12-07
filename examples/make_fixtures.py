"""Generate deterministic synthetic fixtures for the shipped CutForge examples.

Run once before building examples/zelle_mini.json, examples/di_reel.json,
or examples/command_post.json:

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


def generate_presenter_greenscreen_clip(
    path: Path,
    *,
    duration_seconds: float = 6.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    backdrop_color: str = "0x00FF00",
    torso_color: str = "0xCC2424",
    mask_color: str = "0x242C3A",
) -> Path:
    """Generate a synthetic presenter take on a clean solid-color backdrop for composite testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Centered torso + head/mask silhouette with gentle horizontal breathing shift
    torso_w = int(round(width * 0.28))
    torso_h = int(round(height * 0.44))
    torso_x = (width - torso_w) // 2
    torso_y = height - torso_h

    head_w = int(round(width * 0.14))
    head_h = int(round(height * 0.24))
    head_x = (width - head_w) // 2
    head_y = max(20, torso_y - head_h + 12)

    visor_w = int(round(head_w * 0.68))
    visor_h = max(14, int(round(head_h * 0.16)))
    visor_x = (width - visor_w) // 2
    visor_y = head_y + int(round(head_h * 0.36))

    vf = (
        f"drawbox=x={torso_x}:y={torso_y}:w={torso_w}:h={torso_h}:color={torso_color}:t=fill,"
        f"drawbox=x={head_x}:y={head_y}:w={head_w}:h={head_h}:color={mask_color}:t=fill,"
        f"drawbox=x={visor_x}:y={visor_y}:w={visor_w}:h={visor_h}:color=0xDCE8F4:t=fill,"
        "format=yuv420p"
    )
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c={backdrop_color}:s={width}x{height}:r={fps}:d={duration_seconds:.3f}",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(path),
        ],
        description=f"generate presenter greenscreen clip {path.name}",
    )
    return path


def generate_battlefield_clip(
    path: Path,
    *,
    duration_seconds: float = 3.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
) -> Path:
    """Generate a synthetic tactical night-battlefield background plate (loops cleanly)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    horizon_y = int(round(height * 0.64))
    ridge_h = height - horizon_y
    vf = (
        # Distant smoky blue-slate ridge along the lower third
        f"drawbox=x=0:y={horizon_y}:w={width}:h={ridge_h}:color=0x16243B:t=fill,"
        # Left & right tactical distant beacon glows
        f"drawbox=x={int(width * 0.14)}:y={horizon_y - 36}:w=38:h=36:color=0xD87A28@0.85:t=fill,"
        f"drawbox=x={int(width * 0.80)}:y={horizon_y - 28}:w=44:h=28:color=0xC44A24@0.80:t=fill,"
        # Subtle moving tactical horizon pulse
        f"drawbox=x='mod(t*180,{width})':y={horizon_y - 6}:w=64:h=6:color=0xF0A830@0.75:t=fill,"
        "format=yuv420p"
    )
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x143878:s={width}x{height}:r={fps}:d={duration_seconds:.3f}",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(path),
        ],
        description=f"generate battlefield clip {path.name}",
    )
    return path


def generate_vehicle_frame_plate(
    path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    frame_rgb: tuple[int, int, int] = (32, 40, 50),
) -> Path:
    """Generate a 1280x720 RGBA command-vehicle interior frame with a transparent center window."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    opaque = (*frame_rgb, 255)
    trim = (70, 84, 100, 255)
    amber_led = (235, 168, 42, 255)

    pillar_w = max(80, int(round(width * 0.10)))
    roof_h = max(48, int(round(height * 0.09)))
    dash_h = max(84, int(round(height * 0.14)))

    # Left and right armored pillars, roof bar, and lower command console
    draw.rectangle([0, 0, pillar_w - 1, height - 1], fill=opaque)
    draw.rectangle([width - pillar_w, 0, width - 1, height - 1], fill=opaque)
    draw.rectangle([0, 0, width - 1, roof_h - 1], fill=opaque)
    draw.rectangle([0, height - dash_h, width - 1, height - 1], fill=opaque)

    # Inner metallic viewport bezel
    draw.rectangle(
        [pillar_w, roof_h, width - pillar_w - 1, height - dash_h - 1],
        outline=trim,
        width=4,
    )

    # Console instrument indicator bars on the lower dashboard
    for idx in range(5):
        bx = pillar_w + 36 + idx * 54
        by = height - dash_h + 28
        draw.rectangle([bx, by, bx + 32, by + 12], fill=amber_led)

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

    # --- 3. Command Post Composite fixtures (3-layer scene: battlefield + presenter + vehicle frame) ---
    generate_presenter_greenscreen_clip(clips_dir / "presenter_fixture.mp4", duration_seconds=6.0)
    generate_battlefield_clip(clips_dir / "battlefield_fixture.mp4", duration_seconds=3.0)
    generate_vehicle_frame_plate(clips_dir / "vehicle_frame_fixture.png")
    generate_wav(audio_dir / "command_post_narration.wav", 6.00, freq_hz=210.0)

    print(f"Generated example fixtures in {clips_dir} and {audio_dir}.")


if __name__ == "__main__":
    build_all_fixtures()
