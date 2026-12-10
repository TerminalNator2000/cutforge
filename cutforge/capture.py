"""CutForge Capture — CLI webcam & microphone recording module (v2.3).

Enumerates capture devices across Windows (DirectShow), macOS (AVFoundation),
and Linux (V4L2 + PulseAudio/ALSA), records native-aspect H.264/AAC MP4 takes
with graceful interrupt finalization, writes atomic capture provenance sidecars,
and lands sequential takes directly into CutForge projects.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .media import FFmpegError, MediaInfo, VerificationError, atomic_tmp_path, probe_media, resolve_binary, run_ffmpeg


DEFAULT_CAPTURE_WIDTH = 1920
DEFAULT_CAPTURE_HEIGHT = 1080
DEFAULT_CAPTURE_FPS = 30
DEFAULT_HARD_TIMEOUT_SECONDS = 3600.0
GRACEFUL_STOP_WAIT_SECONDS = 10.0

TAKE_FILENAME_RE = re.compile(r"^take-(\d+)\.mp4$", re.IGNORECASE)
TAKES_REGISTRY_FILENAME = "takes.json"
THUMBS_DIRNAME = ".thumbs"


class CaptureError(RuntimeError):
    """Raised when device discovery, selection, or recording fails."""


@dataclass(frozen=True)
class CaptureDevice:
    index: int  # 1-based user-facing index within kind (cameras 1..N, mics 1..M)
    kind: str  # "video" or "audio"
    name: str  # Stable display name
    backend_id: str  # Value passed to ffmpeg (-i)
    alt_name: str | None = None


@dataclass(frozen=True)
class DeviceInventory:
    platform: str  # "windows" | "darwin" | "linux"
    backend: str  # "dshow" | "avfoundation" | "v4l2"
    cameras: tuple[CaptureDevice, ...]
    microphones: tuple[CaptureDevice, ...]


@dataclass(frozen=True)
class CaptureProvenance:
    source: str
    captured_at_utc: str
    backend: str
    camera: str
    microphone: str | None
    requested_width: int
    requested_height: int
    requested_fps: int
    actual_width: int | None
    actual_height: int | None
    actual_fps: float | None
    actual_duration: float
    fallback_applied: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CaptureResult:
    output_path: Path
    relative_path: str | None
    provenance_path: Path
    provenance: CaptureProvenance
    interrupted: bool


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def detect_platform_key(sys_platform: str | None = None) -> str:
    plat = (sys_platform or sys.platform).lower()
    if plat.startswith("win"):
        return "windows"
    if plat == "darwin":
        return "darwin"
    return "linux"


# ---------------------------------------------------------------------------
# Platform device output parsers (pure functions — unit-tested on all 3 OSes)
# ---------------------------------------------------------------------------


def parse_dshow_devices(output: str) -> DeviceInventory:
    """Parse ffmpeg DirectShow `-list_devices true` output (both classic and modern formats)."""
    cameras: list[CaptureDevice] = []
    mics: list[CaptureDevice] = []
    current_section: str | None = None  # "video" or "audio" (classic ffmpeg 4/5)
    last_added: list[CaptureDevice] = []

    inline_re = re.compile(r'\]\s*"([^"]+)"\s*\(([^)]+)\)\s*$')
    quoted_re = re.compile(r'\]\s+"([^"]+)"\s*$')
    alt_re = re.compile(r'Alternative name\s+"([^"]+)"', re.IGNORECASE)

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if "DirectShow video devices" in line:
            current_section = "video"
            last_added = []
            continue
        if "DirectShow audio devices" in line:
            current_section = "audio"
            last_added = []
            continue

        m_alt = alt_re.search(line)
        if m_alt and last_added:
            alt_val = m_alt.group(1)
            for dev in last_added:
                updated = CaptureDevice(
                    index=dev.index,
                    kind=dev.kind,
                    name=dev.name,
                    backend_id=dev.backend_id,
                    alt_name=alt_val,
                )
                target = cameras if dev.kind == "video" else mics
                for i, existing in enumerate(target):
                    if existing.index == dev.index:
                        target[i] = updated
                        break
            last_added = []
            continue

        m_inline = inline_re.search(line)
        if m_inline:
            name = m_inline.group(1).strip()
            tags = {tok.strip().lower() for tok in m_inline.group(2).split(",")}
            last_added = []
            if "video" in tags:
                dev = CaptureDevice(index=len(cameras) + 1, kind="video", name=name, backend_id=name)
                cameras.append(dev)
                last_added.append(dev)
            if "audio" in tags:
                dev = CaptureDevice(index=len(mics) + 1, kind="audio", name=name, backend_id=name)
                mics.append(dev)
                last_added.append(dev)
            continue

        if current_section in ("video", "audio"):
            m_q = quoted_re.search(line)
            if m_q and "Alternative name" not in line:
                name = m_q.group(1).strip()
                if current_section == "video":
                    dev = CaptureDevice(index=len(cameras) + 1, kind="video", name=name, backend_id=name)
                    cameras.append(dev)
                else:
                    dev = CaptureDevice(index=len(mics) + 1, kind="audio", name=name, backend_id=name)
                    mics.append(dev)
                last_added = [dev]

    return DeviceInventory(
        platform="windows",
        backend="dshow",
        cameras=tuple(cameras),
        microphones=tuple(mics),
    )


def parse_avfoundation_devices(output: str) -> DeviceInventory:
    """Parse ffmpeg macOS AVFoundation `-list_devices true` output."""
    cameras: list[CaptureDevice] = []
    mics: list[CaptureDevice] = []
    section: str | None = None

    entry_re = re.compile(r"\[(\d+)\]\s+(.+?)\s*$")
    screen_re = re.compile(r"^capture\s+screen\s+\d+$", re.IGNORECASE)

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "AVFoundation video devices" in line:
            section = "video"
            continue
        if "AVFoundation audio devices" in line:
            section = "audio"
            continue

        if section not in ("video", "audio"):
            continue

        # Strip leading `[AVFoundation indev @ 0x...]` prefix so we match only the device `[N] Name`
        after_prefix = re.sub(r"^\[[^\]]+\]\s*", "", line)
        m = entry_re.match(after_prefix)
        if not m:
            continue
        raw_idx, name = m.group(1), m.group(2).strip()
        if section == "video":
            # Webcam only — exclude macOS screen capture pseudo-devices
            if screen_re.match(name):
                continue
            cameras.append(CaptureDevice(index=len(cameras) + 1, kind="video", name=name, backend_id=raw_idx))
        else:
            mics.append(CaptureDevice(index=len(mics) + 1, kind="audio", name=name, backend_id=raw_idx))

    return DeviceInventory(
        platform="darwin",
        backend="avfoundation",
        cameras=tuple(cameras),
        microphones=tuple(mics),
    )


def parse_v4l2_devices(v4l2_output: str, audio_output: str = "") -> DeviceInventory:
    """Parse Linux `v4l2-ctl --list-devices` plus `arecord -l` / `pactl list short sources` output."""
    cameras: list[CaptureDevice] = []
    mics: list[CaptureDevice] = []

    # 1. Video devices from v4l2-ctl --list-devices
    current_name: str | None = None
    captured_node_for_current = False
    for raw_line in v4l2_output.splitlines():
        if not raw_line.strip():
            current_name = None
            captured_node_for_current = False
            continue
        if not raw_line[0].isspace() and raw_line.rstrip().endswith(":"):
            header = raw_line.strip().rstrip(":")
            # Remove trailing bus info like "(usb-0000:00:14.0-2)"
            clean_name = re.sub(r"\s*\([^)]*\)\s*$", "", header).strip() or header
            current_name = clean_name
            captured_node_for_current = False
            continue
        if current_name and not captured_node_for_current:
            node = raw_line.strip()
            if node.startswith("/dev/video"):
                cameras.append(
                    CaptureDevice(
                        index=len(cameras) + 1,
                        kind="video",
                        name=current_name,
                        backend_id=node,
                    )
                )
                captured_node_for_current = True

    # 2. Audio devices: support `arecord -l` and `pactl list short sources`
    arecord_re = re.compile(
        r"^card\s+(\d+):\s*[^\[]+\[([^\]]+)\],\s*device\s+(\d+):\s*[^\[]+\[([^\]]+)\]",
        re.IGNORECASE,
    )
    for raw_line in audio_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_alsa = arecord_re.match(line)
        if m_alsa:
            card_num, card_label, dev_num, dev_label = m_alsa.groups()
            disp = f"{card_label.strip()} ({dev_label.strip()})"
            mics.append(
                CaptureDevice(
                    index=len(mics) + 1,
                    kind="audio",
                    name=disp,
                    backend_id=f"plughw:{card_num},{dev_num}",
                )
            )
            continue

        # pactl list short sources: "<id>\t<source_name>\t<module>\t<sample_spec>\t<state>"
        parts = raw_line.split("\t")
        if len(parts) >= 2 and parts[0].strip().isdigit():
            src_name = parts[1].strip()
            if src_name.endswith(".monitor"):
                continue
            mics.append(
                CaptureDevice(
                    index=len(mics) + 1,
                    kind="audio",
                    name=src_name,
                    backend_id=src_name,
                )
            )

    return DeviceInventory(
        platform="linux",
        backend="v4l2",
        cameras=tuple(cameras),
        microphones=tuple(mics),
    )


def _run_probe_cmd(cmd: Sequence[str]) -> str:
    try:
        proc = subprocess.run(
            list(cmd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return (proc.stdout or "") + "\n" + (proc.stderr or "")


def discover_devices(*, platform_key: str | None = None) -> DeviceInventory:
    """Enumerate available webcams and microphones on the current OS."""
    plat = platform_key or detect_platform_key()
    if plat == "windows":
        out = _run_probe_cmd([resolve_binary("ffmpeg"), "-hide_banner", "-nostdin", "-list_devices", "true", "-f", "dshow", "-i", "dummy"])
        return parse_dshow_devices(out)
    if plat == "darwin":
        out = _run_probe_cmd([resolve_binary("ffmpeg"), "-hide_banner", "-nostdin", "-f", "avfoundation", "-list_devices", "true", "-i", ""])
        return parse_avfoundation_devices(out)

    # Linux: V4L2 video + PulseAudio / ALSA audio
    v4l2_out = _run_probe_cmd(["v4l2-ctl", "--list-devices"])
    if not v4l2_out.strip():
        # Fallback: inspect /sys/class/video4linux when v4l2-ctl is not installed
        sys_v4l = Path("/sys/class/video4linux")
        if sys_v4l.is_dir():
            blocks: list[str] = []
            for entry in sorted(sys_v4l.glob("video*")):
                name_file = entry / "name"
                dev_name = name_file.read_text(encoding="utf-8", errors="replace").strip() if name_file.is_file() else entry.name
                blocks.append(f"{dev_name}:\n\t/dev/{entry.name}\n")
            v4l2_out = "\n".join(blocks)

    audio_out = _run_probe_cmd(["pactl", "list", "short", "sources"])
    if not audio_out.strip():
        audio_out = _run_probe_cmd(["arecord", "-l"])
    return parse_v4l2_devices(v4l2_out, audio_out)


def format_device_inventory(inv: DeviceInventory) -> str:
    """Format a clean numbered list (cameras first, then microphones)."""
    lines: list[str] = [
        f"CutForge Capture Devices ({inv.platform} / {inv.backend})",
        "=" * 60,
        "Cameras:",
    ]
    if inv.cameras:
        for cam in inv.cameras:
            extra = f"  [{cam.backend_id}]" if cam.backend_id != cam.name else ""
            lines.append(f"  {cam.index}. {cam.name}{extra}")
    else:
        lines.append("  (none detected — use --test-source to test without a webcam)")

    lines.append("")
    lines.append("Microphones:")
    if inv.microphones:
        for mic in inv.microphones:
            extra = f"  [{mic.backend_id}]" if mic.backend_id != mic.name else ""
            lines.append(f"  {mic.index}. {mic.name}{extra}")
    else:
        lines.append("  (none detected)")
    return "\n".join(lines) + "\n"


def select_device(
    devices: Sequence[CaptureDevice],
    selector: str | int | None,
    *,
    kind_label: str,
) -> CaptureDevice:
    """Select a device by 1-based list number or display/backend name (default: first)."""
    if not devices:
        hint = " Use --test-source to record a synthetic test pattern without hardware." if kind_label == "camera" else ""
        raise CaptureError(f"No {kind_label}s detected on this machine.{hint}")

    if selector is None or (isinstance(selector, str) and not selector.strip()):
        return devices[0]

    sel_str = str(selector).strip()
    if sel_str.isdigit():
        idx = int(sel_str)
        for dev in devices:
            if dev.index == idx:
                return dev
        raise CaptureError(
            f"Invalid {kind_label} number {idx}; available {kind_label}s are 1..{len(devices)}."
        )

    low = sel_str.lower()
    for dev in devices:
        if dev.name.lower() == low or dev.backend_id.lower() == low:
            return dev

    matches = [dev for dev in devices if low in dev.name.lower() or low in dev.backend_id.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(f"{d.index}: {d.name!r}" for d in matches)
        raise CaptureError(f"Ambiguous {kind_label} selector {sel_str!r}; matches: {names}. Select by number.")
    available = ", ".join(f"{d.index}: {d.name!r}" for d in devices)
    raise CaptureError(f"{kind_label.capitalize()} {sel_str!r} not found. Available: {available}")


# ---------------------------------------------------------------------------
# Command construction (pure function — unit-tested across all 3 platforms)
# ---------------------------------------------------------------------------


def build_capture_command(
    *,
    output_path: Path,
    platform_key: str,
    camera: CaptureDevice | None,
    microphone: CaptureDevice | None,
    width: int = DEFAULT_CAPTURE_WIDTH,
    height: int = DEFAULT_CAPTURE_HEIGHT,
    fps: int = DEFAULT_CAPTURE_FPS,
    duration: float | None = None,
    test_source: bool = False,
    use_native_resolution: bool = False,
    interactive_stop: bool = False,
) -> list[str]:
    """Build the exact ffmpeg argument list for webcam/mic or synthetic capture.

    Capture never crops, scales, or stretches the camera feed — framing belongs
    to CutForge's visual treatments at build time.
    """
    cmd: list[str] = [resolve_binary("ffmpeg"), "-hide_banner", "-y"]
    if not interactive_stop and duration is not None:
        cmd.append("-nostdin")

    if test_source:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={width}x{height}:rate={fps}",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
            ]
        )
    else:
        if camera is None:
            raise CaptureError("Cannot build capture command without a selected camera.")

        plat = platform_key.lower()
        res_args = [] if use_native_resolution else ["-video_size", f"{width}x{height}", "-framerate", str(fps)]

        if plat == "windows":
            if microphone is not None:
                cmd.extend(
                    [
                        "-f",
                        "dshow",
                        *res_args,
                        "-i",
                        f"video={camera.backend_id}:audio={microphone.backend_id}",
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0",
                    ]
                )
            else:
                cmd.extend(
                    [
                        "-f",
                        "dshow",
                        *res_args,
                        "-i",
                        f"video={camera.backend_id}",
                        "-f",
                        "lavfi",
                        "-i",
                        "anullsrc=r=48000:cl=stereo",
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                    ]
                )
        elif plat == "darwin":
            audio_idx = microphone.backend_id if microphone is not None else "none"
            cmd.extend(["-f", "avfoundation", *res_args, "-i", f"{camera.backend_id}:{audio_idx}"])
            if microphone is None:
                cmd.extend(
                    [
                        "-f",
                        "lavfi",
                        "-i",
                        "anullsrc=r=48000:cl=stereo",
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                    ]
                )
            else:
                cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
        elif plat == "linux":
            cmd.extend(["-f", "v4l2", *res_args, "-i", camera.backend_id])
            if microphone is not None:
                audio_fmt = "alsa" if microphone.backend_id.startswith(("plughw:", "hw:", "default")) else "pulse"
                cmd.extend(["-f", audio_fmt, "-i", microphone.backend_id])
            else:
                cmd.extend(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"])
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
        else:
            raise CaptureError(f"Unsupported capture platform: {platform_key!r}")

    if duration is not None:
        if duration <= 0:
            raise CaptureError(f"Capture duration must be > 0 (got {duration}).")
        cmd.extend(["-t", f"{duration:.3f}"])

    # Native aspect preserved (no scale/crop filter); H.264 + AAC MP4
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(output_path),
        ]
    )
    return cmd


# ---------------------------------------------------------------------------
# Project take naming & provenance sidecar helpers
# ---------------------------------------------------------------------------


def next_take_path(clips_dir: Path) -> Path:
    """Return the next sequential non-existing `take-NNN.mp4` path (never overwrites or reuses deleted numbers)."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    max_num = 0
    for existing in clips_dir.iterdir():
        if not existing.is_file():
            continue
        m = TAKE_FILENAME_RE.match(existing.name)
        if m:
            max_num = max(max_num, int(m.group(1)))

    # Respect high-water mark stored in takes.json so deleted take numbers are never reused
    reg_path = clips_dir / TAKES_REGISTRY_FILENAME
    if reg_path.is_file():
        try:
            reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
            hwm = int(reg_data.get("high_water_mark") or 0)
            max_num = max(max_num, hwm)
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    next_num = max_num + 1
    while True:
        cand = clips_dir / f"take-{next_num:03d}.mp4"
        if not cand.exists():
            return cand
        next_num += 1


def extract_take_thumbnail(media_path: Path, clips_dir: Path) -> Path | None:
    """Extract a single PNG thumbnail frame for a take into `<clips_dir>/.thumbs/<stem>.png`."""
    thumbs_dir = clips_dir / THUMBS_DIRNAME
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    out_png = thumbs_dir / f"{media_path.stem}.png"
    tmp_png = Path(f"{out_png}.tmp.png")
    try:
        run_ffmpeg(
            [
                "-i",
                str(media_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=320:-2",
                "-f",
                "image2",
                str(tmp_png),
            ],
            description=f"extract thumbnail for {media_path.name}",
        )
        if tmp_png.is_file() and tmp_png.stat().st_size > 0:
            os.replace(tmp_png, out_png)
            return out_png
    except FFmpegError:
        tmp_png.unlink(missing_ok=True)
    return None


def grab_take_frame(media_path: Path, timestamp_seconds: float, out_png: Path) -> Path:
    """Extract a single full-resolution PNG frame at `timestamp_seconds` from a recorded take."""
    resolved_src = media_path.resolve()
    if not resolved_src.is_file():
        raise CaptureError(f"Take file not found: {resolved_src}")
    ts = max(0.0, float(timestamp_seconds))
    try:
        info = probe_media(resolved_src)
        if info.duration is not None and info.duration > 0.05 and ts >= info.duration:
            ts = max(0.0, info.duration - 0.05)
    except FFmpegError:
        pass
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = Path(f"{out_png}.tmp.png")
    if tmp_png.exists():
        tmp_png.unlink()
    try:
        run_ffmpeg(
            [
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(resolved_src),
                "-frames:v",
                "1",
                "-f",
                "image2",
                str(tmp_png),
            ],
            description=f"grab frame at {ts:.2f}s from {resolved_src.name}",
        )
    except FFmpegError as exc:
        tmp_png.unlink(missing_ok=True)
        raise CaptureError(f"Failed to grab frame from {resolved_src.name}: {exc}") from exc
    if not tmp_png.is_file() or tmp_png.stat().st_size == 0:
        tmp_png.unlink(missing_ok=True)
        raise CaptureError(f"Empty frame extracted from {resolved_src.name} at {ts:.2f}s.")
    os.replace(tmp_png, out_png)
    return out_png


def _take_number_from_id(take_id: str) -> int:
    m = re.match(r"^take-(\d+)$", take_id.strip(), re.IGNORECASE)
    return int(m.group(1)) if m else 0


class TakeRegistry:
    """Persistent take registry (`<clips_dir>/takes.json`, per-project or per-character).

    Tracks take states (`kept` / `superseded`), thumbnail paths, provenance, and
    a monotonic `high_water_mark` so deleted take numbers are never reused.
    """

    def __init__(
        self,
        project_path: Path | None = None,
        *,
        clips_dir: Path | None = None,
        base_dir: Path | None = None,
    ) -> None:
        if project_path is not None:
            self.project_path: Path | None = project_path.resolve()
            self.project_dir = self.project_path.parent
            self.clips_dir = (clips_dir.resolve() if clips_dir is not None else (self.project_dir / "clips"))
        elif clips_dir is not None:
            self.project_path = None
            self.clips_dir = clips_dir.resolve()
            self.project_dir = base_dir.resolve() if base_dir is not None else self.clips_dir.parent
        else:
            raise CaptureError("TakeRegistry requires either project_path or clips_dir.")
        self.registry_path = self.clips_dir / TAKES_REGISTRY_FILENAME

    def _load_raw(self) -> dict[str, Any]:
        if self.registry_path.is_file():
            try:
                data = json.loads(self.registry_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("takes"), list):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        return {"version": 1, "high_water_mark": 0, "takes": []}

    def _save_raw(self, data: dict[str, Any]) -> None:
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        tmp = Path(f"{self.registry_path}.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.registry_path)

    def sync_from_disk(self) -> dict[str, Any]:
        """Reconcile takes on disk with the registry (adopting CLI-captured takes seamlessly)."""
        data = self._load_raw()
        hwm = int(data.get("high_water_mark") or 0)
        by_id: dict[str, dict[str, Any]] = {}
        kept_entries: list[dict[str, Any]] = []

        for entry in data.get("takes") or []:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                continue
            tid = entry["id"]
            hwm = max(hwm, _take_number_from_id(tid))
            mp4 = self.clips_dir / entry.get("filename", f"{tid}.mp4")
            if mp4.is_file():
                by_id[tid] = entry
                kept_entries.append(entry)

        changed = len(kept_entries) != len(data.get("takes") or [])

        if self.clips_dir.is_dir():
            for mp4 in sorted(self.clips_dir.iterdir()):
                if not mp4.is_file():
                    continue
                m = TAKE_FILENAME_RE.match(mp4.name)
                if not m:
                    continue
                num = int(m.group(1))
                hwm = max(hwm, num)
                tid = f"take-{num:03d}"
                if tid in by_id:
                    continue
                prov = load_capture_provenance(mp4) or {}
                dur = prov.get("actual_duration")
                w = prov.get("actual_width")
                h = prov.get("actual_height")
                fps = prov.get("actual_fps")
                if dur is None:
                    try:
                        info = probe_media(mp4)
                        dur = round(info.duration, 3) if info.duration else 0.0
                        w, h, fps = info.width, info.height, (round(info.fps, 3) if info.fps else None)
                    except FFmpegError:
                        dur = 0.0
                thumb = self.clips_dir / THUMBS_DIRNAME / f"{tid}.png"
                if not thumb.is_file():
                    extract_take_thumbnail(mp4, self.clips_dir)
                try:
                    rel_mp4 = mp4.relative_to(self.project_dir).as_posix()
                except ValueError:
                    rel_mp4 = f"clips/{mp4.name}"
                try:
                    rel_thumb = thumb.relative_to(self.project_dir).as_posix() if thumb.is_file() else None
                except ValueError:
                    rel_thumb = f"clips/{THUMBS_DIRNAME}/{tid}.png" if thumb.is_file() else None
                entry = {
                    "id": tid,
                    "filename": mp4.name,
                    "relative_path": rel_mp4,
                    "thumbnail_rel": rel_thumb,
                    "state": "kept",
                    "superseded_by": None,
                    "duration": dur,
                    "width": w,
                    "height": h,
                    "fps": fps,
                    "camera": prov.get("camera"),
                    "microphone": prov.get("microphone"),
                    "backend": prov.get("backend"),
                    "captured_at_utc": prov.get("captured_at_utc") or _utc_now_iso(),
                }
                by_id[tid] = entry
                kept_entries.append(entry)
                changed = True

        kept_entries.sort(key=lambda e: _take_number_from_id(e["id"]))
        if hwm != int(data.get("high_water_mark") or 0):
            changed = True
        data["high_water_mark"] = hwm
        data["takes"] = kept_entries
        if changed and self.clips_dir.is_dir():
            self._save_raw(data)
        return data

    def list_takes(self) -> list[dict[str, Any]]:
        return list(self.sync_from_disk()["takes"])

    def register_take(
        self,
        result: CaptureResult,
        *,
        supersedes_id: str | None = None,
    ) -> dict[str, Any]:
        """Record a newly finalized take in takes.json (and link superseded take on Retake)."""
        data = self.sync_from_disk()
        tid = result.output_path.stem
        num = _take_number_from_id(tid)
        hwm = max(int(data.get("high_water_mark") or 0), num)

        thumb = extract_take_thumbnail(result.output_path, self.clips_dir)
        prov = result.provenance
        try:
            default_rel_mp4 = result.output_path.relative_to(self.project_dir).as_posix()
        except ValueError:
            default_rel_mp4 = f"clips/{result.output_path.name}"
        try:
            rel_thumb = thumb.relative_to(self.project_dir).as_posix() if thumb and thumb.is_file() else None
        except ValueError:
            rel_thumb = f"clips/{THUMBS_DIRNAME}/{tid}.png" if thumb and thumb.is_file() else None
        entry = {
            "id": tid,
            "filename": result.output_path.name,
            "relative_path": result.relative_path or default_rel_mp4,
            "thumbnail_rel": rel_thumb,
            "state": "kept",
            "superseded_by": None,
            "duration": prov.actual_duration,
            "width": prov.actual_width,
            "height": prov.actual_height,
            "fps": prov.actual_fps,
            "camera": prov.camera,
            "microphone": prov.microphone,
            "backend": prov.backend,
            "captured_at_utc": prov.captured_at_utc,
        }

        takes: list[dict[str, Any]] = [t for t in data["takes"] if t["id"] != tid]
        if supersedes_id:
            for existing in takes:
                if existing["id"] == supersedes_id:
                    existing["state"] = "superseded"
                    existing["superseded_by"] = tid
        takes.append(entry)
        takes.sort(key=lambda e: _take_number_from_id(e["id"]))

        data["high_water_mark"] = hwm
        data["takes"] = takes
        self._save_raw(data)
        return entry

    def keep_take(self, take_id: str) -> dict[str, Any]:
        data = self.sync_from_disk()
        for entry in data["takes"]:
            if entry["id"] == take_id:
                entry["state"] = "kept"
                entry["superseded_by"] = None
                self._save_raw(data)
                return entry
        raise CaptureError(f"Take '{take_id}' not found in project registry.")

    def supersede_take(self, take_id: str, *, superseded_by: str | None = None) -> dict[str, Any]:
        """Flag a take as superseded while preserving the file on disk (never silently deleted)."""
        data = self.sync_from_disk()
        for entry in data["takes"]:
            if entry["id"] == take_id:
                entry["state"] = "superseded"
                if superseded_by is not None:
                    entry["superseded_by"] = superseded_by
                self._save_raw(data)
                return entry
        raise CaptureError(f"Take '{take_id}' not found in project registry.")

    def delete_take(self, take_id: str, *, confirmed: bool = False) -> dict[str, Any]:
        """Remove a take file, sidecar, thumbnail, and registry entry ONLY when `confirmed=True`.

        Preserves `high_water_mark` so the deleted take number is never reused.
        """
        if not confirmed:
            raise CaptureError(
                f"Deleting take '{take_id}' requires explicit confirmation (confirmed=true)."
            )
        data = self.sync_from_disk()
        target: dict[str, Any] | None = None
        remaining: list[dict[str, Any]] = []
        for entry in data["takes"]:
            if entry["id"] == take_id:
                target = entry
            else:
                remaining.append(entry)
        if target is None:
            raise CaptureError(f"Take '{take_id}' not found in project registry.")

        mp4 = self.clips_dir / target["filename"]
        mp4.unlink(missing_ok=True)
        capture_provenance_path(mp4).unlink(missing_ok=True)
        thumb = self.clips_dir / THUMBS_DIRNAME / f"{take_id}.png"
        thumb.unlink(missing_ok=True)

        data["high_water_mark"] = max(int(data.get("high_water_mark") or 0), _take_number_from_id(take_id))
        data["takes"] = remaining
        self._save_raw(data)
        return target


def capture_provenance_path(media_path: Path) -> Path:
    """Return the sibling capture provenance JSON sidecar path for a take."""
    return media_path.with_suffix(".capture.json")


def load_capture_provenance(media_path: Path | None) -> dict[str, Any] | None:
    """Load capture provenance sidecar if `media_path` is a captured take."""
    if media_path is None:
        return None
    sidecar = capture_provenance_path(media_path)
    if not sidecar.is_file():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_provenance(path: Path, prov: CaptureProvenance) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(prov.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Recording execution with graceful finalize & interrupt safety
# ---------------------------------------------------------------------------


def _run_countdown(seconds: int) -> None:
    if seconds <= 0:
        return
    for remaining in range(seconds, 0, -1):
        print(f"Recording starts in {remaining}...", flush=True)
        time.sleep(1.0)


def _send_graceful_stop(proc: subprocess.Popen[bytes]) -> None:
    """Ask ffmpeg to flush and finalize the MP4 container cleanly via 'q' on stdin."""
    if proc.poll() is not None:
        return
    if proc.stdin is not None:
        try:
            proc.stdin.write(b"q\n")
            proc.stdin.flush()
        except OSError:
            pass
    try:
        proc.wait(timeout=GRACEFUL_STOP_WAIT_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.terminate()
        proc.wait(timeout=5.0)
        return
    except subprocess.TimeoutExpired:
        pass
    proc.kill()
    proc.wait(timeout=5.0)


def _execute_ffmpeg_capture(
    cmd: list[str],
    *,
    hard_timeout: float,
    interactive: bool,
) -> tuple[int, str, bool]:
    """Run ffmpeg capture with graceful stop on Enter / SIGINT / SIGTERM and hard timeout."""
    stop_event = threading.Event()
    interrupted = False

    # Keep stdin piped whenever we may need to deliver a clean 'q' finalize command
    use_stdin_pipe = "-nostdin" not in cmd

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if use_stdin_pipe else subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise CaptureError("ffmpeg executable not found on PATH.") from exc

    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            chunk = proc.stderr.read(4096)
            if not chunk:
                break
            stderr_chunks.append(chunk)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    # Optional interactive Enter listener when no fixed --duration is supplied
    if interactive:
        def _wait_enter() -> None:
            try:
                sys.stdin.readline()
            except Exception:
                pass
            stop_event.set()

        enter_thread = threading.Thread(target=_wait_enter, daemon=True)
        enter_thread.start()

    prev_sigint = None
    prev_sigterm = None
    in_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_stop_signal(signum: int, frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        stop_event.set()

    if in_main_thread:
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _handle_stop_signal)
        if hasattr(signal, "SIGTERM"):
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _handle_stop_signal)

    start_time = time.monotonic()
    timed_out = False
    try:
        while proc.poll() is None:
            if stop_event.is_set():
                _send_graceful_stop(proc)
                break
            if time.monotonic() - start_time >= hard_timeout:
                timed_out = True
                interrupted = True
                _send_graceful_stop(proc)
                break
            time.sleep(0.05)
    finally:
        if in_main_thread and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if in_main_thread and prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, prev_sigterm)
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        stderr_thread.join(timeout=5.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    if timed_out:
        stderr_text = f"[Capture hard timeout reached after {hard_timeout:.1f}s]\n" + stderr_text
    return proc.returncode or 0, stderr_text, interrupted


def record_capture(
    *,
    output_path: Path | None = None,
    project_path: Path | None = None,
    camera_selector: str | int | None = None,
    mic_selector: str | int | None = None,
    width: int = DEFAULT_CAPTURE_WIDTH,
    height: int = DEFAULT_CAPTURE_HEIGHT,
    fps: int = DEFAULT_CAPTURE_FPS,
    duration: float | None = None,
    countdown: int = 0,
    test_source: bool = False,
    hard_timeout: float | None = None,
    platform_key: str | None = None,
) -> CaptureResult:
    """Record a webcam+mic (or --test-source) take to MP4 with atomic probe verification."""
    if duration is not None and duration <= 0:
        raise CaptureError(f"--duration must be > 0 (got {duration}).")
    if countdown < 0:
        raise CaptureError(f"--countdown must be >= 0 (got {countdown}).")
    if width <= 0 or height <= 0 or fps <= 0:
        raise CaptureError("width, height, and fps must be positive integers.")

    # Resolve target output path (sequential project take or explicit --out)
    relative_path: str | None = None
    if project_path is not None:
        resolved_proj = project_path.resolve()
        if not resolved_proj.is_file():
            raise CaptureError(f"Project file not found: {resolved_proj}")
        clips_dir = resolved_proj.parent / "clips"
        final_path = next_take_path(clips_dir)
        relative_path = final_path.relative_to(resolved_proj.parent).as_posix()
    elif output_path is not None:
        final_path = output_path.resolve()
        final_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        final_path = next_take_path(Path.cwd())

    # Discover & select devices (unless synthetic --test-source)
    plat = platform_key or detect_platform_key()
    camera: CaptureDevice | None = None
    microphone: CaptureDevice | None = None
    backend = "test-source"

    if test_source:
        cam_label = f"testsrc2 (synthetic {width}x{height}@{fps}fps)"
        mic_label: str | None = "sine 440Hz (synthetic)"
    else:
        inv = discover_devices(platform_key=plat)
        backend = inv.backend
        camera = select_device(inv.cameras, camera_selector, kind_label="camera")
        if inv.microphones:
            microphone = select_device(inv.microphones, mic_selector, kind_label="microphone")
        elif mic_selector is not None:
            raise CaptureError(f"Microphone {mic_selector!r} requested, but no microphones were detected.")
        cam_label = camera.name
        mic_label = microphone.name if microphone is not None else None

    if countdown > 0:
        _run_countdown(countdown)

    interactive = duration is None
    timeout_limit = (
        hard_timeout
        if hard_timeout is not None
        else ((duration + 30.0) if duration is not None else DEFAULT_HARD_TIMEOUT_SECONDS)
    )

    tmp_path = atomic_tmp_path(final_path)
    if tmp_path.exists():
        tmp_path.unlink()

    stop_hint = f"duration={duration:.1f}s" if duration is not None else "press Enter or Ctrl-C to stop"
    print(
        f"[REC LIVE] Camera: {cam_label} | Mic: {mic_label or 'none (silent)'} | "
        f"Target: {width}x{height}@{fps}fps | {stop_hint} -> {final_path.name}",
        flush=True,
    )

    # Always allow graceful 'q' finalize on interrupt (even when --duration is set!)
    cmd = build_capture_command(
        output_path=tmp_path,
        platform_key=plat,
        camera=camera,
        microphone=microphone,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        test_source=test_source,
        use_native_resolution=False,
        interactive_stop=True,
    )

    fallback_applied = False
    t0 = time.monotonic()
    rc, stderr_text, interrupted = _execute_ffmpeg_capture(
        cmd,
        hard_timeout=timeout_limit,
        interactive=interactive,
    )

    # Fallback: if a real camera rejected the requested resolution/fps immediately, retry at native mode
    if not test_source and rc != 0 and not interrupted and (time.monotonic() - t0) < 4.0:
        if tmp_path.exists():
            tmp_path.unlink()
        print(
            f"[WARN] Camera rejected {width}x{height}@{fps}fps; retrying with camera's native mode...",
            file=sys.stderr,
            flush=True,
        )
        fallback_applied = True
        cmd_fb = build_capture_command(
            output_path=tmp_path,
            platform_key=plat,
            camera=camera,
            microphone=microphone,
            width=width,
            height=height,
            fps=fps,
            duration=duration,
            test_source=False,
            use_native_resolution=True,
            interactive_stop=True,
        )
        rc, stderr_text, interrupted = _execute_ffmpeg_capture(
            cmd_fb,
            hard_timeout=timeout_limit,
            interactive=interactive,
        )

    # Probe-verify the staged .tmp file before committing (never silently leave a broken MP4!)
    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        raise CaptureError(
            f"Capture failed (exit {rc}): no playable output produced.\n{stderr_text[-800:]}"
        )

    try:
        info: MediaInfo = probe_media(tmp_path)
    except FFmpegError as exc:
        raise CaptureError(
            f"Capture produced an unplayable file ({tmp_path.name} left on disk for inspection; "
            f"{final_path.name} was not written): {exc}"
        ) from exc

    if not info.has_video or not info.has_audio or info.duration is None or info.duration <= 0:
        raise CaptureError(
            f"Capture verification failed for {tmp_path.name}: "
            f"video={info.has_video}, audio={info.has_audio}, duration={info.duration}. "
            f"Leaving {tmp_path.name} on disk."
        )

    if rc != 0 and not interrupted:
        raise CaptureError(
            f"ffmpeg capture exited with code {rc} (left {tmp_path.name} on disk):\n{stderr_text[-800:]}"
        )

    # Commit atomically
    final_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp_path, final_path)

    prov = CaptureProvenance(
        source=relative_path or final_path.name,
        captured_at_utc=_utc_now_iso(),
        backend=backend,
        camera=cam_label,
        microphone=mic_label,
        requested_width=width,
        requested_height=height,
        requested_fps=fps,
        actual_width=info.width,
        actual_height=info.height,
        actual_fps=round(info.fps, 3) if info.fps is not None else None,
        actual_duration=round(info.duration, 3),
        fallback_applied=fallback_applied,
    )
    prov_path = capture_provenance_path(final_path)
    _write_provenance(prov_path, prov)

    print(
        f"[REC DONE] Saved {final_path} "
        f"({prov.actual_width}x{prov.actual_height} @ {prov.actual_fps}fps, {prov.actual_duration:.2f}s"
        + (", camera native fallback used" if fallback_applied else "")
        + (", finalized on stop" if interrupted else "")
        + ")",
        flush=True,
    )
    if relative_path and project_path is not None:
        TakeRegistry(project_path).register_take(
            CaptureResult(
                output_path=final_path,
                relative_path=relative_path,
                provenance_path=prov_path,
                provenance=prov,
                interrupted=interrupted,
            )
        )
        print(f"  Project source path: {relative_path}", flush=True)

    return CaptureResult(
        output_path=final_path,
        relative_path=relative_path,
        provenance_path=prov_path,
        provenance=prov,
        interrupted=interrupted,
    )


# ---------------------------------------------------------------------------
# Async-stoppable CaptureSession (shared engine for UI Record/Stop/Exit)
# ---------------------------------------------------------------------------


class CaptureSession:
    """Live ffmpeg capture session started by UI Record and stopped by Stop or view-exit.

    Uses the exact same `build_capture_command`, `_send_graceful_stop`, `probe_media`,
    `next_take_path`, and provenance sidecar writer as CLI `record_capture`.
    """

    def __init__(
        self,
        *,
        project_path: Path | None = None,
        clips_dir: Path | None = None,
        base_dir: Path | None = None,
        camera_selector: str | int | None = None,
        mic_selector: str | int | None = None,
        width: int = DEFAULT_CAPTURE_WIDTH,
        height: int = DEFAULT_CAPTURE_HEIGHT,
        fps: int = DEFAULT_CAPTURE_FPS,
        test_source: bool = False,
        retake_of: str | None = None,
        hard_timeout: float = DEFAULT_HARD_TIMEOUT_SECONDS,
        platform_key: str | None = None,
    ) -> None:
        if width <= 0 or height <= 0 or fps <= 0:
            raise CaptureError("width, height, and fps must be positive integers.")

        if project_path is not None:
            resolved_proj = project_path.resolve()
            if not resolved_proj.is_file():
                raise CaptureError(f"Project file not found: {resolved_proj}")
            self.project_path: Path | None = resolved_proj
            self.base_dir = resolved_proj.parent
            self.clips_dir = resolved_proj.parent / "clips"
        elif clips_dir is not None:
            self.project_path = None
            self.clips_dir = clips_dir.resolve()
            self.base_dir = base_dir.resolve() if base_dir is not None else self.clips_dir.parent
        else:
            raise CaptureError("CaptureSession requires either project_path or clips_dir.")

        self.final_path = next_take_path(self.clips_dir)
        try:
            self.relative_path = self.final_path.relative_to(self.base_dir).as_posix()
        except ValueError:
            self.relative_path = self.final_path.name
        self.take_id = self.final_path.stem
        self.tmp_path = atomic_tmp_path(self.final_path)
        self.width = width
        self.height = height
        self.fps = fps
        self.test_source = test_source
        self.retake_of = retake_of
        self.hard_timeout = hard_timeout
        self.platform_key = platform_key or detect_platform_key()

        self.camera: CaptureDevice | None = None
        self.microphone: CaptureDevice | None = None
        if test_source:
            self.backend = "test-source"
            self.cam_label = f"testsrc2 (synthetic {width}x{height}@{fps}fps)"
            self.mic_label: str | None = "sine 440Hz (synthetic)"
        else:
            inv = discover_devices(platform_key=self.platform_key)
            self.backend = inv.backend
            self.camera = select_device(inv.cameras, camera_selector, kind_label="camera")
            if inv.microphones:
                self.microphone = select_device(inv.microphones, mic_selector, kind_label="microphone")
            elif mic_selector is not None:
                raise CaptureError(f"Microphone {mic_selector!r} requested, but no microphones were detected.")
            self.cam_label = self.camera.name
            self.mic_label = self.microphone.name if self.microphone is not None else None

        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_chunks: list[bytes] = []
        self._stderr_thread: threading.Thread | None = None
        self._watchdog_timer: threading.Timer | None = None
        self._lock = threading.Lock()
        self._finalized = False
        self.started_monotonic: float | None = None
        self.fallback_applied = False
        self.cmd: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._finalized

    @property
    def elapsed_seconds(self) -> float:
        if self.started_monotonic is None:
            return 0.0
        return max(0.0, time.monotonic() - self.started_monotonic)

    def _spawn(self, use_native_resolution: bool) -> None:
        if self.tmp_path.exists():
            self.tmp_path.unlink()
        self.cmd = build_capture_command(
            output_path=self.tmp_path,
            platform_key=self.platform_key,
            camera=self.camera,
            microphone=self.microphone,
            width=self.width,
            height=self.height,
            fps=self.fps,
            duration=None,
            test_source=self.test_source,
            use_native_resolution=use_native_resolution,
            interactive_stop=True,
        )
        try:
            self._proc = subprocess.Popen(
                self.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise CaptureError("ffmpeg executable not found on PATH.") from exc

        self._stderr_chunks = []
        proc_ref = self._proc

        def _drain() -> None:
            assert proc_ref.stderr is not None
            while True:
                chunk = proc_ref.stderr.read(4096)
                if not chunk:
                    break
                self._stderr_chunks.append(chunk)

        self._stderr_thread = threading.Thread(target=_drain, daemon=True)
        self._stderr_thread.start()

    def start(self) -> None:
        """Start recording through ffmpeg (with native-resolution fallback if camera rejects target)."""
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self._spawn(use_native_resolution=False)
        self.started_monotonic = time.monotonic()

        # Brief startup check: if a physical camera immediately rejects 1080p30, retry in native mode
        if not self.test_source and self._proc is not None:
            time.sleep(0.5)
            if self._proc.poll() is not None and self._proc.returncode != 0:
                self.fallback_applied = True
                self._spawn(use_native_resolution=True)
                self.started_monotonic = time.monotonic()

        self._watchdog_timer = threading.Timer(self.hard_timeout, self._on_timeout)
        self._watchdog_timer.daemon = True
        self._watchdog_timer.start()

    def _on_timeout(self) -> None:
        try:
            self.finalize(interrupted=True)
        except CaptureError:
            pass

    def finalize(self, *, interrupted: bool = False) -> CaptureResult:
        """Gracefully stop ffmpeg, probe-verify the MP4, commit atomically, and update TakeRegistry."""
        with self._lock:
            if self._finalized:
                raise CaptureError(f"Capture session for '{self.take_id}' is already finalized.")
            self._finalized = True

            if self._watchdog_timer is not None:
                self._watchdog_timer.cancel()
                self._watchdog_timer = None

            if self._proc is not None:
                _send_graceful_stop(self._proc)
                if self._proc.stdin is not None:
                    try:
                        self._proc.stdin.close()
                    except OSError:
                        pass
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=5.0)
            if self._proc is not None and self._proc.stderr is not None:
                try:
                    self._proc.stderr.close()
                except OSError:
                    pass

            stderr_text = b"".join(self._stderr_chunks).decode("utf-8", errors="replace")
            if not self.tmp_path.is_file() or self.tmp_path.stat().st_size == 0:
                raise CaptureError(
                    f"Capture failed for {self.take_id}: no playable output written.\n{stderr_text[-800:]}"
                )

            try:
                info = probe_media(self.tmp_path)
            except FFmpegError as exc:
                raise CaptureError(
                    f"Capture produced an unplayable file ({self.tmp_path.name} left on disk): {exc}"
                ) from exc

            if not info.has_video or not info.has_audio or info.duration is None or info.duration <= 0:
                raise CaptureError(
                    f"Capture verification failed for {self.tmp_path.name}: "
                    f"video={info.has_video}, audio={info.has_audio}, duration={info.duration}."
                )

            os.replace(self.tmp_path, self.final_path)
            prov = CaptureProvenance(
                source=self.relative_path,
                captured_at_utc=_utc_now_iso(),
                backend=self.backend,
                camera=self.cam_label,
                microphone=self.mic_label,
                requested_width=self.width,
                requested_height=self.height,
                requested_fps=self.fps,
                actual_width=info.width,
                actual_height=info.height,
                actual_fps=round(info.fps, 3) if info.fps is not None else None,
                actual_duration=round(info.duration, 3),
                fallback_applied=self.fallback_applied,
            )
            prov_path = capture_provenance_path(self.final_path)
            _write_provenance(prov_path, prov)

            result = CaptureResult(
                output_path=self.final_path,
                relative_path=self.relative_path,
                provenance_path=prov_path,
                provenance=prov,
                interrupted=interrupted,
            )
            TakeRegistry(
                self.project_path,
                clips_dir=self.clips_dir,
                base_dir=self.base_dir,
            ).register_take(result, supersedes_id=self.retake_of)
            return result


def start_capture_session(
    *,
    project_path: Path | None = None,
    clips_dir: Path | None = None,
    base_dir: Path | None = None,
    camera_selector: str | int | None = None,
    mic_selector: str | int | None = None,
    width: int = DEFAULT_CAPTURE_WIDTH,
    height: int = DEFAULT_CAPTURE_HEIGHT,
    fps: int = DEFAULT_CAPTURE_FPS,
    test_source: bool = False,
    retake_of: str | None = None,
) -> CaptureSession:
    """Create and start a live `CaptureSession` backed by the CutForge capture engine."""
    session = CaptureSession(
        project_path=project_path,
        clips_dir=clips_dir,
        base_dir=base_dir,
        camera_selector=camera_selector,
        mic_selector=mic_selector,
        width=width,
        height=height,
        fps=fps,
        test_source=test_source,
        retake_of=retake_of,
    )
    session.start()
    return session


def finalize_capture_session(session: CaptureSession, *, interrupted: bool = False) -> CaptureResult:
    """Finalize an active `CaptureSession` through the shared graceful-finalize path."""
    return session.finalize(interrupted=interrupted)
