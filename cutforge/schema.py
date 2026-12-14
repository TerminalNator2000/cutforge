"""Project schema, validation rules, themes, visual treatments, loop-guard config, and path layout."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .cutmap import TimingsFile, load_timings_file


THEMES: dict[str, str] = {
    "red": "#ff5a4e",
    "bluegreen": "#37e0c8",
    "amber": "#ffb020",
    "blue": "#7db4ff",
    "green": "#7dd87d",
}

VALID_VIDEO_STYLES: tuple[str, ...] = ("realistic", "animation")
DEFAULT_VIDEO_STYLE = "realistic"
VALID_VISUAL_MODES: tuple[str, ...] = ("loop", "stretch", "still")
VALID_SPEAKING_MODES: tuple[str, ...] = ("auto", "plate", "passthrough")
VALID_CROP_PRESETS: tuple[str, ...] = ("full", "tight_center", "tight_left", "tight_right")
VALID_ZOOM_MODES: tuple[str, ...] = ("none", "push_in", "pull_out")
VALID_PLACEMENT_ANCHORS: tuple[str, ...] = ("center", "left_third", "right_third", "custom")
VALID_COMPOSITE_BG_MODES: tuple[str, ...] = ("loop", "still", "stretch")
NAMED_KEY_COLORS: dict[str, str] = {
    "green": "0x00FF00",
    "blue": "0x0000FF",
}
HEX_KEY_COLOR_RE = re.compile(r"^(?:0x|#)([0-9a-fA-F]{6})$")
SOLID_BACKDROP_NOTE = (
    "Composite keying requires a presenter take shot against a single, evenly lit solid-color backdrop."
)

DEFAULT_TTS_CMD = (
    "/opt/hatch/bin/tts speak --voice {voice} --speed {speed} --text-stdin --output {out}"
)
DEFAULT_SIZE_CAP_MB = 98.0
DEFAULT_GAP_SECONDS = 0.6
DEFAULT_CROSSFADE_SECONDS = 0.25
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
DEFAULT_CARD_POS = (36, 36)
DEFAULT_ZOOM_RATE = 0.12
MIN_ZOOM_RATE = 0.0
MAX_ZOOM_RATE = 0.5
MIN_VISUAL_SPEED = 0.25
MAX_VISUAL_SPEED = 4.0
MIN_LIVE_EDIT_SPEED = 0.5
MAX_LIVE_EDIT_SPEED = 2.0
MIN_LIVE_EDIT_VOLUME = 0.0
MAX_LIVE_EDIT_VOLUME = 1.5
DEFAULT_LOOP_GUARD_WINDOW = 20.0
DEFAULT_LOOP_GUARD_MAX_UNIQUE = 9.0


@dataclass(frozen=True)
class ValidationIssue:
    level: str  # "error" or "warning"
    location: str
    message: str

    def format(self) -> str:
        tag = "ERROR" if self.level == "error" else "WARN"
        return f"[{tag}] {self.location}: {self.message}"


@dataclass(frozen=True)
class VoiceSpec:
    name: str
    speed: int = 100


@dataclass(frozen=True)
class KeySpec:
    color: str = "0x00FF00"
    similarity: float = 0.25
    blend: float = 0.08
    despill: bool = True

    @property
    def rgb(self) -> tuple[int, int, int]:
        hex_part = self.color[2:]
        return (int(hex_part[0:2], 16), int(hex_part[2:4], 16), int(hex_part[4:6], 16))

    @property
    def despill_type(self) -> str:
        r, g, b = self.rgb
        return "blue" if (b > g and b > r) else "green"

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "color": self.color,
            "similarity": round(self.similarity, 6),
            "blend": round(self.blend, 6),
            "despill": self.despill,
        }


@dataclass(frozen=True)
class PlacementSpec:
    anchor: str = "center"  # "center", "left_third", "right_third", "custom"
    x: int | None = None
    y: int | None = None
    scale: float = 1.0

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "anchor": self.anchor,
            "x": self.x,
            "y": self.y,
            "scale": round(self.scale, 6),
        }


@dataclass(frozen=True)
class CompositeSpec:
    background: str
    presenter: str
    foreground: str | None = None
    background_mode: str = "loop"  # "loop", "still", "stretch"
    key: KeySpec = field(default_factory=KeySpec)
    placement: PlacementSpec = field(default_factory=PlacementSpec)

    def resolve_background(self, base_dir: Path) -> Path:
        p = Path(self.background)
        return p if p.is_absolute() else (base_dir / p)

    def resolve_presenter(self, base_dir: Path) -> Path:
        p = Path(self.presenter)
        return p if p.is_absolute() else (base_dir / p)

    def resolve_foreground(self, base_dir: Path) -> Path | None:
        if not self.foreground:
            return None
        p = Path(self.foreground)
        return p if p.is_absolute() else (base_dir / p)

    def to_report_dict(self) -> dict[str, Any]:
        return {
            "layers": {
                "background": self.background,
                "background_mode": self.background_mode,
                "presenter": self.presenter,
                "foreground": self.foreground,
            },
            "key": self.key.to_cache_dict(),
            "placement": self.placement.to_cache_dict(),
        }


@dataclass(frozen=True)
class VisualSpec:
    source: str
    mode: str  # "loop", "stretch", "still", or "composite"
    start: float = 0.0
    kind: str = "standard"  # "standard" or "composite"
    composite: CompositeSpec | None = None

    def resolve_path(self, base_dir: Path) -> Path:
        p = Path(self.source)
        return p if p.is_absolute() else (base_dir / p)


@dataclass(frozen=True)
class CropBox:
    x: int
    y: int
    w: int
    h: int

    def to_cache_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass(frozen=True)
class ZoomSpec:
    mode: str = "none"  # "none", "push_in", "pull_out"
    rate: float = 0.0

    def to_cache_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "rate": round(self.rate, 6)}


@dataclass(frozen=True)
class VisualTreatmentSpec:
    crop: str | CropBox = "full"
    zoom: ZoomSpec = field(default_factory=ZoomSpec)
    zoom_specified: bool = False
    speed: float = 1.0
    mirror: bool = False

    def to_cache_dict(self) -> dict[str, Any]:
        crop_val: Any = self.crop.to_cache_dict() if isinstance(self.crop, CropBox) else self.crop
        return {
            "crop": crop_val,
            "zoom": self.zoom.to_cache_dict(),
            "zoom_specified": self.zoom_specified,
            "speed": round(self.speed, 6),
            "mirror": self.mirror,
        }

    def summary(self) -> str:
        if isinstance(self.crop, CropBox):
            crop_str = f"{self.crop.x},{self.crop.y},{self.crop.w}x{self.crop.h}"
        else:
            crop_str = self.crop
        if self.zoom.mode == "none":
            zoom_str = "none"
        else:
            zoom_str = f"{self.zoom.mode}@{self.zoom.rate:.2f}"
        return f"crop={crop_str} zoom={zoom_str} speed={self.speed:.2f} mirror={str(self.mirror).lower()}"


@dataclass(frozen=True)
class LoopGuardSpec:
    enabled: bool = True
    window_seconds: float = DEFAULT_LOOP_GUARD_WINDOW
    max_unique_motion_seconds: float = DEFAULT_LOOP_GUARD_MAX_UNIQUE


@dataclass(frozen=True)
class TreatmentSpec:
    pitch: float = 1.0
    speed_pct: float = 100.0


@dataclass(frozen=True)
class CardSpec:
    start: float
    end: float
    lines: tuple[str, ...]
    x: int = DEFAULT_CARD_POS[0]
    y: int = DEFAULT_CARD_POS[1]

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "lines": list(self.lines),
            "x": self.x,
            "y": self.y,
        }


@dataclass(frozen=True)
class MusicBedSpec:
    source: str
    gain_db: float = -22.0

    def resolve_path(self, base_dir: Path) -> Path:
        p = Path(self.source)
        return p if p.is_absolute() else (base_dir / p)

    def to_cache_dict(self) -> dict[str, Any]:
        return {"source": self.source, "gain_db": round(float(self.gain_db), 3)}


@dataclass(frozen=True)
class SegmentSpec:
    id: str
    visual: VisualSpec
    theme: str
    narration_text: str | None = None
    narration_audio: str | None = None
    timings: str | None = None
    phrases: tuple[int, int] | None = None
    caption_text: str | None = None
    phrase_caption_text: str | None = None
    voice: VoiceSpec | None = None
    treatment: TreatmentSpec | None = None
    visual_treatment: VisualTreatmentSpec | None = None
    cards: tuple[CardSpec, ...] = ()
    speaking: bool = False
    presenter_id: str | None = None
    character: str | None = None
    speaking_mode: str = "auto"  # "auto" | "plate" | "passthrough"
    speaking_animate: bool = True
    speaking_painted_cavity: bool | None = None
    # v2.16 WS1: caller-asserted lip line (relative [0, 1)). A claim to be CHECKED against
    # the plate measurement, never a coordinate to render on; disagreement beyond
    # tolerance fails the segment with RegistrationMismatch.
    speaking_lip_line_y: float | None = None
    music_bed: MusicBedSpec | None = None
    still_fallback: bool = False
    scene_id: str | None = None
    shot_kind: str | None = None
    trim_in: float | None = None
    trim_out: float | None = None
    speed: float = 1.0
    volume: float = 1.0

    @property
    def has_live_edit_overrides(self) -> bool:
        """True only when non-default Live Edit fields (trim/speed/volume) are active."""
        return (
            (self.trim_in is not None and self.trim_in > 0.0)
            or self.trim_out is not None
            or abs(self.speed - 1.0) >= 1e-6
            or abs(self.volume - 1.0) >= 1e-6
        )

    def live_edit_cache_dict(self) -> dict[str, Any] | None:
        if not self.has_live_edit_overrides:
            return None
        return {
            "trim_in": round(float(self.trim_in), 6) if self.trim_in is not None else None,
            "trim_out": round(float(self.trim_out), 6) if self.trim_out is not None else None,
            "speed": round(float(self.speed), 6),
            "volume": round(float(self.volume), 6),
        }

    def resolve_narration_audio(self, base_dir: Path) -> Path | None:
        if not self.narration_audio:
            return None
        p = Path(self.narration_audio)
        return p if p.is_absolute() else (base_dir / p)

    def resolve_music_bed_source(self, base_dir: Path) -> Path | None:
        if self.music_bed is None:
            return None
        return self.music_bed.resolve_path(base_dir)

    def resolve_timings_path(self, base_dir: Path) -> Path | None:
        if not self.timings:
            return None
        p = Path(self.timings)
        return p if p.is_absolute() else (base_dir / p)

    @property
    def effective_caption_text(self) -> str | None:
        if self.narration_text is not None:
            return self.narration_text
        if self.caption_text is not None:
            return self.caption_text
        return self.phrase_caption_text

    @property
    def visual_treatment_summary(self) -> str:
        if self.visual_treatment is None:
            return "none"
        return self.visual_treatment.summary()


@dataclass(frozen=True)
class ProjectSpec:
    project_path: Path
    title: str
    lane: str
    size_cap_mb: float
    gap_seconds: float
    crossfade: bool
    crossfade_seconds: float
    tts_cmd: str
    width: int
    height: int
    fps: int
    segments: tuple[SegmentSpec, ...]
    loop_guard: LoopGuardSpec = field(default_factory=LoopGuardSpec)
    presenter_id: str | None = None
    character: str | None = None
    movie_meta: dict[str, Any] | None = None
    generation_meta: dict[str, Any] | None = None
    style: str = DEFAULT_VIDEO_STYLE
    timings_files: dict[Path, TimingsFile] = field(default_factory=dict, repr=False)
    raw_data: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def base_dir(self) -> Path:
        return self.project_path.parent


@dataclass(frozen=True)
class ProjectPaths:
    base_dir: Path
    cache_dir: Path
    master_path: Path
    web_path: Path
    srt_path: Path
    report_json_path: Path
    report_txt_path: Path
    frames_dir: Path


def normalize_video_style_value(raw: Any) -> str | None:
    """Return the canonical video style for `raw`, or None when invalid.

    Missing/None values normalize to the default ("realistic") so legacy
    projects and requests behave exactly as they did before v2.15.0.
    """
    if raw is None:
        return DEFAULT_VIDEO_STYLE
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if not cleaned:
        return DEFAULT_VIDEO_STYLE
    return cleaned if cleaned in VALID_VIDEO_STYLES else None


def canonical_treatment_dict(
    vt: VisualTreatmentSpec | None,
    *,
    visual_mode: str = "loop",
) -> dict[str, Any]:
    """Return a normalized dict representing effective visual treatment for equality/caching."""
    if vt is None:
        if visual_mode == "still":
            return {
                "crop": "full",
                "zoom": {"mode": "push_in", "rate": 0.12},
                "speed": 1.0,
                "mirror": False,
            }
        return {
            "crop": "full",
            "zoom": {"mode": "none", "rate": 0.0},
            "speed": 1.0,
            "mirror": False,
        }
    crop_val: Any = vt.crop.to_cache_dict() if isinstance(vt.crop, CropBox) else vt.crop
    if visual_mode == "still" and not vt.zoom_specified:
        zoom_val = {"mode": "push_in", "rate": 0.12}
    else:
        zoom_val = vt.zoom.to_cache_dict()
    return {
        "crop": crop_val,
        "zoom": zoom_val,
        "speed": round(vt.speed, 6),
        "mirror": vt.mirror,
    }


def resolve_crop_box(
    crop: str | CropBox,
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
) -> CropBox | None:
    """Resolve a crop preset or custom box into concrete source pixel coordinates."""
    if crop == "full":
        return None
    if isinstance(crop, CropBox):
        return crop

    ar = canvas_w / float(canvas_h)
    box_w = src_w * 0.62
    box_h = box_w / ar
    if box_h > src_h:
        box_h = float(src_h)
        box_w = box_h * ar
    if box_w > src_w:
        box_w = float(src_w)
        box_h = box_w / ar

    w = max(2, int(round(box_w)))
    h = max(2, int(round(box_h)))
    if w > 2 and w % 2 == 1:
        w -= 1
    if h > 2 and h % 2 == 1:
        h -= 1
    w = min(src_w, w)
    h = min(src_h, h)

    if crop == "tight_left":
        center_x = src_w * 0.30
    elif crop == "tight_right":
        center_x = src_w * 0.70
    else:  # tight_center
        center_x = src_w * 0.50

    x = int(round(center_x - w / 2.0))
    y = int(round((src_h - h) / 2.0))
    x = max(0, min(src_w - w, x))
    y = max(0, min(src_h - h, y))
    return CropBox(x=x, y=y, w=w, h=h)


def safe_filename(title: str) -> str:
    """Convert an episode title into a clean, cross-platform filesystem stem."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(". ")
    return cleaned or "episode"


def get_project_paths(project_path: Path, title: str) -> ProjectPaths:
    resolved = project_path.resolve()
    base_dir = resolved.parent
    if resolved.suffix.lower() == ".json":
        cache_dir = resolved.with_suffix(".cache")
    else:
        cache_dir = Path(f"{resolved}.cache")
    stem = safe_filename(title)
    return ProjectPaths(
        base_dir=base_dir,
        cache_dir=cache_dir,
        master_path=base_dir / f"{stem}.master.mp4",
        web_path=base_dir / f"{stem}.web.mp4",
        srt_path=base_dir / f"{stem}.srt",
        report_json_path=base_dir / f"{stem}.report.json",
        report_txt_path=base_dir / f"{stem}.report.txt",
        frames_dir=base_dir / f"{stem}.frames",
    )


def normalize_key_color(raw_color: Any) -> tuple[str | None, str | None]:
    """Normalize named ('green'/'blue') or hex ('0xRRGGBB'/'#RRGGBB') key color."""
    if not isinstance(raw_color, str) or not raw_color.strip():
        return None, f"Invalid key color {raw_color!r}; expected 'green', 'blue', or 6-digit hex (e.g. '0x00FF00'). {SOLID_BACKDROP_NOTE}"
    cleaned = raw_color.strip()
    low = cleaned.lower()
    if low in NAMED_KEY_COLORS:
        return NAMED_KEY_COLORS[low], None
    m = HEX_KEY_COLOR_RE.match(cleaned)
    if m:
        return f"0x{m.group(1).upper()}", None
    return None, (
        f"Malformed key color {raw_color!r}; expected 'green', 'blue', or 6-digit hex ('0xRRGGBB' / '#RRGGBB'). "
        f"{SOLID_BACKDROP_NOTE}"
    )


def resolve_presenter_placement(
    placement: PlacementSpec,
    *,
    canvas_w: int,
    canvas_h: int,
    presenter_w: int,
    presenter_h: int,
) -> tuple[int, int, int, int]:
    """Compute scaled presenter box (px, py, pw, ph) inside canvas (canvas_w, canvas_h)."""
    ph = max(2, int(round(canvas_h * placement.scale)))
    if ph > 2 and ph % 2 == 1:
        ph -= 1
    aspect = (presenter_w / float(presenter_h)) if (presenter_w > 0 and presenter_h > 0) else (canvas_w / float(canvas_h))
    pw = max(2, int(round(ph * aspect)))
    if pw > 2 and pw % 2 == 1:
        pw -= 1

    if placement.anchor == "custom":
        px = int(placement.x if placement.x is not None else 0)
        py = int(placement.y if placement.y is not None else 0)
    else:
        if placement.anchor == "left_third":
            cx = canvas_w / 3.0
        elif placement.anchor == "right_third":
            cx = (canvas_w * 2.0) / 3.0
        else:  # center
            cx = canvas_w / 2.0
        px = int(placement.x) if placement.x is not None else int(round(cx - pw / 2.0))
        py = int(placement.y) if placement.y is not None else int(round(canvas_h - ph))
    return px, py, pw, ph


def is_box_off_frame(px: int, py: int, pw: int, ph: int, canvas_w: int, canvas_h: int) -> bool:
    """Return True if the presenter rectangle lies completely outside the canvas."""
    return (px >= canvas_w) or (px + pw <= 0) or (py >= canvas_h) or (py + ph <= 0)


def check_image_has_alpha(path: Path) -> tuple[bool, str | None]:
    """Verify an image foreground plate carries an alpha channel via Pillow."""
    try:
        with Image.open(path) as im:
            bands = im.getbands()
            if "A" in bands or "a" in bands:
                return True, None
            if im.mode == "P" and "transparency" in im.info:
                return True, None
            return False, (
                f"Foreground plate '{path.name}' has no alpha channel (image mode {im.mode!r}); "
                "foreground plates must carry an alpha channel (e.g. RGBA PNG)."
            )
    except Exception as exc:
        return False, f"Cannot read foreground image '{path.name}': {exc}"


def _parse_composite_visual(
    raw_comp: Any,
    loc: str,
    base_dir: Path,
    canvas_w: int,
    canvas_h: int,
    issues: list[ValidationIssue],
) -> CompositeSpec | None:
    if not isinstance(raw_comp, dict):
        issues.append(
            ValidationIssue(
                "error",
                f"{loc}.visual.composite",
                "Composite visual requires a 'composite' object with 'background' and 'presenter'.",
            )
        )
        return None

    # Background (required; accepts string path or {"source": ..., "mode": ...})
    raw_bg = raw_comp.get("background")
    bg_source = ""
    bg_mode = raw_comp.get("background_mode", "loop")
    if isinstance(raw_bg, dict):
        bg_source = str(raw_bg.get("source") or "").strip()
        if "mode" in raw_bg and raw_bg["mode"] is not None:
            bg_mode = raw_bg["mode"]
    elif isinstance(raw_bg, str):
        bg_source = raw_bg.strip()

    if not bg_source:
        issues.append(
            ValidationIssue("error", f"{loc}.visual.composite.background", "Missing or empty composite 'background' source.")
        )
    else:
        bg_path = Path(bg_source)
        if not bg_path.is_absolute():
            bg_path = base_dir / bg_path
        if not bg_path.is_file():
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.visual.composite.background",
                    f"Composite background file not found: {bg_source} (resolved: {bg_path})",
                )
            )

    if not isinstance(bg_mode, str) or bg_mode not in VALID_COMPOSITE_BG_MODES:
        issues.append(
            ValidationIssue(
                "error",
                f"{loc}.visual.composite.background_mode",
                f"Invalid background_mode {bg_mode!r}; expected one of: {', '.join(VALID_COMPOSITE_BG_MODES)}.",
            )
        )
        bg_mode = "loop"

    # Presenter (required)
    raw_pres = raw_comp.get("presenter")
    pres_source = raw_pres.strip() if isinstance(raw_pres, str) else ""
    if not pres_source:
        issues.append(
            ValidationIssue(
                "error",
                f"{loc}.visual.composite.presenter",
                f"Missing or empty composite 'presenter' source. {SOLID_BACKDROP_NOTE}",
            )
        )
    else:
        pres_path = Path(pres_source)
        if not pres_path.is_absolute():
            pres_path = base_dir / pres_path
        if not pres_path.is_file():
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.visual.composite.presenter",
                    f"Composite presenter file not found: {pres_source} (resolved: {pres_path})",
                )
            )

    # Foreground (optional; if supplied, must exist and carry alpha channel)
    raw_fg = raw_comp.get("foreground")
    fg_source: str | None = None
    if raw_fg is not None:
        if not isinstance(raw_fg, str) or not raw_fg.strip():
            issues.append(
                ValidationIssue("error", f"{loc}.visual.composite.foreground", "'foreground' must be a non-empty path string or null.")
            )
        else:
            fg_source = raw_fg.strip()
            fg_path = Path(fg_source)
            if not fg_path.is_absolute():
                fg_path = base_dir / fg_path
            if not fg_path.is_file():
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.visual.composite.foreground",
                        f"Composite foreground file not found: {fg_source} (resolved: {fg_path})",
                    )
                )
            else:
                has_alpha, alpha_err = check_image_has_alpha(fg_path)
                if not has_alpha and alpha_err:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.foreground",
                            alpha_err,
                        )
                    )

    # Keying config
    raw_key = raw_comp.get("key")
    key_color = "0x00FF00"
    key_sim = 0.25
    key_blend = 0.08
    key_despill: bool | None = None

    if raw_key is not None:
        if not isinstance(raw_key, dict):
            issues.append(
                ValidationIssue("error", f"{loc}.visual.composite.key", f"'key' must be an object. {SOLID_BACKDROP_NOTE}")
            )
        else:
            if "color" in raw_key and raw_key["color"] is not None:
                norm_c, c_err = normalize_key_color(raw_key["color"])
                if c_err or norm_c is None:
                    issues.append(ValidationIssue("error", f"{loc}.visual.composite.key.color", c_err or "Invalid key color."))
                else:
                    key_color = norm_c
            if "similarity" in raw_key and raw_key["similarity"] is not None:
                sim = raw_key["similarity"]
                if not _is_number(sim) or not (0.0 < float(sim) <= 1.0):
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.key.similarity",
                            f"'key.similarity' must be in (0.0, 1.0] (got {sim!r}).",
                        )
                    )
                else:
                    key_sim = float(sim)
            if "blend" in raw_key and raw_key["blend"] is not None:
                bld = raw_key["blend"]
                if not _is_number(bld) or not (0.0 <= float(bld) <= 1.0):
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.key.blend",
                            f"'key.blend' must be in [0.0, 1.0] (got {bld!r}).",
                        )
                    )
                else:
                    key_blend = float(bld)
            if "despill" in raw_key and raw_key["despill"] is not None:
                if not isinstance(raw_key["despill"], bool):
                    issues.append(
                        ValidationIssue("error", f"{loc}.visual.composite.key.despill", "'key.despill' must be a boolean.")
                    )
                else:
                    key_despill = raw_key["despill"]

    # Default despill ON for green keys, OFF otherwise unless explicitly specified
    if key_despill is None:
        hex_p = key_color[2:]
        kr, kg, kb = int(hex_p[0:2], 16), int(hex_p[2:4], 16), int(hex_p[4:6], 16)
        key_despill = (kg > kr and kg > kb)

    key_spec = KeySpec(color=key_color, similarity=key_sim, blend=key_blend, despill=key_despill)

    # Placement config
    raw_place = raw_comp.get("placement")
    anchor = "center"
    px_opt: int | None = None
    py_opt: int | None = None
    scale = 1.0

    if raw_place is not None:
        if not isinstance(raw_place, dict):
            issues.append(ValidationIssue("error", f"{loc}.visual.composite.placement", "'placement' must be an object."))
        else:
            if "anchor" in raw_place and raw_place["anchor"] is not None:
                anc = raw_place["anchor"]
                if not isinstance(anc, str) or anc not in VALID_PLACEMENT_ANCHORS:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.placement.anchor",
                            f"Invalid placement anchor {anc!r}; expected one of: {', '.join(VALID_PLACEMENT_ANCHORS)}.",
                        )
                    )
                else:
                    anchor = anc
            if "scale" in raw_place and raw_place["scale"] is not None:
                sc = raw_place["scale"]
                if not _is_number(sc) or float(sc) <= 0.0 or float(sc) > 4.0:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.composite.placement.scale",
                            f"'placement.scale' must be in (0, 4.0] (got {sc!r}).",
                        )
                    )
                else:
                    scale = float(sc)
            if "x" in raw_place and raw_place["x"] is not None:
                if not _is_number(raw_place["x"]):
                    issues.append(ValidationIssue("error", f"{loc}.visual.composite.placement.x", "'placement.x' must be numeric."))
                else:
                    px_opt = int(round(float(raw_place["x"])))
            if "y" in raw_place and raw_place["y"] is not None:
                if not _is_number(raw_place["y"]):
                    issues.append(ValidationIssue("error", f"{loc}.visual.composite.placement.y", "'placement.y' must be numeric."))
                else:
                    py_opt = int(round(float(raw_place["y"])))

            if anchor == "custom" and (px_opt is None or py_opt is None):
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.visual.composite.placement",
                        "Placement anchor 'custom' requires numeric 'x' and 'y'.",
                    )
                )

    placement_spec = PlacementSpec(anchor=anchor, x=px_opt, y=py_opt, scale=scale)

    # Schema-level bounds check (catches clearly off-frame placements immediately)
    est_x, est_y, est_w, est_h = resolve_presenter_placement(
        placement_spec,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        presenter_w=canvas_w,
        presenter_h=canvas_h,
    )
    if is_box_off_frame(est_x, est_y, est_w, est_h, canvas_w, canvas_h):
        issues.append(
            ValidationIssue(
                "error",
                f"{loc}.visual.composite.placement",
                f"Placement ({anchor}, x={est_x}, y={est_y}, scale={scale}) places presenter completely off-frame "
                f"for canvas {canvas_w}x{canvas_h}.",
            )
        )

    return CompositeSpec(
        background=bg_source,
        presenter=pres_source,
        foreground=fg_source,
        background_mode=bg_mode,
        key=key_spec,
        placement=placement_spec,
    )


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _parse_visual_treatment(
    raw_vt: Any,
    loc: str,
    issues: list[ValidationIssue],
) -> VisualTreatmentSpec | None:
    if raw_vt is None:
        return None
    if not isinstance(raw_vt, dict):
        issues.append(ValidationIssue("error", f"{loc}.visual_treatment", "'visual_treatment' must be an object."))
        return None

    # crop
    crop_val: str | CropBox = "full"
    if "crop" in raw_vt and raw_vt["crop"] is not None:
        raw_crop = raw_vt["crop"]
        if isinstance(raw_crop, str):
            if raw_crop not in VALID_CROP_PRESETS:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.visual_treatment.crop",
                        f"Unknown crop preset {raw_crop!r}; valid presets are: {', '.join(VALID_CROP_PRESETS)} "
                        f"or a custom object {{\"x\", \"y\", \"w\", \"h\"}}.",
                    )
                )
            else:
                crop_val = raw_crop
        elif isinstance(raw_crop, dict):
            cx = raw_crop.get("x")
            cy = raw_crop.get("y")
            cw = raw_crop.get("w")
            ch = raw_crop.get("h")
            bad = False
            for k, v in (("x", cx), ("y", cy), ("w", cw), ("h", ch)):
                if not _is_number(v):
                    issues.append(
                        ValidationIssue("error", f"{loc}.visual_treatment.crop.{k}", f"Custom crop '{k}' must be numeric.")
                    )
                    bad = True
            if not bad:
                ix, iy, iw, ih = int(round(float(cx))), int(round(float(cy))), int(round(float(cw))), int(round(float(ch)))
                if ix < 0 or iy < 0:
                    issues.append(
                        ValidationIssue("error", f"{loc}.visual_treatment.crop", "Custom crop 'x' and 'y' must be >= 0.")
                    )
                if iw <= 0 or ih <= 0:
                    issues.append(
                        ValidationIssue("error", f"{loc}.visual_treatment.crop", "Custom crop 'w' and 'h' must be > 0.")
                    )
                if ix >= 0 and iy >= 0 and iw > 0 and ih > 0:
                    crop_val = CropBox(x=ix, y=iy, w=iw, h=ih)
        else:
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.visual_treatment.crop",
                    "'crop' must be a preset string or a {\"x\", \"y\", \"w\", \"h\"} object.",
                )
            )

    # zoom
    zoom_spec = ZoomSpec(mode="none", rate=0.0)
    zoom_specified = False
    if "zoom" in raw_vt and raw_vt["zoom"] is not None:
        zoom_specified = True
        raw_zoom = raw_vt["zoom"]
        if not isinstance(raw_zoom, dict):
            issues.append(ValidationIssue("error", f"{loc}.visual_treatment.zoom", "'zoom' must be an object."))
        else:
            z_mode = raw_zoom.get("mode", "none")
            if not isinstance(z_mode, str) or z_mode not in VALID_ZOOM_MODES:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.visual_treatment.zoom.mode",
                        f"Invalid zoom mode {z_mode!r}; valid modes are: {', '.join(VALID_ZOOM_MODES)}.",
                    )
                )
                z_mode = "none"
            if z_mode == "none":
                raw_rate = raw_zoom.get("rate", 0.0)
                if raw_rate is not None and (not _is_number(raw_rate) or float(raw_rate) < 0 or float(raw_rate) > MAX_ZOOM_RATE):
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual_treatment.zoom.rate",
                            f"'zoom.rate' must be between 0 and {MAX_ZOOM_RATE}.",
                        )
                    )
                zoom_spec = ZoomSpec(mode="none", rate=0.0)
            else:
                raw_rate = raw_zoom.get("rate", DEFAULT_ZOOM_RATE)
                if not _is_number(raw_rate) or float(raw_rate) <= MIN_ZOOM_RATE or float(raw_rate) > MAX_ZOOM_RATE:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual_treatment.zoom.rate",
                            f"'zoom.rate' must satisfy 0 < rate <= {MAX_ZOOM_RATE} (got {raw_rate!r}).",
                        )
                    )
                    zoom_spec = ZoomSpec(mode=z_mode, rate=DEFAULT_ZOOM_RATE)
                else:
                    zoom_spec = ZoomSpec(mode=z_mode, rate=float(raw_rate))

    # speed
    speed_val = 1.0
    if "speed" in raw_vt and raw_vt["speed"] is not None:
        raw_speed = raw_vt["speed"]
        if not _is_number(raw_speed) or float(raw_speed) < MIN_VISUAL_SPEED or float(raw_speed) > MAX_VISUAL_SPEED:
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.visual_treatment.speed",
                    f"'speed' must be a number between {MIN_VISUAL_SPEED} and {MAX_VISUAL_SPEED} (got {raw_speed!r}).",
                )
            )
        else:
            speed_val = float(raw_speed)

    # mirror
    mirror_val = False
    if "mirror" in raw_vt and raw_vt["mirror"] is not None:
        raw_mirror = raw_vt["mirror"]
        if not isinstance(raw_mirror, bool):
            issues.append(
                ValidationIssue("error", f"{loc}.visual_treatment.mirror", "'mirror' must be a boolean.")
            )
        else:
            mirror_val = raw_mirror

    return VisualTreatmentSpec(
        crop=crop_val,
        zoom=zoom_spec,
        zoom_specified=zoom_specified,
        speed=speed_val,
        mirror=mirror_val,
    )


def _parse_loop_guard(raw_lg: Any, issues: list[ValidationIssue]) -> LoopGuardSpec:
    if raw_lg is None:
        return LoopGuardSpec()
    if not isinstance(raw_lg, dict):
        issues.append(ValidationIssue("error", "project.loop_guard", "'loop_guard' must be a JSON object."))
        return LoopGuardSpec()

    enabled = raw_lg.get("enabled", True)
    if not isinstance(enabled, bool):
        issues.append(ValidationIssue("error", "project.loop_guard.enabled", "'enabled' must be a boolean."))
        enabled = True

    window_seconds = raw_lg.get("window_seconds", DEFAULT_LOOP_GUARD_WINDOW)
    if not _is_number(window_seconds) or float(window_seconds) <= 0:
        issues.append(
            ValidationIssue("error", "project.loop_guard.window_seconds", "'window_seconds' must be a positive number.")
        )
        window_seconds = DEFAULT_LOOP_GUARD_WINDOW
    else:
        window_seconds = float(window_seconds)

    max_unique = raw_lg.get("max_unique_motion_seconds", DEFAULT_LOOP_GUARD_MAX_UNIQUE)
    if not _is_number(max_unique) or float(max_unique) <= 0:
        issues.append(
            ValidationIssue(
                "error",
                "project.loop_guard.max_unique_motion_seconds",
                "'max_unique_motion_seconds' must be a positive number.",
            )
        )
        max_unique = DEFAULT_LOOP_GUARD_MAX_UNIQUE
    else:
        max_unique = float(max_unique)

    return LoopGuardSpec(
        enabled=enabled,
        window_seconds=window_seconds,
        max_unique_motion_seconds=max_unique,
    )


def load_project(
    project_path: Path,
    *,
    tts_cmd_override: str | None = None,
    gap_override: float | None = None,
    crossfade_override: bool | None = None,
) -> tuple[ProjectSpec | None, list[ValidationIssue]]:
    """Load and validate a project JSON file, collecting ALL schema/file issues."""
    issues: list[ValidationIssue] = []
    resolved_path = project_path.resolve()

    if not resolved_path.exists():
        issues.append(ValidationIssue("error", "project", f"Project file not found: {resolved_path}"))
        return None, issues

    try:
        raw = json.loads(resolved_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        issues.append(ValidationIssue("error", "project", f"Invalid JSON: {exc}"))
        return None, issues

    if not isinstance(raw, dict):
        issues.append(ValidationIssue("error", "project", "Top-level JSON value must be an object."))
        return None, issues

    # Never accept a hand-typed duration anywhere in the project.
    if "duration" in raw:
        issues.append(
            ValidationIssue(
                "warning",
                "project.duration",
                "Ignoring forbidden hand-typed 'duration' field; durations are always probed from media.",
            )
        )

    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        issues.append(ValidationIssue("error", "project.title", "Missing or empty 'title' string."))
        title = "untitled"

    lane = raw.get("lane", "")
    if not isinstance(lane, str):
        issues.append(ValidationIssue("error", "project.lane", "'lane' must be a string."))
        lane = ""

    size_cap_mb = raw.get("size_cap_mb", DEFAULT_SIZE_CAP_MB)
    if not _is_number(size_cap_mb) or float(size_cap_mb) <= 0:
        issues.append(ValidationIssue("error", "project.size_cap_mb", "'size_cap_mb' must be a positive number."))
        size_cap_mb = DEFAULT_SIZE_CAP_MB
    else:
        size_cap_mb = float(size_cap_mb)

    gap_seconds = gap_override if gap_override is not None else raw.get("gap_seconds", DEFAULT_GAP_SECONDS)
    if not _is_number(gap_seconds) or float(gap_seconds) < 0:
        issues.append(ValidationIssue("error", "project.gap_seconds", "'gap_seconds' must be a non-negative number."))
        gap_seconds = DEFAULT_GAP_SECONDS
    else:
        gap_seconds = float(gap_seconds)

    crossfade_raw = crossfade_override if crossfade_override is not None else raw.get("crossfade", False)
    if not isinstance(crossfade_raw, bool):
        issues.append(ValidationIssue("error", "project.crossfade", "'crossfade' must be a boolean."))
        crossfade = False
    else:
        crossfade = crossfade_raw

    crossfade_seconds = raw.get("crossfade_seconds", DEFAULT_CROSSFADE_SECONDS)
    if not _is_number(crossfade_seconds) or float(crossfade_seconds) <= 0:
        issues.append(
            ValidationIssue("error", "project.crossfade_seconds", "'crossfade_seconds' must be a positive number.")
        )
        crossfade_seconds = DEFAULT_CROSSFADE_SECONDS
    else:
        crossfade_seconds = float(crossfade_seconds)

    # Video style (v2.15.0): "realistic" (default) or "animation". Projects
    # written before the field existed load as "realistic" — zero behavior
    # change for every existing project.
    raw_style = raw.get("style", DEFAULT_VIDEO_STYLE)
    style = normalize_video_style_value(raw_style)
    if style is None:
        issues.append(
            ValidationIssue(
                "error",
                "project.style",
                f"Invalid 'style' {raw_style!r}; expected one of: {', '.join(VALID_VIDEO_STYLES)}.",
            )
        )
        style = DEFAULT_VIDEO_STYLE

    loop_guard = _parse_loop_guard(raw.get("loop_guard"), issues)

    tts_cmd = (
        tts_cmd_override
        or raw.get("tts_cmd")
        or os.environ.get("CUTFORGE_TTS_CMD")
        or DEFAULT_TTS_CMD
    )
    if not isinstance(tts_cmd, str) or not tts_cmd.strip():
        issues.append(ValidationIssue("error", "project.tts_cmd", "'tts_cmd' must be a non-empty string."))
        tts_cmd = DEFAULT_TTS_CMD

    width = raw.get("width", DEFAULT_WIDTH)
    height = raw.get("height", DEFAULT_HEIGHT)
    fps = raw.get("fps", DEFAULT_FPS)
    for field_name, val in (("width", width), ("height", height), ("fps", fps)):
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            issues.append(ValidationIssue("error", f"project.{field_name}", f"'{field_name}' must be a positive integer."))
    width = width if isinstance(width, int) and not isinstance(width, bool) and width > 0 else DEFAULT_WIDTH
    height = height if isinstance(height, int) and not isinstance(height, bool) and height > 0 else DEFAULT_HEIGHT
    fps = fps if isinstance(fps, int) and not isinstance(fps, bool) and fps > 0 else DEFAULT_FPS

    raw_segments = raw.get("segments")
    if not isinstance(raw_segments, list) or len(raw_segments) == 0:
        issues.append(ValidationIssue("error", "project.segments", "'segments' must be a non-empty array."))
        raw_segments = []

    base_dir = resolved_path.parent
    seen_ids: set[str] = set()
    parsed_segments: list[SegmentSpec] = []
    timings_cache: dict[Path, TimingsFile | None] = {}
    valid_timings_files: dict[Path, TimingsFile] = {}

    for idx, seg_raw in enumerate(raw_segments):
        loc = f"segments[{idx}]"
        if not isinstance(seg_raw, dict):
            issues.append(ValidationIssue("error", loc, "Segment must be a JSON object."))
            continue

        seg_id = seg_raw.get("id")
        if not isinstance(seg_id, str) or not seg_id.strip():
            issues.append(ValidationIssue("error", f"{loc}.id", "Segment 'id' must be a non-empty string."))
            seg_id = f"seg_{idx}"
        else:
            seg_id = seg_id.strip()
            if seg_id in seen_ids:
                issues.append(ValidationIssue("error", f"segment '{seg_id}'", f"Duplicate segment id '{seg_id}'."))
            seen_ids.add(seg_id)
            loc = f"segment '{seg_id}'"

        # Explicitly reject/ignore hand-typed duration on segments.
        if "duration" in seg_raw:
            issues.append(
                ValidationIssue(
                    "warning",
                    f"{loc}.duration",
                    "Ignoring forbidden hand-typed 'duration' field; segment duration is always probed from narration.",
                )
            )

        # Narration: exactly one of narration_text, narration_audio, or timings+phrases
        has_text = "narration_text" in seg_raw and seg_raw["narration_text"] is not None
        has_audio = "narration_audio" in seg_raw and seg_raw["narration_audio"] is not None
        has_timings = "timings" in seg_raw and seg_raw["timings"] is not None
        has_phrases = "phrases" in seg_raw and seg_raw["phrases"] is not None
        has_cutmap = has_timings or has_phrases

        narration_text: str | None = None
        narration_audio: str | None = None
        timings_str: str | None = None
        phrases_range: tuple[int, int] | None = None
        phrase_caption_text: str | None = None

        source_count = int(has_text) + int(has_audio) + int(has_cutmap)
        if source_count > 1:
            issues.append(
                ValidationIssue(
                    "error",
                    loc,
                    "Specify exactly one narration source: 'narration_text', 'narration_audio', or 'timings'+'phrases'.",
                )
            )
        elif source_count == 0:
            issues.append(
                ValidationIssue(
                    "error",
                    loc,
                    "Missing narration: specify 'narration_text', 'narration_audio', or 'timings'+'phrases'.",
                )
            )
        elif has_text:
            if not isinstance(seg_raw["narration_text"], str) or not seg_raw["narration_text"].strip():
                issues.append(ValidationIssue("error", f"{loc}.narration_text", "'narration_text' must be a non-empty string."))
            else:
                narration_text = seg_raw["narration_text"]
        elif has_audio:
            if not isinstance(seg_raw["narration_audio"], str) or not seg_raw["narration_audio"].strip():
                issues.append(ValidationIssue("error", f"{loc}.narration_audio", "'narration_audio' must be a non-empty path string."))
            else:
                narration_audio = seg_raw["narration_audio"]
                audio_path = Path(narration_audio)
                if not audio_path.is_absolute():
                    audio_path = base_dir / audio_path
                if not audio_path.exists():
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.narration_audio",
                            f"Narration audio file not found: {narration_audio} (resolved: {audio_path})",
                        )
                    )
        elif has_cutmap:
            if not has_timings or not has_phrases:
                issues.append(
                    ValidationIssue(
                        "error",
                        loc,
                        "Cut-map narration requires both 'timings' and 'phrases' ([first, last]).",
                    )
                )
            else:
                raw_t = seg_raw["timings"]
                if not isinstance(raw_t, str) or not raw_t.strip():
                    issues.append(ValidationIssue("error", f"{loc}.timings", "'timings' must be a non-empty path string."))
                else:
                    timings_str = raw_t.strip()
                    t_path = Path(timings_str)
                    if not t_path.is_absolute():
                        t_path = base_dir / t_path
                    t_resolved = t_path.resolve()
                    if t_resolved not in timings_cache:
                        tf, tf_issues = load_timings_file(t_resolved)
                        timings_cache[t_resolved] = tf
                        if tf is not None:
                            valid_timings_files[t_resolved] = tf
                        for lvl, t_loc, t_msg in tf_issues:
                            issues.append(ValidationIssue(lvl, t_loc, t_msg))
                    tf = timings_cache[t_resolved]

                    raw_p = seg_raw["phrases"]
                    if (
                        not isinstance(raw_p, list)
                        or len(raw_p) != 2
                        or not all(isinstance(v, int) and not isinstance(v, bool) for v in raw_p)
                    ):
                        issues.append(
                            ValidationIssue(
                                "error",
                                f"{loc}.phrases",
                                "'phrases' must be a two-integer array [first, last] (inclusive indices).",
                            )
                        )
                    else:
                        first_idx, last_idx = raw_p[0], raw_p[1]
                        if first_idx < 0 or last_idx < first_idx:
                            issues.append(
                                ValidationIssue(
                                    "error",
                                    f"{loc}.phrases",
                                    f"Invalid phrase range [{first_idx}, {last_idx}]; require 0 <= first <= last.",
                                )
                            )
                        elif tf is not None:
                            if last_idx >= len(tf.phrases):
                                issues.append(
                                    ValidationIssue(
                                        "error",
                                        f"{loc}.phrases",
                                        f"Phrase index range [{first_idx}, {last_idx}] out of range for "
                                        f"'{timings_str}' (has {len(tf.phrases)} phrase(s), valid indices 0..{len(tf.phrases) - 1}).",
                                    )
                                )
                            else:
                                phrases_range = (first_idx, last_idx)
                                phrase_caption_text = tf.joined_text(first_idx, last_idx)

        # caption_text validation (GitHub issue #2)
        caption_text: str | None = None
        warned_empty_caption = False
        if "caption_text" in seg_raw and seg_raw["caption_text"] is not None:
            raw_cap = seg_raw["caption_text"]
            if not isinstance(raw_cap, str):
                issues.append(ValidationIssue("error", f"{loc}.caption_text", "'caption_text' must be a string."))
            elif not raw_cap.strip():
                warned_empty_caption = True
                issues.append(
                    ValidationIssue(
                        "warning",
                        f"{loc}.caption_text",
                        "empty, segment will produce no caption cues.",
                    )
                )
            else:
                caption_text = raw_cap
                if has_text:
                    issues.append(
                        ValidationIssue(
                            "warning",
                            f"{loc}.caption_text",
                            "'caption_text' provided alongside 'narration_text'; 'narration_text' will be used for captioning.",
                        )
                    )

        # Warn when pre-recorded narration (or cut-map without phrase text) has no caption text
        if has_audio and caption_text is None and not warned_empty_caption:
            issues.append(
                ValidationIssue(
                    "warning",
                    loc,
                    "pre-recorded narration without caption_text — no caption cues will be generated for this segment.",
                )
            )
        elif has_cutmap and phrases_range is not None and caption_text is None and phrase_caption_text is None and not warned_empty_caption:
            issues.append(
                ValidationIssue(
                    "warning",
                    loc,
                    "pre-recorded narration without caption_text — no caption cues will be generated for this segment.",
                )
            )

        # Voice
        voice_spec: VoiceSpec | None = None
        raw_voice = seg_raw.get("voice")
        if raw_voice is not None:
            if not isinstance(raw_voice, dict):
                issues.append(ValidationIssue("error", f"{loc}.voice", "'voice' must be an object."))
            else:
                v_name = raw_voice.get("name", "")
                v_speed = raw_voice.get("speed", 100)
                if not isinstance(v_name, str) or not v_name.strip():
                    issues.append(ValidationIssue("error", f"{loc}.voice.name", "'voice.name' must be a non-empty string."))
                if not _is_number(v_speed) or float(v_speed) <= 0:
                    issues.append(ValidationIssue("error", f"{loc}.voice.speed", "'voice.speed' must be a positive number."))
                    v_speed = 100
                voice_spec = VoiceSpec(name=str(v_name), speed=int(round(float(v_speed))))
        elif has_text:
            voice_spec = VoiceSpec(name="default", speed=100)

        # Visual (standard media source OR v2.4 composite scene)
        raw_visual = seg_raw.get("visual")
        visual_source = ""
        visual_mode = "loop"
        visual_start = 0.0
        visual_kind = "standard"
        composite_spec: CompositeSpec | None = None
        if not isinstance(raw_visual, dict):
            issues.append(ValidationIssue("error", f"{loc}.visual", "Missing or invalid 'visual' object."))
        else:
            if "duration" in raw_visual:
                issues.append(
                    ValidationIssue(
                        "warning",
                        f"{loc}.visual.duration",
                        "Ignoring forbidden hand-typed 'duration' field on visual.",
                    )
                )
            raw_kind = raw_visual.get("kind", "standard")
            if raw_kind == "composite":
                visual_kind = "composite"
                visual_mode = "composite"
                composite_spec = _parse_composite_visual(
                    raw_visual.get("composite"),
                    loc,
                    base_dir,
                    width,
                    height,
                    issues,
                )
                visual_source = composite_spec.presenter if composite_spec else ""
            elif raw_kind != "standard":
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.visual.kind",
                        f"Invalid visual kind {raw_kind!r}; expected 'standard' or 'composite'.",
                    )
                )
            else:
                v_src = raw_visual.get("source")
                if not isinstance(v_src, str) or not v_src.strip():
                    issues.append(ValidationIssue("error", f"{loc}.visual.source", "Missing or empty 'visual.source'."))
                else:
                    visual_source = v_src
                    v_path = Path(visual_source)
                    if not v_path.is_absolute():
                        v_path = base_dir / v_path
                    if not v_path.exists():
                        issues.append(
                            ValidationIssue(
                                "error",
                                f"{loc}.visual.source",
                                f"Visual source file not found: {visual_source} (resolved: {v_path})",
                            )
                        )
                v_mode = raw_visual.get("mode")
                if not isinstance(v_mode, str) or v_mode not in VALID_VISUAL_MODES:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{loc}.visual.mode",
                            f"Invalid visual mode {v_mode!r}; expected one of: {', '.join(VALID_VISUAL_MODES)}.",
                        )
                    )
                else:
                    visual_mode = v_mode

                if "start" in raw_visual and raw_visual["start"] is not None:
                    v_start = raw_visual["start"]
                    if not _is_number(v_start) or float(v_start) < 0:
                        issues.append(
                            ValidationIssue("error", f"{loc}.visual.start", "'visual.start' must be a number >= 0.")
                        )
                    else:
                        visual_start = float(v_start)

        # Visual treatment
        visual_treatment = _parse_visual_treatment(seg_raw.get("visual_treatment"), loc, issues)

        # Speaking-shot properties (v2.7)
        speaking_val = False
        if "speaking" in seg_raw and seg_raw["speaking"] is not None:
            if not isinstance(seg_raw["speaking"], bool):
                issues.append(ValidationIssue("error", f"{loc}.speaking", "'speaking' must be a boolean."))
            else:
                speaking_val = seg_raw["speaking"]

        seg_presenter_id: str | None = None
        raw_pid = seg_raw.get("presenter_id") if seg_raw.get("presenter_id") is not None else seg_raw.get("character_id")
        if raw_pid is not None:
            if not isinstance(raw_pid, str) or not raw_pid.strip():
                issues.append(ValidationIssue("error", f"{loc}.presenter_id", "'presenter_id' must be a non-empty string."))
            else:
                seg_presenter_id = raw_pid.strip()

        seg_character: str | None = None
        raw_char = seg_raw.get("character") if seg_raw.get("character") is not None else seg_raw.get("character_name")
        if raw_char is not None:
            if not isinstance(raw_char, str) or not raw_char.strip():
                issues.append(ValidationIssue("error", f"{loc}.character", "'character' must be a non-empty string."))
            else:
                seg_character = raw_char.strip()

        speaking_mode = "auto"
        if "speaking_mode" in seg_raw and seg_raw["speaking_mode"] is not None:
            raw_sm = seg_raw["speaking_mode"]
            if not isinstance(raw_sm, str) or raw_sm not in VALID_SPEAKING_MODES:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.speaking_mode",
                        f"Invalid speaking_mode {raw_sm!r}; expected one of: {', '.join(VALID_SPEAKING_MODES)}.",
                    )
                )
            else:
                speaking_mode = raw_sm

        speaking_animate = True
        if "speaking_animate" in seg_raw and seg_raw["speaking_animate"] is not None:
            if not isinstance(seg_raw["speaking_animate"], bool):
                issues.append(
                    ValidationIssue("error", f"{loc}.speaking_animate", "'speaking_animate' must be a boolean.")
                )
            else:
                speaking_animate = seg_raw["speaking_animate"]

        speaking_painted_cavity: bool | None = None
        raw_pc = (
            seg_raw.get("speaking_painted_cavity")
            if "speaking_painted_cavity" in seg_raw
            else seg_raw.get("painted_cavity")
        )
        if raw_pc is not None:
            if not isinstance(raw_pc, bool):
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.speaking_painted_cavity",
                        "'speaking_painted_cavity' must be a boolean.",
                    )
                )
            else:
                speaking_painted_cavity = raw_pc

        speaking_lip_line_y: float | None = None
        raw_lly = seg_raw.get("speaking_lip_line_y")
        if raw_lly is not None:
            if not _is_number(raw_lly) or not (0.0 <= float(raw_lly) < 1.0):
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.speaking_lip_line_y",
                        "'speaking_lip_line_y' must be a number in [0.0, 1.0) (relative plate height).",
                    )
                )
            else:
                speaking_lip_line_y = float(raw_lly)

        # Theme
        theme = seg_raw.get("theme")
        if not isinstance(theme, str) or theme not in THEMES:
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.theme",
                    f"Unknown theme {theme!r}; valid themes are: {', '.join(THEMES.keys())}.",
                )
            )
            theme_val = str(theme) if theme is not None else ""
        else:
            theme_val = theme

        # Audio Treatment
        treatment_spec: TreatmentSpec | None = None
        raw_treatment = seg_raw.get("treatment")
        if raw_treatment is not None:
            if not isinstance(raw_treatment, dict):
                issues.append(ValidationIssue("error", f"{loc}.treatment", "'treatment' must be an object."))
            else:
                pitch = raw_treatment.get("pitch", 1.0)
                speed_pct = raw_treatment.get("speed_pct", 100.0)
                if not _is_number(pitch) or float(pitch) <= 0:
                    issues.append(ValidationIssue("error", f"{loc}.treatment.pitch", "'pitch' must be > 0."))
                    pitch = 1.0
                if not _is_number(speed_pct) or float(speed_pct) <= 0:
                    issues.append(ValidationIssue("error", f"{loc}.treatment.speed_pct", "'speed_pct' must be > 0."))
                    speed_pct = 100.0
                treatment_spec = TreatmentSpec(pitch=float(pitch), speed_pct=float(speed_pct))

        # Cards
        parsed_cards: list[CardSpec] = []
        raw_cards = seg_raw.get("cards", [])
        if raw_cards is None:
            raw_cards = []
        if not isinstance(raw_cards, list):
            issues.append(ValidationIssue("error", f"{loc}.cards", "'cards' must be an array."))
            raw_cards = []

        for c_idx, c_raw in enumerate(raw_cards):
            c_loc = f"{loc}.cards[{c_idx}]"
            if not isinstance(c_raw, dict):
                issues.append(ValidationIssue("error", c_loc, "Card must be an object."))
                continue
            start = c_raw.get("start")
            end = c_raw.get("end")
            lines = c_raw.get("lines")
            if not _is_number(start) or float(start) < 0:
                issues.append(ValidationIssue("error", f"{c_loc}.start", "'start' must be a number >= 0."))
                start = 0.0
            if not _is_number(end) or float(end) <= float(start):
                issues.append(ValidationIssue("error", f"{c_loc}.end", "'end' must be a number greater than 'start'."))
                end = float(start) + 1.0
            if (
                not isinstance(lines, list)
                or len(lines) == 0
                or not all(isinstance(ln, str) and ln.strip() for ln in lines)
            ):
                issues.append(ValidationIssue("error", f"{c_loc}.lines", "'lines' must be a non-empty array of non-empty strings."))
                lines = ["(invalid)"]

            # Position override: supports pos: [x, y] or x/y keys
            cx, cy = DEFAULT_CARD_POS
            if "pos" in c_raw and c_raw["pos"] is not None:
                pos = c_raw["pos"]
                if (
                    isinstance(pos, list)
                    and len(pos) == 2
                    and _is_number(pos[0])
                    and _is_number(pos[1])
                ):
                    cx, cy = int(pos[0]), int(pos[1])
                else:
                    issues.append(ValidationIssue("error", f"{c_loc}.pos", "'pos' must be [x, y] numeric pair."))
            if "x" in c_raw and c_raw["x"] is not None:
                if _is_number(c_raw["x"]):
                    cx = int(c_raw["x"])
                else:
                    issues.append(ValidationIssue("error", f"{c_loc}.x", "'x' must be numeric."))
            if "y" in c_raw and c_raw["y"] is not None:
                if _is_number(c_raw["y"]):
                    cy = int(c_raw["y"])
                else:
                    issues.append(ValidationIssue("error", f"{c_loc}.y", "'y' must be numeric."))

            parsed_cards.append(
                CardSpec(
                    start=float(start),
                    end=float(end),
                    lines=tuple(lines),
                    x=cx,
                    y=cy,
                )
            )

        # Warn on overlapping card windows within the same segment
        sorted_cards = sorted(enumerate(parsed_cards), key=lambda pair: (pair[1].start, pair[1].end))
        for prev_pair, curr_pair in zip(sorted_cards, sorted_cards[1:]):
            p_idx, prev_c = prev_pair
            c_idx, curr_c = curr_pair
            if curr_c.start < prev_c.end:
                issues.append(
                    ValidationIssue(
                        "warning",
                        f"{loc}.cards",
                        f"Card[{p_idx}] ({prev_c.start:.2f}-{prev_c.end:.2f}s) overlaps "
                        f"Card[{c_idx}] ({curr_c.start:.2f}-{curr_c.end:.2f}s).",
                    )
                )

        # Optional per-segment music bed & movie metadata (v2.8)
        music_bed_spec: MusicBedSpec | None = None
        raw_mb = seg_raw.get("music_bed")
        if raw_mb is not None:
            if not isinstance(raw_mb, dict):
                issues.append(ValidationIssue("error", f"{loc}.music_bed", "'music_bed' must be an object."))
            else:
                mb_src = raw_mb.get("source")
                mb_gain = raw_mb.get("gain_db", -22.0)
                if not isinstance(mb_src, str) or not mb_src.strip():
                    issues.append(ValidationIssue("error", f"{loc}.music_bed.source", "'music_bed.source' must be a non-empty string."))
                else:
                    mb_path = Path(mb_src.strip())
                    if not mb_path.is_absolute():
                        mb_path = base_dir / mb_path
                    if not mb_path.is_file():
                        issues.append(
                            ValidationIssue(
                                "error",
                                f"{loc}.music_bed.source",
                                f"Music bed file not found: {mb_src} (resolved: {mb_path})",
                            )
                        )
                    if not _is_number(mb_gain) or float(mb_gain) > 0.0 or float(mb_gain) < -60.0:
                        issues.append(
                            ValidationIssue("error", f"{loc}.music_bed.gain_db", "'music_bed.gain_db' must be in [-60.0, 0.0].")
                        )
                        mb_gain = -22.0
                    music_bed_spec = MusicBedSpec(source=mb_src.strip(), gain_db=float(mb_gain))

        still_fallback_val = bool(seg_raw.get("still_fallback", False))
        scene_id_val = str(seg_raw["scene_id"]).strip() if isinstance(seg_raw.get("scene_id"), str) and seg_raw["scene_id"].strip() else None
        shot_kind_val = str(seg_raw["shot_kind"]).strip() if isinstance(seg_raw.get("shot_kind"), str) and seg_raw["shot_kind"].strip() else None

        # Non-destructive Live Edit fields (v2.14): trim_in, trim_out, speed, volume
        trim_in_val: float | None = None
        if "trim_in" in seg_raw and seg_raw["trim_in"] is not None:
            raw_ti = seg_raw["trim_in"]
            if not _is_number(raw_ti) or float(raw_ti) < 0.0:
                issues.append(ValidationIssue("error", f"{loc}.trim_in", "'trim_in' must be a number >= 0."))
            else:
                trim_in_val = round(float(raw_ti), 4)

        trim_out_val: float | None = None
        if "trim_out" in seg_raw and seg_raw["trim_out"] is not None:
            raw_to = seg_raw["trim_out"]
            if not _is_number(raw_to) or float(raw_to) <= 0.0:
                issues.append(ValidationIssue("error", f"{loc}.trim_out", "'trim_out' must be a number > 0."))
            else:
                trim_out_val = round(float(raw_to), 4)
        if trim_in_val is not None and trim_out_val is not None and trim_out_val <= trim_in_val:
            issues.append(
                ValidationIssue(
                    "error",
                    f"{loc}.trim_out",
                    f"'trim_out' ({trim_out_val}s) must be greater than 'trim_in' ({trim_in_val}s).",
                )
            )

        seg_speed_val = 1.0
        if "speed" in seg_raw and seg_raw["speed"] is not None:
            raw_spd = seg_raw["speed"]
            if not _is_number(raw_spd) or not (MIN_LIVE_EDIT_SPEED <= float(raw_spd) <= MAX_LIVE_EDIT_SPEED):
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.speed",
                        f"'speed' must be between {MIN_LIVE_EDIT_SPEED} and {MAX_LIVE_EDIT_SPEED} (50%–200%).",
                    )
                )
            else:
                seg_speed_val = round(float(raw_spd), 4)

        seg_volume_val = 1.0
        if "volume" in seg_raw and seg_raw["volume"] is not None:
            raw_vol = seg_raw["volume"]
            if not _is_number(raw_vol) or not (MIN_LIVE_EDIT_VOLUME <= float(raw_vol) <= MAX_LIVE_EDIT_VOLUME):
                issues.append(
                    ValidationIssue(
                        "error",
                        f"{loc}.volume",
                        f"'volume' must be between {MIN_LIVE_EDIT_VOLUME} and {MAX_LIVE_EDIT_VOLUME} (0%–150%).",
                    )
                )
            else:
                seg_volume_val = round(float(raw_vol), 4)

        parsed_segments.append(
            SegmentSpec(
                id=seg_id,
                visual=VisualSpec(
                    source=visual_source,
                    mode=visual_mode,
                    start=visual_start,
                    kind=visual_kind,
                    composite=composite_spec,
                ),
                theme=theme_val,
                narration_text=narration_text,
                narration_audio=narration_audio,
                timings=timings_str,
                phrases=phrases_range,
                caption_text=caption_text,
                phrase_caption_text=phrase_caption_text,
                voice=voice_spec,
                treatment=treatment_spec,
                visual_treatment=visual_treatment,
                cards=tuple(parsed_cards),
                speaking=speaking_val,
                presenter_id=seg_presenter_id,
                character=seg_character,
                speaking_mode=speaking_mode,
                speaking_animate=speaking_animate,
                speaking_painted_cavity=speaking_painted_cavity,
                speaking_lip_line_y=speaking_lip_line_y,
                music_bed=music_bed_spec,
                still_fallback=still_fallback_val,
                scene_id=scene_id_val,
                shot_kind=shot_kind_val,
                trim_in=trim_in_val,
                trim_out=trim_out_val,
                speed=seg_speed_val,
                volume=seg_volume_val,
            )
        )

    proj_presenter_id: str | None = None
    if isinstance(raw.get("presenter_id"), str) and raw["presenter_id"].strip():
        proj_presenter_id = raw["presenter_id"].strip()

    proj_character: str | None = None
    raw_pchar = raw.get("character") if raw.get("character") is not None else raw.get("character_name")
    if isinstance(raw_pchar, str) and raw_pchar.strip():
        proj_character = raw_pchar.strip()

    proj_movie_meta = raw.get("movie") if isinstance(raw.get("movie"), dict) else None
    proj_gen_meta = raw.get("generation") if isinstance(raw.get("generation"), dict) else None

    spec = ProjectSpec(
        project_path=resolved_path,
        title=title,
        lane=lane,
        size_cap_mb=size_cap_mb,
        gap_seconds=gap_seconds,
        crossfade=crossfade,
        crossfade_seconds=crossfade_seconds,
        tts_cmd=tts_cmd,
        width=width,
        height=height,
        fps=fps,
        segments=tuple(parsed_segments),
        loop_guard=loop_guard,
        presenter_id=proj_presenter_id,
        character=proj_character,
        movie_meta=proj_movie_meta,
        generation_meta=proj_gen_meta,
        style=style,
        timings_files=valid_timings_files,
        raw_data=raw,
    )
    return spec, issues
