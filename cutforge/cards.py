"""PIL label-card renderer with theme palettes and strict font resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from .schema import CardSpec, THEMES


class FontNotFoundError(RuntimeError):
    """Raised loudly when no usable Liberation Sans / fallback font is found."""


DEFAULT_BOLD_FONT_PATHS: tuple[str, ...] = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/LiberationSans-Bold.ttf",
    "/Library/Fonts/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/LiberationSans-Bold.ttf",
    # Metric-compatible sans-serif fallbacks when Liberation Sans is not installed
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

DEFAULT_REGULAR_FONT_PATHS: tuple[str, ...] = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/LiberationSans-Regular.ttf",
    "/Library/Fonts/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/LiberationSans-Regular.ttf",
    # Metric-compatible sans-serif fallbacks when Liberation Sans is not installed
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


@dataclass(frozen=True)
class ResolvedFonts:
    bold_path: Path
    regular_path: Path


def _find_font(candidates: Sequence[str], label: str) -> Path:
    searched: list[str] = []
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        searched.append(str(p))
        if p.is_file():
            return p
    searched_text = "\n  - ".join(searched) if searched else "(empty search list)"
    raise FontNotFoundError(
        f"Could not find required {label} font (Liberation Sans). Searched:\n  - {searched_text}\n"
        f"Install fonts-liberation or set CUTFORGE_FONT_DIR / CUTFORGE_FONT_BOLD / CUTFORGE_FONT_REGULAR."
    )


def resolve_fonts(
    *,
    bold_candidates: Sequence[str] | None = None,
    regular_candidates: Sequence[str] | None = None,
) -> ResolvedFonts:
    """Resolve Bold and Regular TrueType font paths; fail loudly if none exist."""
    if bold_candidates is None:
        env_bold = os.environ.get("CUTFORGE_FONT_BOLD", "")
        env_dir = os.environ.get("CUTFORGE_FONT_DIR", "")
        extra_bold: list[str] = []
        if env_bold:
            extra_bold.append(env_bold)
        if env_dir:
            extra_bold.append(str(Path(env_dir) / "LiberationSans-Bold.ttf"))
        bold_candidates = (*extra_bold, *DEFAULT_BOLD_FONT_PATHS)

    if regular_candidates is None:
        env_reg = os.environ.get("CUTFORGE_FONT_REGULAR", "")
        env_dir = os.environ.get("CUTFORGE_FONT_DIR", "")
        extra_reg: list[str] = []
        if env_reg:
            extra_reg.append(env_reg)
        if env_dir:
            extra_reg.append(str(Path(env_dir) / "LiberationSans-Regular.ttf"))
        regular_candidates = (*extra_reg, *DEFAULT_REGULAR_FONT_PATHS)

    bold_path = _find_font(bold_candidates, "Bold")
    regular_path = _find_font(regular_candidates, "Regular")
    return ResolvedFonts(bold_path=bold_path, regular_path=regular_path)


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def light_tint(rgb: tuple[int, int, int], white_mix: float = 0.62) -> tuple[int, int, int, int]:
    """Blend accent color toward white for high-contrast secondary card lines."""
    r = int(round(rgb[0] * (1.0 - white_mix) + 255 * white_mix))
    g = int(round(rgb[1] * (1.0 - white_mix) + 255 * white_mix))
    b = int(round(rgb[2] * (1.0 - white_mix) + 255 * white_mix))
    return (r, g, b, 255)


def _measure_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return (max(0, bbox[2] - bbox[0]), max(0, bbox[3] - bbox[1]))


def _wrap_line(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_text_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    wrapped: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        w, _ = _measure_text(draw, candidate, font)
        if w <= max_text_width:
            current = candidate
        else:
            wrapped.append(current)
            current = word
    wrapped.append(current)
    return wrapped


def render_card_png(
    card: CardSpec,
    theme: str,
    out_path: Path,
    *,
    canvas_width: int = 1280,
    canvas_height: int = 720,
    fonts: ResolvedFonts | None = None,
) -> Path:
    """Render a themed label card as a transparent RGBA PNG.

    Style:
      - Semi-transparent dark panel fill (alpha 168)
      - 3px accent left bar + 2px accent border, rounded corners
      - Padding: 18px horizontal, 14px vertical
      - Line 1: Bold white; remaining lines: Regular light tint of accent
      - Width fits longest line up to 1100px at 1280x720
    """
    if theme not in THEMES:
        raise ValueError(f"Unknown theme: {theme!r}")

    resolved = fonts or resolve_fonts()
    scale = canvas_width / 1280.0
    title_size = max(14, int(round(26 * scale)))
    body_size = max(12, int(round(20 * scale)))
    pad_x = max(10, int(round(18 * scale)))
    pad_y = max(8, int(round(14 * scale)))
    border_w = max(1, int(round(2 * scale)))
    left_bar_w = max(2, int(round(3 * scale)))
    corner_r = max(6, int(round(10 * scale)))
    line_gap = max(4, int(round(6 * scale)))
    max_card_width = max(200, int(round(1100 * scale)))

    bold_font = ImageFont.truetype(str(resolved.bold_path), size=title_size)
    reg_font = ImageFont.truetype(str(resolved.regular_path), size=body_size)

    accent_rgb = hex_to_rgb(THEMES[theme])
    accent_rgba = (*accent_rgb, 255)
    fill_rgba = (14, 18, 24, 168)
    title_rgba = (255, 255, 255, 255)
    body_rgba = light_tint(accent_rgb, white_mix=0.62)

    # Compute text layout and wrap lines if wider than max_card_width.
    left_inset = border_w + left_bar_w + pad_x
    right_inset = border_w + pad_x
    max_text_width = max(100, max_card_width - left_inset - right_inset)

    scratch = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    scratch_draw = ImageDraw.Draw(scratch)

    rendered_lines: list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int, int], int]] = []
    max_measured_w = 0
    for idx, raw_line in enumerate(card.lines):
        font = bold_font if idx == 0 else reg_font
        color = title_rgba if idx == 0 else body_rgba
        ascent, descent = font.getmetrics()
        line_h = ascent + descent
        for part in _wrap_line(scratch_draw, raw_line, font, max_text_width):
            w, _ = _measure_text(scratch_draw, part, font)
            max_measured_w = max(max_measured_w, w)
            rendered_lines.append((part, font, color, line_h))

    card_w = min(max_card_width, left_inset + max_measured_w + right_inset)
    total_text_h = sum(item[3] for item in rendered_lines) + line_gap * max(0, len(rendered_lines) - 1)
    card_h = (border_w + pad_y) * 2 + total_text_h

    # Ensure even dimensions aren't strictly required for PNG overlay, just >= 4px
    card_w = max(card_w, 40)
    card_h = max(card_h, 30)

    img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))

    # Build rounded-rectangle mask so the 3px accent left bar clips cleanly to corners.
    mask = Image.new("L", (card_w, card_h), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=corner_r, fill=255)

    # Panel fill + 3px accent left bar (immediately inside the 2px border)
    panel_layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    panel_draw = ImageDraw.Draw(panel_layer)
    panel_draw.rectangle([0, 0, card_w - 1, card_h - 1], fill=fill_rgba)
    panel_draw.rectangle([border_w, 0, border_w + left_bar_w - 1, card_h - 1], fill=accent_rgba)
    img.paste(panel_layer, (0, 0), mask)

    # 2px accent border around the rounded rectangle
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, card_w - 1, card_h - 1],
        radius=corner_r,
        outline=accent_rgba,
        width=border_w,
    )

    # Draw text lines
    cursor_y = border_w + pad_y
    for text, font, color, line_h in rendered_lines:
        draw.text((left_inset, cursor_y), text, font=font, fill=color)
        cursor_y += line_h + line_gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{out_path}.tmp.png")
    img.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)
    return out_path


def render_full_card_still(
    lines: Sequence[str],
    theme: str,
    out_path: Path,
    *,
    subtitle: str | None = None,
    badge: str | None = None,
    canvas_width: int = 1280,
    canvas_height: int = 720,
    fonts: ResolvedFonts | None = None,
) -> Path:
    """Render a full-frame title_card or headline_card still PNG using the PIL card renderer."""
    if theme not in THEMES:
        raise ValueError(f"Unknown theme: {theme!r}")

    resolved = fonts or resolve_fonts()
    accent_rgb = hex_to_rgb(THEMES[theme])

    # Dark themed studio backdrop with subtle accent top/bottom bars
    canvas = Image.new("RGBA", (canvas_width, canvas_height), (12, 16, 24, 255))
    draw = ImageDraw.Draw(canvas)
    bar_h = max(4, int(round(canvas_height * 0.008)))
    draw.rectangle([0, 0, canvas_width - 1, bar_h - 1], fill=(*accent_rgb, 255))
    draw.rectangle([0, canvas_height - bar_h, canvas_width - 1, canvas_height - 1], fill=(*accent_rgb, 180))

    # Build centered hero card using render_card_png
    card_lines: list[str] = []
    if badge and badge.strip():
        card_lines.append(badge.strip())
    card_lines.extend(ln.strip() for ln in lines if ln and ln.strip())
    if subtitle and subtitle.strip():
        card_lines.append(subtitle.strip())
    if not card_lines:
        card_lines = ["CUTFORGE"]

    tmp_card = Path(f"{out_path}.card.tmp.png")
    try:
        render_card_png(
            CardSpec(start=0.0, end=1.0, lines=tuple(card_lines)),
            theme,
            tmp_card,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            fonts=resolved,
        )
        with Image.open(tmp_card) as card_img:
            card_rgba = card_img.convert("RGBA")
            px = max(0, (canvas_width - card_rgba.width) // 2)
            py = max(0, (canvas_height - card_rgba.height) // 2)
            canvas.alpha_composite(card_rgba, dest=(px, py))
    finally:
        tmp_card.unlink(missing_ok=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(f"{out_path}.tmp.png")
    canvas.convert("RGB").save(tmp_out, format="PNG")
    os.replace(tmp_out, out_path)
    return out_path


def render_slide_card_still(
    title: str,
    bullets: Sequence[str],
    theme: str,
    out_path: Path,
    *,
    chapter_label: str | None = None,
    canvas_width: int = 1280,
    canvas_height: int = 720,
    fonts: ResolvedFonts | None = None,
) -> Path:
    """Render a full-frame structured presentation slide still PNG for long-form prompt videos."""
    if theme not in THEMES:
        raise ValueError(f"Unknown theme: {theme!r}")

    resolved = fonts or resolve_fonts()
    accent_rgb = hex_to_rgb(THEMES[theme])
    tint_rgba = light_tint(accent_rgb, white_mix=0.72)

    canvas = Image.new("RGBA", (canvas_width, canvas_height), (11, 16, 25, 255))
    draw = ImageDraw.Draw(canvas)

    # Subtle architectural grid accents + left studio rail
    grid_rgba = (*accent_rgb, 18)
    step = max(64, canvas_width // 16)
    for gx in range(step, canvas_width, step):
        draw.line([(gx, 0), (gx, canvas_height)], fill=grid_rgba, width=1)
    for gy in range(step, canvas_height, step):
        draw.line([(0, gy), (canvas_width, gy)], fill=grid_rgba, width=1)

    rail_w = max(8, int(round(canvas_width * 0.01)))
    draw.rectangle([0, 0, rail_w - 1, canvas_height - 1], fill=(*accent_rgb, 255))

    pad_x = max(56, int(round(canvas_width * 0.075)))
    pad_y = max(48, int(round(canvas_height * 0.09)))
    content_w = canvas_width - pad_x * 2

    scale = max(0.75, min(canvas_width, canvas_height) / 720.0)
    kicker_font = ImageFont.truetype(str(resolved.bold_path), max(16, int(round(20 * scale))))
    title_font = ImageFont.truetype(str(resolved.bold_path), max(28, int(round(44 * scale))))
    bullet_font = ImageFont.truetype(str(resolved.regular_path), max(20, int(round(28 * scale))))

    cursor_y = pad_y
    if chapter_label and chapter_label.strip():
        draw.text((pad_x, cursor_y), chapter_label.strip().upper(), font=kicker_font, fill=(*accent_rgb, 255))
        _, kh = _measure_text(draw, chapter_label.strip().upper(), kicker_font)
        cursor_y += kh + int(round(16 * scale))

    # Headline
    for line in _wrap_line(draw, title.strip() or "CUTFORGE STUDIO", title_font, content_w)[:3]:
        draw.text((pad_x, cursor_y), line, font=title_font, fill=(246, 250, 255, 255))
        _, lh = _measure_text(draw, line, title_font)
        cursor_y += lh + int(round(8 * scale))

    # Divider accent bar
    cursor_y += int(round(12 * scale))
    div_w = min(content_w, int(round(canvas_width * 0.28)))
    draw.rectangle([pad_x, cursor_y, pad_x + div_w, cursor_y + max(3, int(round(4 * scale)))], fill=(*accent_rgb, 230))
    cursor_y += int(round(30 * scale))

    # Structured bullet panel
    clean_bullets = [b.strip() for b in bullets if b and b.strip()][:5]
    if clean_bullets:
        panel_x0 = pad_x - 16
        panel_y0 = cursor_y - 14
        panel_x1 = canvas_width - pad_x + 16
        panel_y1 = min(canvas_height - pad_y, panel_y0 + int(round((len(clean_bullets) * 86 + 32) * scale)))
        draw.rounded_rectangle(
            [panel_x0, panel_y0, panel_x1, panel_y1],
            radius=14,
            fill=(18, 25, 38, 225),
            outline=(*accent_rgb, 95),
            width=2,
        )
        bullet_indent = int(round(32 * scale))
        for b_text in clean_bullets:
            if cursor_y > canvas_height - pad_y - 36:
                break
            wrapped = _wrap_line(draw, b_text, bullet_font, content_w - bullet_indent - 12)[:2]
            dot_r = max(5, int(round(6 * scale)))
            draw.ellipse(
                [pad_x + 2, cursor_y + int(round(10 * scale)), pad_x + 2 + dot_r * 2, cursor_y + int(round(10 * scale)) + dot_r * 2],
                fill=(*accent_rgb, 255),
            )
            for wl in wrapped:
                draw.text((pad_x + bullet_indent, cursor_y), wl, font=bullet_font, fill=tint_rgba)
                _, bh = _measure_text(draw, wl, bullet_font)
                cursor_y += bh + int(round(6 * scale))
            cursor_y += int(round(14 * scale))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(f"{out_path}.tmp.png")
    canvas.convert("RGB").save(tmp_out, format="PNG")
    os.replace(tmp_out, out_path)
    return out_path


def render_callout_card_still(
    headline: str,
    detail: str | None,
    theme: str,
    out_path: Path,
    *,
    kicker: str = "KEY TAKEAWAY",
    canvas_width: int = 1280,
    canvas_height: int = 720,
    fonts: ResolvedFonts | None = None,
) -> Path:
    """Render a high-impact focal callout card still PNG for long-form chapter transitions."""
    if theme not in THEMES:
        raise ValueError(f"Unknown theme: {theme!r}")

    resolved = fonts or resolve_fonts()
    accent_rgb = hex_to_rgb(THEMES[theme])
    tint_rgba = light_tint(accent_rgb, white_mix=0.70)

    canvas = Image.new("RGBA", (canvas_width, canvas_height), (10, 14, 22, 255))
    draw = ImageDraw.Draw(canvas)

    margin_x = max(72, int(round(canvas_width * 0.10)))
    margin_y = max(72, int(round(canvas_height * 0.16)))
    draw.rounded_rectangle(
        [margin_x, margin_y, canvas_width - margin_x, canvas_height - margin_y],
        radius=18,
        fill=(18, 24, 36, 245),
        outline=(*accent_rgb, 235),
        width=3,
    )
    draw.rectangle(
        [margin_x + 3, margin_y + 24, margin_x + 11, canvas_height - margin_y - 24],
        fill=(*accent_rgb, 255),
    )

    scale = max(0.75, min(canvas_width, canvas_height) / 720.0)
    kicker_font = ImageFont.truetype(str(resolved.bold_path), max(16, int(round(20 * scale))))
    head_font = ImageFont.truetype(str(resolved.bold_path), max(28, int(round(42 * scale))))
    sub_font = ImageFont.truetype(str(resolved.regular_path), max(20, int(round(26 * scale))))

    inner_x = margin_x + int(round(42 * scale))
    inner_w = (canvas_width - margin_x - int(round(36 * scale))) - inner_x
    cy = margin_y + int(round(44 * scale))

    draw.text((inner_x, cy), kicker.upper(), font=kicker_font, fill=(*accent_rgb, 255))
    _, kh = _measure_text(draw, kicker.upper(), kicker_font)
    cy += kh + int(round(20 * scale))

    for wl in _wrap_line(draw, headline.strip() or "CUTFORGE", head_font, inner_w)[:3]:
        draw.text((inner_x, cy), wl, font=head_font, fill=(248, 251, 255, 255))
        _, lh = _measure_text(draw, wl, head_font)
        cy += lh + int(round(10 * scale))

    if detail and detail.strip():
        cy += int(round(14 * scale))
        for wl in _wrap_line(draw, detail.strip(), sub_font, inner_w)[:3]:
            draw.text((inner_x, cy), wl, font=sub_font, fill=tint_rgba)
            _, sh = _measure_text(draw, wl, sub_font)
            cy += sh + int(round(8 * scale))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(f"{out_path}.tmp.png")
    canvas.convert("RGB").save(tmp_out, format="PNG")
    os.replace(tmp_out, out_path)
    return out_path


