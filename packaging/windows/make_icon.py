"""Generate CutForge Video Studio's distinct multi-size Windows icon (16-256px)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_ICO = Path(__file__).resolve().parent / "cutforge.ico"
OUT_PNG = Path(__file__).resolve().parent / "cutforge_256.png"

SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/LiberationSans-Bold.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def render_master_icon(size: int = 512) -> Image.Image:
    """Render a crisp 512x512 CutForge 'CF' brand badge on deep obsidian-navy + teal + coral."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(round(size * 0.05))
    radius = int(round(size * 0.19))

    # Outer precision teal border + deep charcoal-navy studio body
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=radius,
        fill=(14, 22, 33, 255),
        outline=(55, 224, 200, 255),
        width=max(4, size // 26),
    )

    # Top cut/clapper accent stripe (distinctive studio bar in coral-red + amber)
    bar_y0 = pad + int(round(size * 0.10))
    bar_y1 = bar_y0 + int(round(size * 0.075))
    bar_x0 = pad + int(round(size * 0.11))
    bar_x1 = size - pad - int(round(size * 0.11))
    split_x = bar_x0 + int(round((bar_x1 - bar_x0) * 0.68))

    draw.rounded_rectangle([bar_x0, bar_y0, split_x - 6, bar_y1], radius=8, fill=(255, 90, 78, 255))
    draw.rounded_rectangle([split_x + 6, bar_y0, bar_x1, bar_y1], radius=8, fill=(255, 176, 32, 255))

    # Crisp centered 'CF' monogram
    font = _load_bold_font(int(round(size * 0.44)))
    text = "CF"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (size - tw) // 2 - bbox[0]
    ty = bar_y1 + ((size - pad - bar_y1 - th) // 2) - bbox[1] - int(round(size * 0.02))

    # Subtle shadow + bright crisp foreground
    draw.text((tx + 4, ty + 6), text, font=font, fill=(6, 10, 16, 180))
    draw.text((tx, ty), text, font=font, fill=(242, 248, 252, 255))

    # Small glowing record/active dot in bottom-right inside frame
    dot_r = int(round(size * 0.042))
    dot_cx = bar_x1 - dot_r
    dot_cy = size - pad - int(round(size * 0.11))
    draw.ellipse(
        [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
        fill=(55, 224, 200, 255),
    )

    return img


def main() -> None:
    master = render_master_icon(512)
    master.resize((256, 256), Image.Resampling.LANCZOS).save(OUT_PNG, format="PNG")
    master.save(OUT_ICO, format="ICO", sizes=SIZES)
    print(f"Generated {OUT_ICO} ({OUT_ICO.stat().st_size:,} bytes) with sizes {SIZES}")


if __name__ == "__main__":
    main()
