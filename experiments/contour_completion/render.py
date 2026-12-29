import argparse
from io import BytesIO
from pathlib import Path

import resvg_py
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps


def make_comparison(original: Image.Image, composite: Image.Image, strokes: Image.Image) -> Image.Image:
    neutral = Image.new("RGBA", original.size, "#c3c0bb")
    panels = (
        ("Original", original),
        ("Contour completion", composite),
        ("Strokes alone", Image.alpha_composite(neutral, strokes).convert("RGB")),
    )
    panel_width = 360
    panel_height = round(panel_width * original.height / original.width)
    margin = 12
    top = 40
    sheet = Image.new(
        "RGB", (panel_width * len(panels) + margin * 4, panel_height + top + margin), "#eeeae3"
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for index, (label, panel) in enumerate(panels):
        left = margin + index * (panel_width + margin)
        draw.text((left, 11), label, fill="#29272a", font=font)
        preview = panel.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        sheet.paste(preview, (left, top))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview a hand-annotated contour completion.")
    parser.add_argument("photo", type=Path)
    parser.add_argument("strokes", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    with Image.open(args.photo) as photo:
        original = ImageOps.exif_transpose(photo).convert("RGB")
    # Supersample only the pencil layer so fine hatching survives at photo resolution.
    scale = 2
    layer = resvg_py.svg_to_bytes(svg_path=str(args.strokes), zoom=scale)
    with Image.open(BytesIO(layer)) as rendered:
        if rendered.size != (original.width * scale, original.height * scale):
            parser.error(f"SVG canvas must match the photo {original.size}")
        strokes = rendered.convert("RGBA").resize(original.size, Image.Resampling.LANCZOS)

    composite = Image.alpha_composite(original.convert("RGBA"), strokes).convert("RGB")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    composite.save(args.output_dir / "overlay.png")
    strokes.save(args.output_dir / "strokes.png")
    make_comparison(original, composite, strokes).save(args.output_dir / "comparison.jpg", quality=94)
    red, green, blue = ImageChops.difference(original, composite).split()
    changed_mask = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    total = original.width * original.height
    changed = total - changed_mask.histogram()[0]
    print(f"Changed {changed:,} of {total:,} pixels ({changed / total:.2%}).")


if __name__ == "__main__":
    main()
