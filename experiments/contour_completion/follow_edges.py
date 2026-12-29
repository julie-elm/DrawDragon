"""Snap loose anatomical guides to photographic edges and keep pencil accents separate."""

import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.app.contours import SVG, follow, gradients, raster


def fit(photo: Image.Image, drawing: Path) -> ET.Element:
    root = ET.parse(drawing).getroot()
    if photo.size != (int(root.get("width")), int(root.get("height"))):
        raise ValueError(f"{drawing} must match the oriented photo size {photo.size}")
    guides = root.find("./*[@id='edges']")
    if guides is None or root.find("./*[@id='pencil']") is None:
        raise ValueError("Expected SVG groups with ids 'edges' and 'pencil'")
    fields = gradients(photo)
    for guide in list(guides):
        coordinates = guide.attrib.pop("points").replace(",", " ").split()
        points = np.array(coordinates, dtype=float).reshape(-1, 2)
        if (points < 0).any() or (points >= photo.size).any():
            raise ValueError(f"Guide {guide.get('id')} extends outside the photo")
        paths = follow(points, fields, int(guide.attrib.pop("data-radius", "9")))
        if not paths:
            guides.remove(guide)
            continue
        guide.tag = f"{{{SVG}}}path"
        guide.set("d", " ".join("M" + " ".join(f"{x:.1f},{y:.1f}" for x, y in path) for path in paths))
    if not len(guides):
        raise ValueError("No matching contours in the photo")
    ET.indent(root)
    return root


def render_case(photo: Image.Image, drawing: Path, output: Path) -> Image.Image:
    root = fit(photo, drawing)
    strokes = raster(root)
    result = Image.alpha_composite(photo.convert("RGBA"), strokes).convert("RGB")
    output.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output / "layer.svg", encoding="utf-8")
    result.save(output / "overlay.png")
    return strokes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("drawing", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.photo) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    render_case(photo, args.drawing, args.output_dir)


if __name__ == "__main__":
    main()
