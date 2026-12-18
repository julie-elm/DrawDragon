import argparse
import json
import time
from pathlib import Path

import resvg_py
import vtracer
from PIL import Image, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("line_art", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(args.line_art) as source:
        grayscale = ImageOps.grayscale(source)
        binary = grayscale.point(lambda value: 0 if value < 210 else 255)
        binary_path = args.output_dir / "cleaned.png"
        binary.save(binary_path)
        width, height = source.size

    svg_path = args.output_dir / "line_art.svg"
    started = time.perf_counter()
    vtracer.convert_image_to_svg_py(
        str(binary_path),
        str(svg_path),
        colormode="binary",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=4,
        corner_threshold=60,
        length_threshold=4.0,
        splice_threshold=45,
        path_precision=3,
    )
    elapsed = time.perf_counter() - started

    render_path = args.output_dir / "render.png"
    render_path.write_bytes(resvg_py.svg_to_bytes(
        svg_path=str(svg_path),
        width=width,
        height=height,
    ))

    with Image.open(render_path) as rendered:
        rendered = rendered.convert("RGBA")
        alpha = rendered.getchannel("A").point(
            lambda value: min(255, int(value * 1.6))
        )
        strokes = Image.new("RGBA", rendered.size, (45, 45, 45, 255))
        strokes.putalpha(alpha)
        with Image.open(args.original) as original:
            background = original.convert("RGBA").resize(rendered.size, Image.Resampling.LANCZOS)
        overlay = Image.alpha_composite(background, strokes).convert("RGB")
        overlay.save(args.output_dir / "overlay.jpg", quality=94)

    metrics = {
        "vectorization_seconds": round(elapsed, 3),
        "svg_bytes": svg_path.stat().st_size,
        "input_resolution": [width, height],
        "output": str(args.output_dir / "overlay.jpg"),
    }
    (args.output_dir / "metrics-vector.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
