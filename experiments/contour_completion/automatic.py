"""Run the same photo-to-strokes logic as the API, or replay a saved model response."""

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.pollinations_cloud import load_api_key
from server.app.articulation import NoSilhouette, locate
from server.app.automatic import QuotaError, compose, plan, sketch
from server.app.surface import locate_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--contour", action="store_true", help="Use the offline Android 0.4 contour mode")
    modes.add_argument("--replay", type=Path, help="Read <photo stem>/plan.json from this folder offline")
    modes.add_argument("--cloud", action="store_true", help="Send the reduced image to Pollinations")
    parser.add_argument("--variant", type=int, default=0, help="Local pose variant")
    args = parser.parse_args()
    for path in args.photos:
        started = time.monotonic()
        with Image.open(path) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        photo.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        data = None
        if args.replay:
            saved = args.replay / path.stem / "plan.json"
            data = json.loads(saved.read_text(encoding="utf-8"))
        elif args.cloud:
            try:
                data = plan(photo, load_api_key(), timeout=160)
            except QuotaError as error:
                raise SystemExit(f"{path.name}: {error}") from None

        try:
            if args.contour:
                drawing = locate_rgb(np.asarray(photo), args.variant).root
            else:
                drawing = sketch(photo, data) if data is not None else locate(photo, args.variant).root
        except NoSilhouette as error:
            raise SystemExit(f"{path.name}: {error}") from None
        result = compose(photo, drawing)
        output = args.output_dir / path.stem
        output.mkdir(exist_ok=True, parents=True)
        if data is not None:
            (output / "plan.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        ET.ElementTree(drawing).write(output / "layer.svg", encoding="utf-8")
        result.save(output / "overlay.png")
        print(path.name, round(time.monotonic() - started, 1), "seconds", flush=True)


if __name__ == "__main__":
    main()
