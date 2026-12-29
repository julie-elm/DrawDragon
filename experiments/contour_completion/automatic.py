"""Run the same photo-to-strokes logic as the API, or replay a saved model response."""

import argparse
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.pollinations_cloud import load_api_key
from server.app.automatic import QuotaError, compose, plan, sketch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Read <photo stem>/plan.json from this folder offline")
    args = parser.parse_args()
    for path in args.photos:
        started = time.monotonic()
        with Image.open(path) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        photo.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        if args.replay:
            saved = args.replay / path.stem / "plan.json"
            data = json.loads(saved.read_text(encoding="utf-8"))
        else:
            try:
                data = plan(photo, load_api_key(), timeout=160)
            except QuotaError as error:
                raise SystemExit(f"{path.name}: {error}") from None

        drawing = sketch(photo, data)
        result = compose(photo, drawing)
        output = args.output_dir / path.stem
        output.mkdir(exist_ok=True, parents=True)
        (output / "plan.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        ET.ElementTree(drawing).write(output / "layer.svg", encoding="utf-8")
        result.save(output / "overlay.png")
        print(path.name, round(time.monotonic() - started, 1), "seconds", flush=True)


if __name__ == "__main__":
    main()
