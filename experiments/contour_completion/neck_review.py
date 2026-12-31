"""Show matching Android crops for inspection of the full jaw-to-shoulder contour."""

import argparse
import base64
import csv
import json
from io import BytesIO
from pathlib import Path

from PIL import Image


def read_table(folder):
    with (folder / "report.tsv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def roi(path, bounds):
    with Image.open(path) as image:
        x, y, a, b = bounds
        if not (0 <= x < a <= image.width and 0 <= y < b <= image.height):
            raise ValueError(f"Invalid neck bounds in {path.name}")
        buf = BytesIO()
        image.crop(bounds).save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def assemble(pairs, output, first=None, version="0.6.2"):
    previous_version={"0.6.1":"0.6.0","0.6.2":"0.6.1"}[version]
    rows = []
    for group, previous, current in pairs:
        old, new = read_table(Path(previous)), read_table(Path(current))
        if [r["source"] for r in new] != [r["source"] for r in old]:
            raise ValueError(f"Input mismatch in {group}")
        for i, (before, after) in enumerate(zip(old, new), 1):
            if not after.get("neck") or before["status"] != "drawn" or after["status"] != "drawn":
                continue
            bounds = tuple(map(int, after["neck"].split()))
            png = after["source"] + ".png"
            # A different winning pose can put the old head outside the new crop.
            # Compare full frames then, instead of implying that the head was absent.
            x0, y0, x1, y1 = bounds
            old_x, old_y, *_ = map(float, before["reveal"].split())
            moved = not (x0 <= old_x <= x1 and y0 <= old_y <= y1)
            if moved:
                with Image.open(Path(current) / png) as image:
                    bounds = (0, 0, *image.size)
            rows.append(
                {
                    "group": group,
                    "index": i,
                    "source": after["source"],
                    "moved": moved,
                    "bounds": bounds,
                    "before": roi(Path(previous) / png, bounds),
                    "after": roi(Path(current) / png, bounds),
                }
            )
    if not rows:
        raise ValueError("No matching necks to compare")
    if first:
        rows.sort(key=lambda r: r["source"] != first)
    output.parent.mkdir(exist_ok=True, parents=True)
    page = Path(__file__).with_name("neck.template.html").read_text(encoding="utf-8")
    page=page.replace("{{before}}",previous_version).replace("{{after}}",version)
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    output.write_text(page.replace("/*DATA*/", payload), encoding="utf-8")
    print(len(rows), "pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair", nargs=3, action="append", required=True, metavar=("SERIES", "PREVIOUS", "CURRENT")
    )
    parser.add_argument("--version",choices=("0.6.1","0.6.2"),default="0.6.2")
    parser.add_argument("--first", help="Optional filename to display on opening the viewer")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.pair, args.output, args.first, args.version)
