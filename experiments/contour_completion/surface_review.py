"""Assemble the contour gallery from actual Android PNGs and a previous desktop or Android run."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from PIL import Image, ImageOps


def image(path):
    kind = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".svg": "svg+xml"}[path.suffix.lower()]
    return "data:image/" + kind + ";base64," + base64.b64encode(path.read_bytes()).decode()


def assemble(inputs, baseline, credits, destination, previous=(), version="0.6.2"):
    rows = []
    known = set()
    prev = {}
    if baseline:
        info = json.loads((baseline / "results.json").read_text(encoding="utf-8"))
        prev = {entry["sha256"]: entry for entry in info}
    if previous:
        if baseline or len(previous) != len(inputs):
            raise ValueError(
                "Provide one previous Android directory per input pair and no desktop baseline"
            )
        version_map={
            "0.5":("0.4","validation_v4",("comparison.json","fresh.json")),
            "0.6":("0.5","validation_v5",("compare.json","archive.json","new.json")),
            "0.6.2":("0.6.1","validation_v61",("compare.json","archive.json","new.json","trial.json")),
            "0.6.1":("0.6","validation_v6",("compare.json","archive.json","new.json","trial.json")),
        }
        comparison,directory,manifests=version_map[version]
        reports=Path(__file__).parents[1]/"outputs"/directory
        for path in manifests:
            for record in json.loads((reports / path).read_text(encoding="utf-8")):
                prev[record["sha256"]] = record
    sources = {}
    for manifest in credits:
        for record in json.loads(manifest.read_text(encoding="utf-8")):
            sources[record["sha256"]] = record
    for pair, (folder, device) in enumerate(inputs):
        with (device / "report.tsv").open(encoding="utf-8") as file:
            table = list(csv.DictReader(file, delimiter="\t"))
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
        if [p.name for p in files] != [r["source"] for r in table]:
            raise ValueError(f"Android inputs disagree with {folder.name}")
        for i, (path, row) in enumerate(zip(files, table), 1):
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha in known or ((baseline or previous) and sha not in prev):
                raise ValueError(f"Duplicate or mismatched file {path}")
            known.add(sha)
            row.update(
                version=version, series=folder.name, index=i, name=path.name, sha256=sha, ms=int(row["ms"])
            )
            if sha in sources:
                entry = sources[sha]
                row.update(author=entry["author"], url=entry["url"])
            elif folder.name in ("fresh", "picsum-input", "unseen", "trial"):
                raise ValueError(f"Missing source for {path}")
            if row["status"] == "drawn":
                output = device / (path.name + ".png")
                with Image.open(output) as result, Image.open(path) as photo:
                    if result.format != "PNG" or result.size != ImageOps.exif_transpose(photo).size:
                        raise ValueError(f"Bad Android output dimensions for {path}")
                    result.verify()
                row["drawing"] = image(output)
            if baseline:
                prior = prev[sha]
                row["previous"] = prior["status"]
                if prior["status"] == "found":
                    row["prior"] = image(baseline / prior["series"] / (Path(prior["name"]).stem + ".svg"))
            if previous:
                prior = prev[sha]
                row["previous"] = prior["status"]
                row["comparison"] = comparison
                if prior["status"] == "drawn":
                    row["prior"] = image(previous[pair] / (prior["source"] + ".png"))
            row["original"] = image(path)
            rows.append(row)
    summary = [{k: v for k, v in row.items() if k not in ("prior", "drawing", "original")} for row in rows]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    page = Path(__file__).with_name("flank.template.html").read_text(encoding="utf-8")
    values = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (destination / "index.html").write_text(page.replace("/*DATA*/", values), encoding="utf-8")
    elapsed = [r["ms"] for r in rows if r.get("drawing")]
    print("Total", len(rows), "found", len(elapsed), "median ms", median(elapsed) if elapsed else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair", nargs=2, type=Path, action="append", required=True, metavar=("INPUT", "ANDROID")
    )
    parser.add_argument(
        "--previous",
        type=Path,
        action="append",
        default=[],
        help="Previous release results for each --pair, in the same order",
    )
    parser.add_argument("--version", default="0.6.2")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--credits", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.pair, args.baseline, args.credits, args.output, args.previous, args.version)
