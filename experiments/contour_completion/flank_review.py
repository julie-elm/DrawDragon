"""Evaluate the continuous-surface experiment with the same code on each image."""

import argparse
import base64
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.app.articulation import NoSilhouette
from server.app.contours import raster
from server.app.flank import discover
from server.app.subjects import analyze


def data(mime, raw):
    return "data:image/" + mime + ";base64," + base64.b64encode(raw).decode()


def evaluate(photos, folder, baseline):
    hashes = set()
    rows = []
    for group in photos:
        paths = sorted(p for p in group.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        for index, path in enumerate(paths, 1):
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate input {path.name}")
            hashes.add(digest)
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            rgb = np.asarray(image)
            item = {
                "name": path.name,
                "series": group.name,
                "index": index,
                "sha256": digest,
                "width": image.width,
                "height": image.height,
            }
            try:
                scene = analyze(rgb)
                drawing = discover(scene, rgb)
            except NoSilhouette:
                item.update(status="miss")
            else:
                strokes = raster(drawing.root)
                result = Image.alpha_composite(image.convert("RGBA"), strokes).convert("RGB")
                delta = np.any(np.asarray(result) != rgb, axis=2)
                if not delta.any() or delta[np.asarray(strokes.getchannel("A")) == 0].any():
                    raise AssertionError(f"Stroke mask mismatch on {path}")
                if delta[scene.faces > 0].any():
                    raise AssertionError(f"Marks on detected face in {path}")
                item.update(
                    status="found",
                    score=float(drawing.root.get("data-score")),
                    subject=drawing.root.get("data-subject"),
                    changed=round(float(100 * delta.mean()), 2),
                )
                dest = folder / group.name
                dest.mkdir(parents=True, exist_ok=True)
                ET.ElementTree(drawing.root).write(dest / (path.stem + ".svg"), encoding="utf-8")
                result.save(dest / (path.stem + ".png"))
                for prev in baseline:
                    prev_path = prev / (path.name + ".png")
                    if prev_path.is_file():
                        item["prior"] = data("png", prev_path.read_bytes())
                        break
                item["drawing"] = data("svg+xml", ET.tostring(drawing.root, encoding="utf-8"))
            item["original"] = data("png" if path.suffix.lower() == ".png" else "jpeg", raw)
            rows.append(item)
            if len(rows) % 20 == 0:
                print(len(rows), "processed", flush=True)
    stats = [{k: v for k, v in row.items() if k not in ("prior", "drawing", "original")} for row in rows]
    (folder / "results.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(len(rows), sum(row["status"] == "found" for row in rows), "found", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--baseline", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    rows = evaluate(args.photos, args.output, args.baseline)
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("flank.template.html").read_text(encoding="utf-8")
    (args.output / "index.html").write_text(template.replace("/*DATA*/", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
