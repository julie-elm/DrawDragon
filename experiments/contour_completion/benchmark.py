"""Exercise the local algorithm on a fixed set of previously unseen photos."""

import argparse
import base64
import csv
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.app.articulation import NoSilhouette, locate_gray
from server.app.contours import raster


def evaluate(image, folder):
    gray = np.asarray(image.convert("L"))
    start = time.perf_counter()
    try:
        drawing = locate_gray(gray)
    except NoSilhouette:
        return {"status": "miss", "ms": round(1000 * (time.perf_counter() - start))}
    strokes = raster(drawing.root)
    composite = Image.alpha_composite(image.convert("RGBA"), strokes).convert("RGB")
    elapsed = round(1000 * (time.perf_counter() - start))
    changed = np.any(np.asarray(image) != np.asarray(composite), axis=2)
    if not changed.any() or changed[np.asarray(strokes.getchannel("A")) == 0].any():
        raise AssertionError("Unexpected change outside the stroke mask")
    ET.ElementTree(drawing.root).write(folder / "strokes.svg", encoding="utf-8")
    composite.save(folder / "result.png")
    return {"status": "drawn", "ms": elapsed, "changed": round(100 * changed.mean(), 2)}


def device_review(archive_path, device, destination, notes_path):
    """Match the instrumentation report to its inputs. Show the real device PNGs."""
    with (device / "report.tsv").open(encoding="utf-8") as file:
        records = list(csv.DictReader(file, delimiter="\t"))
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path else {}
    images = []
    hashes = set()
    with ZipFile(archive_path) as archive:
        files = sorted(n for n in archive.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
        if sorted(Path(n).name for n in files) != [row["source"] for row in records]:
            raise ValueError("Photo list does not match the Android run")
        for index, (name, row) in enumerate(zip(files, records), 1):
            original = archive.read(name)
            digest = hashlib.sha256(original).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate photo {name}")
            hashes.add(digest)
            row.update(index=index, sha256=digest, ms=int(row["ms"]))
            result = None
            if row["status"] == "drawn":
                result = (device / (row["source"] + ".png")).read_bytes()
                with Image.open(BytesIO(result)) as saved:
                    if saved.format != "PNG":
                        raise ValueError("Unexpected result format")
                    saved.verify()
            original_url = "data:image/" + ("png" if name.lower().endswith(".png") else "jpeg")
            images.append(
                dict(
                    original=original_url + ";base64," + base64.b64encode(original).decode(),
                    result="data:image/png;base64," + base64.b64encode(result).decode() if result else None,
                    note=notes.get(row["source"]),
                    **row,
                )
            )
    destination.mkdir(exist_ok=True, parents=True)
    (destination / "results.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    page = Path(__file__).with_name("benchmark.template.html").read_text(encoding="utf-8")
    payload = json.dumps(images, ensure_ascii=False).replace("<", "\\u003c")
    (destination / "index.html").write_text(page.replace("/*DATA*/", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device-dir", type=Path, help="Build a gallery from a pulled SnapshotSweep directory"
    )
    parser.add_argument(
        "--notes", type=Path, help="Optional review comments indexed by the original filename"
    )
    args = parser.parse_args()
    if args.device_dir:
        device_review(args.archive, args.device_dir, args.output_dir, args.notes)
        return
    cv2.setNumThreads(2)
    rows = []
    hashes = set()
    with ZipFile(args.archive) as archive:
        files = sorted(n for n in archive.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
        for index, name in enumerate(files, 1):
            data = archive.read(name)
            digest = hashlib.sha256(data).hexdigest()
            if digest in hashes:
                raise ValueError(f"Duplicate photo {name}")
            hashes.add(digest)
            folder = args.output_dir / f"{index:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            row = {"index": index, "source": Path(name).name, "sha256": digest}
            with Image.open(BytesIO(data)) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            image.save(folder / "photo.png")
            try:
                row.update(evaluate(image, folder))
            except (ValueError, AssertionError, RuntimeError, cv2.error, OSError) as error:
                row.update(status="error", reason=type(error).__name__)
            rows.append(row)
            if index % 20 == 0:
                print(index, "processed", flush=True)
    report = json.dumps(rows, ensure_ascii=False, indent=2)
    (args.output_dir / "results.json").write_text(report + "\n", encoding="utf-8")
    print(
        "Total",
        len(rows),
        "drawn",
        sum(row["status"] == "drawn" for row in rows),
        "errors",
        sum(row["status"] == "error" for row in rows),
    )


if __name__ == "__main__":
    main()
