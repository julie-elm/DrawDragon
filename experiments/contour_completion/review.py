"""Rebuild the annotated photos and compare stroke alignment to shifted controls."""

import base64
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageOps

from follow_edges import fit, raster, render_case
from server.app.articulation import locate
from server.app.automatic import sketch


HERE = Path(__file__).resolve().parent
PHOTOS = HERE.parents[1] / "test_photos"
OUTPUT = HERE.parent / "outputs" / "follow_edges"
LOCAL_CASES = (
    ("local_mountain", "03_mountain", "Горы"),
    ("local_coffee", "02_coffee", "Кофе"),
    ("local_circuit", "01_circuit", "Плата"),
)
REPEATS = (
    ("repeat_mountain", "03_mountain", "Сложенные крылья"),
    ("repeat_coffee", "02_coffee", "Другая чашка"),
)
AUTOMATIC_CASES = (
    ("auto_mountain", "03_mountain", "Горы · авто"),
    ("auto_coffee", "02_coffee", "Кофе · авто"),
)
MANUAL_CASES = (
    ("flight", "03_mountain", "Дракон"),
    ("wing", "03_mountain", "Крыло"),
    ("mountain", "03_mountain", "Хребет"),
    ("coffee", "02_coffee", "Кофе"),
    ("circuit", "01_circuit", "Плата"),
    ("previous", "03_mountain", "Было"),
)


def alignment(photo: Image.Image, strokes: Image.Image) -> dict:
    # Re-detect longer edges at a different scale and higher threshold than the fitter.
    gray = cv2.GaussianBlur(np.asarray(photo.convert("L")), (0, 0), 1.0)
    edges = cv2.Canny(gray, 30, 80, L2gradient=True)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    long_edges = np.zeros_like(gray)
    cv2.drawContours(long_edges, [c for c in contours if len(c) >= 20], -1, 255, 1)
    distance = cv2.distanceTransform(255 - long_edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    alpha = np.asarray(strokes.getchannel("A"))
    y, x = np.nonzero(alpha)
    weights = alpha[y, x]

    def score(dx, dy):
        horizontal = x + dx
        vertical = y + dy
        valid = (horizontal >= 0) & (horizontal < photo.width) & (vertical >= 0) & (vertical < photo.height)
        near = distance[vertical[valid], horizontal[valid]] <= 3
        return float(100 * weights[valid][near].sum() / weights.sum())

    shifts = [(dx, dy) for step in (24, 48)
              for dx in (-step, 0, step) for dy in (-step, 0, step) if dx or dy]
    displaced = [score(dx, dy) for dx, dy in shifts]
    return {
        "near_edge_pct": round(score(0, 0), 1),
        "shifted_median_pct": round(float(np.median(displaced)), 1),
        "shifted_max_pct": round(max(displaced), 1),
    }


def isolate(drawing: ET.Element, group: str) -> ET.Element:
    layer = deepcopy(drawing)
    for child in list(layer):
        if child.get("id") != group:
            layer.remove(child)
    return layer


def layer_data(layer: ET.Element) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(ET.tostring(layer, encoding="utf-8")).decode()


def agreement(first: np.ndarray, second: np.ndarray) -> float:
    """Bidirectional pixel agreement, allowing one pixel of rasterization error."""
    square = np.ones((3, 3), np.uint8)
    first_near = cv2.dilate(first.astype(np.uint8), square)
    second_near = cv2.dilate(second.astype(np.uint8), square)
    matched = (first & second_near).sum() + (second & first_near).sum()
    return float(matched / (first.sum() + second.sum()))


def tracking(photo: Image.Image, guide: Path, traced: ET.Element) -> dict:
    def mask(edges):
        return np.asarray(raster(edges).getchannel("A")) > 45

    original = mask(traced)
    refitted = []
    fixed = []
    for delta in [(4, 0), (-4, 0), (0, 4), (0, -4)]:
        shifted = Image.fromarray(np.roll(np.asarray(photo), delta, axis=(0, 1)))
        expected = np.roll(original, delta, axis=(0, 1))
        moved = mask(isolate(fit(shifted, guide), "edges"))
        refitted.append(agreement(expected, moved))
        fixed.append(agreement(expected, original))
    return {
        "refitted_agreement_pct": round(float(np.mean(refitted)) * 100, 1),
        "fixed_agreement_pct": round(float(np.mean(fixed)) * 100, 1),
    }


def check_render(photo: Image.Image, guide: Path, folder: Path, strokes: Image.Image) -> None:
    with Image.open(folder / "overlay.png") as result:
        changed = np.any(np.asarray(result) != np.asarray(photo), axis=2)
        outside = np.asarray(strokes.getchannel("A")) == 0
        if not changed.any() or changed[outside].any():
            raise AssertionError(f"Check the stroke mask for {guide.name}")
    try:
        fit(Image.new("RGB", photo.size, "gray"), guide)
    except ValueError as error:
        if "No matching contours" not in str(error):
            raise
    else:
        raise AssertionError(f"{guide.name} produced contours on a flat field")


def main() -> None:
    samples = []
    images = {}
    metrics = {}
    for case, filename, label in LOCAL_CASES + REPEATS + AUTOMATIC_CASES + MANUAL_CASES:
        path = PHOTOS / (filename + ".jpg")
        with Image.open(path) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        if filename not in images:
            images[filename] = "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()

        motion = {}
        automatic = case.startswith("auto_")
        repeated = case.startswith("repeat_")
        local = case.startswith("local_") or repeated
        if local:
            drawing = locate(photo, variant=int(repeated)).root
            strokes = raster(drawing)
            result = Image.alpha_composite(photo.convert("RGBA"), strokes).convert("RGB")
            folder = OUTPUT.parent / "local" / (filename + "_2" if repeated else filename)
            folder.mkdir(parents=True, exist_ok=True)
            ET.ElementTree(drawing).write(folder / "layer.svg", encoding="utf-8")
            result.save(folder / "overlay.png")
        elif automatic:
            folder = OUTPUT.parent / "automatic" / filename
            data = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
            drawing = sketch(photo, data)
            strokes = raster(drawing)
        elif case == "previous":
            baseline = HERE.parent / "outputs" / "contour_completion" / "strokes.png"
            with Image.open(baseline) as png:
                strokes = png.convert("RGBA")
            traced = None
            pencil = "data:image/png;base64," + base64.b64encode(baseline.read_bytes()).decode()
        else:
            guide = HERE / "guides" / (case + ".svg")
            folder = OUTPUT / case
            strokes = render_case(photo, guide, folder)
            check_render(photo, guide, folder, strokes)
            drawing = ET.parse(folder / "layer.svg").getroot()
            contours = isolate(drawing, "edges")
            motion = tracking(photo, guide, contours)

        if case != "previous":
            traced = layer_data(isolate(drawing, "edges"))
            pencil = layer_data(isolate(drawing, "pencil"))
        metrics[case] = {**alignment(photo, strokes), **motion}
        samples.append(dict(label=label, photo=filename, automatic=automatic, local=local, repeated=repeated, traced=traced,
                            pencil=pencil, **metrics[case]))
    report = json.dumps(metrics, indent=2)
    print(report)
    (OUTPUT / "metrics.json").write_text(report + "\n", encoding="utf-8")
    page = (HERE / "review.template.html").read_text(encoding="utf-8")
    payload = json.dumps(dict(images=images, samples=samples), ensure_ascii=False)
    (OUTPUT / "review.html").write_text(page.replace("/*DATA*/", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
