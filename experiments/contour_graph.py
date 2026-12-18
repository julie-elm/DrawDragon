import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def normalized_points(contour: np.ndarray, width: int, height: int) -> list[list[float]]:
    return [
        [round(int(point[0][0]) / width, 5), round(int(point[0][1]) / height, 5)]
        for point in contour
    ]


def centroid(contour: np.ndarray) -> tuple[float, float]:
    moments = cv2.moments(contour)
    if abs(moments["m00"]) > 1e-6:
        return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
    points = contour.reshape(-1, 2).mean(axis=0)
    return float(points[0]), float(points[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-length", type=float, default=55.0)
    parser.add_argument("--max-paths", type=int, default=120)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    pixels = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if pixels is None:
        raise RuntimeError(f"Cannot read {args.image}")
    height, width = pixels.shape[:2]
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(gray, 60, 140)
    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    cv2.imwrite(str(args.output_dir / "edges.png"), edges)

    raw_contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in raw_contours:
        length = cv2.arcLength(contour, False)
        if length < args.min_length:
            continue
        epsilon = max(1.2, length * 0.006)
        simplified = cv2.approxPolyDP(contour, epsilon, False)
        if len(simplified) < 2:
            continue
        candidates.append((length, simplified))
    candidates.sort(key=lambda item: item[0], reverse=True)
    candidates = candidates[:args.max_paths]
    candidates.sort(key=lambda item: centroid(item[1])[1] * width + centroid(item[1])[0])

    paths = []
    for index, (length, contour) in enumerate(candidates, start=1):
        x, y, box_width, box_height = cv2.boundingRect(contour)
        center_x, center_y = centroid(contour)
        endpoint_distance = float(np.linalg.norm(contour[0][0] - contour[-1][0]))
        paths.append({
            "id": index,
            "points": normalized_points(contour, width, height),
            "segment_count": len(contour),
            "length_pixels": round(length, 2),
            "endpoint_distance_pixels": round(endpoint_distance, 2),
            "bbox": [x, y, box_width, box_height],
            "centroid": [round(center_x, 2), round(center_y, 2)],
            "neighbors": [],
        })

    for path in paths:
        endpoints = np.array([path["points"][0], path["points"][-1]]) * [width, height]
        distances = []
        for other in paths:
            if other["id"] == path["id"]:
                continue
            other_endpoints = np.array([other["points"][0], other["points"][-1]]) * [width, height]
            distance = np.linalg.norm(endpoints[:, None, :] - other_endpoints[None, :, :], axis=2).min()
            if distance <= 16:
                distances.append((other["id"], round(float(distance), 2)))
        path["neighbors"] = sorted(distances)

    filtered = np.zeros_like(edges)
    palette = []
    for index, (_, contour) in enumerate(candidates):
        color = (
            int(70 + (index * 67) % 186),
            int(90 + (index * 101) % 166),
            int(100 + (index * 137) % 156),
        )
        palette.append(color)
        cv2.drawContours(filtered, [contour], -1, 255, 1, cv2.LINE_AA)
    cv2.imwrite(str(args.output_dir / "filtered_edges.png"), filtered)

    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", max(12, width // 64))
    for path, (_, contour) in zip(paths, candidates):
        index = path["id"] - 1
        color = palette[index]
        cv2.drawContours(pixels, [contour], -1, color, 2, cv2.LINE_AA)
    map_image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(map_image)
    for path in paths:
        center_x, center_y = path["centroid"]
        draw.text((center_x + 5, center_y - 8), str(path["id"]), fill="white", font=font, stroke_width=2, stroke_fill="black")
    map_image.save(args.output_dir / "contour_map.jpg", quality=94)

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<g fill="none" stroke="#303030" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for path in paths:
        points = [(round(x * width, 2), round(y * height, 2)) for x, y in path["points"]]
        data = " ".join(f"{'M' if index == 0 else 'L'}{x} {y}" for index, (x, y) in enumerate(points))
        svg_lines.append(f'<path id="path-{path["id"]}" d="{data}"/>')
    svg_lines.extend(["</g>", "</svg>"])
    (args.output_dir / "contours.svg").write_text("\n".join(svg_lines), encoding="utf-8")

    metrics = {
        "input": str(args.image),
        "resolution": [width, height],
        "raw_contours": len(raw_contours),
        "selected_paths": len(paths),
        "min_length": args.min_length,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (args.output_dir / "contours.json").write_text(
        json.dumps({"metadata": metrics, "paths": paths}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
