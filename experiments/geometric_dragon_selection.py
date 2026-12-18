import argparse
import json
import math
from pathlib import Path


def convex_hull(points: list[list[float]]) -> list[list[float]]:
    ordered = sorted({(round(x, 5), round(y, 5)) for x, y in points})
    if len(ordered) <= 3:
        return [list(point) for point in ordered]

    def cross(origin, first, second):
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (second[0] - origin[0])

    lower = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    return [list(point) for point in hull] + [list(hull[0])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("graph", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    width, height = graph["metadata"]["resolution"]
    paths = graph["paths"]
    paths_by_id = {path["id"]: path for path in paths}

    def center_x(path: dict) -> float:
        return path["bbox"][0] + path["bbox"][2] / 2

    def center_y(path: dict) -> float:
        return path["bbox"][1] + path["bbox"][3] / 2

    body = max(
        (path for path in paths if path["bbox"][2] > width * 0.4 and center_y(path) > height * 0.4),
        key=lambda path: path["length_pixels"],
    )
    body_id = body["id"]
    body_points = body["points"]
    central_points = [point for point in body_points if 0.35 < point[0] < 0.7]
    head_x, head_y = min(central_points, key=lambda point: point[1])

    cloud_candidates = [
        path for path in paths
        if path["id"] != body_id
        and center_x(path) < width * 0.65
        and center_y(path) < height * 0.47
    ]
    cloud_candidates.sort(key=lambda path: path["length_pixels"], reverse=True)
    left_wing = sorted(path["id"] for path in cloud_candidates[:5])
    cloud_points = [
        point
        for path_id in left_wing
        for point in paths_by_id[path_id]["points"]
    ]
    wing_envelope = convex_hull(cloud_points)

    right_candidates = [
        path for path in paths
        if path["id"] != body_id
        and center_x(path) > width * 0.6
        and center_y(path) < height * 0.55
        and path.get("segment_count", len(path["points"])) <= 8
    ]
    right_wing = [max(right_candidates, key=lambda path: path["length_pixels"])["id"]] if right_candidates else []

    def nearest_body(target_x: float, target_y: float) -> list[float]:
        return min(body_points, key=lambda point: math.dist(point, [target_x, target_y]))

    def nearest_path_point(path_ids: list[int], anchor: list[float]) -> list[float]:
        candidates = [
            (math.dist(point, anchor), point)
            for path_id in path_ids
            for point in paths_by_id[path_id]["points"]
        ]
        return min(candidates, key=lambda item: item[0])[1]

    left_anchor = nearest_body(head_x - 0.08, head_y + 0.04)
    right_anchor = nearest_body(head_x + 0.18, head_y + 0.08)
    new_strokes = []
    if wing_envelope:
        new_strokes.append({"role": "derived_wing_envelope", "points": wing_envelope})
        nearest_envelope_point = min(wing_envelope, key=lambda point: math.dist(point, left_anchor))
        new_strokes.append({"role": "wing_joint", "points": [left_anchor, nearest_envelope_point]})
    if right_wing:
        nearest = nearest_path_point(right_wing, right_anchor)
        new_strokes.append({"role": "wing_joint", "points": [right_anchor, nearest]})
    new_strokes.extend([
        {
            "role": "connector",
            "points": [[head_x, head_y], [head_x + 0.055, head_y - 0.055]],
        },
        {
            "role": "connector",
            "points": [[head_x + 0.055, head_y - 0.055], [head_x + 0.075, head_y - 0.045]],
        },
        {
            "role": "horn",
            "points": [[head_x + 0.04, head_y - 0.04], [head_x + 0.05, head_y - 0.085]],
        },
        {
            "role": "eye",
            "points": [[head_x + 0.047, head_y - 0.05], [head_x + 0.05, head_y - 0.05]],
        },
    ])

    selection = {
        "body_ids": [body_id],
        "neck_head_ids": [],
        "left_wing_ids": left_wing,
        "right_wing_ids": right_wing,
        "tail_ids": [],
        "new_strokes": new_strokes,
        "explanation": "Geometry v2: body from the longest lower path, a wing envelope derived from real cloud points, a simple right diagonal and small head details at the central summit.",
        "confidence": 0.5,
    }
    (args.output_dir / "selection.json").write_text(
        json.dumps({
            "model": "deterministic-geometry-v2",
            "selection": selection,
            "raw_response": None,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(selection, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
