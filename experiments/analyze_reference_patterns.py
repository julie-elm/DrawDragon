import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
from PIL import Image


def palette(image_path: Path) -> list[dict]:
    with Image.open(image_path) as source:
        source = source.convert("RGB")
        source.thumbnail((160, 160), Image.Resampling.LANCZOS)
        quantized = source.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
        colors = quantized.getpalette()[:15]
        counts = sorted(quantized.getcolors(), reverse=True)
        total = sum(count for count, _ in counts)
        result = []
        for count, index in counts:
            rgb = colors[index * 3:index * 3 + 3]
            result.append({
                "hex": "#" + "".join(f"{channel:02x}" for channel in rgb),
                "ratio": round(count / total, 4),
            })
        return result


def path_features(path: dict, resolution: list[int]) -> dict:
    points = np.array(path["points"], dtype=float) * resolution
    if len(points) > 2:
        centered = points - points.mean(axis=0)
        _, _, vectors = np.linalg.svd(centered, full_matrices=False)
        direction = vectors[0]
        angle = (math.degrees(math.atan2(direction[1], direction[0])) + 180) % 180
    else:
        delta = points[-1] - points[0]
        angle = (math.degrees(math.atan2(delta[1], delta[0])) + 180) % 180
    turns = []
    if len(points) >= 3:
        first = points[1:-1] - points[:-2]
        second = points[2:] - points[1:-1]
        cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        dot = (first * second).sum(axis=1)
        turns = np.degrees(np.arctan2(np.abs(cross), dot)).tolist()
    return {
        "id": path["id"],
        "length": path["length_pixels"],
        "angle": round(angle, 2),
        "mean_turn": round(float(np.mean(turns)), 2) if turns else 0.0,
        "closed": path["endpoint_distance_pixels"] <= 3.0,
        "neighbors": len(path["neighbors"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--artist-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.analysis_dir / "batch_summary.json").read_text(encoding="utf-8"))
    results = []

    for item in summary["items"]:
        analysis_path = Path(item["analysis_dir"])
        data = json.loads((analysis_path / "contours.json").read_text(encoding="utf-8"))
        features = [path_features(path, data["metadata"]["resolution"]) for path in data["paths"]]
        lengths = [path["length_pixels"] for path in data["paths"]]
        results.append({
            "project": item["project"],
            "asset_id": item["asset_id"],
            "source_image": item["image"],
            "analysis_dir": item["analysis_dir"],
            "selected_paths": data["metadata"]["selected_paths"],
            "raw_contours": data["metadata"]["raw_contours"],
            "total_path_length": round(sum(lengths), 2),
            "median_path_length": round(statistics.median(lengths), 2) if lengths else 0,
            "closed_path_ratio": round(sum(path["closed"] for path in features) / len(features), 4) if features else 0,
            "mean_turn": round(statistics.mean(path["mean_turn"] for path in features), 2) if features else 0,
            "mean_neighbors": round(statistics.mean(path["neighbors"] for path in features), 2) if features else 0,
            "dominant_palette": palette(Path(item["image"])),
            "paths": features,
        })

    (args.analysis_dir / "reference_metrics.json").write_text(
        json.dumps({"image_count": len(results), "items": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Analyzed geometry and palettes for {len(results)} references", flush=True)


if __name__ == "__main__":
    main()
