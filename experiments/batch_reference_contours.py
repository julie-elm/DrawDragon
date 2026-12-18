import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artist-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-paths", type=int, default=80)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parent / "contour_graph.py"
    manifest = json.loads((args.artist_dir / "artstation" / "manifest.json").read_text(encoding="utf-8"))

    jobs = []
    for project in manifest["projects"]:
        for asset in project["assets"]:
            jobs.append({
                "project": project["slug"],
                "asset_id": str(asset["id"]),
                "image": args.artist_dir / "artstation" / asset["file"],
            })
    for directory, project in [(args.artist_dir / "messenger", "messenger"), (args.artist_dir / "artstation" / "manual", "manual")]:
        for image in sorted(directory.glob("*.jpg")):
            jobs.append({"project": project, "asset_id": image.stem, "image": image})

    summary = []
    for index, job in enumerate(jobs, start=1):
        with Image.open(job["image"]) as image:
            width, height = image.size
        min_length = max(30.0, (width * width + height * height) ** 0.5 * 0.04)
        target = args.output_dir / job["project"] / job["asset_id"]
        target.mkdir(parents=True, exist_ok=True)
        if not (target / "contours.svg").is_file() or not (target / "contours.json").is_file():
            subprocess.run([
                sys.executable,
                str(script),
                str(job["image"]),
                "--output-dir",
                str(target),
                "--min-length",
                str(min_length),
                "--max-paths",
                str(args.max_paths),
            ], check=True, capture_output=True)
        data = json.loads((target / "contours.json").read_text(encoding="utf-8"))
        summary.append({
            **job,
            "image": str(job["image"]),
            "analysis_dir": str(target),
            "selected_paths": data["metadata"]["selected_paths"],
            "raw_contours": data["metadata"]["raw_contours"],
            "min_length": data["metadata"]["min_length"],
        })
        print(f"{index}/{len(jobs)} {job['project']}/{job['asset_id']}: {data['metadata']['selected_paths']} paths", flush=True)

    (args.output_dir / "batch_summary.json").write_text(
        json.dumps({"image_count": len(jobs), "items": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Created contour analyses for {len(jobs)} references", flush=True)


if __name__ == "__main__":
    main()
