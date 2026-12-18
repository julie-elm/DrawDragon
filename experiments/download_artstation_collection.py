import argparse
import json
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from PIL import Image

from download_artstation import curl_bytes, extension


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("collection", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--delay", type=float, default=0.2)
    args = parser.parse_args()
    collection = json.loads(args.collection.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "artist": "takumy_s",
        "profile": collection["profile"],
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Public project images only; no source models or paid assets",
        "projects": [],
    }
    source_lines = [
        "# ArtStation references",
        "",
        f"Profile: {collection['profile']}",
        "",
        "Only public project images are included. Each project retains its source URL.",
        "",
    ]

    for project in collection["projects"]:
        project_dir = args.output_dir / project["slug"]
        project_dir.mkdir(parents=True, exist_ok=True)
        project_entry = {key: project[key] for key in ("id", "title", "slug", "permalink", "medium")}
        project_entry["assets"] = []
        source_lines.extend([f"## {project['title']}", "", project["permalink"], ""])

        for index, asset in enumerate(project["assets"], start=1):
            suffix = extension(asset["image_url"])
            filename = f"{index:02d}_{asset['id']}{suffix}"
            path = project_dir / filename
            if path.is_file():
                try:
                    with Image.open(path) as image:
                        image.verify()
                except OSError:
                    path.unlink()
            if not path.is_file():
                content = curl_bytes(asset["image_url"], project["permalink"])
                with Image.open(BytesIO(content)) as image:
                    image.verify()
                path.write_bytes(content)
                time.sleep(args.delay)

            relative = path.relative_to(args.output_dir).as_posix()
            with Image.open(path) as image:
                width, height = image.size
            project_entry["assets"].append({
                "id": asset["id"],
                "title": asset["title"],
                "asset_type": asset["asset_type"],
                "source_url": asset["image_url"],
                "file": relative,
                "width": width,
                "height": height,
            })
            source_lines.append(f"- [{filename}]({relative}) — {asset['title']}")
            print(f"{project['slug']}/{filename}", flush=True)

        source_lines.append("")
        manifest["projects"].append(project_entry)

    manifest["image_count"] = sum(len(project["assets"]) for project in manifest["projects"])
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "SOURCES.md").write_text(
        "\n".join(source_lines).rstrip() + "\n",
        encoding="utf-8",
    )
    print(f"Downloaded {manifest['image_count']} images from {len(manifest['projects'])} projects", flush=True)


if __name__ == "__main__":
    main()
