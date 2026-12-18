import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image


PROFILE = "https://www.artstation.com/takumy_s"
PROJECTS_URL = "https://www.artstation.com/users/takumy_s/projects.json"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def curl_bytes(url: str, referer: str | None = None) -> bytes:
    for attempt in range(3):
        command = ["curl", "-fsSL", "--max-time", "90", "-A", USER_AGENT]
        if referer:
            command.extend(["-e", referer])
        command.append(url)
        result = subprocess.run(command, capture_output=True, check=False)
        if result.returncode == 0:
            return result.stdout
        if attempt < 2:
            time.sleep(attempt + 1)
    raise RuntimeError(f"Download failed: {url}\n{result.stderr.decode('utf-8', errors='replace')}")


def get_json(url: str) -> dict:
    return json.loads(curl_bytes(url))


def extension(url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--delay", type=float, default=0.35)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "artist": "takumy_s",
        "profile": PROFILE,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Public project images only; no source models or paid assets",
        "projects": [],
    }
    source_lines = [
        "# ArtStation references",
        "",
        f"Profile: {PROFILE}",
        "",
        "Only public project images are included. Each project retains its source URL.",
        "",
    ]

    page = 1
    projects = []
    while True:
        payload = get_json(f"{PROJECTS_URL}?page={page}")
        projects.extend(payload["data"])
        if len(projects) >= payload["total_count"] or not payload["data"]:
            break
        page += 1
        time.sleep(args.delay)

    for project in sorted(projects, key=lambda item: item["id"], reverse=True):
        detail = get_json(f"https://www.artstation.com/projects/{project['hash_id']}.json")
        project_dir = args.output_dir / detail["slug"]
        project_dir.mkdir(parents=True, exist_ok=True)
        project_entry = {
            "id": detail["id"],
            "title": detail["title"],
            "slug": detail["slug"],
            "permalink": detail["permalink"],
            "description_html": detail.get("description_html", ""),
            "published_at": detail.get("published_at"),
            "medium": (detail.get("medium") or {}).get("name"),
            "assets": [],
        }
        source_lines.extend([f"## {detail['title']}", "", detail["permalink"], ""])
        assets = sorted(detail.get("assets", []), key=lambda item: item.get("position", 0))
        for index, asset in enumerate(assets, start=1):
            url = asset.get("image_url")
            if not asset.get("has_image") or not url:
                continue
            content = curl_bytes(url, detail["permalink"])
            with Image.open(BytesIO(content)) as image:
                image.verify()
            filename = f"{index:02d}_{asset['id']}{extension(url)}"
            path = project_dir / filename
            path.write_bytes(content)
            relative = path.relative_to(args.output_dir).as_posix()
            project_entry["assets"].append({
                "id": asset["id"],
                "title": asset.get("title", ""),
                "asset_type": asset.get("asset_type"),
                "source_url": url,
                "file": relative,
                "width": asset.get("width"),
                "height": asset.get("height"),
            })
            source_lines.append(f"- [{filename}]({relative}) — {asset.get('title') or asset.get('asset_type', 'image')}")
            print(f"{detail['slug']}/{filename}", flush=True)
            time.sleep(args.delay)
        source_lines.append("")
        manifest["projects"].append(project_entry)
        time.sleep(args.delay)

    manifest["image_count"] = sum(len(project["assets"]) for project in manifest["projects"])
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "SOURCES.md").write_text(
        "\n".join(source_lines).rstrip() + "\n",
        encoding="utf-8",
    )
    print(f"Downloaded {manifest['image_count']} images from {len(projects)} projects", flush=True)


if __name__ == "__main__":
    main()
