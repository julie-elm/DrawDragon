import argparse
import base64
import io
import json
import os
import time
from pathlib import Path

import httpx
from PIL import Image, ImageOps


PROMPT = (
    "Reveal the dragon hidden in the shapes of the main subject. Make its head, wings, "
    "claws and long curling tail follow the existing contours. Add only expressive "
    "monochrome graphite pencil lines and light hatching over the photograph. Preserve "
    "the original subject, photographic background, lighting and composition. Do not "
    "replace the photo with a separate fantasy scene and do not add text."
)


def load_api_key() -> str:
    key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    env_file = Path(__file__).resolve().parent / ".env"
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("POLLINATIONS_API_KEY="):
                key = line.split("=", 1)[1].strip()
                break
    if not key or key == "replace_me":
        raise RuntimeError("Set POLLINATIONS_API_KEY in experiments/.env")
    return key


def prepare_image(path: Path) -> bytes:
    with Image.open(path) as source:
        image = ImageOps.fit(
            source.convert("RGB"),
            (768, 512),
            method=Image.Resampling.LANCZOS,
        )
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=92)
        return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    key = load_api_key()
    metrics = {
        "backend": "pollinations-flux.2-klein-4b",
        "requested_resolution": [768, 512],
        "images": [],
    }

    with httpx.Client(timeout=httpx.Timeout(30.0, read=300.0)) as client:
        for photo in args.photos:
            started = time.perf_counter()
            response = client.post(
                "https://gen.pollinations.ai/v1/images/edits",
                headers={"Authorization": f"Bearer {key}"},
                data={
                    "model": "black-forest-labs/flux.2-klein-4b",
                    "prompt": PROMPT,
                    "response_format": "b64_json",
                },
                files={"image": (f"{photo.stem}.jpg", prepare_image(photo), "image/jpeg")},
            )
            if response.is_error:
                raise RuntimeError(
                    f"Pollinations returned HTTP {response.status_code}: {response.text[:1000]}"
                )
            payload = response.json()
            item = payload["data"][0]
            if item.get("b64_json"):
                image_bytes = base64.b64decode(item["b64_json"])
            elif item.get("url"):
                image_bytes = client.get(item["url"]).raise_for_status().content
            else:
                raise RuntimeError("Pollinations returned no image")
            elapsed = time.perf_counter() - started
            output_path = args.output_dir / f"{photo.stem}_cloud.jpg"
            output_path.write_bytes(image_bytes)
            with Image.open(io.BytesIO(image_bytes)) as generated:
                output_resolution = list(generated.size)
            metrics["images"].append({
                "input": str(photo),
                "output": str(output_path),
                "output_resolution": output_resolution,
                "generation_seconds": round(elapsed, 3),
            })
            print(f"{photo.name}: {elapsed:.1f}s -> {output_path}", flush=True)

    (args.output_dir / "metrics-cloud.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
