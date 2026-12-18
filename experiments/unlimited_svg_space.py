import argparse
import json
import os
import re
import time
from pathlib import Path
from xml.etree import ElementTree

import httpx
from gradio_client import Client


SPACE_ID = "akhaliq/Unlimited-SVG-ZeroGPU"
SPACE_URL = "https://akhaliq-unlimited-svg-zerogpu.hf.space"


def load_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN", "").strip()
    env_file = Path(__file__).resolve().parent / ".env"
    if not token and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip()
                break
    return token or None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-continuations", type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    with httpx.Client(timeout=60.0) as http:
        response = http.post(
            f"{SPACE_URL}/upload",
            content=args.image.read_bytes(),
            headers={"Content-Type": "image/jpeg"},
        )
        response.raise_for_status()
        uploaded_path = response.json()["path"]

    client = Client(SPACE_ID, token=load_hf_token(), verbose=False)
    raw = ""
    events = []
    match = None
    attempts = 0
    for attempt in range(args.max_continuations + 1):
        attempts = attempt + 1
        job = client.submit(
            uploaded_path,
            args.temperature,
            args.max_tokens,
            raw,
            None,
            api_name="/generate",
        )
        fragments = []
        attempt_events = []
        try:
            for item in job:
                attempt_events.append(item)
                payload = json.loads(item) if isinstance(item, str) else item
                if isinstance(payload, dict):
                    if payload.get("error"):
                        raise RuntimeError(payload["error"])
                    fragments.append(payload.get("add", ""))
        finally:
            events.append(attempt_events)
            raw += "".join(fragments)
            (args.output_dir / "output.txt").write_text(raw, encoding="utf-8")
            (args.output_dir / "events.json").write_text(
                json.dumps(events, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(f"Pass {attempts}: {len(fragments)} chunks, {len(raw)} characters", flush=True)
        match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
        if match is not None or not fragments:
            break

    if match is None:
        raise RuntimeError("Generation finished without a complete SVG; see output.txt")
    svg = match.group()
    ElementTree.fromstring(svg)
    (args.output_dir / "output.svg").write_text(svg, encoding="utf-8")
    elapsed = time.perf_counter() - started
    (args.output_dir / "metrics.json").write_text(
        json.dumps({
            "generation_seconds": round(elapsed, 3),
            "passes": attempts,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Complete SVG saved in {elapsed:.1f}s after {attempts} passes", flush=True)


if __name__ == "__main__":
    main()
