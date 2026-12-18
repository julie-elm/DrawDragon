import argparse
import base64
import json
import re
import time
from pathlib import Path

import httpx

from pollinations_cloud import load_api_key


def data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def graph_summary(graph: dict) -> str:
    paths = []
    for path in graph["paths"]:
        paths.append({
            "id": path["id"],
            "length": path["length_pixels"],
            "bbox": path["bbox"],
            "centroid": path["centroid"],
            "segments": path.get("segment_count", len(path["points"])),
            "neighbors": [item[0] for item in path["neighbors"]],
        })
    return json.dumps(paths, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("numbered_map", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="openai/gpt-5.4-nano")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    graph = json.loads(args.graph.read_text(encoding="utf-8"))

    instruction = f"""
You are performing spatial path selection for a contour-completion artwork.
The first image is the original mountain photograph. The second image is the
same photograph with numbered contour paths. The JSON after this instruction
contains metadata for those paths. Find a dragon primarily FROM THESE EXISTING
PATHS, not by inventing a standalone dragon.

Return ONLY a JSON object with this schema:
{{
  "body_ids": [1],
  "neck_head_ids": [2],
  "left_wing_ids": [3],
  "right_wing_ids": [4],
  "tail_ids": [5],
  "new_strokes": [
    {{"role": "connector|eye|horn|claw|wing_joint|tail_tip", "points": [[0.1, 0.2], [0.3, 0.4]]}}
  ],
  "explanation": "short explanation",
  "confidence": 0.0
}}

Rules:
- Reuse meaningful existing contours as the main body and wings.
- Metadata coordinates are pixels with origin at the TOP-LEFT. Y increases DOWNWARD:
  sky has small Y, the mountain ridge and foreground have larger Y. The image
  resolution is {graph['metadata']['resolution']}.
- The mountain skyline may be the spine/body, and sky or cloud fragments may be wings.
- The head must be attached to or touch the body, not float in the sky. Wings must
  connect to the body rather than to unrelated foreground trees.
- Keep the entire head and its details within the central 60% of the image
  (X 0.2..0.8, Y 0.25..0.75). Never put the head at an image border. If no such
  candidate exists, leave neck_head_ids empty and add only a small eye/horn there.
- A wing may be a coherent group of related cloud paths. Do not represent a large
  wing with one tiny fragment when a related cloud cluster is available.
- Prefer the smallest sufficient set of paths. Do not add redundant fragments to
  the body when one long ridge path already forms it.
- An empty list is allowed for any part that has no good candidate.
- Use no more than 8 new_strokes total. Each must be short and normalized to 0..1
  relative to the original image width and height.
- New strokes may only connect existing paths or add an eye, a small horn, a claw,
  a wing joint or a tail tip. Do not create a complete body, full wing, scales,
  a new silhouette or a new background.
- Choose spatially coherent combinations: head near the body, tail continuing the
  spine, wings attached near the body. Do not select paths merely because they
  resemble isolated dragon parts.
- If a single long path contains repeated back-and-forth edges, you may still use
  its ID, but explain what part of it matters.

Path metadata:
{graph_summary(graph)}
""".strip()

    payload = {
        "model": args.model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": data_url(args.original)}},
                {"type": "image_url", "image_url": {"url": data_url(args.numbered_map)}},
            ],
        }],
        "temperature": 0.2,
        "max_tokens": 6000,
    }
    started = time.perf_counter()
    with httpx.Client(timeout=httpx.Timeout(30.0, read=180.0)) as client:
        response = client.post(
            "https://gen.pollinations.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {load_api_key()}"},
            json=payload,
        )
    if response.is_error:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    result = response.json()
    raw = result["choices"][0]["message"]["content"]
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise RuntimeError(f"Model returned no JSON: {raw}")
    selection = json.loads(match.group())
    (args.output_dir / "selection.json").write_text(
        json.dumps({
            "model": args.model,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "selection": selection,
            "raw_response": raw,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(selection, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
