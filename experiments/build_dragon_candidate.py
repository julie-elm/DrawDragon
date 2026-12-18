import argparse
import json
from pathlib import Path

import resvg_py
from PIL import Image, ImageDraw, ImageEnhance, ImageFont


ROLES = {
    "body_ids": ("body", "#303030"),
    "neck_head_ids": ("head", "#b33a3a"),
    "left_wing_ids": ("left_wing", "#3478a8"),
    "right_wing_ids": ("right_wing", "#4c8a54"),
    "tail_ids": ("tail", "#82548f"),
}


def path_data(points: list[list[float]], width: int, height: int) -> str:
    commands = []
    for index, (x, y) in enumerate(points):
        commands.append(f"{'M' if index == 0 else 'L'}{x * width:.2f} {y * height:.2f}")
    return " ".join(commands)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    selection_document = json.loads(args.selection.read_text(encoding="utf-8"))
    selection = selection_document["selection"]
    width, height = graph["metadata"]["resolution"]
    paths_by_id = {path["id"]: path for path in graph["paths"]}

    used_ids = set()
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<g fill="none" stroke="#303030" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for role_key in ROLES:
        for path_id in selection.get(role_key, []):
            if path_id not in paths_by_id:
                raise RuntimeError(f"Unknown path ID {path_id}")
            used_ids.add(path_id)
            data = path_data(paths_by_id[path_id]["points"], width, height)
            svg.append(f'<path id="{ROLES[role_key][0]}-{path_id}" data-source-path="{path_id}" d="{data}"/>')
    for index, stroke in enumerate(selection.get("new_strokes", []), start=1):
        points = stroke["points"]
        if len(points) < 2:
            continue
        clamped = [[min(1.0, max(0.0, x)), min(1.0, max(0.0, y))] for x, y in points]
        data = path_data(clamped, width, height)
        svg.append(f'<path id="new-{index}" data-role="{stroke["role"]}" d="{data}"/>')
    svg.extend(["</g>", "</svg>"])
    svg_path = args.output_dir / "dragon_candidate.svg"
    svg_path.write_text("\n".join(svg), encoding="utf-8")

    with Image.open(args.original) as source:
        original = source.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
        debug = ImageEnhance.Brightness(original).enhance(0.62)
        draw = ImageDraw.Draw(debug)
        for role_key, (role, color) in ROLES.items():
            for path_id in selection.get(role_key, []):
                path = paths_by_id[path_id]
                points = [(x * width, y * height) for x, y in path["points"]]
                draw.line(points, fill=color, width=4, joint="curve")
                center_x, center_y = path["centroid"]
                draw.text((center_x + 5, center_y - 8), str(path_id), fill=color, stroke_width=2, stroke_fill="black")
        for stroke in selection.get("new_strokes", []):
            points = [(x * width, y * height) for x, y in stroke["points"]]
            if len(points) >= 2:
                draw.line(points, fill="#e09b42", width=4, joint="curve")
        debug.convert("RGB").save(args.output_dir / "selection_map.jpg", quality=94)

    render_path = args.output_dir / "dragon_render.png"
    render_path.write_bytes(resvg_py.svg_to_bytes(
        svg_path=str(svg_path),
        width=width,
        height=height,
    ))
    with Image.open(render_path) as rendered:
        rendered = rendered.convert("RGBA")
        overlay = Image.alpha_composite(original, rendered).convert("RGB")
        overlay.save(args.output_dir / "dragon_overlay.jpg", quality=94)

    print(json.dumps({
        "reused_paths": len(used_ids),
        "new_strokes": len(selection.get("new_strokes", [])),
        "svg": str(svg_path),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
