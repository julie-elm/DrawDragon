import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault(
    "HF_HOME",
    str(Path(__file__).resolve().parents[1] / ".cache" / "huggingface"),
)

import cv2
import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
)
from PIL import Image, ImageOps


PROMPT = (
    "a photograph with a hidden dragon revealed in the shapes of the main subject, "
    "dragon head, wings, claws and a long curling tail following the existing contours, "
    "expressive monochrome graphite pencil sketch drawn over the photograph, loose grey "
    "pencil lines and light hatching, original photographic background preserved, "
    "subtle integrated hand-drawn art"
)
NEGATIVE_PROMPT = (
    "full color painting, fantasy poster, new landscape, replaced background, text, "
    "watermark, frame, photorealistic dragon, 3d render, low quality, deformed"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def prepare_image(path: Path) -> tuple[Image.Image, Image.Image]:
    with Image.open(path) as source:
        image = ImageOps.fit(
            source.convert("RGB"),
            (768, 512),
            method=Image.Resampling.LANCZOS,
        )
    pixels = np.array(image)
    edges = cv2.Canny(pixels, 100, 200)
    control = Image.fromarray(np.stack([edges] * 3, axis=-1))
    return image, control


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this benchmark")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    load_started = time.perf_counter()
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-canny",
        torch_dtype=torch.float16,
    )
    pipeline = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        variant="fp16",
    )
    pipeline.enable_model_cpu_offload()
    pipeline.enable_attention_slicing("max")
    pipeline.enable_vae_slicing()
    load_seconds = time.perf_counter() - load_started
    print(f"Pipeline ready in {load_seconds:.1f}s", flush=True)

    metrics = {
        "backend": "local-sd15-controlnet-canny",
        "gpu": torch.cuda.get_device_name(0),
        "resolution": [768, 512],
        "steps": args.steps,
        "seed": args.seed,
        "cold_load_seconds": round(load_seconds, 3),
        "images": [],
    }

    for index, photo in enumerate(args.photos):
        image, control = prepare_image(photo)
        image.save(args.output_dir / f"{photo.stem}_input.jpg", quality=92)
        control.save(args.output_dir / f"{photo.stem}_control.png")
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        started = time.perf_counter()
        result = pipeline(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=image,
            control_image=control,
            strength=0.72,
            num_inference_steps=args.steps,
            guidance_scale=7.5,
            controlnet_conditioning_scale=0.85,
            generator=generator,
        ).images[0]
        elapsed = time.perf_counter() - started
        output_path = args.output_dir / f"{photo.stem}_sd15.jpg"
        result.save(output_path, quality=94)
        metrics["images"].append({
            "input": str(photo),
            "output": str(output_path),
            "generation_seconds": round(elapsed, 3),
        })
        print(f"{photo.name}: {elapsed:.1f}s -> {output_path}", flush=True)

    (args.output_dir / "metrics-sd15.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
