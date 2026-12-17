import asyncio
import base64
import time
from pathlib import Path

import httpx

from .config import Settings


PENCIL_PROMPT = """
Reveal the dragon hidden in the shapes of the object in the source photograph.
Make the dragon follow the object's contours, bends, details and perspective.
Add only an expressive graphite pencil sketch: loose hand-drawn grey graphite
lines, light hatching, a curling tail, wings, head and claws emerging naturally
from the object's shapes. Keep the pencil drawing monochromatic and visually
integrated with the photograph. Preserve the original object, background,
lighting, colors and composition. Do not replace the object, do not create a
separate fantasy scene, and do not add text. The first image is the photograph
to edit; any following images are only
style references.
""".strip()


class GenerationError(Exception):
    pass


class BflClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def generate(self, image: bytes) -> bytes:
        if not self.settings.bfl_api_key:
            raise GenerationError("BFL_API_KEY is not configured on the server")

        images = [base64.b64encode(image).decode("ascii")]
        images.extend(self._encoded_references())
        headers = {"x-key": self.settings.bfl_api_key}
        timeout = httpx.Timeout(30.0, read=90.0)

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    "https://api.bfl.ai/v1/flux-3-image-klein",
                    headers=headers,
                    json={
                        "prompt": PENCIL_PROMPT,
                        "images": images,
                        "output_format": "jpeg",
                        "user": "drawdragon-android",
                    },
                )
                if response.is_error:
                    raise GenerationError(
                        f"Image provider rejected the request with HTTP {response.status_code}"
                    )
                polling_url = response.json()["polling_url"]
                sample_url = await self._poll(client, polling_url, headers)
                result = await client.get(sample_url)
                result.raise_for_status()
                return result.content
        except GenerationError:
            raise
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            raise GenerationError("Image provider returned an invalid response") from error

    async def _poll(
        self,
        client: httpx.AsyncClient,
        polling_url: str,
        headers: dict[str, str],
    ) -> str:
        deadline = time.monotonic() + self.settings.generation_timeout_seconds
        while time.monotonic() < deadline:
            response = await client.get(polling_url, headers=headers)
            response.raise_for_status()
            payload = response.json()
            status = payload.get("status")
            if status == "Ready":
                sample_url = (payload.get("result") or {}).get("sample")
                if not isinstance(sample_url, str):
                    raise GenerationError("Image provider returned no image")
                return sample_url
            if status in {
                "Error",
                "Request Moderated",
                "Content Moderated",
                "No Card Generated",
                "Task not found",
            }:
                raise GenerationError(f"Image generation failed with status: {status}")
            await asyncio.sleep(1.5)
        raise GenerationError("Image generation timed out")

    def _encoded_references(self) -> list[str]:
        directory = self.settings.reference_dir
        if not directory.is_dir():
            return []
        references = []
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            if path.is_file():
                references.append(base64.b64encode(path.read_bytes()).decode("ascii"))
            if len(references) == 9:
                break
        return references
