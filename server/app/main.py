import asyncio
import secrets
import time
from collections import defaultdict, deque
from io import BytesIO

from fastapi import FastAPI, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .articulation import NoSilhouette, locate
from .automatic import QuotaError, generate, render_png
from .bfl import BflClient, GenerationError
from .config import Settings

settings = Settings.from_env()
app = FastAPI(title="DrawDragon API", version="0.1.0")
bfl_client = BflClient(settings)
generation_slots = asyncio.Semaphore(2)
request_history: dict[str, deque[float]] = defaultdict(deque)


@app.get("/api/v1/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/dragons", response_class=Response)
async def create_dragon(
    request: Request,
    image: UploadFile,
    x_api_key: str | None = Header(default=None),
    variant: int = Query(default=0, ge=0),
) -> Response:
    if settings.app_api_key and (
        x_api_key is None or not secrets.compare_digest(x_api_key, settings.app_api_key)
    ):
        raise HTTPException(status_code=401, detail="Invalid application access code")

    check_rate_limit(request.client.host if request.client else "unknown")
    uploaded = await image.read(settings.max_image_bytes + 1)
    await image.close()
    if len(uploaded) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image is larger than 12 MB")
    if not uploaded:
        raise HTTPException(status_code=400, detail="Image is empty")

    async with generation_slots:
        try:
            if settings.provider == "local":
                result = await run_in_threadpool(local_dragon, uploaded, variant)
                media_type = "image/png"
            elif settings.provider == "pollinations":
                if not settings.pollinations_api_key:
                    raise GenerationError("POLLINATIONS_API_KEY is not configured")
                photo = await run_in_threadpool(prepare_photo, uploaded, 1024)
                result = await run_in_threadpool(
                    generate, photo, settings.pollinations_api_key, settings.generation_timeout_seconds
                )
                media_type = "image/png"
            else:
                normalized = await run_in_threadpool(normalize_image, uploaded)
                result = await bfl_client.generate(normalized)
                media_type = "image/jpeg"
        except NoSilhouette as error:
            raise HTTPException(status_code=422, detail="No coherent subject found") from error
        except QuotaError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except GenerationError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
            raise HTTPException(status_code=415, detail="Unsupported or damaged image") from error

    return Response(
        content=result,
        media_type=media_type,
        headers={"Cache-Control": "no-store"},
    )


def local_dragon(data: bytes, variant: int) -> bytes:
    photo = prepare_photo(data, 1024)
    return render_png(photo, locate(photo, variant).root)


def prepare_photo(data: bytes, max_dimension: int) -> Image.Image:
    Image.MAX_IMAGE_PIXELS = 25_000_000
    with Image.open(BytesIO(data)) as source:
        source.load()
        converted = ImageOps.exif_transpose(source).convert("RGB")
        converted.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
        converted.info.clear()
        return converted


def normalize_image(data: bytes) -> bytes:
    photo = prepare_photo(data, 1536)
    output = BytesIO()
    photo.save(output, format="JPEG", quality=90, optimize=True)
    return output.getvalue()


def check_rate_limit(client: str) -> None:
    now = time.monotonic()
    window_start = now - settings.rate_window_seconds
    history = request_history[client]
    while history and history[0] < window_start:
        history.popleft()
    if len(history) >= settings.rate_limit:
        raise HTTPException(status_code=429, detail="Too many generations; try again later")
    history.append(now)
