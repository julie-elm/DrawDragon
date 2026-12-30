import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    bfl_api_key: str
    app_api_key: str
    reference_dir: Path
    generation_timeout_seconds: float
    rate_limit: int
    rate_window_seconds: int
    max_image_bytes: int = 12 * 1024 * 1024
    pollinations_api_key: str = ""
    provider: str = "local"

    @classmethod
    def from_env(cls) -> "Settings":
        project_root = Path(__file__).resolve().parents[2]
        provider = os.getenv("DRAWDRAGON_PROVIDER", "local").strip().lower()
        if provider not in {"local", "pollinations", "bfl"}:
            raise ValueError("DRAWDRAGON_PROVIDER must be local, pollinations or bfl")
        return cls(
            provider=provider,
            bfl_api_key=os.getenv("BFL_API_KEY", "").strip(),
            pollinations_api_key=os.getenv("POLLINATIONS_API_KEY", "").strip(),
            app_api_key=os.getenv("DRAWDRAGON_API_KEY", "").strip(),
            reference_dir=Path(
                os.getenv("DRAWDRAGON_REFERENCE_DIR", project_root / "references" / "pencil")
            ),
            generation_timeout_seconds=float(
                os.getenv("DRAWDRAGON_GENERATION_TIMEOUT_SECONDS", "240")
            ),
            rate_limit=int(os.getenv("DRAWDRAGON_RATE_LIMIT", "20")),
            rate_window_seconds=int(os.getenv("DRAWDRAGON_RATE_WINDOW_SECONDS", "3600")),
        )
