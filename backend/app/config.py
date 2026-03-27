"""
Application configuration loaded from `backend/.env`.

Uses `pydantic-settings` (Pydantic v2 style) so values are available via a
cached `get_settings()` helper.
"""

from __future__ import annotations

from functools import lru_cache
import json

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Backend settings loaded from environment variables.

    Defaults are provided so the application can start even without an `.env`
    file (useful for local development and tests).
    """

    DEVICE: str = "cpu"  # "cuda" or "cpu"
    MODEL_NAME: str = "zhengpeng7/BiRefNet"
    MAX_IMAGE_SIZE: int = 4096
    MAX_UPLOAD_SIZE_MB: int = 20
    ENABLE_MATTING: bool = True
    DEFAULT_QUALITY: str = "balanced"
    # During local development we often run the frontend on multiple ports
    # (3000/3004/3009/etc). Allow all origins by default so browser requests
    # (like the frontend `/api/health` call) don't fail with CORS.
    CORS_ORIGINS: list[str] = ["*"]
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    model_config = SettingsConfigDict(env_file=".env")

    @field_validator("DEVICE")
    @classmethod
    def _validate_device(cls, v: str) -> str:
        """Validate `DEVICE` is an allowed value."""
        allowed = {"cuda", "cpu"}
        v_lower = v.lower().strip()
        if v_lower not in allowed:
            raise ValueError(f"DEVICE must be one of {sorted(allowed)}")
        return v_lower

    @field_validator("DEFAULT_QUALITY")
    @classmethod
    def _validate_quality(cls, v: str) -> str:
        """Validate `DEFAULT_QUALITY` is an allowed value."""
        allowed = {"fast", "balanced", "maximum"}
        v_lower = v.lower().strip()
        if v_lower not in allowed:
            raise ValueError(f"DEFAULT_QUALITY must be one of {sorted(allowed)}")
        return v_lower

    @field_validator("MAX_IMAGE_SIZE")
    @classmethod
    def _validate_max_image_size(cls, v: int) -> int:
        """Validate `MAX_IMAGE_SIZE` falls within the allowed range."""
        if not (256 <= v <= 8192):
            raise ValueError("MAX_IMAGE_SIZE must be between 256 and 8192")
        return v

    @field_validator("MAX_UPLOAD_SIZE_MB")
    @classmethod
    def _validate_max_upload_mb(cls, v: int) -> int:
        """Validate `MAX_UPLOAD_SIZE_MB` falls within the allowed range."""
        if not (1 <= v <= 100):
            raise ValueError("MAX_UPLOAD_SIZE_MB must be between 1 and 100")
        return v

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def _parse_cors_origins(cls, v: object) -> list[str]:
        """Parse CORS origins when provided as a JSON string in `.env`."""
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            raw = v.strip()
            if raw.startswith("[") and raw.endswith("]"):
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as e:
                    raise ValueError("CORS_ORIGINS must be a JSON list string") from e
            # Fallback: comma-separated list
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            return parts
        raise ValueError("CORS_ORIGINS must be a list or a JSON list string")


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
