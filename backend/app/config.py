"""Backend configuration via environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings

from ml.config import PROJECT_ROOT


class BackendSettings(BaseSettings):
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "podcast_highlighter"
    storage_dir: Path = PROJECT_ROOT / "data" / "jobs"
    device: str = "cpu"
    allow_memory_fallback: bool = True

    model_config = {"env_prefix": "PH_"}


settings = BackendSettings()
