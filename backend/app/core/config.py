"""Application configuration loaded from environment variables."""

from functools import lru_cache
import os
from pathlib import Path
import socket
from typing import List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
if os.environ.get("LOOMA_FORCE_IPV4", "1") == "1":
    _orig_getaddrinfo = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig_getaddrinfo(
        h, p, socket.AF_INET, t, pr, fl
    )

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Looma"
    APP_ENV: str = "development"
    API_V1_PREFIX: str = "/api/v1"
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    DATABASE_URL: str = f"sqlite+aiosqlite:///{(PROJECT_ROOT / 'looma.db').as_posix()}"
    SYNC_DATABASE_URL: str = f"sqlite:///{(PROJECT_ROOT / 'looma.db').as_posix()}"

    STORAGE_DIR: str = str(PROJECT_ROOT / "backend" / "storage")
    MAX_UPLOAD_SIZE_MB: int = 25

    MODEL_CHECKPOINTS_DIR: str = str(PROJECT_ROOT / "model_checkpoints")
    HF_CACHE_DIR: str = ""
    TORCH_DEVICE: str = "auto"
    ALLOW_PRETRAINED_DEV_FALLBACK: bool = True
    LOW_MEMORY_MODE: bool = True

    CLASSIFIER_BASE_MODEL: str = "allenai/scibert_scivocab_uncased"
    NER_BASE_MODEL: str = "allenai/scibert_scivocab_uncased"
    REL_BASE_MODEL: str = "allenai/scibert_scivocab_uncased"
    SUMMARIZER_BASE_MODEL: str = "google-t5/t5-small"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def storage_path(self) -> Path:
        p = Path(self.STORAGE_DIR)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def checkpoints_path(self) -> Path:
        p = Path(self.MODEL_CHECKPOINTS_DIR)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
