"""
Application configuration using pydantic-settings.
Loads environment variables from .env file and provides
typed settings for the entire application.
"""
import os
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the backend directory (two levels up from this file: app/config.py -> app/ -> backend/)
BACKEND_DIR = Path(__file__).resolve().parent.parent


def _resolve_path(raw: str) -> str:
    """Resolve a path that may be relative (relative to backend dir) or absolute."""
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    return str((BACKEND_DIR / p).resolve())


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Database ──────────────────────────────────────────────────────────────
    DATABASE_URL: str = (
        "mysql+pymysql://root:password@localhost/patient_deterioration_db"
    )

    # ── ML artifact paths (raw values from env; resolved below) ──────────────
    MODEL_PATH: str = "../ml/models/lstm_model.keras"
    SCALER_PATH: str = "../ml/models/scaler.pkl"
    FEATURE_CONFIG_PATH: str = "../ml/models/feature_config.json"
    MODEL_METADATA_PATH: str = "../ml/models/model_metadata.json"

    # ── App settings ──────────────────────────────────────────────────────────
    SECRET_KEY: str = "change-this-to-a-random-secret-key"
    DEBUG: bool = False
    SEQUENCE_LENGTH: int = 6

    # ── CORS ──────────────────────────────────────────────────────────────────
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]

    # ── Resolved absolute paths (computed properties) ─────────────────────────
    @property
    def resolved_model_path(self) -> str:
        return _resolve_path(self.MODEL_PATH)

    @property
    def resolved_scaler_path(self) -> str:
        return _resolve_path(self.SCALER_PATH)

    @property
    def resolved_feature_config_path(self) -> str:
        return _resolve_path(self.FEATURE_CONFIG_PATH)

    @property
    def resolved_model_metadata_path(self) -> str:
        return _resolve_path(self.MODEL_METADATA_PATH)


# Module-level singleton
settings = Settings()
