"""Centralized application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration populated via .env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    database_url: str = "postgresql://user:password@db:5432/helpdesk"
    chroma_persist_dir: str = str(BASE_DIR / "chroma_data")

    groq_model: str = "openai/gpt-oss-120b"
    groq_classifier_model: str = "openai/gpt-oss-20b"
    groq_whisper_model: str = "whisper-large-v3-turbo"
    edge_tts_voice: str = "en-US-AriaNeural"

    data_dir: Path = BASE_DIR / "data"
    logs_dir: Path = BASE_DIR / "logs"
    chroma_collection_name: str = "helpdesk_policies"
    rag_max_distance: float = 1.6
    session_signing_secret: str = ""
    require_session_token: bool = False
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
