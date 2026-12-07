"""Application settings loaded from the project .env file."""

from functools import lru_cache 
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_ENV_PATH = REPO_ROOT / ".env"
DEFAULT_DATASET_PATH = REPO_ROOT / "sample_data" / "eval_dataset.json"


class Settings(BaseSettings):
    """Typed runtime configuration for Gemini and self-hosted Langfuse."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_default_model: str = "gemini-3.5-flash-lite"

    langfuse_base_url: str = "http://localhost:3100"
    langfuse_public_key: str = "pk-lf-local-ai-eval-public"
    langfuse_secret_key: str = "sk-lf-local-ai-eval-secret"
    langfuse_dataset_name: str = "ai-eval-golden-dataset"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    # Load and cache the Settings instance from environment variables and .env.
    return Settings()
