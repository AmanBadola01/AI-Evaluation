"""Application settings for MLflow evaluation loaded from the project .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_ENV_PATH = REPO_ROOT / ".env"
DEFAULT_DATASET_PATH = REPO_ROOT / "sample_data" / "eval_dataset.json"
DEFAULT_MLFLOW_DB_PATH = REPO_ROOT / "mlflow.db"


class MLflowSettings(BaseSettings):
    """Typed runtime configuration for Gemini and local MLflow tracking."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_default_model: str = "gemini-3.5-flash-lite"

    mlflow_tracking_uri: str = f"sqlite:///{DEFAULT_MLFLOW_DB_PATH.as_posix()}"
    mlflow_experiment_name: str = "ai-eval-gemini"
    mlflow_dataset_name: str = "ai-eval-golden-dataset"


@lru_cache
def get_settings() -> MLflowSettings:
    """Return cached MLflow and Gemini settings."""
    # Load and cache Gemini and MLflow settings from environment variables and .env.
    return MLflowSettings()
