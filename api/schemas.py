"""Request models for the thin evaluation API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    """Options for POST /api/eval/run."""

    track: Literal["langfuse", "mlflow"] = "langfuse"
    name: str | None = None
    model: str | None = None
    limit: int | None = Field(default=None, ge=1)


class UploadRequest(BaseModel):
    """Options for POST /api/eval/datasets/upload."""

    track: Literal["langfuse", "mlflow"] = "langfuse"
