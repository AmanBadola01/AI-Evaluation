"""Thin FastAPI layer over the existing evaluation tracks.

This module only *calls* the existing ``evals`` (Langfuse) and
``mlflow_evals`` (MLflow) packages. It changes none of their behaviour.

Run from the repository root::

    uvicorn api.main:app --port 8000
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException

from api.schemas import RunRequest, UploadRequest
from evals.config import DEFAULT_DATASET_PATH
from evals.config import get_settings as get_langfuse_settings
from evals.langfuse_client import init_langfuse
from evals.run_experiment import run_experiment as run_langfuse_experiment
from evals.upload_dataset import upload_dataset as upload_langfuse_dataset
from mlflow_evals.config import get_settings as get_mlflow_settings
from mlflow_evals.mlflow_client import init_mlflow
from mlflow_evals.run_experiment import run_experiment as run_mlflow_experiment
from mlflow_evals.upload_dataset import upload_dataset as upload_mlflow_dataset

app = FastAPI(title="AI Eval API", version="0.1.0")


# Build a unique run name from a model prefix plus a UTC timestamp.
def _default_run_name(prefix: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{timestamp}"


# Point humans at the interactive API docs.
@app.get("/")
def root() -> dict[str, str]:
    """Point humans at the interactive API docs."""
    return {"message": "AI Eval API is running", "docs": "/docs"}


# Report API status and whether each tracking backend is reachable.
@app.get("/api/health")
def health() -> dict[str, object]:
    """Report API status and whether each tracking backend is reachable."""
    langfuse_settings = get_langfuse_settings()
    mlflow_settings = get_mlflow_settings()

    langfuse_reachable = False
    try:
        with urlopen(langfuse_settings.langfuse_base_url, timeout=5):
            langfuse_reachable = True
    except Exception:
        langfuse_reachable = False

    return {
        "api": "ok",
        "langfuse": {
            "base_url": langfuse_settings.langfuse_base_url,
            "reachable": langfuse_reachable,
        },
        "mlflow": {
            "tracking_uri": mlflow_settings.mlflow_tracking_uri,
            "experiment": mlflow_settings.mlflow_experiment_name,
        },
    }


# Run an experiment on the chosen track and return its summary.
@app.post("/api/eval/run")
def run_evaluation(body: RunRequest) -> dict[str, str]:
    """Run an experiment on the chosen track and return its summary.

    This can take a few minutes (one Gemini call per case with Free Tier
    pacing), so allow the HTTP request time to complete.
    """
    if body.track == "langfuse":
        if body.limit is not None:
            raise HTTPException(
                status_code=400,
                detail="limit is only supported on the mlflow track for now.",
            )
        settings = get_langfuse_settings()
        model = body.model or settings.gemini_default_model
        run_name = body.name or _default_run_name(model)
        try:
            summary = run_langfuse_experiment(
                dataset_name=settings.langfuse_dataset_name,
                run_name=run_name,
                model=model,
                temperature=0.0,
                max_concurrency=1,
                min_interval_seconds=4.2,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"track": "langfuse", "run_name": run_name, "summary": summary}

    settings = get_mlflow_settings()
    model = body.model or settings.gemini_default_model
    run_name = body.name or _default_run_name(model)
    try:
        summary = run_mlflow_experiment(
            dataset_name=settings.mlflow_dataset_name,
            run_name=run_name,
            model=model,
            temperature=0.0,
            max_concurrency=1,
            min_interval_seconds=4.2,
            limit=body.limit,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"track": "mlflow", "run_name": run_name, "summary": summary}


# Upload the local eval JSON file to the chosen track (idempotent).
@app.post("/api/eval/datasets/upload")
def upload_dataset(body: UploadRequest) -> dict[str, object]:
    """Upload the local eval JSON file to the chosen track (idempotent)."""
    if not DEFAULT_DATASET_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file not found: {DEFAULT_DATASET_PATH}",
        )
    if body.track == "langfuse":
        settings = get_langfuse_settings()
        langfuse = init_langfuse(settings)
        count = upload_langfuse_dataset(
            langfuse=langfuse,
            dataset_name=settings.langfuse_dataset_name,
            dataset_path=DEFAULT_DATASET_PATH,
        )
        return {
            "track": "langfuse",
            "dataset": settings.langfuse_dataset_name,
            "items": count,
        }
    settings = get_mlflow_settings()
    experiment_id = init_mlflow(settings, enable_autolog=False)
    count = upload_mlflow_dataset(
        dataset_name=settings.mlflow_dataset_name,
        dataset_path=DEFAULT_DATASET_PATH,
        experiment_id=experiment_id,
    )
    return {
        "track": "mlflow",
        "dataset": settings.mlflow_dataset_name,
        "items": count,
    }


# Describe the local golden dataset file without needing a tracking backend.
@app.get("/api/eval/datasets")
def dataset_info() -> dict[str, object]:
    """Describe the local golden dataset file (no tracking backend needed)."""
    if not DEFAULT_DATASET_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file not found: {DEFAULT_DATASET_PATH}",
        )
    cases = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise HTTPException(status_code=500, detail="Dataset JSON must be an array.")
    with_context = sum(1 for c in cases if isinstance(c, dict) and c.get("context"))
    return {
        "file": DEFAULT_DATASET_PATH.name,
        "total": len(cases),
        "with_context": with_context,
        "without_context": len(cases) - with_context,
    }
