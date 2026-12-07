"""Run an MLflow GenAI evaluation experiment using Google Gemini.

Usage:
    python -m mlflow_evals.run_experiment
    python -m mlflow_evals.run_experiment --name gemini-mlflow-v1 --limit 3
"""

from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
from google import genai
from mlflow.exceptions import MlflowException
from mlflow.genai.datasets import get_dataset
from mlflow.genai.evaluation.entities import EvaluationResult

from mlflow_evals.config import DEFAULT_DATASET_PATH, get_settings
from mlflow_evals.evaluators import exact_match_scorer, non_empty_scorer
from mlflow_evals.llm_task import GeminiMLflowTask, make_traced_predictor
from mlflow_evals.mlflow_client import init_mlflow
from mlflow_evals.upload_dataset import load_cases, to_mlflow_records, upload_dataset


def format_evaluation_summary(
    *,
    run_name: str,
    result: EvaluationResult,
    tracking_uri: str,
) -> str:
    """Format run metadata and aggregated metrics from an MLflow EvaluationResult."""
    # Build a human-readable summary of run ID, evaluated rows, and metric scores.
    eval_table = result.tables.get("eval_results")
    row_count = len(eval_table) if eval_table is not None else 0
    lines = [
        f"MLflow Run Name : {run_name}",
        f"MLflow Run ID   : {result.run_id}",
        f"Tracking URI    : {tracking_uri}",
        f"Evaluated Rows  : {row_count}",
        "Metrics:",
    ]
    for metric_name, metric_val in sorted(result.metrics.items()):
        lines.append(f"  - {metric_name}: {float(metric_val):.4f}")
    return "\n".join(lines)


def _resolve_eval_data(
    *,
    dataset_name: str,
    dataset_path: Path,
    experiment_id: str,
    limit: int | None,
) -> Any:
    # Return limited local records when limit is set, or load/create the MLflow dataset.
    if limit is not None:
        cases = load_cases(dataset_path)[:limit]
        return to_mlflow_records(cases)

    try:
        return get_dataset(name=dataset_name)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        upload_dataset(
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            experiment_id=experiment_id,
        )
        return get_dataset(name=dataset_name)


def run_experiment(
    *,
    dataset_name: str,
    run_name: str,
    model: str,
    temperature: float,
    max_concurrency: int,
    min_interval_seconds: float,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    limit: int | None = None,
) -> str:
    """Execute ``mlflow.genai.evaluate`` against Gemini and return formatted summary."""
    # Validate API key, prepare data and traced predictor, run MLflow evaluate, and summarize.
    settings = get_settings()
    if not settings.gemini_api_key.strip() or settings.gemini_api_key == "YOUR_GEMINI_API_KEY_HERE":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set a valid key in .env before running experiments."
        )

    experiment_id = init_mlflow(settings, enable_autolog=True)
    eval_data = _resolve_eval_data(
        dataset_name=dataset_name,
        dataset_path=dataset_path,
        experiment_id=experiment_id,
        limit=limit,
    )

    genai_client = genai.Client(api_key=settings.gemini_api_key)
    task = GeminiMLflowTask(
        genai_client=genai_client,
        model=model,
        temperature=temperature,
        min_interval_seconds=min_interval_seconds,
    )
    predict_fn = make_traced_predictor(task)

    previous_workers = os.environ.get("MLFLOW_GENAI_EVAL_MAX_WORKERS")
    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = str(max(1, max_concurrency))
    try:
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "model": model,
                    "temperature": temperature,
                    "dataset_name": dataset_name,
                    "max_concurrency": max_concurrency,
                    "min_interval_seconds": min_interval_seconds,
                    "limit": limit if limit is not None else "all",
                }
            )
            result = mlflow.genai.evaluate(
                data=eval_data,
                predict_fn=predict_fn,
                scorers=[exact_match_scorer, non_empty_scorer],
            )
        mlflow.flush_trace_async_logging()
    finally:
        if previous_workers is None:
            os.environ.pop("MLFLOW_GENAI_EVAL_MAX_WORKERS", None)
        else:
            os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = previous_workers

    return format_evaluation_summary(
        run_name=run_name,
        result=result,
        tracking_uri=settings.mlflow_tracking_uri,
    )


def main() -> None:
    """CLI entrypoint for executing an MLflow GenAI evaluation experiment."""
    # Parse CLI arguments, run the MLflow evaluation, and print the formatted summary.
    settings = get_settings()
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    default_run_name = f"{settings.gemini_default_model}-{timestamp}"

    parser = argparse.ArgumentParser(description="Run MLflow GenAI experiment against Gemini.")
    parser.add_argument(
        "--dataset",
        default=settings.mlflow_dataset_name,
        help="MLflow dataset name to evaluate.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the evaluation JSON file (used if dataset is created or --limit is set).",
    )
    parser.add_argument(
        "--name",
        default=default_run_name,
        help="MLflow run name shown in the UI.",
    )
    parser.add_argument(
        "--model",
        default=settings.gemini_default_model,
        help="Gemini model name.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for Gemini.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum concurrent dataset item evaluations (default 1 for Free Tier RPM).",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=4.2,
        help="Minimum seconds between Gemini requests to respect Free Tier 15 RPM.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of cases to evaluate (useful for quick pilot runs).",
    )
    args = parser.parse_args()

    summary = run_experiment(
        dataset_name=args.dataset,
        run_name=args.name,
        model=args.model,
        temperature=args.temperature,
        max_concurrency=args.concurrency,
        min_interval_seconds=args.min_interval,
        dataset_path=args.file,
        limit=args.limit,
    )
    print(summary)


if __name__ == "__main__":
    main()
