"""Log sample evaluation traces with user/session metadata and feedback to MLflow.

Usage:
    python -m mlflow_evals.run_sample_traces
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import mlflow
from google import genai

from mlflow_evals.config import DEFAULT_DATASET_PATH, get_settings
from mlflow_evals.evaluators import evaluate_exact_match, evaluate_non_empty
from mlflow_evals.llm_task import GeminiMLflowTask
from mlflow_evals.mlflow_client import init_mlflow
from mlflow_evals.upload_dataset import load_cases

DEFAULT_SAMPLE_INDICES = (0, 1, 12, 15, 18, 21)


def select_sample_cases(
    cases: list[dict[str, Any]],
    *,
    limit: int,
) -> list[tuple[int, dict[str, Any]]]:
    """Pick a diverse subset of cases when ``limit <= len(DEFAULT_SAMPLE_INDICES)``."""
    # Select representative sample indices up to limit, or fall back to the first cases.
    if limit <= len(DEFAULT_SAMPLE_INDICES):
        picked = [
            (idx, cases[idx])
            for idx in DEFAULT_SAMPLE_INDICES
            if idx < len(cases)
        ]
        if len(picked) >= limit:
            return picked[:limit]
    return list(enumerate(cases[:limit]))


def run_sample_traces(
    *,
    dataset_path: Path,
    model: str,
    limit: int,
    min_interval_seconds: float,
) -> list[str]:
    """Execute sample cases as traced MLflow spans with feedback and return trace IDs."""
    # Run selected cases with user/session metadata, flush traces, log feedback, and return IDs.
    settings = get_settings()
    if not settings.gemini_api_key.strip() or settings.gemini_api_key == "YOUR_GEMINI_API_KEY_HERE":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set a valid key in .env before running."
        )

    cases = load_cases(dataset_path)
    selected = select_sample_cases(cases, limit=limit)

    init_mlflow(settings, enable_autolog=True)
    genai_client = genai.Client(api_key=settings.gemini_api_key)
    task = GeminiMLflowTask(
        genai_client=genai_client,
        model=model,
        temperature=0.0,
        min_interval_seconds=min_interval_seconds,
    )

    trace_ids: list[str] = []
    for position, (case_idx, case) in enumerate(selected):
        context = case.get("context")
        has_context = bool(context)
        category = "rag-qa" if has_context else "classification-or-sql"
        user_id = f"demo-user-{(position % 2) + 1}"
        session_id = f"demo-session-{category}"
        question = str(case["input"])

        with mlflow.start_span(name=f"sample-{category}") as root_span:
            root_span.set_inputs({"question": question, "context": context})
            mlflow.update_current_trace(
                tags={
                    "sample_demo": "true",
                    "category": category,
                    "environment": "default",
                    "case_index": str(case_idx),
                },
                user=user_id,
                session_id=session_id,
            )
            output = task.predict(question=question, context=context)
            root_span.set_outputs(output)
            trace_id = str(root_span.trace_id)

        mlflow.flush_trace_async_logging()
        expectations = {"expected_response": case.get("expected_output")}
        for feedback in (
            evaluate_exact_match(outputs=output, expectations=expectations),
            evaluate_non_empty(outputs=output),
        ):
            mlflow.log_feedback(
                trace_id=trace_id,
                name=feedback.name,
                value=feedback.value,
                rationale=feedback.rationale,
            )
        trace_ids.append(trace_id)

    return trace_ids


def main() -> None:
    """CLI entrypoint for logging sample traced evaluations to MLflow."""
    # Parse CLI arguments, log sample traces to MLflow, and print the logged count.
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Run sample dataset items as traced MLflow evaluations."
    )
    parser.add_argument("--file", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", default=settings.gemini_default_model)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--min-interval", type=float, default=4.2)
    args = parser.parse_args()

    trace_ids = run_sample_traces(
        dataset_path=args.file,
        model=args.model,
        limit=args.limit,
        min_interval_seconds=args.min_interval,
    )
    print(
        f"Logged {len(trace_ids)} sample traces to MLflow "
        f"({settings.mlflow_tracking_uri})."
    )


if __name__ == "__main__":
    main()
