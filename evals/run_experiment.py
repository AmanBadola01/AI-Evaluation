"""Run a Langfuse dataset experiment using Google Gemini.

Usage:
    python -m evals.run_experiment
    python -m evals.run_experiment --name gemini-flash-v1 --model gemini-3.5-flash-lite
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

from google import genai

from evals.config import get_settings
from evals.evaluators import exact_match_evaluator, non_empty_evaluator
from evals.langfuse_client import init_langfuse
from evals.llm_task import GeminiEvalTask


def run_experiment(
    *,
    dataset_name: str,
    run_name: str,
    model: str,
    temperature: float,
    max_concurrency: int,
    min_interval_seconds: float,
) -> str:
    """Execute ``dataset.run_experiment`` against Gemini and return formatted output."""
    # Validate config, run the dataset experiment with evaluators, and return summary text.
    settings = get_settings()
    if not settings.gemini_api_key.strip() or settings.gemini_api_key == "YOUR_GEMINI_API_KEY_HERE":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set a valid key in .env before running experiments."
        )

    langfuse = init_langfuse(settings)
    genai_client = genai.Client(api_key=settings.gemini_api_key)

    dataset = langfuse.get_dataset(dataset_name)
    task = GeminiEvalTask(
        genai_client=genai_client,
        langfuse_client=langfuse,
        model=model,
        temperature=temperature,
        min_interval_seconds=min_interval_seconds,
    )

    result = dataset.run_experiment(
        name=run_name,
        description=f"Standalone evaluation run with model={model}, temperature={temperature}",
        task=task,
        evaluators=[exact_match_evaluator, non_empty_evaluator],
        max_concurrency=max_concurrency,
        metadata={"model": model, "temperature": temperature},
    )
    langfuse.flush()
    return result.format()


def main() -> None:
    """CLI entrypoint for executing an evaluation experiment."""
    # Parse CLI arguments, run the Langfuse experiment, and print the formatted summary.
    settings = get_settings()
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    default_run_name = f"{settings.gemini_default_model}-{timestamp}"

    parser = argparse.ArgumentParser(description="Run Langfuse experiment against Gemini.")
    parser.add_argument(
        "--dataset",
        default=settings.langfuse_dataset_name,
        help="Langfuse dataset name to evaluate.",
    )
    parser.add_argument(
        "--name",
        default=default_run_name,
        help="Experiment run name shown in Langfuse UI.",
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
    args = parser.parse_args()

    summary = run_experiment(
        dataset_name=args.dataset,
        run_name=args.name,
        model=args.model,
        temperature=args.temperature,
        max_concurrency=args.concurrency,
        min_interval_seconds=args.min_interval,
    )
    print(summary)


if __name__ == "__main__":
    main()
