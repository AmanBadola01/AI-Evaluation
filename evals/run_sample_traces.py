"""Send sample evaluation traces in the default environment for dashboard visibility.

Langfuse hides ``sdk-experiment`` traces from Home, Tracing, Sessions, Users,
and Scores by default so offline experiments do not mix with live app traffic.
This script runs a small, diverse slice of ``sample_data/eval_dataset.json``
as standard ``default``-environment traces with ``user_id``, ``session_id``,
and scores so every dashboard tab displays values immediately.

Usage:
    python -m evals.run_sample_traces
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from google import genai
from langfuse import propagate_attributes

from evals.config import DEFAULT_DATASET_PATH, get_settings
from evals.evaluators import exact_match_evaluator, non_empty_evaluator
from evals.langfuse_client import init_langfuse
from evals.llm_task import GeminiEvalTask
from evals.upload_dataset import load_cases

# Diverse indices in sample_data/eval_dataset.json: RAG Q&A, classification, summary, SQL.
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
    """Execute sample cases as default-environment Langfuse traces and return trace IDs."""
    # Run selected cases with user/session tags, log scores to Langfuse, and return IDs.
    settings = get_settings()
    if not settings.gemini_api_key.strip() or settings.gemini_api_key == "YOUR_GEMINI_API_KEY_HERE":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set a valid key in .env before running."
        )

    cases = load_cases(dataset_path)
    selected = select_sample_cases(cases, limit=limit)

    langfuse = init_langfuse(settings)
    genai_client = genai.Client(api_key=settings.gemini_api_key)
    task = GeminiEvalTask(
        genai_client=genai_client,
        langfuse_client=langfuse,
        model=model,
        temperature=0.0,
        min_interval_seconds=min_interval_seconds,
    )

    trace_ids: list[str] = []
    for position, (case_idx, case) in enumerate(selected):
        has_context = bool(case.get("context"))
        category = "rag-qa" if has_context else "classification-or-sql"
        user_id = f"demo-user-{(position % 2) + 1}"
        session_id = f"demo-session-{category}"
        item = {
            "input": case["input"],
            "expected_output": case.get("expected_output"),
            "metadata": {"context": case.get("context"), "case_index": case_idx},
        }

        with (
            propagate_attributes(
                user_id=user_id,
                session_id=session_id,
                tags=["sample-demo", category],
                trace_name=f"sample-{category}",
                environment="default",
                version="sample-v1",
            ),
            langfuse.start_as_current_observation(
                as_type="span",
                name=f"sample-{category}",
                input=case["input"],
                metadata={"case_index": case_idx, "context": case.get("context")},
            ) as root_span,
        ):
            output = task(item=item)
            root_span.update(output=output)
            trace_id = root_span.trace_id
            trace_ids.append(trace_id)

            for evaluator in (exact_match_evaluator, non_empty_evaluator):
                score = evaluator(
                    input=case["input"],
                    output=output,
                    expected_output=case.get("expected_output"),
                    metadata=item["metadata"],
                )
                score_value: float | str = (
                    float(score.value)
                    if isinstance(score.value, bool)
                    else score.value
                )
                root_span.score_trace(
                    name=score.name,
                    value=score_value,
                    data_type=score.data_type,
                    comment=score.comment,
                )

    langfuse.flush()
    return trace_ids


def main() -> None:
    """CLI entrypoint for populating default-environment sample traces."""
    # Parse CLI options, send sample traces to Langfuse, and print the trace count.
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Run sample dataset items as default-environment traces in Langfuse."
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
        f"Logged {len(trace_ids)} sample traces (environment='default') to "
        f"{settings.langfuse_base_url}"
    )


if __name__ == "__main__":
    main()
