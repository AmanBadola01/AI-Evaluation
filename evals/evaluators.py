"""Lightweight deterministic evaluators logged alongside Langfuse UI judges."""

from __future__ import annotations

from typing import Any

from langfuse import Evaluation


def _normalize(text: Any) -> str:
    # Convert input to trimmed, lowercase text with single spaces for fair comparison.
    return " ".join(str(text or "").strip().lower().split())


def exact_match_evaluator(
    *,
    input: Any,
    output: Any,
    expected_output: Any,
    metadata: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Evaluation:
    """Score 1.0 when normalized output matches expected_output (ideal for labels)."""
    # Score 1.0 if normalized output equals expected_output, or 0.0 if missing/different.
    if expected_output is None:
        return Evaluation(
            name="exact_match",
            value=0.0,
            comment="Skipped: no expected_output on dataset item.",
        )

    matched = _normalize(output) == _normalize(expected_output)
    return Evaluation(
        name="exact_match",
        value=1.0 if matched else 0.0,
        comment="Normalized exact match" if matched else "Output differed from expected_output",
    )

def non_empty_evaluator(
    *,
    input: Any,
    output: Any,
    expected_output: Any = None,
    metadata: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Evaluation:
    """Verify the model returned a non-empty response."""
    # Check that the output has non-whitespace text and return a boolean evaluation.
    has_content = bool(str(output or "").strip())
    return Evaluation(
        name="non_empty",
        value=has_content,
        data_type="BOOLEAN",
        comment="Response contains text" if has_content else "Empty response",
    )
