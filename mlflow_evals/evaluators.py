"""Deterministic MLflow GenAI scorers mirroring the standalone evaluation suite."""

from __future__ import annotations

from typing import Any

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer


def _normalize(text: Any) -> str:
    # Convert text to trimmed lowercase with single spaces for fair exact-match checks.
    return " ".join(str(text or "").strip().lower().split())


def _extract_expected_response(expectations: dict[str, Any] | None) -> Any:
    # Read expected_response (or fallback expected_output) from MLflow expectations.
    if not isinstance(expectations, dict):
        return None
    if "expected_response" in expectations:
        return expectations.get("expected_response")
    return expectations.get("expected_output")


def evaluate_exact_match(
    *,
    outputs: Any,
    expectations: dict[str, Any] | None = None,
) -> Feedback:
    """Compute a normalized exact-match Feedback score between output and expected answer."""
    # Score 1.0 if normalized output matches expected_response, or 0.0 if missing/different.
    expected = _extract_expected_response(expectations)
    if expected is None:
        return Feedback(
            name="exact_match",
            value=0.0,
            rationale="Skipped: no expected_response on dataset item.",
        )

    matched = _normalize(outputs) == _normalize(expected)
    return Feedback(
        name="exact_match",
        value=1.0 if matched else 0.0,
        rationale="Normalized exact match" if matched else "Output differed from expected_response",
    )


def evaluate_non_empty(*, outputs: Any) -> Feedback:
    """Verify the model returned a non-empty response."""
    # Check that the output has non-whitespace text and return a boolean Feedback.
    has_content = bool(str(outputs or "").strip())
    return Feedback(
        name="non_empty",
        value=has_content,
        rationale="Response contains text" if has_content else "Empty response",
    )


@scorer(name="exact_match")
def exact_match_scorer(
    *,
    inputs: dict[str, Any] | None = None,
    outputs: Any = None,
    expectations: dict[str, Any] | None = None,
) -> Feedback:
    """MLflow GenAI scorer checking normalized exact match against expected_response."""
    # Delegate exact-match evaluation to evaluate_exact_match for MLflow scoring.
    del inputs
    return evaluate_exact_match(outputs=outputs, expectations=expectations)


@scorer(name="non_empty")
def non_empty_scorer(
    *,
    inputs: dict[str, Any] | None = None,
    outputs: Any = None,
    expectations: dict[str, Any] | None = None,
) -> Feedback:
    """MLflow GenAI scorer verifying non-empty model output."""
    # Delegate non-empty verification to evaluate_non_empty for MLflow scoring.
    del inputs, expectations
    return evaluate_non_empty(outputs=outputs)
