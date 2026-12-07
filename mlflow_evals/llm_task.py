"""Gemini prediction task runner instrumented for MLflow GenAI evaluation."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import mlflow
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

SYSTEM_INSTRUCTION = (
    "You are a concise, accurate assistant. "
    "When Context is provided, answer strictly from the Context and do not invent facts."
)


def extract_item_fields(item: Any) -> tuple[str, str | None]:
    """Extract ``(question, context)`` from a raw dataset case or MLflow record."""
    # Read question and optional context from MLflow inputs/expectations or raw dataset dicts.
    if isinstance(item, dict):
        if isinstance(item.get("inputs"), dict):
            raw_inputs = item["inputs"]
            question = str(raw_inputs.get("question", ""))
            raw_context = raw_inputs.get("context")
        else:
            raw_input = item.get("input", "")
            question = (
                str(raw_input.get("question", ""))
                if isinstance(raw_input, dict)
                else str(raw_input)
            )
            metadata = item.get("metadata")
            raw_context = (
                metadata.get("context")
                if isinstance(metadata, dict)
                else item.get("context")
            )
    else:
        raw_inputs_attr = getattr(item, "inputs", None)
        if isinstance(raw_inputs_attr, dict):
            question = str(raw_inputs_attr.get("question", ""))
            raw_context = raw_inputs_attr.get("context")
        else:
            raw_input = getattr(item, "input", "")
            question = (
                str(raw_input.get("question", ""))
                if isinstance(raw_input, dict)
                else str(raw_input)
            )
            metadata = getattr(item, "metadata", None)
            raw_context = (
                metadata.get("context")
                if isinstance(metadata, dict)
                else getattr(item, "context", None)
            )

    context = raw_context.strip() if isinstance(raw_context, str) and raw_context.strip() else None
    return question, context


def build_prompt(question: str, context: str | None) -> str:
    """Build the user prompt, attaching Context when present."""
    # Format the prompt with a Context block above the Question when context is provided.
    if context:
        return f"Context:\n{context}\n\nQuestion:\n{question}"
    return question


def extract_usage_details(response: Any) -> dict[str, int] | None:
    """Extract input, output, and total token counts from Gemini response metadata."""
    # Read prompt, candidate, and total token counts from Gemini usage_metadata if present.
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_token_count", None) or 0
    output_tokens = getattr(usage, "candidates_token_count", None) or 0
    total_tokens = getattr(usage, "total_token_count", None) or (prompt_tokens + output_tokens)
    return {
        "input": int(prompt_tokens),
        "output": int(output_tokens),
        "total": int(total_tokens),
    }


def _is_rate_limit_error(exc: Exception) -> bool:
    # Return True when an exception indicates an HTTP 429 or resource-exhausted error.
    if isinstance(exc, genai_errors.APIError):
        return exc.code == 429
    return "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)


class GeminiMLflowTask:
    """Callable Gemini task runner with rate-limit pacing and retry backoff."""

    def __init__(
        self,
        *,
        genai_client: genai.Client,
        model: str,
        temperature: float = 0.0,
        min_interval_seconds: float = 0.0,
        max_retries: int = 3,
        retry_base_seconds: float = 15.0,
    ) -> None:
        # Store Gemini client, model settings, and thread-safe rate-limiting state.
        self._genai = genai_client
        self.model = model
        self.temperature = temperature
        self.min_interval_seconds = min_interval_seconds
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self._rate_lock = threading.Lock()
        self._last_call_at = 0.0

    def _wait_for_rate_slot(self) -> None:
        # Sleep if needed so consecutive Gemini requests respect min_interval_seconds.
        if self.min_interval_seconds <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            elapsed = now - self._last_call_at
            if self._last_call_at > 0 and elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
            self._last_call_at = time.monotonic()

    def _generate_with_retry(self, prompt_text: str) -> Any:
        # Call Gemini with rate pacing and exponential backoff on rate-limit errors.
        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_slot()
            try:
                return self._genai.models.generate_content(
                    model=self.model,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=self.temperature,
                    ),
                )
            except Exception as exc:
                if attempt >= self.max_retries or not _is_rate_limit_error(exc):
                    raise
                time.sleep(self.retry_base_seconds * (2**attempt))
        raise RuntimeError("Unreachable retry loop exit")

    def predict(self, question: str, context: str | None = None) -> str:
        """Query Gemini for one question and optional context and return trimmed text."""
        # Build the prompt, invoke Gemini with retry handling, and return stripped text.
        clean_context = context.strip() if isinstance(context, str) and context.strip() else None
        prompt_text = build_prompt(question, clean_context)
        response = self._generate_with_retry(prompt_text)
        return str(response.text or "").strip()

    def __call__(self, question: str, context: str | None = None) -> str:
        """Allow calling the task instance directly with question and context."""
        # Delegate direct instance calls to predict for convenience.
        return self.predict(question=question, context=context)


def make_traced_predictor(task: GeminiMLflowTask) -> Callable[[str, str | None], str]:
    """Return an MLflow-traced predictor function compatible with ``mlflow.genai.evaluate``."""
    # Wrap GeminiMLflowTask in a plain traced function whose arguments match dataset inputs.

    @mlflow.trace(name="gemini-generate")
    def predict(question: str, context: str | None = None) -> str:
        # Execute the Gemini prediction inside an MLflow root trace span.
        return task.predict(question=question, context=context)

    return predict
