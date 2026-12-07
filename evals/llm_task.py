"""Gemini task runner instrumented with Langfuse generation observations."""

from __future__ import annotations

import threading
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from langfuse import Langfuse

SYSTEM_INSTRUCTION = (
    "You are a concise, accurate assistant. "
    "When Context is provided, answer strictly from the Context and do not invent facts."
)


def extract_item_fields(item: Any) -> tuple[str, str | None]:
    """Extract ``(input_text, context)`` from a Langfuse DatasetItem or raw dict."""
    # Read the question text and optional context from a dataset item object or dict.
    if isinstance(item, dict):
        raw_input = item.get("input", "")
        metadata = item.get("metadata")
    else:
        raw_input = getattr(item, "input", "")
        metadata = getattr(item, "metadata", None)

    question = raw_input.get("question", "") if isinstance(raw_input, dict) else str(raw_input)
    context: str | None = None
    if isinstance(metadata, dict):
        raw_context = metadata.get("context")
        if isinstance(raw_context, str) and raw_context.strip():
            context = raw_context
    return question, context


def build_prompt(question: str, context: str | None) -> str:
    """Build the user prompt, attaching Context when present."""
    # Format the prompt with a Context block above the Question when context exists.
    if context:
        return f"Context:\n{context}\n\nQuestion:\n{question}"
    return question


def extract_usage_details(response: Any) -> dict[str, int] | None:
    """Convert Gemini usage_metadata into Langfuse ``usage_details``."""
    # Extract input, output, and total token counts from the Gemini response metadata.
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


class GeminiEvalTask:
    """Callable experiment task that queries Gemini and logs a Langfuse generation."""

    def __init__(
        self,
        *,
        genai_client: genai.Client,
        langfuse_client: Langfuse,
        model: str,
        temperature: float = 0.0,
        min_interval_seconds: float = 0.0,
        max_retries: int = 3,
        retry_base_seconds: float = 15.0,
    ) -> None:
        # Store Gemini/Langfuse clients, model settings, and thread-safe rate-limit state.
        self._genai = genai_client
        self._langfuse = langfuse_client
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

    def __call__(self, *, item: Any, **kwargs: Any) -> str:
        """Execute Gemini on one dataset item inside a Langfuse generation span."""
        # Run Gemini on one item, log inputs/outputs/tokens to Langfuse, and return text.
        question, context = extract_item_fields(item)
        prompt_text = build_prompt(question, context)

        with self._langfuse.start_as_current_observation(
            as_type="generation",
            name="gemini-generate",
            model=self.model,
            model_parameters={"temperature": self.temperature},
            input={"system": SYSTEM_INSTRUCTION, "prompt": prompt_text},
            metadata={"has_context": context is not None},
        ) as generation:
            response = self._generate_with_retry(prompt_text)
            output_text = (response.text or "").strip()
            generation.update(
                output=output_text,
                usage_details=extract_usage_details(response),
            )
            return output_text
