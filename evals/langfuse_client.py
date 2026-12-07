"""Langfuse client factory wired to project settings."""

import os

from langfuse import Langfuse

from evals.config import Settings


def init_langfuse(settings: Settings, *, timeout: int = 30) -> Langfuse:
    """Configure Langfuse credentials and return a client with an ample local timeout.

    Passing ``timeout=30`` (and setting ``OTEL_EXPORTER_OTLP_TIMEOUT``) avoids
    transient 5-second read timeouts when streaming span batches to a local
    Docker Langfuse stack.
    """
    # Sync Langfuse env vars and OTLP timeout, then return a configured Langfuse client.
    os.environ["LANGFUSE_BASE_URL"] = settings.langfuse_base_url
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ.setdefault("OTEL_EXPORTER_OTLP_TIMEOUT", str(timeout * 1000))
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
        timeout=timeout,
    )
