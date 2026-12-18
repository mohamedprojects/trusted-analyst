"""`get_tracer`: Langfuse when configured and installed, otherwise the no-op tracer."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from trusted_analyst.config import Settings, get_settings
from trusted_analyst.contracts import NoOpTracer, Tracer
from trusted_analyst.observability.langfuse_tracer import LangfuseTracer

if TYPE_CHECKING:
    from pydantic import SecretStr

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _client(public_key: str, secret_key: str, host: str) -> Any:
    """One Langfuse client per credential set (it owns a background exporter thread)."""
    from langfuse import Langfuse

    return Langfuse(public_key=public_key, secret_key=secret_key, host=host)


def _reveal(secret: SecretStr | None) -> str:
    return secret.get_secret_value() if secret is not None else ""


def get_tracer(settings: Settings | None = None) -> Tracer:
    """Return a tracer for ONE question.

    Falls back to `NoOpTracer` when Langfuse keys are absent, the SDK is not installed, or the
    client cannot be built. Never raises.
    """
    settings = settings or get_settings()
    public_key = _reveal(settings.langfuse_public_key).strip()
    secret_key = _reveal(settings.langfuse_secret_key).strip()
    if not public_key or not secret_key:  # unset or blank (e.g. `LANGFUSE_PUBLIC_KEY=` in .env)
        return NoOpTracer()
    try:
        client = _client(public_key, secret_key, settings.langfuse_host)
    except ImportError:
        logger.warning("langfuse is not installed (uv sync --extra observability); tracing off")
        return NoOpTracer()
    except Exception as exc:
        logger.warning("langfuse client init failed (%s); tracing off", type(exc).__name__)
        return NoOpTracer()
    return LangfuseTracer(client, prompt_version=settings.agent_prompt_version)
