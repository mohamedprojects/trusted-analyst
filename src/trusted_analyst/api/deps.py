"""Dependency wiring. `get_agent` is THE switch between the stub and the real agent."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from trusted_analyst.config import get_settings

if TYPE_CHECKING:
    from collections.abc import Callable

    from trusted_analyst.contracts import Agent


def get_database_check() -> Callable[[], bool] | None:
    """What `/health` calls to see whether the warehouse answers; None with the stub agent."""
    settings = get_settings()
    if settings.api_use_stub_agent:
        return None
    from trusted_analyst.guardrails import database_reachable

    return lambda: database_reachable(settings)


@lru_cache(maxsize=1)
def get_agent() -> Agent:
    """Return the agent that serves `/ask` (one thread-safe instance per process).

    The real agent (`trusted_analyst.agent.create_agent`) by default. `API_USE_STUB_AGENT=true`
    serves the keyword stub instead (no database, no LLM): UI work and smoke checks only.
    """
    settings = get_settings()
    if settings.api_use_stub_agent:
        from trusted_analyst.api.stub import StubAgent

        return StubAgent()
    from trusted_analyst.agent import create_agent

    return create_agent(settings)
