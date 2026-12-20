"""Dependency wiring. `get_agent` is THE switch between the stub and the real agent."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from trusted_analyst.api.stub import StubAgent

if TYPE_CHECKING:
    from trusted_analyst.contracts import Agent


@lru_cache(maxsize=1)
def get_agent() -> Agent:
    """Return the agent that serves `/ask`.

    TODO(orchestrator): replace the stub with the real agent, e.g.
    `from trusted_analyst.agent import build_agent; return build_agent(get_settings())`.
    """
    return StubAgent()
