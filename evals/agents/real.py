"""SINGLE import point for the real agent (in-process target).

Uses ONLY the pinned entry point `contracts.AGENT_FACTORY` ("module:function"), called as
`factory(settings)`. It must return a `contracts.Agent` (`ask(AskRequest) -> AgentAnswer`).
Per-request switches come from `AskRequest.config`, so one instance serves every experiment.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from trusted_analyst.config import Settings, get_settings
from trusted_analyst.contracts import AGENT_FACTORY

if TYPE_CHECKING:
    from collections.abc import Callable

    from trusted_analyst.contracts import Agent


class AgentUnavailableError(RuntimeError):
    """The pinned agent factory cannot be imported (the agent is not implemented yet)."""


def resolve_factory(spec: str) -> Callable[[Settings], Any]:
    """Import "module:attr". Raises AgentUnavailableError if the module or attribute is missing."""
    module_name, _, attr = spec.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise AgentUnavailableError(f"cannot import {module_name} for {spec}: {exc}") from exc
    factory = getattr(module, attr, None)
    if not callable(factory):
        raise AgentUnavailableError(f"{spec} does not exist yet")
    return factory  # type: ignore[no-any-return]


def load_real_agent_factory(settings: Settings | None = None) -> Callable[[], Agent]:
    factory = resolve_factory(AGENT_FACTORY)
    s = settings or get_settings()

    def make() -> Agent:
        agent: Agent = factory(s)
        return agent

    return make
