"""SINGLE import point for the real agent (in-process target).

`trusted_analyst.agent` will expose a factory later. This module is the only place in `evals/`
that imports it, so wiring is a one-line change. Names tried, in order: `create_agent`,
`build_agent`, `get_agent` in `trusted_analyst.agent`. The factory is called as
`factory(settings)` (or `factory()` if it takes no argument) and must return an object with
`ask(AskRequest) -> AgentAnswer` (contracts.Agent). Per-request switches come from
`AskRequest.config`, so one instance can serve every experiment.
"""

from __future__ import annotations

import importlib
import inspect
from typing import TYPE_CHECKING

from trusted_analyst.config import Settings, get_settings

if TYPE_CHECKING:
    from collections.abc import Callable

    from trusted_analyst.contracts import Agent

FACTORY_NAMES = ("create_agent", "build_agent", "get_agent")


class AgentUnavailableError(RuntimeError):
    """The real agent package does not expose a factory (yet)."""


def load_real_agent_factory(settings: Settings | None = None) -> Callable[[], Agent]:
    try:
        module = importlib.import_module("trusted_analyst.agent")
    except ImportError as exc:  # pragma: no cover - the package always imports today
        raise AgentUnavailableError(f"cannot import trusted_analyst.agent: {exc}") from exc
    for name in FACTORY_NAMES:
        factory = getattr(module, name, None)
        if factory is None:
            continue
        s = settings or get_settings()
        takes_args = bool(inspect.signature(factory).parameters)

        def make(
            factory: Callable[..., Agent] = factory, takes_args: bool = takes_args, s: Settings = s
        ) -> Agent:
            return factory(s) if takes_args else factory()

        return make
    raise AgentUnavailableError(
        "trusted_analyst.agent exposes none of "
        f"{FACTORY_NAMES}; use --agent oracle|refuse-all|stub, or --target http"
    )
