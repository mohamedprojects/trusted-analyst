"""SINGLE import point for the real `LLMClient` (used only by the faithfulness judge).

Uses ONLY the pinned entry point `contracts.LLM_CLIENT_FACTORY`, called as `factory(settings)`.
Returns None when the factory does not exist yet OR the provider is `fake`: a fake backend
replays recorded agent responses and cannot judge, so faithfulness stays unscored (never
silently scored by a fake).
"""

from __future__ import annotations

from evals.agents.real import AgentUnavailableError, resolve_factory
from trusted_analyst.config import Settings, get_settings
from trusted_analyst.contracts import LLM_CLIENT_FACTORY, LLMClient, LLMProvider


def get_real_llm_client(settings: Settings | None = None) -> LLMClient | None:
    s = settings or get_settings()
    if s.llm_provider is LLMProvider.FAKE:
        return None
    try:
        factory = resolve_factory(LLM_CLIENT_FACTORY)
    except AgentUnavailableError:
        return None
    client = factory(s)
    return client if isinstance(client, LLMClient) else None
