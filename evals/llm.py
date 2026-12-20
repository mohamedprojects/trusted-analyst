"""SINGLE import point for the real `LLMClient` (used only by the faithfulness judge).

`trusted_analyst.agent.llm` is owned by the agent-engineer and may not exist yet. Names tried:
`get_llm_client`, `create_llm_client`, `build_llm_client`, called with a `Settings` (or no
argument). Returns None when the module/factory is missing OR the provider is `fake`: a fake
backend replays recorded agent responses and cannot judge, so faithfulness stays unscored
(never silently scored by a fake).
"""

from __future__ import annotations

import importlib
import inspect

from trusted_analyst.config import Settings, get_settings
from trusted_analyst.contracts import LLMClient, LLMProvider

FACTORY_NAMES = ("get_llm_client", "create_llm_client", "build_llm_client")


def get_real_llm_client(settings: Settings | None = None) -> LLMClient | None:
    s = settings or get_settings()
    if s.llm_provider is LLMProvider.FAKE:
        return None
    try:
        module = importlib.import_module("trusted_analyst.agent.llm")
    except ImportError:
        return None
    for name in FACTORY_NAMES:
        factory = getattr(module, name, None)
        if factory is None:
            continue
        client = factory(s) if inspect.signature(factory).parameters else factory()
        return client if isinstance(client, LLMClient) else None
    return None
