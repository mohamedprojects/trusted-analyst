"""TrustedAnalyst agent package.

`create_agent(settings)` is the pinned entry point (`contracts.AGENT_FACTORY`). Evals, the API
and the UI import only that name; everything else here is implementation detail.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from trusted_analyst.agent.core import TrustedAnalystAgent
from trusted_analyst.config import get_settings
from trusted_analyst.guardrails import GuardedSqlRunner, PostgresExecutor, SqlGuard
from trusted_analyst.semantic import MetricFlowSemanticLayer

if TYPE_CHECKING:
    from trusted_analyst.config import Settings


def create_agent(settings: Settings | None = None, *, warm_up: bool = True) -> TrustedAnalystAgent:
    """Build the production agent: analyst_ro executor, SQL guard, MetricFlow semantic layer.

    The instance is thread-safe and honours per-request `AgentRunConfig`. With `warm_up`, the
    MetricFlow engine loads in a background thread so the first question does not pay for it.
    """
    s = settings or get_settings()
    executor = PostgresExecutor(s)
    guard = SqlGuard(
        row_limit=s.sql_row_limit,
        allowed_catalogs=frozenset({s.postgres_db.lower()}),
    )
    runner = GuardedSqlRunner(executor, guard)
    semantic = MetricFlowSemanticLayer(runner=runner)
    agent = TrustedAnalystAgent(s, runner=runner, semantic=semantic)
    if warm_up:
        agent.warm_up(background=True)
    return agent


__all__ = ["TrustedAnalystAgent", "create_agent"]
