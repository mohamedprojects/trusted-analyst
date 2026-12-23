"""Guard + execute in one call: the only path from generated SQL to the database."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from trusted_analyst.guardrails.sql_guard import (
    GuardrailUnavailableError,
    GuardrailViolation,
    SqlGuard,
)

if TYPE_CHECKING:
    from trusted_analyst.contracts import QueryResult, SqlExecutor


@dataclass(frozen=True)
class SqlRun:
    sql: str  # the SQL that actually ran (guarded, LIMIT forced)
    result: QueryResult
    guarded: bool


class GuardedSqlRunner:
    """Checks SQL with `SqlGuard`, then runs it through the read-only executor.

    With `enable_guardrails=False` (Experiment 4 only) the AST check is skipped, but the executor
    still runs the text as `analyst_ro` in a read-only transaction with a statement timeout and
    fetches at most `row_limit` rows.
    """

    def __init__(self, executor: SqlExecutor, guard: SqlGuard) -> None:
        self.executor = executor
        self.guard = guard

    @property
    def row_limit(self) -> int:
        return self.guard.row_limit

    def check_database(self) -> None:
        """Raise `SqlExecutionError(unavailable=True)` when the executor knows the database is
        out of reach. Executors without that check (test doubles) are taken as reachable."""
        check = getattr(self.executor, "check_reachable", None)
        if callable(check):
            check()

    def run(self, sql: str, *, enable_guardrails: bool = True) -> SqlRun:
        """Raise `GuardrailViolation` (blocked, nothing ran), `GuardrailUnavailableError` (the
        guard could not decide in time, nothing ran) or `SqlExecutionError` (the DB failed)."""
        if not enable_guardrails:
            result = self.executor.execute(sql, row_limit=self.row_limit)
            return SqlRun(sql=sql, result=result, guarded=False)
        decision = self.guard.check(sql)
        if decision.unavailable:
            raise GuardrailUnavailableError(decision.reason)
        if not decision.allowed or decision.sql is None:
            raise GuardrailViolation(decision.violations or ("rejected",))
        result = self.executor.execute(decision.sql, row_limit=self.row_limit)
        if decision.forced_limit and result.row_count >= self.row_limit and not result.truncated:
            result = result.model_copy(update={"truncated": True})
        return SqlRun(sql=decision.sql, result=result, guarded=True)


__all__ = ["GuardedSqlRunner", "SqlRun"]
