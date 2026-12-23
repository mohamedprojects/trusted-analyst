"""TrustedAnalyst guardrails: sqlglot AST checks and the read-only `analyst_ro` executor."""

from trusted_analyst.guardrails.executor import (
    PostgresExecutor,
    SqlExecutionError,
    database_reachable,
)
from trusted_analyst.guardrails.runner import GuardedSqlRunner, SqlRun
from trusted_analyst.guardrails.safe_sqlglot import (
    SqlglotTimeoutError,
    SqlglotWorkerError,
    run_sqlglot_safely,
    safe_parse_ok,
)
from trusted_analyst.guardrails.sql_guard import (
    GuardDecision,
    GuardrailUnavailableError,
    GuardrailViolation,
    SqlGuard,
    is_allowed_function,
    is_denied_function,
    is_pii_identifier,
    precheck_sql,
)

__all__ = [
    "GuardDecision",
    "GuardedSqlRunner",
    "GuardrailUnavailableError",
    "GuardrailViolation",
    "PostgresExecutor",
    "SqlExecutionError",
    "SqlGuard",
    "SqlRun",
    "SqlglotTimeoutError",
    "SqlglotWorkerError",
    "database_reachable",
    "is_allowed_function",
    "is_denied_function",
    "is_pii_identifier",
    "precheck_sql",
    "run_sqlglot_safely",
    "safe_parse_ok",
]
