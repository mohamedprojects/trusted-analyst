"""`SqlExecutor` over Postgres, connected ONLY as the read-only role `analyst_ro`.

Every query runs as:

    begin;
    set transaction read only;
    set local statement_timeout = '<settings.sql_statement_timeout_s>s';
    set local search_path = marts;
    <sql>                         -- extended protocol: one statement only
    rollback;

The role defaults (read-only, 10 s timeout) are not trusted on their own because a session can
override them with `set_config`. The query is sent through the extended protocol (`prepare=True`),
which Postgres refuses for multi-statement strings, so even with the AST guardrail switched off
(Experiment 4) a stacked `select 1; commit; ...` cannot escape the read-only transaction.
Connections come from a small thread-safe pool; session settings are reset when a connection is
returned. At most `row_limit + 1` rows are fetched, whatever the SQL says.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import UUID

import psycopg
from psycopg import errors as pg_errors
from psycopg_pool import ConnectionPool

from trusted_analyst.contracts import QueryResult

if TYPE_CHECKING:
    from trusted_analyst.config import Settings

logger = logging.getLogger(__name__)

_MAX_ERROR_CHARS = 600


class SqlExecutionError(Exception):
    """The database rejected or failed the query. `message` is safe to show the LLM."""

    def __init__(self, message: str, *, timed_out: bool = False) -> None:
        self.message = message
        self.timed_out = timed_out
        super().__init__(message)


def _json_safe(value: Any) -> Any:
    """Decimals become floats (money is 2 dp, well inside float precision); UUIDs become text."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value).hex()
    if isinstance(value, datetime | date | str | int | float | bool) or value is None:
        return value
    return str(value)


def format_db_error(exc: psycopg.Error) -> str:
    """Primary message + hint + the LINE/caret context psycopg adds: what a repair needs."""
    diag = getattr(exc, "diag", None)
    primary = getattr(diag, "message_primary", None) or str(exc).splitlines()[0]
    parts = [primary.strip()]
    hint = getattr(diag, "message_hint", None)
    if hint:
        parts.append(f"HINT: {hint.strip()}")
    context = [ln for ln in str(exc).splitlines()[1:] if ln.strip()]
    if context:
        parts.append(" | ".join(context[:3]))
    return " ".join(parts)[:_MAX_ERROR_CHARS]


class PostgresExecutor:
    """Thread-safe executor. The pool opens lazily on the first query."""

    def __init__(self, settings: Settings, *, max_connections: int = 8) -> None:
        self._timeout_s = int(settings.sql_statement_timeout_s)
        self._conninfo = psycopg.conninfo.make_conninfo(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.analyst_ro_user,
            password=settings.analyst_ro_password.get_secret_value(),
            connect_timeout=5,
            application_name="trusted_analyst_agent",
        )
        self._max_connections = max_connections
        self._pool: ConnectionPool[psycopg.Connection[tuple[Any, ...]]] | None = None
        self._lock = threading.Lock()

    @property
    def role(self) -> str:
        return str(psycopg.conninfo.conninfo_to_dict(self._conninfo).get("user"))

    def _get_pool(self) -> ConnectionPool[psycopg.Connection[tuple[Any, ...]]]:
        with self._lock:
            if self._pool is None:
                pool: ConnectionPool[psycopg.Connection[tuple[Any, ...]]] = ConnectionPool(
                    self._conninfo,
                    min_size=1,
                    max_size=self._max_connections,
                    kwargs={"autocommit": True},
                    reset=_reset_session,
                    open=False,
                    timeout=10.0,
                    name="analyst_ro",
                )
                pool.open(wait=False)
                self._pool = pool
            return self._pool

    def execute(self, sql: str, *, row_limit: int) -> QueryResult:
        start = time.perf_counter()
        try:
            with self._get_pool().connection() as conn:
                try:
                    conn.execute("begin")
                    conn.execute("set transaction read only")
                    conn.execute(f"set local statement_timeout = '{self._timeout_s}s'")
                    conn.execute("set local search_path = marts")
                    cur = conn.cursor()
                    cur.execute(sql, prepare=True)
                    if cur.description is None:
                        columns: tuple[str, ...] = ()
                        fetched: list[tuple[Any, ...]] = []
                    else:
                        columns = tuple(d.name for d in cur.description)
                        fetched = cur.fetchmany(row_limit + 1)
                finally:
                    _safe_rollback(conn)
        except pg_errors.QueryCanceled as exc:
            raise SqlExecutionError(
                f"query cancelled after the {self._timeout_s}s statement timeout; "
                "simplify it (filter earlier, aggregate, avoid cross joins)",
                timed_out=True,
            ) from exc
        except psycopg.Error as exc:
            raise SqlExecutionError(format_db_error(exc)) from exc
        except Exception as exc:  # pool timeout, connection refused, ...
            raise SqlExecutionError(f"database unavailable: {type(exc).__name__}") from exc
        truncated = len(fetched) > row_limit
        rows = tuple(tuple(_json_safe(v) for v in r) for r in fetched[:row_limit])
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None


def _safe_rollback(conn: psycopg.Connection[tuple[Any, ...]]) -> None:
    try:
        if not conn.closed:
            conn.execute("rollback")
    except psycopg.Error:  # pragma: no cover - broken connection; the pool discards it
        logger.debug("rollback failed; connection will be discarded")


def _reset_session(conn: psycopg.Connection[Any]) -> None:
    """Undo any session-level `set_config` a guardrails-off query may have made."""
    conn.execute("reset all")


__all__ = ["PostgresExecutor", "SqlExecutionError", "format_db_error"]
