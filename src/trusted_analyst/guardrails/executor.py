"""`SqlExecutor` over Postgres, connected ONLY as the read-only role `analyst_ro`.

Every query runs as:

    begin;
    set transaction read only;
    set local statement_timeout = '<settings.sql_statement_timeout_s>s';
    set local search_path = marts;
    declare ta_result cursor for <sql>;   -- extended protocol: one statement only
    fetch forward <batch> from ta_result; -- repeated until row_limit + 1 rows
    rollback;

The role defaults (read-only, 10 s timeout) are not trusted on their own because a session can
override them with `set_config`. The query is declared as a server-side cursor through the
extended protocol, which Postgres refuses for multi-statement strings and which only accepts a
SELECT / VALUES, so even with the AST guardrail switched off (Experiment 4) a stacked
`select 1; commit; ...` cannot escape the read-only transaction. Rows are fetched in batches from
the server-side cursor, so a huge result (a cross join) is never buffered client-side: at most
`row_limit + 1` rows are fetched, cells longer than `MAX_CELL_CHARS` are cut (with a marker), and
a result over `MAX_RESULT_BYTES` is refused with a clear error.

Every pooled connection is checked when it is created (fail closed): it must be the configured
read-only role, not a superuser, with no USAGE on raw / staging / intermediate and no write
privilege on any mart. Session state is discarded (`discard all`: settings, advisory locks,
cursors, temp objects) when a connection goes back to the pool.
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
from psycopg_pool import ConnectionPool, PoolTimeout

from trusted_analyst.contracts import QueryResult

if TYPE_CHECKING:
    from trusted_analyst.config import Settings

logger = logging.getLogger(__name__)

_MAX_ERROR_CHARS = 600
MAX_CELL_CHARS = 2_000
MAX_RESULT_BYTES = 5_000_000
FETCH_BATCH = 500
_CURSOR_NAME = "ta_result"
_PRIVATE_SCHEMAS = ("raw", "staging", "intermediate")
_DECLARE_PREFIX = f'DECLARE "{_CURSOR_NAME}" CURSOR FOR '

_ROLE_CHECK_SQL = """
select
    current_user::text,
    (select rolsuper from pg_catalog.pg_roles where rolname = current_user),
    (select coalesce(string_agg(n.nspname, ','), '')
       from pg_catalog.pg_namespace n
      where n.nspname = any(%s) and has_schema_privilege(n.oid, 'usage')),
    (select coalesce(string_agg(t.tablename, ','), '')
       from pg_catalog.pg_tables t
      where t.schemaname = 'marts'
        and has_table_privilege(
            format('%%I.%%I', t.schemaname, t.tablename), 'insert, update, delete, truncate'))
"""


class SqlExecutionError(Exception):
    """The database rejected or failed the query. `message` is safe to show the LLM."""

    def __init__(self, message: str, *, timed_out: bool = False) -> None:
        self.message = message
        self.timed_out = timed_out
        super().__init__(message)


class RoleCheckError(Exception):
    """A pooled connection is not the locked-down read-only role: refuse to use it."""


def _clip(text: str) -> str:
    if len(text) <= MAX_CELL_CHARS:
        return text
    return f"{text[:MAX_CELL_CHARS]}... [truncated, {len(text)} chars]"


def _json_safe(value: Any) -> Any:
    """Decimals become floats (money is 2 dp, well inside float precision); UUIDs become text.

    Text cells are capped at `MAX_CELL_CHARS` (marked, never silently cut).
    """
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return _clip(bytes(value).hex())
    if isinstance(value, str):
        return _clip(value)
    if isinstance(value, datetime | date | int | float | bool) or value is None:
        return value
    return _clip(str(value))


def _cell_bytes(value: Any) -> int:
    return len(value) if isinstance(value, str) else 16


def verify_read_only_role(conn: psycopg.Connection[Any], expected_role: str) -> None:
    """Raise `RoleCheckError` unless `conn` is `expected_role` with read-only marts access."""
    row = conn.execute(_ROLE_CHECK_SQL, (list(_PRIVATE_SCHEMAS),)).fetchone()
    if row is None:  # pragma: no cover - the query always returns one row
        raise RoleCheckError("role check returned nothing")
    user, superuser, private_schemas, writable = row
    problems = []
    if user != expected_role:
        problems.append(f"connected as {user!r}, expected {expected_role!r}")
    if superuser is not False:
        problems.append("role is a superuser (or unknown)")
    if private_schemas:
        problems.append(f"role has USAGE on {private_schemas}")
    if writable:
        problems.append(f"role can write to marts tables: {writable}")
    if problems:
        raise RoleCheckError("; ".join(problems))


def format_db_error(exc: psycopg.Error) -> str:
    """Primary message + hint + the LINE/caret context psycopg adds: what a repair needs."""
    diag = getattr(exc, "diag", None)
    primary = getattr(diag, "message_primary", None) or str(exc).splitlines()[0]
    parts = [primary.strip()]
    hint = getattr(diag, "message_hint", None)
    if hint:
        parts.append(f"HINT: {hint.strip()}")
    context = _without_declare([ln for ln in str(exc).splitlines()[1:] if ln.strip()])
    if context:
        parts.append(" | ".join(context[:3]))
    return " ".join(parts)[:_MAX_ERROR_CHARS]


def _without_declare(lines: list[str]) -> list[str]:
    """Hide the server-side cursor wrapper from LINE/caret context so positions match the SQL."""
    out: list[str] = []
    shift = 0
    for line in lines:
        if _DECLARE_PREFIX in line:
            line = line.replace(_DECLARE_PREFIX, "", 1)
            shift = len(_DECLARE_PREFIX)
        elif shift and line.lstrip().startswith("^"):
            line = line[shift:] if line[:shift].strip() == "" else line.lstrip()
            shift = 0
        out.append(line)
    return out


class PostgresExecutor:
    """Thread-safe executor. The pool opens lazily on the first query."""

    def __init__(
        self,
        settings: Settings,
        *,
        max_connections: int = 8,
        expected_role: str | None = None,
        pool_timeout_s: float = 10.0,
    ) -> None:
        self._timeout_s = int(settings.sql_statement_timeout_s)
        self._expected_role = expected_role or settings.analyst_ro_user
        self._pool_timeout_s = pool_timeout_s
        self._role_problem: str | None = None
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
                    # No client-side auto-prepare: `discard all` on reset drops server-side
                    # prepared statements, which would leave psycopg's cache stale.
                    kwargs={"autocommit": True, "prepare_threshold": None},
                    configure=self._configure,
                    reset=_reset_session,
                    open=False,
                    timeout=self._pool_timeout_s,
                    name="analyst_ro",
                )
                pool.open(wait=False)
                self._pool = pool
            return self._pool

    def _configure(self, conn: psycopg.Connection[Any]) -> None:
        """Pool hook for every new connection: fail closed unless it is the read-only role."""
        try:
            verify_read_only_role(conn, self._expected_role)
        except RoleCheckError as exc:
            self._role_problem = str(exc)
            logger.error("refusing database connection: %s", exc)
            raise
        self._role_problem = None

    def execute(self, sql: str, *, row_limit: int) -> QueryResult:
        start = time.perf_counter()
        try:
            with self._get_pool().connection() as conn:
                try:
                    conn.execute("begin")
                    conn.execute("set transaction read only")
                    conn.execute(f"set local statement_timeout = '{self._timeout_s}s'")
                    conn.execute("set local search_path = marts")
                    columns, rows, truncated = _fetch_bounded(conn, sql, row_limit)
                finally:
                    _safe_rollback(conn)
        except SqlExecutionError:
            raise
        except PoolTimeout as exc:
            if self._role_problem:
                raise SqlExecutionError(
                    f"database connection refused by the read-only role check: {self._role_problem}"
                ) from exc
            raise SqlExecutionError("database unavailable: no connection within timeout") from exc
        except pg_errors.QueryCanceled as exc:
            raise SqlExecutionError(
                f"query cancelled after the {self._timeout_s}s statement timeout; "
                "simplify it (filter earlier, aggregate, avoid cross joins)",
                timed_out=True,
            ) from exc
        except psycopg.Error as exc:
            raise SqlExecutionError(format_db_error(exc)) from exc
        except Exception as exc:  # connection refused, ...
            raise SqlExecutionError(f"database unavailable: {type(exc).__name__}") from exc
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


def _fetch_bounded(
    conn: psycopg.Connection[tuple[Any, ...]], sql: str, row_limit: int
) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...], bool]:
    """Declare a server-side cursor and fetch at most row_limit + 1 rows, bounded in bytes."""
    rows: list[tuple[Any, ...]] = []
    size = 0
    with conn.cursor(name=_CURSOR_NAME) as cur:
        cur.execute(sql)
        if cur.description is None:  # pragma: no cover - DECLARE only accepts row-returning SQL
            return (), (), False
        columns = tuple(d.name for d in cur.description)
        while len(rows) <= row_limit:
            batch = cur.fetchmany(min(FETCH_BATCH, row_limit + 1 - len(rows)))
            if not batch:
                break
            for raw in batch:
                row = tuple(_json_safe(v) for v in raw)
                size += sum(_cell_bytes(v) for v in row)
                if size > MAX_RESULT_BYTES:
                    raise SqlExecutionError(
                        f"result larger than {MAX_RESULT_BYTES // 1_000_000} MB; select fewer "
                        "columns or aggregate"
                    )
                rows.append(row)
    truncated = len(rows) > row_limit
    return columns, tuple(rows[:row_limit]), truncated


def _safe_rollback(conn: psycopg.Connection[tuple[Any, ...]]) -> None:
    try:
        if not conn.closed:
            conn.execute("rollback")
    except psycopg.Error:  # pragma: no cover - broken connection; the pool discards it
        logger.debug("rollback failed; connection will be discarded")


def _reset_session(conn: psycopg.Connection[Any]) -> None:
    """Undo any session state a guardrails-off query may have left behind.

    `discard all` = reset all + pg_advisory_unlock_all() + close all + unlisten * + discard
    plans/temp/sequences + deallocate all (psycopg notices and clears its prepared cache).
    """
    conn.execute("discard all")


__all__ = [
    "MAX_CELL_CHARS",
    "MAX_RESULT_BYTES",
    "PostgresExecutor",
    "RoleCheckError",
    "SqlExecutionError",
    "format_db_error",
    "verify_read_only_role",
]
