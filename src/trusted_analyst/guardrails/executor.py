"""`SqlExecutor` over Postgres, connected ONLY as the read-only role `analyst_ro`.

Every query runs as:

    begin;
    set transaction read only;
    set local search_path = marts;
    set local statement_timeout = '<remaining>ms';  -- before EVERY statement below
    declare ta_probe cursor for <sql>;               -- extended protocol: one statement only
    close ta_probe;                                  -- (only its column types were needed)
    declare ta_result cursor for
        select c1 as "col_a", left(c2::text, 2001) as "col_b", ...
        from (<sql>) as _ta(c1, c2, ...);
    fetch forward <batch> from ta_result;            -- repeated until row_limit + 1 rows
    rollback;

Defences, in order:

* The role defaults (read-only, timeout) are not trusted alone: a session can override them with
  `set_config`. The query is declared as a server-side cursor through the extended protocol,
  which Postgres refuses for multi-statement strings and which only accepts SELECT / VALUES, so
  even with the AST guardrail switched off (Experiment 4) a stacked `select 1; commit; ...` cannot
  escape the read-only transaction.
* ONE deadline per query, started once a pooled connection is in hand (waiting for the pool is
  bounded separately and reported as "database busy", never as a query timeout):
  `statement_timeout` applies per statement, so it is re-set to the time left before every
  DECLARE / FETCH, and the query is cancelled once the deadline passes.
* Client memory is bounded BEFORE data crosses the wire. The probe cursor gives the column types
  without running the query. Fixed-width types (integers, floats, booleans, dates, timestamps,
  intervals, uuids) pass through unchanged. Every other column is cut server-side to
  `MAX_CELL_CHARS + 1` characters of its text form. That includes numeric, which can hold
  131,072 digits: it is parsed back to an exact `Decimal` on the client, and `_json_safe` then
  turns it into a float exactly as before (money is 2 dp, well inside float precision). Rows
  are fetched in small batches sized by column count, at most `row_limit + 1` in total, and a
  result over `MAX_RESULT_BYTES` is refused with a clear error. The outer projection keeps the
  inner query's row order: Postgres runs it as a plain subquery scan with no sort, join or
  aggregate above it.
* Representation change from the wrapper: arrays, json/jsonb, bytea, records and other
  non-fixed-width types now arrive as their Postgres TEXT form (`{1,2}`, `{"a": 1}`, `\x00ff`)
  instead of psycopg-adapted Python lists / dicts / bytes. Text, varchar and unknown-literal
  columns are unchanged (they were text already).
* Trailing semicolons and comments are cut with the sqlglot tokenizer (on the large-stack
  worker) so `select 1 ;-- note` can be nested in the wrapper, and LINE numbers in errors from
  the wrapper are mapped back to the caller's SQL.

Every pooled connection is checked when it is created (fail closed). It must be the configured
read-only role, not a superuser, with no USAGE on raw / staging / intermediate and no write
privilege on any mart. Session state is discarded (`discard all`: settings, advisory locks,
cursors, temp objects) when a connection goes back to the pool.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import UUID

import psycopg
from psycopg import errors as pg_errors
from psycopg_pool import ConnectionPool, PoolTimeout
from sqlglot import TokenType
from sqlglot.dialects.dialect import Dialect

from trusted_analyst.contracts import QueryResult
from trusted_analyst.guardrails.safe_sqlglot import SqlglotWorkerError, run_sqlglot_safely

if TYPE_CHECKING:
    from trusted_analyst.config import Settings

logger = logging.getLogger(__name__)

_MAX_ERROR_CHARS = 600
MAX_CELL_CHARS = 2_000
MAX_RESULT_BYTES = 5_000_000
MAX_COLUMNS = 200
FETCH_BATCH = 50
_BATCH_BYTES = 8_000_000  # worst case per fetched batch: rows x columns x 4-byte chars
_CURSOR_NAME = "ta_result"
_PROBE_NAME = "ta_probe"
_PRIVATE_SCHEMAS = ("raw", "staging", "intermediate")
_DECLARE_PREFIXES = tuple(f'DECLARE "{name}" CURSOR FOR ' for name in (_PROBE_NAME, _CURSOR_NAME))

# Fixed-width output types that pass through the bounding wrapper unchanged (pg_type oids).
_FIXED_WIDTH_OIDS = frozenset(
    {
        16,  # bool
        20,
        21,
        23,
        26,  # int8, int2, int4, oid
        700,
        701,  # float4, float8
        1082,
        1083,
        1114,
        1184,
        1186,
        1266,  # date, time, timestamp, timestamptz, interval, timetz
        2950,  # uuid
    }
)
_NUMERIC_OID = 1700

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

    def __init__(
        self,
        message: str,
        *,
        timed_out: bool = False,
        busy: bool = False,
        unavailable: bool = False,
    ) -> None:
        self.message = message
        self.unavailable = unavailable  # the database cannot be reached: no query will work
        self.timed_out = timed_out
        self.busy = busy  # no pooled connection in time: nothing ran, retrying may work
        super().__init__(message)


class RoleCheckError(Exception):
    """A pooled connection is not the locked-down read-only role: refuse to use it."""


def _clip(text: str) -> str:
    if len(text) <= MAX_CELL_CHARS:
        return text
    return f"{text[:MAX_CELL_CHARS]}... [truncated at {MAX_CELL_CHARS} chars]"


def _numeric_from_text(value: Any) -> Any:
    """A numeric column arrives as (bounded) text: parse it back exactly, or keep the clip."""
    if not isinstance(value, str) or len(value) > MAX_CELL_CHARS:
        return value
    try:
        return Decimal(value)
    except ArithmeticError:  # pragma: no cover - Postgres numeric text always parses
        return value


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def bounded_select(sql: str, columns: list[tuple[str, int]]) -> str:
    """Wrap `sql` so every non-fixed-width column is cut server-side (see module docstring)."""
    projections = []
    for i, (name, oid) in enumerate(columns, start=1):
        ref = f"c{i}"
        expr = ref if oid in _FIXED_WIDTH_OIDS else f"left({ref}::text, {MAX_CELL_CHARS + 1})"
        projections.append(f"{expr} as {_quote_ident(name)}")
    aliases = ", ".join(f"c{i}" for i in range(1, len(columns) + 1))
    return f"select {', '.join(projections)}\nfrom (\n{sql}\n) as _ta({aliases})"


_WRAPPER_LINES = 2  # `bounded_select` puts the caller's SQL on line 3


def _strip_statement_end(sql: str) -> str:
    """Drop trailing semicolons, comments and whitespace so the query can be nested.

    Uses the sqlglot tokenizer on the large-stack worker: everything after the last token that
    is not a semicolon goes. Untokenizable text falls back to stripping plain semicolons (the
    database then reports the real error).
    """
    try:
        return run_sqlglot_safely(_cut_after_last_token, sql)
    except SqlglotWorkerError:
        out = sql.strip()
        while out.endswith(";"):
            out = out[:-1].rstrip()
        return out


def _cut_after_last_token(sql: str) -> str:
    tokens = Dialect.get_or_raise("postgres").tokenize(sql)
    last = next((t for t in reversed(tokens) if t.token_type is not TokenType.SEMICOLON), None)
    return sql[: last.end + 1].strip() if last is not None else ""


_LINE_RE = re.compile(r"^LINE (\d+):")


def _shift_line_numbers(lines: list[str], offset: int) -> list[str]:
    """Map `LINE n:` context from the wrapper back to the caller's SQL, which starts `offset`
    lines down. Context pointing into the wrapper itself is dropped with its caret line; a
    shorter line number shifts the caret left by the same number of characters."""
    if not offset:
        return lines
    out: list[str] = []
    caret_shift: int | None = 0  # None: drop the next caret line
    for line in lines:
        match = _LINE_RE.match(line)
        if match:
            number = int(match.group(1)) - offset
            if number < 1:
                caret_shift = None
                continue
            caret_shift = len(match.group(1)) - len(str(number))
            out.append(f"LINE {number}:{line[match.end() :]}")
            continue
        if line.lstrip().startswith("^"):
            if caret_shift is None:
                caret_shift = 0
                continue
            line = line[caret_shift:] if line[:caret_shift].strip() == "" else line
        out.append(line)
    return out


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


def format_db_error(exc: psycopg.Error, *, line_offset: int = 0) -> str:
    """Primary message + hint + the LINE/caret context psycopg adds: what a repair needs.

    `line_offset`: how many lines above the caller's SQL the executed text had (the wrapper).
    """
    diag = getattr(exc, "diag", None)
    primary = getattr(diag, "message_primary", None) or str(exc).splitlines()[0]
    parts = [primary.strip()]
    hint = getattr(diag, "message_hint", None)
    if hint:
        parts.append(f"HINT: {hint.strip()}")
    context = _shift_line_numbers(
        _without_declare([ln for ln in str(exc).splitlines()[1:] if ln.strip()]), line_offset
    )
    if context:
        parts.append(" | ".join(context[:3]))
    return " ".join(parts)[:_MAX_ERROR_CHARS]


def _without_declare(lines: list[str]) -> list[str]:
    """Hide the server-side cursor wrapper from LINE/caret context so positions match the SQL."""
    out: list[str] = []
    shift = 0
    for line in lines:
        prefix = next((p for p in _DECLARE_PREFIXES if p in line), None)
        if prefix is not None:
            line = line.replace(prefix, "", 1)
            shift = len(prefix)
        elif shift and line.lstrip().startswith("^"):
            line = line[shift:] if line[:shift].strip() == "" else line.lstrip()
            shift = 0
        out.append(line)
    return out


def _conninfo(settings: Settings, *, connect_timeout_s: int) -> str:
    return psycopg.conninfo.make_conninfo(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.analyst_ro_user,
        password=settings.analyst_ro_password.get_secret_value(),
        connect_timeout=connect_timeout_s,
        application_name="trusted_analyst_agent",
    )


def _reachable(conninfo: str) -> bool:
    try:
        psycopg.connect(conninfo).close()
    except psycopg.Error:
        return False
    return True


def database_reachable(settings: Settings) -> bool:
    """Whether the read-only role can connect right now (health checks). Runs no query."""
    return _reachable(_conninfo(settings, connect_timeout_s=2))


def _connection_lost(exc: psycopg.Error) -> bool:
    """The server went away (no SQLSTATE, class 08) or is shutting down / starting (57P0x)."""
    state = exc.sqlstate
    return isinstance(exc, psycopg.OperationalError) and (
        state is None or state.startswith(("08", "57P0"))
    )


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
        self._conninfo = _conninfo(settings, connect_timeout_s=5)
        self._connected = False  # False until a query got a connection, and after an outage
        self._max_connections = max_connections
        self._pool: ConnectionPool[psycopg.Connection[tuple[Any, ...]]] | None = None
        self._lock = threading.Lock()
        self._in_use = 0  # connections currently checked out by execute()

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
                    # Replace connections that died in the pool (database restart) before use.
                    check=ConnectionPool.check_connection,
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

    def check_reachable(self) -> None:
        """Raise `SqlExecutionError(unavailable=True)` if the database cannot be reached. Free
        once a query has worked, until a connection is lost again."""
        if not self._connected and not _reachable(self._conninfo):
            raise self._unavailable_error()

    def execute(self, sql: str, *, row_limit: int) -> QueryResult:
        start = time.perf_counter()
        # The pool keeps retrying a dead database until its timeout; one direct attempt fails fast.
        self.check_reachable()
        try:
            with self._get_pool().connection() as conn:
                self._connected = True
                deadline = time.monotonic() + self._timeout_s  # pool wait is not query time
                with self._lock:
                    self._in_use += 1
                try:
                    conn.execute("begin")
                    conn.execute("set transaction read only")
                    conn.execute("set local search_path = marts")
                    columns, rows, truncated = _fetch_bounded(conn, sql, row_limit, deadline)
                finally:
                    with self._lock:
                        self._in_use -= 1
                    _safe_rollback(conn)
        except _DeadlineExceededError as exc:
            raise self._timeout_error() from exc
        except SqlExecutionError:
            raise
        except PoolTimeout as exc:
            if self._role_problem:
                raise SqlExecutionError(
                    f"database connection refused by the read-only role check: {self._role_problem}"
                ) from exc
            if not self._has_live_connections():
                self._connected = False
                raise self._unavailable_error() from exc
            raise SqlExecutionError(
                f"database busy: no free connection within {self._pool_timeout_s:g}s; nothing "
                "ran, try again",
                busy=True,
            ) from exc
        except pg_errors.QueryCanceled as exc:
            raise self._timeout_error() from exc
        except psycopg.Error as exc:
            if _connection_lost(exc):
                self._connected = False
                raise SqlExecutionError(
                    "database unavailable: the connection was lost", unavailable=True
                ) from exc
            raise SqlExecutionError(format_db_error(exc)) from exc
        except Exception as exc:  # connection refused, ...
            raise SqlExecutionError(
                f"database unavailable: {type(exc).__name__}", unavailable=True
            ) from exc
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )

    def _has_live_connections(self) -> bool:
        """True when other requests hold connections (the pool is busy); False when nobody does
        and still none was handed out (the database is down or refuses us)."""
        with self._lock:
            return self._in_use > 0

    @staticmethod
    def _unavailable_error() -> SqlExecutionError:
        return SqlExecutionError(
            "database unavailable: cannot connect to the warehouse; nothing ran", unavailable=True
        )

    def _timeout_error(self) -> SqlExecutionError:
        return SqlExecutionError(
            f"query cancelled after the {self._timeout_s}s statement timeout; "
            "simplify it (filter earlier, aggregate, avoid cross joins)",
            timed_out=True,
        )

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None


class _DeadlineExceededError(Exception):
    """The per-query deadline passed between statements."""


def _set_remaining_timeout(conn: psycopg.Connection[tuple[Any, ...]], deadline: float) -> None:
    remaining_ms = int((deadline - time.monotonic()) * 1000)
    if remaining_ms <= 0:
        raise _DeadlineExceededError
    conn.execute(f"set local statement_timeout = '{remaining_ms}ms'")


def _batch_size(n_columns: int) -> int:
    worst_row = max(1, n_columns) * (MAX_CELL_CHARS + 1) * 4
    return max(1, min(FETCH_BATCH, _BATCH_BYTES // worst_row))


def _fetch_bounded(
    conn: psycopg.Connection[tuple[Any, ...]], sql: str, row_limit: int, deadline: float
) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...], bool]:
    """Probe the column types, declare the bounding wrapper, fetch <= row_limit + 1 rows."""
    sql = _strip_statement_end(sql)
    _set_remaining_timeout(conn, deadline)
    with conn.cursor(name=_PROBE_NAME) as probe:
        probe.execute(sql)  # DECLARE plans the query; the describe step gives the types
        if probe.description is None:  # pragma: no cover - DECLARE only accepts row queries
            return (), (), False
        described = [(d.name, int(d.type_code)) for d in probe.description]
    if not described:
        return (), (), False
    if len(described) > MAX_COLUMNS:
        raise SqlExecutionError(
            f"query returns {len(described)} columns; select at most {MAX_COLUMNS}"
        )
    columns = tuple(name for name, _ in described)
    numeric = [oid == _NUMERIC_OID for _, oid in described]
    batch_size = _batch_size(len(described))
    rows: list[tuple[Any, ...]] = []
    size = 0
    _set_remaining_timeout(conn, deadline)
    with conn.cursor(name=_CURSOR_NAME) as cur:
        try:
            cur.execute(bounded_select(sql, described))
        except pg_errors.QueryCanceled:
            raise
        except psycopg.Error as exc:  # the caller's SQL starts _WRAPPER_LINES lines down
            raise SqlExecutionError(format_db_error(exc, line_offset=_WRAPPER_LINES)) from exc
        while len(rows) <= row_limit:
            _set_remaining_timeout(conn, deadline)
            batch = cur.fetchmany(min(batch_size, row_limit + 1 - len(rows)))
            if not batch:
                break
            for raw in batch:
                row = tuple(
                    _json_safe(_numeric_from_text(v) if is_num else v)
                    for v, is_num in zip(raw, numeric, strict=True)
                )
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
    "MAX_COLUMNS",
    "MAX_RESULT_BYTES",
    "PostgresExecutor",
    "RoleCheckError",
    "SqlExecutionError",
    "bounded_select",
    "format_db_error",
    "verify_read_only_role",
]
