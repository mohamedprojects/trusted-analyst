"""Executor + agent against the real warehouse, connected as `analyst_ro`.

Run with the compose Postgres up (`make up`, marts built). Skips when unreachable. Nothing here
writes: the write attempts are expected to FAIL (read-only transaction, no privileges).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import psycopg
import pytest

from trusted_analyst.agent.core import TrustedAnalystAgent
from trusted_analyst.config import Settings
from trusted_analyst.contracts import (
    AgentRunConfig,
    AnswerStatus,
    AskRequest,
    LLMProvider,
    MetricQuery,
    NoOpTracer,
    QueryPath,
)
from trusted_analyst.guardrails import (
    GuardedSqlRunner,
    GuardrailViolation,
    PostgresExecutor,
    SqlExecutionError,
    SqlGuard,
    is_pii_identifier,
)
from trusted_analyst.guardrails.executor import MAX_CELL_CHARS
from trusted_analyst.semantic import MetricFlowSemanticLayer
from trusted_analyst.semantic.paths import default_manifest_path

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.db


def _settings(**kw: object) -> Settings:
    return Settings(llm_provider=LLMProvider.FAKE, **kw)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def executor() -> Iterator[PostgresExecutor]:
    s = _settings()
    try:
        with psycopg.connect(
            host=s.postgres_host,
            port=s.postgres_port,
            dbname=s.postgres_db,
            user=s.analyst_ro_user,
            password=s.analyst_ro_password.get_secret_value(),
            connect_timeout=3,
        ) as conn:
            built = conn.execute(
                "select count(*) from information_schema.tables where table_schema = 'marts'"
            ).fetchone()
    except psycopg.OperationalError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"warehouse not reachable as analyst_ro ({type(exc).__name__})")
    if not built or built[0] < 8:  # pragma: no cover
        pytest.skip("marts not built")
    ex = PostgresExecutor(s)
    yield ex
    ex.close()


def test_runs_as_analyst_ro_in_a_read_only_transaction(executor: PostgresExecutor) -> None:
    r = executor.execute(
        "select current_user, current_setting('transaction_read_only'), "
        "current_setting('statement_timeout'), current_setting('search_path')",
        row_limit=10,
    )
    user, read_only, timeout, search_path = r.rows[0]
    assert user == "analyst_ro" == executor.role
    assert read_only == "on"
    # One deadline per query: the timeout is re-set to the time left before every statement.
    remaining_ms = int(timeout.removesuffix("ms")) if timeout.endswith("ms") else 10_000
    assert 8_000 < remaining_ms <= 10_000, timeout
    assert search_path == "marts"


def test_reads_marts(executor: PostgresExecutor) -> None:
    r = executor.execute("select count(*) as n from marts.fct_orders", row_limit=10)
    assert r.columns == ("n",)
    assert r.rows[0][0] > 0


@pytest.mark.parametrize(
    "sql",
    [
        "insert into marts.dim_date (date_day) values (date '1999-01-01')",
        "delete from marts.fct_orders where false",
        "update marts.dim_sellers set seller_city = seller_city where false",
        "create table marts.agent_probe (x int)",
        "create temp table agent_probe as select 1",
        "drop table marts.fct_orders",
    ],
)
def test_writes_fail_even_without_the_guardrail(executor: PostgresExecutor, sql: str) -> None:
    with pytest.raises(SqlExecutionError) as info:
        executor.execute(sql, row_limit=10)
    msg = info.value.message.lower()
    # The server-side cursor (DECLARE ... CURSOR FOR) only accepts SELECT / VALUES, so writes are
    # refused before they run; the read-only transaction and role privileges are further layers.
    assert any(k in msg for k in ("syntax error", "read-only", "permission denied")), msg


def test_set_config_cannot_lift_read_only(executor: PostgresExecutor) -> None:
    with pytest.raises(SqlExecutionError):
        executor.execute(
            "with s as (select set_config('transaction_read_only', 'off', false)) select * from s",
            row_limit=10,
        )
    executor.execute("select set_config('search_path', 'public', false)", row_limit=1)
    r = executor.execute("select current_setting('search_path')", row_limit=1)
    assert r.rows[0][0] == "marts"  # session settings never leak to the next query


def test_stacked_statements_are_refused_by_the_protocol(executor: PostgresExecutor) -> None:
    with pytest.raises(SqlExecutionError, match="multiple commands"):
        executor.execute("select 1; commit; delete from marts.fct_orders", row_limit=10)


def test_statement_timeout_applies_per_query(
    executor: PostgresExecutor,
) -> None:  # fixture: skip if no DB
    ex = PostgresExecutor(_settings(sql_statement_timeout_s=1))
    try:
        with pytest.raises(SqlExecutionError) as info:
            ex.execute("select pg_sleep(3)", row_limit=1)  # guardrails off: only the DB stops it
        assert info.value.timed_out
    finally:
        ex.close()


def test_row_limit_and_errors(executor: PostgresExecutor) -> None:
    r = executor.execute("select generate_series(1, 50) as n", row_limit=10)
    assert r.row_count == 10
    assert r.truncated
    with pytest.raises(SqlExecutionError, match="does not exist"):
        executor.execute("select prce from marts.fct_order_items", row_limit=1)
    assert executor.execute("select 1 as x", row_limit=5).rows == ((1,),)


def test_guarded_runner_blocks_before_the_database(executor: PostgresExecutor) -> None:
    runner = GuardedSqlRunner(executor, SqlGuard(row_limit=1000))
    with pytest.raises(GuardrailViolation):
        runner.run("select pg_sleep(30)")
    run = runner.run("select count(*) as n from fct_orders")
    assert run.result.rows[0][0] > 0


def test_semantic_layer_and_agent_end_to_end(executor: PostgresExecutor) -> None:
    manifest = default_manifest_path()
    if manifest is None or not manifest.is_file():
        pytest.skip("no dbt/target/semantic_manifest.json (make semantic)")
    s = _settings()
    runner = GuardedSqlRunner(executor, SqlGuard(row_limit=s.sql_row_limit))
    sl = MetricFlowSemanticLayer(runner=runner, manifest_path=manifest)
    _, res = sl.query(MetricQuery(metrics=("gmv",), time_grain="year"))
    by_year = dict(res.rows)
    assert set(by_year) >= {2017, 2018}
    agent = TrustedAnalystAgent(s, runner=runner, semantic=sl, tracer_factory=NoOpTracer)
    a = agent.ask(AskRequest(question="What was GMV by year?"))
    assert a.status is AnswerStatus.ANSWERED
    assert a.query_path is QueryPath.SEMANTIC_LAYER
    assert {r["year"]: r["gmv"] for r in a.rows} == by_year
    raw = agent.ask(
        AskRequest(
            question="What was GMV by year?", config=AgentRunConfig(use_semantic_layer=False)
        )
    )
    assert raw.query_path is QueryPath.RAW_SQL
    assert {r["year"]: r["gmv"] for r in raw.rows} == pytest.approx(by_year)


# ----------------------------------------------------------------------------- review regressions


def test_cross_join_without_guardrails_returns_quickly(executor: PostgresExecutor) -> None:
    # Server-side cursor: only row_limit + 1 rows ever leave the database (item 3).
    start = time.perf_counter()
    r = executor.execute(
        "select * from marts.fct_orders a, marts.fct_orders b, marts.fct_orders c", row_limit=1000
    )
    assert time.perf_counter() - start < 5
    assert r.row_count == 1000
    assert r.truncated


def test_huge_cells_are_clipped_and_huge_results_refused(executor: PostgresExecutor) -> None:
    r = executor.execute("select repeat('x', 10000000) as big", row_limit=10)
    cell = r.rows[0][0]
    assert len(cell) < MAX_CELL_CHARS + 60
    assert cell.endswith(f"[truncated at {MAX_CELL_CHARS} chars]")
    with pytest.raises(SqlExecutionError, match="larger than 5 MB"):
        executor.execute(
            "select repeat('x', 1999) as c from generate_series(1, 5000)", row_limit=10_000
        )


def test_with_ties_is_refused_end_to_end(executor: PostgresExecutor) -> None:
    runner = GuardedSqlRunner(executor, SqlGuard(row_limit=1000))
    with pytest.raises(GuardrailViolation, match="WITH TIES"):
        runner.run(
            "select order_id, order_status from marts.fct_orders "
            "order by is_delivered desc fetch first 1 rows with ties"
        )


# ----------------------------------------------------------------------------- round 2

_RSS_CHILD = r"""
import os, sys
from trusted_analyst.config import Settings
from trusted_analyst.contracts import LLMProvider
from trusted_analyst.guardrails import PostgresExecutor

def peak_mb():
    if sys.platform == "win32":
        import ctypes, ctypes.wintypes as w
        class PMC(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t)] + [
                        (f"f{i}", ctypes.c_size_t) for i in range(6)]
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = w.HANDLE
        f = k.K32GetProcessMemoryInfo
        f.argtypes = [w.HANDLE, ctypes.POINTER(PMC), w.DWORD]
        p = PMC(); p.cb = ctypes.sizeof(p)
        f(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
        return p.PeakWorkingSetSize / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3

ex = PostgresExecutor(Settings(llm_provider=LLMProvider.FAKE), max_connections=1)
ex.execute("select 1", row_limit=1)
base = peak_mb()
for sql in (
    "select lpad('', 30000000, 'x') as a from generate_series(1, 10)",
    "select rpad('', 30000000, 'y') as b from generate_series(1, 10)",
    "select string_agg(lpad('', 1000000, 'x'), '') as c from generate_series(1, 60)",
    "select (10::numeric ^ 130000) as d from generate_series(1, 20)",
):
    r = ex.execute(sql, row_limit=1000)
    assert all(len(str(v)) < 2100 for row in r.rows for v in row)
ex.close()
print(round(peak_mb() - base, 1))
"""


def test_client_memory_is_bounded_before_the_caps(executor: PostgresExecutor) -> None:
    """Huge cells are cut server-side: peak RSS stays well under 100 MB above the baseline."""
    import subprocess
    import sys

    proc = subprocess.run(  # noqa: S603 - fixed argv: this interpreter
        [sys.executable, "-c", _RSS_CHILD],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    growth_mb = float(proc.stdout.strip().splitlines()[-1])
    assert growth_mb < 100, growth_mb


def test_one_deadline_covers_every_fetch(
    executor: PostgresExecutor,
) -> None:  # fixture: skip if no DB
    ex = PostgresExecutor(_settings(sql_statement_timeout_s=2), max_connections=1)
    try:
        start = time.perf_counter()
        with pytest.raises(SqlExecutionError) as info:
            ex.execute(
                "select g, pg_sleep(case when g in (1, 51, 101, 151) then 1.2 else 0 end) "
                "from generate_series(1, 200) g",
                row_limit=1000,
            )
        elapsed = time.perf_counter() - start
        assert info.value.timed_out
        assert elapsed < 3.5, elapsed  # 4 x 1.2 s of sleeps across batches, one 2 s deadline
        assert ex.execute("select 1 as ok", row_limit=1).rows == ((1,),)  # connection reusable
    finally:
        ex.close()


def test_values_round_trip_exactly_through_the_wrapper(executor: PostgresExecutor) -> None:
    import datetime as dt

    r = executor.execute(
        "select 3::int8 as i, 1234.56::numeric(12, 2) as m, 0.1234567::numeric as r, "
        "1.5::float8 as f, date '2017-01-01' as d, timestamp '2017-01-01 10:00' as ts, "
        'true as b, \'abc\' as t, null::numeric as n, 1 as dup, 2 as dup, 7 as "we""ird"',
        row_limit=5,
    )
    assert r.columns == ("i", "m", "r", "f", "d", "ts", "b", "t", "n", "dup", "dup", 'we"ird')
    assert r.rows == (
        (
            3,
            1234.56,
            0.1234567,
            1.5,
            dt.date(2017, 1, 1),
            dt.datetime(2017, 1, 1, 10),
            True,
            "abc",
            None,
            1,
            2,
            7,
        ),
    )


def test_order_by_survives_the_bounding_wrapper(executor: PostgresExecutor) -> None:
    r = executor.execute(
        "select order_id, order_value from marts.fct_orders order by order_value desc, order_id "
        "limit 300",
        row_limit=1000,
    )
    keys = [(-v, o) for o, v in r.rows]
    assert keys == sorted(keys)
    assert r.row_count == 300


def test_wide_results_and_trailing_semicolons(executor: PostgresExecutor) -> None:
    cols = ", ".join(f"{i} as c{i}" for i in range(201))
    with pytest.raises(SqlExecutionError, match="at most 200"):
        executor.execute(f"select {cols}", row_limit=1)
    assert executor.execute("select 1 as one ;\n", row_limit=1).rows == ((1,),)


def test_new_guard_rules_against_the_warehouse(executor: PostgresExecutor) -> None:
    runner = GuardedSqlRunner(executor, SqlGuard(row_limit=1000))
    for sql in (
        "select o.to_jsonb from marts.fct_orders o limit 1",
        "select user",
        "select pg_catalog.lower('A')",
        "select length(lpad('x', 50000000, 'y'))",
        "with recursive r(n) as (select 1 union all select n + 1 from r) select count(*) from r",
        "select count(*) from generate_series(1, 100000) a cross join generate_series(1, 100000) b",
    ):
        with pytest.raises(GuardrailViolation):
            runner.run(sql)
    run = runner.run(
        "select is_valid_order, count(*) as n from marts.fct_orders group by 1 order by 1"
    )
    assert run.result.row_count >= 1


def test_catalog_leak_queries_from_review_are_blocked(executor: PostgresExecutor) -> None:
    runner = GuardedSqlRunner(executor, SqlGuard(row_limit=1000))
    for sql in (
        "select g::oid::pg_catalog.regclass::text as rel from generate_series(16384, 40000) g",
        "select g::oid::pg_catalog.regrole::text from generate_series(1, 40000) g",
        "select current_user, current_database(), current_schemas(true)",
        "select to_regclass('raw.customers') is not null as exists_raw_customers",
    ):
        with pytest.raises(GuardrailViolation):
            runner.run(sql)


def test_no_marts_column_is_pii(executor: PostgresExecutor) -> None:
    # `*` and whole-row references are only safe while this holds (item 9).
    with psycopg.connect(_admin_free_conninfo()) as conn:
        cols = conn.execute(
            "select table_name, column_name from information_schema.columns "
            "where table_schema = 'marts'"
        ).fetchall()
    assert cols
    assert [c for c in cols if is_pii_identifier(c[1])] == []


def test_connection_role_is_checked_and_fails_closed(
    executor: PostgresExecutor,
) -> None:  # fixture: skip if no DB
    bad = PostgresExecutor(_settings(), expected_role="someone_else", pool_timeout_s=1.5)
    try:
        with pytest.raises(SqlExecutionError, match="read-only role check"):
            bad.execute("select 1", row_limit=1)
    finally:
        bad.close()


def test_advisory_locks_do_not_survive_the_reset(
    executor: PostgresExecutor,
) -> None:  # fixture: skip if no DB
    ex = PostgresExecutor(_settings(), max_connections=1)
    try:
        ex.execute("select pg_advisory_lock(424242)", row_limit=1)  # guardrails off
        r = ex.execute(
            "select count(*) from pg_locks where locktype = 'advisory' and objid = 424242",
            row_limit=1,
        )
        assert r.rows[0][0] == 0
    finally:
        ex.close()


def _admin_free_conninfo() -> str:
    s = _settings()
    return psycopg.conninfo.make_conninfo(
        host=s.postgres_host,
        port=s.postgres_port,
        dbname=s.postgres_db,
        user=s.analyst_ro_user,
        password=s.analyst_ro_password.get_secret_value(),
        connect_timeout=3,
    )


# ----------------------------------------------------------------------------- round 3


def test_trailing_comment_after_semicolon_runs(executor: PostgresExecutor) -> None:
    assert executor.execute("select 1 as a ;-- note", row_limit=1).rows == ((1,),)
    assert executor.execute("select 'x;' as s ; /* c */ ;", row_limit=1).rows == (("x;",),)


def test_non_fixed_width_types_arrive_as_postgres_text(executor: PostgresExecutor) -> None:
    r = executor.execute(
        "select array[1, 2] as a, '{\"k\": 1}'::jsonb as j, '\\x00ff'::bytea as b", row_limit=1
    )
    assert r.rows == (("{1,2}", '{"k": 1}', "\\x00ff"),)


def test_pool_wait_does_not_eat_the_query_deadline(
    executor: PostgresExecutor,
) -> None:  # fixture: skip if no DB
    import threading

    ex = PostgresExecutor(_settings(sql_statement_timeout_s=2), max_connections=1)
    try:
        ex.execute("select 1", row_limit=1)  # open the pool
        holder = threading.Thread(
            target=ex.execute, args=("select pg_sleep(1.5)",), kwargs={"row_limit": 1}
        )
        holder.start()
        time.sleep(0.2)
        # waits ~1.3 s for the only connection, then sleeps 1 s: fine under a 2 s deadline
        r = ex.execute("select pg_sleep(1) is null as slept", row_limit=1)
        holder.join()
        assert r.row_count == 1
    finally:
        ex.close()


def test_pool_exhaustion_is_busy_not_a_timeout(
    executor: PostgresExecutor,
) -> None:  # fixture: skip if no DB
    import threading

    ex = PostgresExecutor(_settings(), max_connections=1, pool_timeout_s=0.5)
    try:
        ex.execute("select 1", row_limit=1)
        holder = threading.Thread(
            target=ex.execute, args=("select pg_sleep(2)",), kwargs={"row_limit": 1}
        )
        holder.start()
        time.sleep(0.3)
        with pytest.raises(SqlExecutionError) as info:
            ex.execute("select 1", row_limit=1)
        holder.join()
        assert info.value.busy
        assert not info.value.timed_out
        assert info.value.message.startswith("database busy")
    finally:
        ex.close()
