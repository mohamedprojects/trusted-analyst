"""Regression tests for the third review round (items 1, 3, 4, 6, 7)."""

# ruff: noqa: S608 - the SQL here is built from constants to exercise the guard, never executed

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from tests.unit.agent.conftest import FakeExecutor
from trusted_analyst.config import Settings
from trusted_analyst.contracts import LLMProvider
from trusted_analyst.guardrails import (
    GuardedSqlRunner,
    GuardrailUnavailableError,
    GuardrailViolation,
    PostgresExecutor,
    SqlExecutionError,
    SqlGuard,
)
from trusted_analyst.guardrails import executor as ex_mod
from trusted_analyst.guardrails import safe_sqlglot as ss
from trusted_analyst.guardrails import sql_guard as guard_mod
from trusted_analyst.guardrails.sql_guard import STRUCTURE_CAPS

GUARD = SqlGuard(row_limit=1000)
TABLES = [
    "fct_orders",
    "fct_order_items",
    "fct_payments",
    "fct_reviews",
    "dim_customers",
    "dim_sellers",
    "dim_products",
    "dim_date",
]


def _natural(n: int) -> str:
    return "select * from marts.fct_orders t0 " + " ".join(
        f"natural join marts.fct_orders t{i}" for i in range(1, n)
    )


# ===================================================== item 1a: bounded work before `qualify`


def test_natural_joins_are_rejected_before_any_resolution() -> None:
    d = GUARD.check("select * from marts.fct_orders a natural join marts.fct_reviews b")
    assert not d.allowed
    assert "NATURAL JOIN is not allowed" in d.reason
    start = time.perf_counter()
    d = GUARD.check(_natural(559))  # ~19.5k chars: 28 s+ in qualify before the caps
    assert time.perf_counter() - start < 2
    assert "table references" in d.reason


@pytest.mark.parametrize(
    ("sql", "fragment"),
    [
        (
            "select * from marts.fct_orders t0 "
            + " ".join(f"join marts.fct_orders t{i} using (order_id)" for i in range(1, 6)),
            "USING joins",
        ),
        (
            "select * from marts.fct_orders t0 "
            + " ".join(
                f"join marts.fct_orders t{i} on t{i}.order_id = t0.order_id" for i in range(1, 18)
            ),
            "17 joins",
        ),
        (" union all ".join(["select order_id from marts.fct_orders"] * 18), "set operations"),
        ("select " + ", ".join(["*"] * 9) + " from marts.fct_orders", "* expansions"),
        (
            "with "
            + ", ".join(
                ["c0 as (select order_id from marts.fct_orders)"]
                + [f"c{i} as (select order_id from c{i - 1})" for i in range(1, 17)]
            )
            + " select order_id from c16",
            "17 CTEs",
        ),
        (
            "select 1 as x from marts.fct_orders o where "
            + " and ".join(
                f"exists (select 1 as y from marts.fct_orders p{i} where p{i}.order_id = "
                "o.order_id)"
                for i in range(33)
            ),
            "table references",
        ),
    ],
)
def test_structure_caps(sql: str, fragment: str) -> None:
    d = GUARD.check(sql)
    assert not d.allowed
    assert "query too complex" in d.reason
    assert fragment in d.reason


def _at_caps() -> dict[str, str]:
    """The most expensive allowed shape for each cap (all must pass the guard)."""
    joins_on = "select * from marts.fct_orders t0 " + " ".join(
        f"join marts.{TABLES[i % 4]} t{i} on t{i}.order_id = t0.order_id" for i in range(1, 17)
    )
    using = "select * from marts.fct_orders t0 " + " ".join(
        f"join marts.fct_orders t{i} using (order_id)" for i in range(1, 5)
    )
    ctes = (
        "with "
        + ", ".join(
            ["c0 as (select a.order_id from marts.fct_orders a)"]
            + [
                f"c{i} as (select a.order_id from c{i - 1} a join c{i - 1} b "
                "on a.order_id = b.order_id)"
                for i in range(1, 16)
            ]
        )
        + " select * from c15"
    )
    corr = "select 1 as x from marts.fct_orders o where " + " and ".join(
        f"exists (select 1 as y from marts.fct_orders p{i} where p{i}.order_id = o.order_id)"
        for i in range(16)
    )
    stars = (
        "select "
        + ", ".join(["*"] * 8)
        + " from marts.fct_orders a join marts.fct_order_items b on a.order_id = b.order_id"
    )
    unions = " union all ".join(["select o.order_id, o.order_value from marts.fct_orders o"] * 17)
    return {
        "joins_on": joins_on,
        "using": using,
        "ctes": ctes,
        "corr": corr,
        "stars": stars,
        "unions": unions,
    }


@pytest.mark.parametrize("name", list(_at_caps()))
def test_worst_allowed_shapes_check_in_under_two_seconds(name: str) -> None:
    sql = _at_caps()[name]
    start = time.perf_counter()
    d = GUARD.check(sql)
    elapsed = time.perf_counter() - start
    assert d.allowed, d.reason
    assert elapsed < 2, elapsed


def test_caps_have_headroom_over_legitimate_sql() -> None:
    # Measured on the dev golden SQL + every MetricFlow compile (see STRUCTURE_CAPS comment).
    peaks = {
        "table references": 4,
        "joins": 2,
        "SELECTs": 6,
        "subqueries": 5,
        "CTEs": 2,
        "* expansions": 3,
    }
    for what, peak in peaks.items():
        assert STRUCTURE_CAPS[what] >= 2 * peak


def test_concurrent_expensive_checks_do_not_starve_a_trivial_one() -> None:
    bad = _natural(559)
    threads = [threading.Thread(target=GUARD.check, args=(bad,)) for _ in range(6)]
    for t in threads:
        t.start()
    try:
        start = time.perf_counter()
        d = GUARD.check("select order_id from marts.fct_orders")
        assert d.allowed
        assert time.perf_counter() - start < 2
    finally:
        for t in threads:
            t.join(30)


# ================================================== item 1b: cancellation and worker replacement


def _pool(workers: int, max_threads: int) -> ss._Workers:
    return ss._Workers(workers, 8 << 20, max_threads)


def _wait_until(cond: Any, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def test_cancelled_queued_job_is_skipped_at_dequeue() -> None:
    pool = _pool(1, 1)
    release = threading.Event()
    ran: list[str] = []
    blocker = ss._Job(release.wait, (5,), {})
    pool.submit(blocker)  # occupies the only worker; nobody waits on it
    with pytest.raises(ss.SqlglotTimeoutError):
        ss._run_on(pool, ran.append, ("queued",), {}, 0.05)
    release.set()
    assert ss._run_on(pool, lambda: "next", (), {}, 5) == "next"
    assert ran == []  # the cancelled job never ran


def test_stuck_worker_is_replaced_and_retires_afterwards() -> None:
    pool = _pool(1, 3)
    release = threading.Event()
    with pytest.raises(ss.SqlglotTimeoutError):
        ss._run_on(pool, release.wait, (5,), {}, 0.05)
    assert pool.alive == 2  # stuck one + its replacement
    start = time.perf_counter()
    assert ss._run_on(pool, lambda: 42, (), {}, 2) == 42
    assert time.perf_counter() - start < 1  # served by the replacement, not queued behind
    release.set()
    assert _wait_until(lambda: pool.alive == 1)  # the stuck one exited after its job


def test_replacements_are_bounded_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    pool = _pool(1, 2)
    release = threading.Event()
    with caplog.at_level(logging.WARNING, logger=ss.__name__):
        for _ in range(2):
            with pytest.raises(ss.SqlglotTimeoutError):
                ss._run_on(pool, release.wait, (5,), {}, 0.05)
    assert pool.alive == 2
    assert any("replaced" in r.message and "not" not in r.message for r in caplog.records)
    assert any("not replaced" in r.message for r in caplog.records)
    release.set()
    assert _wait_until(lambda: pool.alive == 0)


# ============================================================ item 1c: unavailable, not blocked


def test_guard_timeout_is_unavailable_not_a_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(fn: Any, *args: Any, **kwargs: Any) -> Any:
        raise ss.SqlglotTimeoutError(10.0)

    monkeypatch.setattr(guard_mod, "run_sqlglot_safely", slow)
    d = SqlGuard(row_limit=10).check("select 1")
    assert d.unavailable
    assert not d.allowed
    ex = FakeExecutor()
    with pytest.raises(GuardrailUnavailableError, match="unavailable"):
        GuardedSqlRunner(ex, SqlGuard(row_limit=10)).run("select 1")
    assert ex.executed == []


def test_other_worker_failures_still_block(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(fn: Any, *args: Any, **kwargs: Any) -> Any:
        raise ss.SqlglotWorkerError("MemoryError", "")

    monkeypatch.setattr(guard_mod, "run_sqlglot_safely", broken)
    d = SqlGuard(row_limit=10).check("select 1")
    assert not d.allowed
    assert not d.unavailable


# ============================================ item 3: attribute notation is not a typo


@pytest.mark.parametrize(
    "sql",
    [
        "select o.to_jsonb from marts.fct_orders o",
        "select o.row_to_json from marts.fct_orders o",
        "select o.pg_typeof from marts.fct_orders o",
        "with c as (select order_id from marts.fct_orders) select c.to_jsonb from c",
        "select o.prce from marts.fct_orders o",
    ],
)
def test_unknown_qualified_names_are_not_repairable(sql: str) -> None:
    with pytest.raises(GuardrailViolation) as info:
        GuardedSqlRunner(FakeExecutor(), GUARD).run(sql)
    assert not info.value.repairable
    assert "not a column of any table in scope" in str(info.value)


def test_unknown_unqualified_or_misattributed_columns_stay_repairable() -> None:
    for sql in (
        "select prce from marts.fct_order_items",
        # price exists in scope (fct_order_items) but not on `o`: a wrong alias, a typo
        "select o.price from marts.fct_orders o join marts.fct_order_items i "
        "on i.order_id = o.order_id",
    ):
        with pytest.raises(GuardrailViolation) as info:
            GuardedSqlRunner(FakeExecutor(), GUARD).run(sql)
        assert info.value.repairable, info.value


def test_qualified_aliases_and_function_named_columns_still_resolve() -> None:
    for sql in (
        "select d.year, d.month from marts.dim_date d",
        "select x.n from (select count(*) as n from marts.fct_orders) x",
        "select g.g from generate_series(1, 3) as g(g)",
        "with c as (select * from marts.fct_orders) select c.order_id from c",
        "select d.*, o.order_id from marts.dim_date d, marts.fct_orders o",
    ):
        assert GUARD.check(sql).allowed, sql


# ======================================= item 4: pool wait is not query time; busy vs down


class _TimeoutPool:
    def connection(self) -> Any:
        raise PoolTimeout("no connection")


def _executor() -> PostgresExecutor:
    ex = PostgresExecutor(
        Settings(llm_provider=LLMProvider.FAKE, _env_file=None),  # type: ignore[call-arg]
        pool_timeout_s=0.5,
    )
    ex._connected = True  # skip the direct connection attempt: these tests have no database
    return ex


def test_pool_wait_with_connections_in_use_is_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    ex = _executor()
    monkeypatch.setattr(ex, "_get_pool", lambda: _TimeoutPool())
    ex._in_use = 1
    with pytest.raises(SqlExecutionError) as info:
        ex.execute("select 1", row_limit=1)
    assert info.value.busy
    assert not info.value.timed_out
    assert info.value.message.startswith("database busy")
    assert "simplify" not in info.value.message


def test_pool_wait_with_no_connection_at_all_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ex = _executor()
    monkeypatch.setattr(ex, "_get_pool", lambda: _TimeoutPool())
    with pytest.raises(SqlExecutionError) as info:
        ex.execute("select 1", row_limit=1)
    assert not info.value.busy
    assert info.value.unavailable
    assert info.value.message.startswith("database unavailable")
    assert not ex._connected  # the next query tries a direct connection first


def test_a_dead_database_fails_without_waiting_for_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ex = _executor()
    ex._connected = False
    monkeypatch.setattr(ex_mod, "_reachable", lambda _conninfo: False)
    monkeypatch.setattr(ex, "_get_pool", lambda: pytest.fail("the pool must not be used"))
    with pytest.raises(SqlExecutionError) as info:
        ex.execute("select 1", row_limit=1)
    assert info.value.unavailable


def test_deadline_starts_after_the_connection_is_handed_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, float] = {}

    class SlowPool:
        def connection(self) -> Any:
            time.sleep(0.3)  # pool wait
            seen["handed_out"] = time.monotonic()
            return _FakeConnCtx()

    def fake_fetch(conn: Any, sql: str, row_limit: int, deadline: float) -> Any:
        seen["deadline"] = deadline
        return ("n",), ((1,),), False

    ex = _executor()
    monkeypatch.setattr(ex, "_get_pool", lambda: SlowPool())
    monkeypatch.setattr(ex_mod, "_fetch_bounded", fake_fetch)
    ex.execute("select 1 as n", row_limit=1)
    assert seen["deadline"] - seen["handed_out"] == pytest.approx(ex._timeout_s, abs=0.05)
    assert ex._in_use == 0


class _FakeConnCtx:
    closed = False

    def __enter__(self) -> _FakeConnCtx:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str) -> None:
        return None


# ========================================== item 6: statement end via the tokenizer; LINE map


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("select 1 as a ;-- c", "select 1 as a"),
        ("select 'x;' as s ; /* c */ ;", "select 'x;' as s"),
        ("select $$a;$$ as d ;", "select $$a;$$ as d"),
        ('select "q;" from t;;  -- x\n', 'select "q;" from t'),
        ("select 1 -- trailing", "select 1"),
        ("select 'é😀' as \"ç\" ; -- x", "select 'é😀' as \"ç\""),
        ("select 1\n-- note\nfrom t\n;\n", "select 1\n-- note\nfrom t"),
        (" ; ", ""),
    ],
)
def test_statement_end_is_cut_with_the_tokenizer(sql: str, expected: str) -> None:
    assert ex_mod._strip_statement_end(sql) == expected


def test_untokenizable_text_falls_back_to_plain_strip() -> None:
    assert ex_mod._strip_statement_end("select 'unterminated ;") == "select 'unterminated"


def test_wrapper_line_numbers_map_back_to_the_callers_sql() -> None:
    assert ex_mod._shift_line_numbers(["LINE 12: select x", "         ^"], 2) == [
        "LINE 10: select x",
        "         ^",
    ]
    assert ex_mod._shift_line_numbers(["LINE 10: select x", "          ^"], 2) == [
        "LINE 8: select x",
        "         ^",
    ]
    # context pointing into the wrapper itself is dropped with its caret
    assert ex_mod._shift_line_numbers(["LINE 2: from (", "        ^", "other"], 2) == ["other"]
    assert ex_mod._shift_line_numbers(["LINE 5: x"], 0) == ["LINE 5: x"]


def test_format_db_error_applies_the_line_offset() -> None:
    class Diag:
        message_primary = 'column "prce" does not exist'
        message_hint = None

    class FakeError(psycopg.Error):
        diag = Diag()  # type: ignore[assignment]

        def __str__(self) -> str:
            return 'column "prce" does not exist\nLINE 4: select prce\n               ^'

    msg = ex_mod.format_db_error(FakeError(), line_offset=2)
    assert "LINE 2: select prce" in msg
    assert "LINE 4" not in msg


# ===================================================== item 7 + nits: documentation is accurate


def test_docstrings_describe_the_representation_and_point_at_real_tests() -> None:
    from pathlib import Path

    doc = ex_mod.__doc__ or ""
    assert "turns it into a float" in doc
    assert "Postgres TEXT form" in doc
    sdoc = ss.__doc__ or ""
    assert "stack_size" in sdoc
    assert "caveat" in sdoc.lower()
    root = Path(__file__).resolve().parents[3]
    for name in ("test_round2_regressions.py",):
        assert name in sdoc
        assert (root / "tests" / "unit" / "guardrails" / name).is_file()


@pytest.mark.parametrize(
    "sql",
    [
        "select a" + "[" * 5 + "1" + "]" * 5 + " from marts.fct_orders",
        "select " + "array[" * 5 + "1" + "]" * 5,
        # the shape that took minutes on Linux: pretty-printed nested subscripts
        "select\n  a[" + "array[" * 30 + "1" + "]" * 31 + "\nfrom marts.fct_orders",
    ],
)
def test_deep_square_brackets_are_rejected_on_tokens_before_parsing(sql: str) -> None:
    from trusted_analyst.guardrails import SqlGuard
    from trusted_analyst.guardrails.sql_guard import MAX_BRACKET_NESTING

    started = time.perf_counter()
    decision = SqlGuard(row_limit=10).check(sql)
    assert not decision.allowed
    assert f"square brackets nested more than {MAX_BRACKET_NESTING}" in decision.reason
    assert time.perf_counter() - started < 2


def test_shallow_square_brackets_still_reach_the_parser() -> None:
    from trusted_analyst.guardrails import SqlGuard

    sql = "select array[array[1, 2], array[3, 4]] as m from marts.fct_orders limit 1"
    decision = SqlGuard(row_limit=10).check(sql)
    assert "square brackets" not in (decision.reason or "")
