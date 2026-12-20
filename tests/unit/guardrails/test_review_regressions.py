"""Regression tests for the code-review findings on the guardrails (items 1, 2, 3, 4, 9, 12).

Pathological SQL is checked in a subprocess: if a regression brought back the native stack
overflow, it would kill that child process, not pytest.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

from tests.unit.agent.conftest import FakeExecutor, result
from trusted_analyst.guardrails import (
    GuardedSqlRunner,
    GuardrailViolation,
    SqlGuard,
    precheck_sql,
)
from trusted_analyst.guardrails import executor as ex_mod
from trusted_analyst.guardrails import sql_guard as guard_mod
from trusted_analyst.guardrails.executor import (
    MAX_CELL_CHARS,
    RoleCheckError,
    _json_safe,
    _without_declare,
    verify_read_only_role,
)
from trusted_analyst.guardrails.sql_guard import MAX_NESTING, MAX_SQL_TOKENS

GUARD = SqlGuard(row_limit=1000)

# ----------------------------------------------------------------------------- item 1: nesting

PATHOLOGICAL = {
    "parens_190": "select * from marts.fct_orders where order_value > "
    + "(" * 190
    + "1"
    + ")" * 190,
    "case_300": "select " + "case when true then " * 300 + "1" + " end" * 300,
    "not_1000": "select " + "not " * 1000 + "true",
    "minus_1000": "select " + "- " * 1000 + "1",
    "nested_brackets_200": "select a" + "[" * 200 + "1" + "]" * 200 + " from marts.fct_orders",
    "not_paren_mix": "select " + "not (" * 200 + "true" + ")" * 200,
}

_CHILD = r"""
import sys
from trusted_analyst.guardrails import SqlGuard
sql = sys.stdin.read()
d = SqlGuard(row_limit=10).check(sql)
print("ALLOWED" if d.allowed else "BLOCKED:" + d.reason)
"""


def _check_in_child(sql: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv: this interpreter
        [sys.executable, "-c", _CHILD],
        input=sql,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("name", sorted(PATHOLOGICAL))
def test_pathological_nesting_is_rejected_without_crashing(name: str) -> None:
    proc = _check_in_child(PATHOLOGICAL[name])
    assert proc.returncode == 0, f"child crashed rc={proc.returncode} {proc.stderr[-300:]}"
    assert proc.stdout.startswith("BLOCKED:"), proc.stdout
    assert "nested" in proc.stdout


def test_queries_at_the_nesting_limit_parse_safely() -> None:
    at_limit = [
        "select " + "(" * MAX_NESTING + "1" + ")" * MAX_NESTING,
        "select " + "not (" * (MAX_NESTING // 2) + "true" + ")" * (MAX_NESTING // 2),
        "select " + "case when true then " * MAX_NESTING + "1" + " end" * MAX_NESTING,
        "select " + "not " * MAX_NESTING + "true",
    ]
    for sql in at_limit:
        assert precheck_sql(sql) is None
        proc = _check_in_child(sql)
        assert proc.returncode == 0, proc.stderr[-300:]
        assert proc.stdout.startswith("ALLOWED"), proc.stdout


def test_precheck_limits() -> None:
    assert precheck_sql("select 1") is None
    assert precheck_sql("") == "empty SQL"
    assert "characters" in (precheck_sql("select " + "1," * 15_000 + "1") or "")
    many = "select " + ",".join(["1"] * (MAX_SQL_TOKENS // 2 + 10))
    assert "tokens" in (precheck_sql(many) or "")
    over = "select " + "(" * (MAX_NESTING + 1) + "1" + ")" * (MAX_NESTING + 1)
    assert "nested" in (precheck_sql(over) or "")
    # unary chains count only while consecutive: many separate NOTs are fine
    many_nots = "select " + " and ".join(["not a"] * 200) + " from t"  # noqa: S608
    assert precheck_sql(many_nots) is None
    # a long left-associative chain is not nesting
    assert precheck_sql("select " + "+".join(["1"] * 1000)) is None


def test_unicode_escapes_are_rejected_before_parsing() -> None:
    for sql in (
        'select U&"customer\\005funique_id" from marts.dim_customers',
        "select u&'d\\0061ta'",
        'select * from U&"pg\\005fclass"',
    ):
        assert "U&" in (precheck_sql(sql) or ""), sql
        assert not GUARD.check(sql).allowed
    assert precheck_sql("select 'u&x' as a, b & 1 from t") is None


def test_recursion_error_is_a_block_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*_: Any, **__: Any) -> Any:
        raise RecursionError

    monkeypatch.setattr(guard_mod.sqlglot, "parse", explode)
    decision = GUARD.check("select 1")
    assert not decision.allowed
    assert "too deeply nested" in decision.reason
    runner = GuardedSqlRunner(FakeExecutor(), GUARD)
    with pytest.raises(GuardrailViolation):
        runner.run("select 1")


# ----------------------------------------------------------------------------- item 2: allowlists


@pytest.mark.parametrize(
    "sql",
    [
        "select g::oid::pg_catalog.regclass::text from generate_series(16384, 40000) g",
        'select cast(1 as "pg_catalog"."regrole")',
        "select 'pg_authid'::regclass",
        "select 'x'::REGPROC",
        "select 1::public.my_type",
        "select 1::oid",
        "select current_user",
        "select session_user",
        "select current_database()",
        "select current_schemas(true)",
        "select current_schema()",
        "select to_regclass('raw.customers') is not null",
        "select to_regrole('postgres')",
        "select has_table_privilege('raw.customers', 'select')",
        "select has_schema_privilege('raw', 'usage')",
        "select obj_description(1)",
        "select col_description(1, 1)",
        "select format_type(23, null)",
        "select acldefault('r', 10)",
        "select aclexplode(null)",
        "select version()",
        "select inet_server_addr()",
        "select pg_backend_pid()",
        "select repeat('x', 1000000000)",
        "select format('%I', 'x')",
        "select random()",
        "select txid_current()",
        "select query_to_xml('select 1', true, false, '')",
        "select row_to_json(o) from marts.fct_orders o, lo_import('/etc/passwd') l",
        "select * from generate_series(1, 100000000000)",
    ],
)
def test_catalog_and_system_access_is_blocked(sql: str) -> None:
    decision = GUARD.check(sql)
    assert not decision.allowed, decision.sql


@pytest.mark.parametrize(
    "sql",
    [
        # legitimate analytics shapes from the reviewer's roundtrip set must keep working
        "select date_trunc('month', order_date)::date as m, count(*) "
        "from marts.fct_orders group by 1",
        "select to_char(order_date, 'YYYY-MM') m, count(*) from marts.fct_orders group by 1",
        "select extract(isodow from order_date) d, count(*) from marts.fct_orders group by 1",
        "select percentile_cont(0.5) within group (order by delivery_days) from marts.fct_orders",
        "select count(*) filter (where is_delivered) from marts.fct_orders",
        "select string_agg(distinct order_status, ',' order by order_status) from marts.fct_orders",
        "select age(max(order_date), min(order_date)) from marts.fct_orders",
        "select width_bucket(order_value, 0, 1000, 10) b, count(*) "
        "from marts.fct_orders group by 1",
        "select round(100.0 * avg(is_delivered_on_time::int), 2) from marts.fct_orders",
        "select avg(delivery_days)::numeric(10,2) from marts.fct_orders",
        "select order_date + interval '1 month' from marts.fct_orders",
        "select customer_state, rank() over (order by count(*) desc) from marts.fct_orders "
        "group by 1",
        "select mode() within group (order by payment_type) from marts.fct_payments",
        "select split_part(customer_city, ' ', 1), coalesce(nullif(customer_city, ''), '?') "
        "from marts.fct_orders",
        "select regexp_replace(customer_city, '\\s+', '_', 'g') from marts.fct_orders",
        "select generate_series('2017-01-01'::date, '2017-12-01'::date, interval '1 month')::date",
        "select * from generate_series(1, 100000) g",
        "select now(), current_date, lag(order_value) over (order by order_date) "
        "from marts.fct_orders",
        "select count(*)::float / nullif(sum(item_count), 0) from marts.fct_orders",
        "select order_id from marts.fct_orders where order_status = any(array['delivered'])",
    ],
)
def test_legitimate_analytics_sql_is_still_allowed(sql: str) -> None:
    decision = GUARD.check(sql)
    assert decision.allowed, decision.reason


# ----------------------------------------------------------------------------- item 4: ties


@pytest.mark.parametrize(
    "sql",
    [
        "select order_id from marts.fct_orders order by order_status fetch first 1 rows with ties",
        "select order_id from marts.fct_orders fetch first 50 percent rows only",
        "select order_id from marts.fct_orders limit 10 percent",
    ],
)
def test_ties_and_percent_are_wrapped_in_a_hard_limit(sql: str) -> None:
    decision = GUARD.check(sql)
    assert decision.allowed
    assert decision.forced_limit
    rendered = " ".join((decision.sql or "").split())
    assert rendered.startswith("SELECT * FROM (")
    assert rendered.endswith(") AS _ta_limited LIMIT 1000")


# ----------------------------------------------------------------------------- item 9: whole rows

PII_COLUMNS = {
    "fct_orders": ("order_id", "order_value", "customer_unique_id"),
    "dim_date": ("date_day",),
}
PII_GUARD = SqlGuard(row_limit=1000, table_columns=PII_COLUMNS)


@pytest.mark.parametrize(
    "sql",
    [
        "select * from marts.fct_orders",
        "select o.* from marts.fct_orders o",
        "select o from marts.fct_orders o",
        "select row_to_json(o) from marts.fct_orders o",
        "select to_jsonb(fct_orders) from marts.fct_orders",
        "select * from marts.dim_date d join marts.fct_orders o on true",
        "select x.* from (select * from marts.fct_orders) x",
    ],
)
def test_star_and_whole_row_refs_are_expanded_for_pii(sql: str) -> None:
    decision = PII_GUARD.check(sql)
    assert not decision.allowed
    assert "customer_unique_id" in decision.reason


def test_star_without_pii_columns_is_fine() -> None:
    assert PII_GUARD.check("select * from marts.dim_date").allowed
    assert PII_GUARD.check("select d.* from marts.dim_date d, marts.fct_orders o").allowed
    assert PII_GUARD.check("select order_id, order_value from marts.fct_orders o").allowed
    # the real marts hold no PII column, so stars over them are allowed
    assert GUARD.check("select * from marts.dim_customers").allowed


# ----------------------------------------------------------------------------- item 3: cells


def test_cells_are_capped_and_marked() -> None:
    big = "x" * (MAX_CELL_CHARS + 500)
    clipped = _json_safe(big)
    assert clipped.startswith("x" * MAX_CELL_CHARS)
    assert clipped.endswith(f"[truncated, {len(big)} chars]")
    assert _json_safe("short") == "short"
    assert len(_json_safe(b"\x00" * 5000)) < MAX_CELL_CHARS + 50


def test_declare_wrapper_is_hidden_from_error_context() -> None:
    declared = 'LINE 1: DECLARE "ta_result" CURSOR FOR select prce from marts.fct_order_items'
    lines = [declared, " " * declared.index("prce") + "^"]
    out = _without_declare(lines)
    assert out[0] == "LINE 1: select prce from marts.fct_order_items"
    assert out[1].index("^") == out[0].index("prce")


# ----------------------------------------------------------------------------- item 12: role


class _FakeConn:
    def __init__(self, row: tuple[Any, ...]) -> None:
        self.row = row

    def execute(self, *_: Any) -> _FakeConn:
        return self

    def fetchone(self) -> tuple[Any, ...]:
        return self.row


def test_role_check_accepts_the_locked_down_role() -> None:
    verify_read_only_role(_FakeConn(("analyst_ro", False, "", "")), "analyst_ro")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        (("postgres", False, "", ""), "connected as 'postgres'"),
        (("analyst_ro", True, "", ""), "superuser"),
        (("analyst_ro", None, "", ""), "superuser"),
        (("analyst_ro", False, "raw,staging", ""), "USAGE on raw,staging"),
        (("analyst_ro", False, "", "fct_orders"), "write to marts"),
    ],
)
def test_role_check_fails_closed(row: tuple[Any, ...], problem: str) -> None:
    with pytest.raises(RoleCheckError, match=problem):
        verify_read_only_role(_FakeConn(row), "analyst_ro")  # type: ignore[arg-type]


def test_reset_discards_session_state() -> None:
    seen: list[str] = []

    class Conn:
        def execute(self, sql: str) -> None:
            seen.append(sql)

    ex_mod._reset_session(Conn())  # type: ignore[arg-type]
    assert seen == ["discard all"]  # includes pg_advisory_unlock_all() and reset all


def test_runner_still_truncates_with_wrapped_limit() -> None:
    ex = FakeExecutor(default=result(("n",), [(1,)] * 3))
    run = GuardedSqlRunner(ex, SqlGuard(row_limit=3)).run(
        "select order_id as n from marts.fct_orders fetch first 1 rows with ties"
    )
    assert run.result.truncated
