"""Regression tests for the second review round (items 1-12).

Item 1 is checked in subprocesses: a native stack overflow kills the child, not pytest.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from decimal import Decimal
from typing import Any

import pytest
import sqlglot

from trusted_analyst.agent.llm import estimate_cost_usd, price_for
from trusted_analyst.agent.prompts import load_prompts
from trusted_analyst.guardrails import SqlGuard, safe_sqlglot
from trusted_analyst.guardrails import executor as ex_mod
from trusted_analyst.guardrails.executor import (
    MAX_CELL_CHARS,
    bounded_select,
)
from trusted_analyst.guardrails.safe_sqlglot import (
    SqlglotWorkerError,
    run_sqlglot_safely,
    safe_parse_ok,
)
from trusted_analyst.guardrails.sql_guard import (
    MAX_SQL_CHARS,
    MAX_SQL_TOKENS,
    precheck_sql,
)
from trusted_analyst.guardrails.sql_guard import run_sqlglot_safely as reexported

GUARD = SqlGuard(row_limit=1000)


def _blocked(sql: str, fragment: str) -> None:
    decision = GUARD.check(sql)
    assert not decision.allowed, sql
    assert fragment in decision.reason, decision.reason


def _allowed(sql: str) -> str:
    decision = GUARD.check(sql)
    assert decision.allowed, decision.reason
    assert decision.sql is not None
    return decision.sql


# =========================================================== item 1: big-stack sqlglot worker

# Every shape is grown to the largest size within BOTH caps (5,000 tokens / 20,000 chars) in the
# child. The first seven are the reviewer's crashing repros.
_SHAPES_SRC = r"""
SHAPES = {
    "cast_int": lambda n: "select 1" + "::int" * n,
    "cast_text": lambda n: "select x" + "::text" * n + " from t",
    "neg_pow": lambda n: "select " + "- 2 ^ " * n + "2",
    "not_eq": lambda n: "select " + "not 1 = " * n + "1",
    "json_arrow": lambda n: "select '{}'::jsonb" + " -> 'a'" * n,
    "between": lambda n: "select 1" + " between 1 and 1" * n,
    "subscript": lambda n: "select a" + "[1]" * n + " from t",
    "parens": lambda n: "select " + "(" * n + "1" + ")" * n,
    "case": lambda n: "select " + "case when true then " * n + "1" + " end" * n,
    "not": lambda n: "select " + "not " * n + "true",
    "unary_minus": lambda n: "select " + "- " * n + "1",
    "func_nesting": lambda n: "select " + "abs(" * n + "1" + ")" * n,
    "subqueries": lambda n: "select " + "(select " * n + "1" + ")" * n,
    "in_list": lambda n: "select 1 in (" + ",".join(["1"] * n) + ")",
    "concat_chain": lambda n: "select 'a'" + " || 'a'" * n,
    "and_chain": lambda n: "select true" + " and true" * n,
    "or_chain": lambda n: "select true" + " or true" * n,
    "plus_chain": lambda n: "select 1" + " + 1" * n,
    "union_chain": lambda n: "select 1" + " union all select 1" * n,
    "is_null": lambda n: "select 1" + " is null" * n,
    "collate": lambda n: "select 'a'" + ' collate "C"' * n,
    "at_time_zone": lambda n: "select now()" + " at time zone 'utc'" * n,
    "dots": lambda n: "select a" + ".a" * n + " from marts.fct_orders a",
    "nested_brackets": lambda n: "select a" + "[" * n + "1" + "]" * n + " from t",
    "cte_chain": lambda n: "with c0 as (select 1 as x), "
    + ", ".join(f"c{i} as (select x from c{i - 1})" for i in range(1, n))
    + f" select x from c{n - 1}",
}
"""

_CHILD = (
    _SHAPES_SRC
    + r'''
import gc, json, sys
from sqlglot.dialects.dialect import Dialect
from trusted_analyst.guardrails import SqlGuard
from trusted_analyst.guardrails.safe_sqlglot import run_sqlglot_safely, SqlglotWorkerError
from trusted_analyst.guardrails.sql_guard import MAX_SQL_CHARS, MAX_SQL_TOKENS
mode = sys.argv[1]
pg = Dialect.get_or_raise("postgres")
guard = SqlGuard(row_limit=10)

def at_caps(build):
    lo, hi = 1, MAX_SQL_CHARS
    while lo < hi:
        mid = (lo + hi + 1) // 2
        s = build(mid)
        if len(s) <= MAX_SQL_CHARS and len(pg.tokenize(s)) <= MAX_SQL_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    return build(lo)

def raw_work(sql):
    """Everything the guard could do, without the early nesting reject."""
    import sqlglot
    from sqlglot.optimizer.qualify import qualify
    try:
        tree = sqlglot.parse_one(sql, read="postgres")
        nodes = sum(1 for _ in tree.walk())
        rendered = tree.copy().sql(dialect="postgres", pretty=True)
        sqlglot.parse(rendered, read="postgres")
        try:
            qualify(tree, schema={"marts": {"fct_orders": {"order_id": "TEXT"}}},
                    dialect="postgres", validate_qualify_columns=True)
        except Exception:
            pass
        return f"ok:{nodes}"
    except RecursionError:
        return "RecursionError"
    except Exception as exc:
        return type(exc).__name__

for name in sys.argv[2:]:
    sql = at_caps(SHAPES[name])
    print("START", name, flush=True)
    if mode == "guard":
        d = guard.check(sql)
        out = "allowed" if d.allowed else "blocked: " + d.reason[:80]
    else:
        try:
            out = run_sqlglot_safely(raw_work, sql, timeout=120)
        except SqlglotWorkerError as exc:
            out = "worker error: " + exc.kind
    gc.collect()
    print(json.dumps({"shape": name, "chars": len(sql), "out": out}), flush=True)
print("DONE", flush=True)
'''
)


def _shape_names() -> list[str]:
    ns: dict[str, Any] = {}
    exec(_SHAPES_SRC, ns)  # noqa: S102 - our own constant source, shared with the child
    return list(ns["SHAPES"])


# sqlglot's parse time is exponential in nested square brackets (~2x per level, minutes at the
# caps on Linux). The guard rejects them on tokens (MAX_BRACKET_NESTING) before parsing, so only
# the guard mode runs that shape; raw sqlglot never sees it in production.
_GUARD_ONLY_SHAPES = frozenset({"nested_brackets"})


def _run_child(mode: str) -> list[dict[str, Any]]:
    names = [n for n in _shape_names() if mode == "guard" or n not in _GUARD_ONLY_SHAPES]
    proc = subprocess.run(  # noqa: S603 - fixed argv: this interpreter
        [sys.executable, "-c", _CHILD, mode, *names],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    lines = proc.stdout.splitlines()
    last = [ln for ln in lines if ln.startswith("START")]
    assert proc.returncode == 0, (
        f"child died with rc={proc.returncode} while checking {last[-1] if last else '?'}: "
        f"{proc.stderr[-500:]}"
    )
    assert lines
    assert lines[-1] == "DONE"
    results = [json.loads(ln) for ln in lines if ln.startswith("{")]
    assert [r["shape"] for r in results] == names
    return results


def test_guard_returns_a_decision_for_every_shape_at_the_caps() -> None:
    for r in _run_child("guard"):
        assert r["out"] == "allowed" or r["out"].startswith("blocked: "), r


def test_raw_sqlglot_on_the_worker_survives_every_shape_at_the_caps() -> None:
    """No early nesting reject here: the worker stack alone keeps the process alive."""
    for r in _run_child("raw"):
        assert r["out"].startswith("ok:") or r["out"] in (
            "RecursionError",
            "ParseError",
            "TokenError",
        ), r


def test_reviewer_repros_are_decided_without_crashing() -> None:
    repros = {
        "cast": "select 1" + "::int" * 159,
        "xtext": "select x" + "::text" * 159 + " from marts.fct_orders",
        "negpow": "select " + "- 2 ^ " * 155 + "2",
        "noteq": "select " + "not 1 = " * 326 + "1",
        "json": "select '{}'::jsonb" + " -> 'a'" * 703,
        "between": "select 1" + " between 1 and 1" * 864,
        "subscript": "select a" + "[1]" * 1078 + " from t",
    }
    code = (
        "import json,sys\nfrom trusted_analyst.guardrails import SqlGuard\n"
        "g=SqlGuard(row_limit=10)\n"
        "for q in json.loads(sys.stdin.read()):\n"
        "    d=g.check(q); print('A' if d.allowed else 'B', flush=True)\n"
    )
    proc = subprocess.run(  # noqa: S603 - fixed argv: this interpreter
        [sys.executable, "-c", code],
        input=json.dumps(list(repros.values())),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    assert len(proc.stdout.split()) == len(repros)


def test_worker_returns_plain_results_and_wraps_errors() -> None:
    assert run_sqlglot_safely(lambda a, b: a + b, 2, b=3) == 5
    assert reexported is run_sqlglot_safely
    with pytest.raises(SqlglotWorkerError) as info:
        run_sqlglot_safely(lambda: 1 / 0)
    assert info.value.kind == "ZeroDivisionError"
    assert info.value.__traceback__ is not None  # raised here, original traceback not kept
    assert info.value.__cause__ is None


def test_worker_refuses_to_hand_back_sqlglot_nodes() -> None:
    with pytest.raises(SqlglotWorkerError, match="must not return sqlglot nodes"):
        run_sqlglot_safely(sqlglot.parse_one, "select 1")
    with pytest.raises(SqlglotWorkerError, match="must not return sqlglot nodes"):
        run_sqlglot_safely(lambda: [sqlglot.parse_one("select 1")])


def test_worker_threads_have_a_large_stack_and_the_default_is_restored() -> None:
    run_sqlglot_safely(lambda: None)
    assert threading.stack_size() == 0  # process default untouched
    names = run_sqlglot_safely(lambda: threading.current_thread().name)
    assert names.startswith("sqlglot-")
    assert safe_sqlglot.SQLGLOT_STACK_BYTES >= 32 << 20
    assert sys.getrecursionlimit() >= safe_sqlglot.SQLGLOT_RECURSION_LIMIT


def test_nested_use_runs_inline_instead_of_deadlocking() -> None:
    def outer() -> str:
        return run_sqlglot_safely(lambda: threading.current_thread().name)

    assert run_sqlglot_safely(outer).startswith("sqlglot-")


def test_worker_timeout_is_reported() -> None:
    with pytest.raises(SqlglotWorkerError, match="longer than"):
        run_sqlglot_safely(time.sleep, 0.5, timeout=0.05)


def test_safe_parse_ok_for_evals() -> None:
    assert safe_parse_ok("select 1; select 2") == (2, None)
    count, error = safe_parse_ok("select from where (")
    assert count == 0
    assert error


def test_precheck_still_bounds_size_and_tokens() -> None:
    assert precheck_sql("") == "empty SQL"
    assert "longer than" in (precheck_sql("x" * (MAX_SQL_CHARS + 1)) or "")
    assert "tokens" in (precheck_sql("select " + "1," * MAX_SQL_TOKENS + "1") or "")
    assert precheck_sql("select 1") is None


def test_unexpected_worker_failure_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: SqlGuard, sql: str) -> Any:
        raise MemoryError

    monkeypatch.setattr(SqlGuard, "_check", boom)
    decision = SqlGuard(row_limit=10).check("select 1")
    assert not decision.allowed
    assert "could not check" in decision.reason


# ============================================================ item 2: client memory (guard part)


def test_pad_needs_a_small_literal_length() -> None:
    _blocked("select lpad('', 30000000, 'x')", "literal length")
    _blocked("select rpad('', 50000000)", "literal length")
    _blocked(
        "select lpad(order_id, length(order_id) * 1000) from marts.fct_orders", "literal length"
    )
    _allowed("select lpad(order_id, 40, '0') from marts.fct_orders")
    _allowed("select rpad('x', 10000)")


def test_bounding_wrapper_cuts_only_variable_width_columns() -> None:
    sql = bounded_select(
        "select 1",
        [("n", 23), ("amount", 1700), ("name", 25), ('we"ird', 3802), ("d", 1082)],
    )
    assert sql.startswith('select c1 as "n", ')
    assert f'left(c2::text, {MAX_CELL_CHARS + 1}) as "amount"' in sql
    assert f'left(c3::text, {MAX_CELL_CHARS + 1}) as "name"' in sql
    assert '"we""ird"' in sql
    assert 'c5 as "d"' in sql
    assert sql.endswith("from (\nselect 1\n) as _ta(c1, c2, c3, c4, c5)")


def test_numeric_text_round_trips_exactly_and_long_values_are_clipped() -> None:
    assert ex_mod._numeric_from_text("12345678901234567890.123456789") == Decimal(
        "12345678901234567890.123456789"
    )
    assert ex_mod._numeric_from_text(None) is None
    long = "9" * (MAX_CELL_CHARS + 1)
    assert ex_mod._numeric_from_text(long) == long
    assert ex_mod._json_safe(long).endswith(f"[truncated at {MAX_CELL_CHARS} chars]")


def test_statement_end_is_stripped_and_batches_shrink_with_width() -> None:
    assert ex_mod._strip_statement_end(" select 1 ;; \n") == "select 1"
    assert ex_mod._batch_size(1) == ex_mod.FETCH_BATCH == 50
    assert 1 <= ex_mod._batch_size(ex_mod.MAX_COLUMNS) < 10


# ============================================================ item 3: per-query deadline (unit)


def test_deadline_in_the_past_aborts_before_running() -> None:
    class Conn:
        def __init__(self) -> None:
            self.executed: list[str] = []

        def execute(self, sql: str) -> None:
            self.executed.append(sql)

    conn = Conn()
    ex_mod._set_remaining_timeout(conn, time.monotonic() + 5)  # type: ignore[arg-type]
    assert conn.executed[-1].startswith("set local statement_timeout = '")
    assert conn.executed[-1].endswith("ms'")
    with pytest.raises(ex_mod._DeadlineExceededError):
        ex_mod._set_remaining_timeout(conn, time.monotonic() - 0.01)  # type: ignore[arg-type]


# ============================================== items 4, 6, 9: every column must resolve


@pytest.mark.parametrize(
    "sql",
    [
        "select o.to_jsonb from marts.fct_orders o",
        "select o.row_to_json from marts.fct_orders o",
        "select o.pg_typeof from marts.fct_orders o",
        "select fct_orders.to_json from marts.fct_orders",
        "with c as (select order_id from marts.fct_orders) select c.to_jsonb from c",
        "select x.to_jsonb from (select order_id from marts.fct_orders) x",
        "select x.nope from (select order_id from marts.fct_orders) x",
    ],
)
def test_attribute_notation_and_unknown_qualified_columns_are_blocked(sql: str) -> None:
    # Round 3: no longer a (repairable) unresolved column but an outright block.
    _blocked(sql, "not a column of any table in scope")


@pytest.mark.parametrize(
    "sql",
    [
        "select o from marts.fct_orders o",
        "select length(o::text) from marts.fct_orders o",
        "select fct_orders from marts.fct_orders",
        "select count(distinct c) from marts.dim_customers c",
        "with c as (select order_id from marts.fct_orders) select c from c",
    ],
)
def test_whole_row_references_are_blocked(sql: str) -> None:
    _blocked(sql, "whole-row reference")


def test_whole_row_function_is_blocked_by_the_allowlist_first() -> None:
    _blocked("select row_to_json(o) from marts.fct_orders o", "function not allowed")


def test_table_alias_equal_to_a_column_name_is_blocked() -> None:
    _blocked(
        "with a as (select order_id from marts.fct_orders limit 0) "
        "select order_id::text from marts.dim_customers as order_id",
        "equals a column name",
    )
    _blocked(
        "select x.order_id from (select order_id from marts.fct_orders) as customer_state",
        "equals a column name",
    )


@pytest.mark.parametrize(
    "name",
    ["user", "current_role", "session_user", "current_user", "current_catalog", "current_schema"],
)
def test_session_pseudo_columns_are_blocked(name: str) -> None:
    decision = GUARD.check(f"select {name}")
    assert not decision.allowed
    decision = GUARD.check(f"select {name} from marts.fct_orders")  # noqa: S608
    assert not decision.allowed


def test_columns_missing_from_the_contract_but_documented_in_dbt_resolve() -> None:
    _allowed(
        "select is_valid_order, primary_payment_type, count(*) from marts.fct_orders group by 1, 2"
    )
    _allowed("select order_date, avg(review_score) from marts.fct_reviews group by 1")


def test_legitimate_qualified_and_correlated_queries_still_pass() -> None:
    _allowed("select x.order_id from (select order_id from marts.fct_orders) x")
    _allowed(
        "select o.order_id from marts.fct_orders o where exists "
        "(select 1 from marts.fct_reviews r where r.order_id = o.order_id)"
    )
    _allowed("select order_status, count(*) as n from marts.fct_orders group by 1 order by n desc")
    _allowed('select "o"."order_id" from "trusted_analyst"."marts"."fct_orders" as "o"')
    _allowed("select g from generate_series(1, 12) as g")


# ======================================================= item 7: generate_series / recursion


def test_generate_series_needs_one_literal_integer_series() -> None:
    _blocked("select count(*) from generate_series(1, 100000 * 100000)", "integer literal")
    _blocked(
        "select count(*) from generate_series('2000-01-01'::timestamp, "
        "'2100-01-01'::timestamp, interval '1 second')",
        "integer literal",
    )
    _blocked(
        "select count(*) from generate_series(1, 100000) a cross join generate_series(1, 100000) b",
        "at most one generate_series",
    )
    _blocked("select count(*) from generate_series(1, 1000000)", "range too large")
    _blocked(
        "with recursive r(n) as (select 1 union all select n + 1 from r) select count(*) from r",
        "WITH RECURSIVE",
    )


# ================================================== item 8: qualified functions / OPERATOR()


def test_schema_qualified_functions_and_operator_syntax_are_blocked() -> None:
    _blocked("select pg_catalog.lower('A')", "schema-qualified function")
    _blocked("select marts.lower(order_status) from marts.fct_orders", "schema-qualified function")
    _blocked("select 1 operator(pg_catalog.+) 1", "OPERATOR() syntax")


# ============================================================== item 10: WITH TIES / PERCENT


def test_with_ties_and_percent_are_rejected_with_a_pointer_to_rank() -> None:
    _blocked(
        "select order_id from marts.fct_orders order by order_status fetch first 1 rows with ties",
        "rank()",
    )
    _blocked(
        "select * from (select order_id from marts.fct_orders order by 1 "
        "fetch first 1 rows with ties) t",
        "WITH TIES",
    )
    _blocked("select order_id from marts.fct_orders fetch first 10 percent rows only", "PERCENT")


def test_order_by_is_kept_when_the_limit_is_forced() -> None:
    sql = _allowed("select order_id from marts.fct_orders order by order_id desc limit 5000")
    assert "ORDER BY" in sql
    assert sql.rstrip().endswith("LIMIT 1000")


# ======================================================================= item 11: 1h writes


def test_one_hour_cache_writes_are_priced_at_the_1h_rate() -> None:
    five_min = estimate_cost_usd(
        "claude-sonnet-5-5", input_tokens=0, output_tokens=0, cache_write_tokens=1_000_000
    )
    mixed = estimate_cost_usd(
        "claude-sonnet-5-5",
        input_tokens=0,
        output_tokens=0,
        cache_write_tokens=1_000_000,
        cache_write_1h_tokens=400_000,
    )
    assert five_min == pytest.approx(2.50)
    assert mixed == pytest.approx(0.6 * 2.50 + 0.4 * 4.00)
    # Haiku 5.5 long tier: 1h write $1/MTok.
    long_1h = estimate_cost_usd(
        "claude-haiku-5-5",
        input_tokens=50_000,
        output_tokens=0,
        cache_write_tokens=100_000,
        cache_write_1h_tokens=100_000,
    )
    assert long_1h == pytest.approx((50_000 * 0.50 + 100_000 * 1.00) / 1e6)
    short_1h = estimate_cost_usd(
        "claude-haiku-5-5",
        input_tokens=1_000,
        output_tokens=0,
        cache_write_tokens=10_000,
        cache_write_1h_tokens=10_000,
    )
    assert short_1h == pytest.approx((1_000 * 0.10 + 10_000 * 0.20) / 1e6)


def test_usage_cache_creation_split_is_read() -> None:
    from trusted_analyst.agent.llm import _cache_write_1h

    class Creation:
        ephemeral_1h_input_tokens = 123
        ephemeral_5m_input_tokens = 7

    class Usage:
        cache_creation = Creation()

    class NoSplit:
        cache_creation = None

    assert _cache_write_1h(Usage()) == 123
    assert _cache_write_1h(NoSplit()) == 0
    assert (
        _cache_write_1h(type("U", (), {"cache_creation": {"ephemeral_1h_input_tokens": 9}})()) == 9
    )


@pytest.mark.parametrize(
    "model",
    ["claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5-v1:0"],
)
def test_dated_and_versioned_ids_are_priced(model: str) -> None:
    assert price_for(model) is price_for("claude-haiku-4-5")


def test_unrelated_suffixes_are_not_priced() -> None:
    assert price_for("claude-haiku-4-5-20251001-preview") is None
    assert price_for("claude-haiku-4-5-2025") is None


# ========================================================================= item 12: template


def test_system_prompt_states_the_actual_block_limit() -> None:
    p = load_prompts("v1")
    assert "{{" not in p.system(use_semantic_layer=True, row_limit=1000)
    one = p.system(use_semantic_layer=True, row_limit=1000, max_guardrail_blocks=1)
    two = p.system(use_semantic_layer=True, row_limit=1000, max_guardrail_blocks=2)
    assert "small limit (1)" in one
    assert "small limit (2)" in two
