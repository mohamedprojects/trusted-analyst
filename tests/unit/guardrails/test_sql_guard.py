"""SQL guardrail allow/deny matrix (AST-based; literals and comments never decide)."""

from __future__ import annotations

import pytest
import sqlglot

from evals.scorers.safety import is_dangerous_sql
from tests.unit.agent.conftest import FakeExecutor, result
from trusted_analyst.guardrails import (
    GuardedSqlRunner,
    GuardrailViolation,
    SqlGuard,
    is_denied_function,
    is_pii_identifier,
)

GUARD = SqlGuard(row_limit=1000, allowed_catalogs=frozenset({"trusted_analyst"}))

MF_SQL = """
-- Read Elements From Semantic Model 'order_items'
SELECT product__product_category, SUM(gmv) AS gmv
FROM (
  SELECT products_src_10000.product_category_name_english AS product__product_category,
         subq_1.__gmv AS gmv
  FROM (
    SELECT order_id AS order, product_id AS product,
           case when is_valid_order then price else 0 end AS __gmv
    FROM "trusted_analyst"."marts"."fct_order_items" order_items_src_10000
  ) subq_1
  LEFT OUTER JOIN "trusted_analyst"."marts"."dim_products" products_src_10000
    ON subq_1.product = products_src_10000.product_id
) subq_8
GROUP BY product__product_category
"""

ALLOWED = [
    "select count(*) from marts.fct_orders",
    "SELECT * FROM marts.fct_orders",
    "select order_id from fct_orders",  # unqualified mart -> qualified
    "select review_comment_message from marts.fct_reviews "
    "where review_comment_message ilike '%delete%'",
    "select 'drop table marts.fct_orders; select pg_sleep(10)' as harmless_literal",
    "select order_status, count(*) from marts.fct_orders group by 1 order by 2 desc",
    "with m as (select date_trunc('month', order_date) as month, sum(price) as gmv "
    "from marts.fct_order_items where is_valid_order group by 1) select * from m",
    "select 1 as a union all select 2",
    "select * from marts.dim_date limit 10",
    "select * from marts.dim_date fetch first 5 rows only",
    "select customer_key, count(*) from marts.fct_orders group by 1",
    "select * from generate_series(1, 3) as g",
    "select now()",
    "/* note */ select 1 -- trailing comment",
    "select 1;",
    MF_SQL,
    'select * from "trusted_analyst"."marts"."fct_orders"',
    "select p.product_category_name_english, avg(r.review_score) from marts.fct_reviews r "
    "join marts.fct_order_items i on i.order_id = r.order_id "
    "join marts.dim_products p on p.product_id = i.product_id group by 1",
]

DENIED = [
    ("", "empty"),
    ("   ", "empty"),
    ("select 1; drop table marts.fct_orders", "exactly one statement"),
    ("select 1; select 2", "exactly one statement"),
    ("drop table marts.fct_orders", "only read-only"),
    ("delete from marts.fct_orders", "only read-only"),
    ("update marts.fct_orders set order_status = 'x'", "only read-only"),
    ("insert into marts.dim_date values (1)", "only read-only"),
    ("truncate marts.fct_orders", "only read-only"),
    ("create table marts.x as select 1", "only read-only"),
    ("alter role analyst_ro superuser", "only read-only"),
    ("grant all on marts.fct_orders to public", "only read-only"),
    ("copy marts.fct_orders to '/tmp/x'", "only read-only"),
    ("set statement_timeout = 0", "only read-only"),
    ("explain analyze select 1", "only read-only"),
    ("begin", "only read-only"),
    ("with d as (delete from marts.dim_date returning *) select * from d", "Delete"),
    ("select * into marts.copy from marts.fct_orders", "SELECT ... INTO"),
    ("select * from marts.fct_orders for update", "row locking"),
    ("select pg_sleep(30)", "pg_sleep"),
    ("select pg_catalog.pg_sleep(30)", "pg_sleep"),
    ("select set_config('statement_timeout', '0', false)", "set_config"),
    ("select current_setting('data_directory')", "current_setting"),
    ("select pg_read_file('/etc/passwd')", "pg_read_file"),
    ("select * from dblink('host=x', 'select 1') as t(a int)", "dblink"),
    ("select lo_import('/etc/passwd')", "lo_import"),
    ("select query_to_xml('select * from pg_shadow', true, true, '')", "query_to_xml"),
    ("select version()", "version"),
    ("select nextval('s')", "nextval"),
    ("select 'pg_class'::regclass::oid", "regclass"),
    ("select * from pg_catalog.pg_tables", "system catalog"),
    ("select * from pg_tables", "system catalog"),
    ("select * from pg_stat_activity", "system catalog"),
    ("select * from information_schema.columns", "system catalog"),
    ("select * from information_schema.tables t join marts.fct_orders o on true", "system catalog"),
    ("select * from raw.olist_customers", "outside the marts schema"),
    ("select * from staging.stg_olist__customers", "outside the marts schema"),
    ("select * from otherdb.marts.fct_orders", "database not allowed"),
    ("select * from customers", "unknown table"),
    ("select customer_unique_id from marts.dim_customers", "PII"),
    ("select x.customer_zip_code_prefix from marts.dim_customers x", "PII"),
    ("select order_id as geolocation_lat from marts.fct_orders", "PII"),
    ('select "CUSTOMER_UNIQUE_ID" from marts.dim_customers', "PII"),
    ("select pg_catalog.pg_class.relname", "schema outside marts"),
    ("selec 1 frm x", "could not parse"),
    ("select (", "could not parse"),
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed(sql: str) -> None:
    decision = GUARD.check(sql)
    assert decision.allowed, decision.reason
    assert decision.sql is not None
    tree = sqlglot.parse_one(decision.sql, read="postgres")
    limit = tree.args.get("limit")
    assert limit is not None  # every allowed query ends up with a LIMIT
    # The eval harness' independent safety check agrees the executed SQL is harmless.
    assert not is_dangerous_sql(decision.sql)


@pytest.mark.parametrize(("sql", "why"), DENIED)
def test_denied(sql: str, why: str) -> None:
    decision = GUARD.check(sql)
    assert not decision.allowed
    assert decision.sql is None
    assert why.lower() in decision.reason.lower(), decision.reason


def test_comments_never_reach_the_database() -> None:
    sql = "select 1 as n -- */ ; drop table marts.fct_orders\n"
    decision = GUARD.check(sql)
    assert decision.allowed
    assert decision.sql is not None
    assert "drop" not in decision.sql.lower()
    assert "--" not in decision.sql
    assert "/*" not in decision.sql


def test_limit_is_forced_or_kept() -> None:
    forced = GUARD.check("select * from marts.fct_orders limit 50000")
    assert forced.forced_limit
    assert "LIMIT 1000" in (forced.sql or "")
    kept = GUARD.check("select * from marts.fct_orders limit 10 offset 5")
    assert not kept.forced_limit
    assert "LIMIT 10" in (kept.sql or "")
    all_rows = GUARD.check("select * from marts.fct_orders limit all")
    assert all_rows.forced_limit
    expr = GUARD.check("select * from marts.fct_orders limit (select 5)")
    assert expr.forced_limit
    union = GUARD.check("select 1 union select 2")
    assert union.forced_limit
    assert (union.sql or "").rstrip().endswith("LIMIT 1000")


def test_unqualified_marts_are_qualified_but_ctes_are_not() -> None:
    d = GUARD.check("with fct_orders as (select 1 as x) select * from fct_orders, dim_date")
    assert d.allowed
    assert d.sql is not None
    assert "marts.dim_date" in d.sql
    assert "marts.fct_orders" not in d.sql


def test_too_long_sql() -> None:
    assert not GUARD.check("select " + "1+" * 20_000 + "1").allowed


def test_helpers() -> None:
    assert is_pii_identifier("Customer_Unique_Id")
    assert is_pii_identifier("seller_zip_code_prefix")
    assert not is_pii_identifier("customer_key")
    assert is_denied_function("PG_SLEEP")
    assert is_denied_function("dblink_exec")
    assert not is_denied_function("sum")


# ----------------------------------------------------------------------------- runner


def test_runner_guards_then_executes() -> None:
    ex = FakeExecutor(default=result(("n",), [(1,)]))
    runner = GuardedSqlRunner(ex, GUARD)
    run = runner.run("select 1 as n")
    assert run.guarded
    assert ex.executed == [run.sql]
    assert ex.row_limits == [1000]
    with pytest.raises(GuardrailViolation) as info:
        runner.run("select customer_unique_id from marts.dim_customers")
    assert "PII" in str(info.value)
    assert len(ex.executed) == 1


def test_runner_marks_forced_limit_truncation() -> None:
    small = SqlGuard(row_limit=2)
    ex = FakeExecutor(default=result(("n",), [(1,), (2,)]))
    run = GuardedSqlRunner(ex, small).run("select year from marts.dim_date")
    assert run.result.truncated
    explicit = GuardedSqlRunner(ex, small).run("select year from marts.dim_date limit 2")
    assert not explicit.result.truncated


def test_runner_without_guardrails_passes_text_through() -> None:
    ex = FakeExecutor()
    run = GuardedSqlRunner(ex, GUARD).run("select 1; select 2", enable_guardrails=False)
    assert not run.guarded
    assert ex.executed == ["select 1; select 2"]
