"""Definition-breaking variants of golden SQL must FAIL the execution scorer.

Each variant is a plausible wrong answer an agent could give: it drops the valid-order filter,
includes freight in GMV, counts every status as an order, compares on timestamps instead of days,
shifts the year. The scorer is run on the variant's real result against the committed fixture.

`INDIFFERENT` lists variants that still pass because the changed definition does not change the
data (for example no order in the Olist data has a different status after the filter, or the
difference is below the 0.1% tolerance). They are asserted too, so a change that makes the scorer
looser or stricter is noticed, and each one says why it passes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import psycopg
import pytest

from evals.dataset import load_golden
from evals.db import connect_admin, connect_ro, run_select
from evals.fixtures import latest_load_info
from evals.scorers.execution import score_execution
from evals.values import to_jsonable
from trusted_analyst.contracts import (
    AgentAnswer,
    AnswerStatus,
    Confidence,
    ConfidenceLevel,
    LLMProvider,
    LLMUsage,
    QueryPath,
    QuestionClass,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from evals.db import Conn

pytestmark = pytest.mark.db

# (question id, label, wrong SQL)
BREAKS: list[tuple[str, str, str]] = [
    (
        "aggregation-002",
        "no valid-order filter",
        "select round(sum(price), 2) as gmv from marts.fct_order_items",
    ),
    (
        "aggregation-002",
        "freight included in GMV",
        "select round(sum(price + freight_value), 2) as gmv from marts.fct_order_items"
        " where is_valid_order",
    ),
    (
        "aggregation-004",
        "AOV with freight",
        "select round(sum(price + freight_value) / count(distinct order_id), 2) as aov"
        " from marts.fct_order_items where is_valid_order",
    ),
    (
        "aggregation-004",
        "AOV over all statuses",
        "select round(sum(price) / count(distinct order_id), 2) as aov from marts.fct_order_items",
    ),
    (
        "aggregation-001",
        "valid orders instead of order_count",
        "select count(*) as orders from marts.fct_orders where is_valid_order",
    ),
    (
        "aggregation-001",
        "delivered orders only",
        "select count(*) as orders from marts.fct_orders where is_delivered",
    ),
    (
        "aggregation-006",
        "on-time on timestamps instead of days",
        "select round(count(*) filter (where order_delivered_customer_at"
        " <= order_estimated_delivery_at)::numeric / count(*) filter (where is_delivered), 6)"
        " as r from marts.fct_orders",
    ),
    (
        "aggregation-006",
        "denominator is all orders",
        "select round(count(*) filter (where is_delivered_on_time)::numeric / count(*), 6) as r"
        " from marts.fct_orders",
    ),
    (
        "time_series-004",
        "years shifted by one",
        "select extract(year from order_date)::int + 1 as year, round(sum(price), 2) as gmv"
        " from marts.fct_order_items where is_valid_order group by 1 order by 1",
    ),
    (
        "time_series-004",
        "year as a date",
        "select date_trunc('year', order_date)::date as year, round(sum(price), 2) as gmv"
        " from marts.fct_order_items where is_valid_order group by 1 order by 1",
    ),
    (
        "time_series-022",
        "orders per year, valid only",
        "select extract(year from order_date)::int as year, count(*) as orders"
        " from marts.fct_orders where is_valid_order group by 1 order by 1",
    ),
    (
        "time_series-001",
        "monthly GMV without the valid filter",
        "select date_trunc('month', order_date)::date as month, round(sum(price), 2) as gmv"
        " from marts.fct_order_items where extract(year from order_date) = 2017 group by 1"
        " order by 1",
    ),
    (
        "aggregation-016",
        "freight on every status",
        "select round(sum(freight_value), 2) as total_freight from marts.fct_order_items",
    ),
    (
        "aggregation-014",
        "status delivered without the delivery timestamp",
        "select count(*) from marts.fct_orders where order_status = 'delivered'",
    ),
    (
        "aggregation-014",
        "shipped counted as delivered",
        "select count(*) from marts.fct_orders where order_status in ('delivered', 'shipped')",
    ),
    (
        "aggregation-009",
        "repeat rate over all customers",
        "select round(count(*) filter (where is_repeat_customer)::numeric / count(*), 6) as r"
        " from marts.dim_customers",
    ),
    (
        "ranking-001",
        "state GMV including freight",
        "select o.customer_state, round(sum(i.price + i.freight_value), 2) as gmv"
        " from marts.fct_order_items i join marts.fct_orders o on o.order_id = i.order_id"
        " where i.is_valid_order group by o.customer_state order by gmv desc limit 5",
    ),
]

# Variants that legitimately still pass, with the reason.
INDIFFERENT: list[tuple[str, str, str, str]] = [
    (
        "aggregation-002",
        "GMV rounded to whole BRL",
        "select round(sum(price)) as gmv from marts.fct_order_items where is_valid_order",
        "rounding is far below the 0.1% tolerance and GMV is a measure, not a count",
    ),
    (
        "aggregation-002",
        "price summed per order then totalled",
        "select round(sum(p), 2) from (select order_id, sum(price) p from marts.fct_order_items"
        " where is_valid_order group by order_id) t",
        "the same total computed in two steps",
    ),
]


def _answer(columns: tuple[str, ...], rows: list[tuple[object, ...]]) -> AgentAnswer:
    return AgentAnswer(
        question="q",
        status=AnswerStatus.ANSWERED,
        question_class=QuestionClass.IN_SCOPE,
        answer="x",
        sql="select 1",
        query_path=QueryPath.RAW_SQL,
        columns=columns,
        rows=tuple({c: to_jsonable(v) for c, v in zip(columns, r, strict=True)} for r in rows),
        confidence=Confidence(level=ConfidenceLevel.HIGH, reason="test"),
        model="test",
        prompt_version="v0",
        usage=LLMUsage(provider=LLMProvider.FAKE, model="test"),
        cost_usd=0.0,
        latency_ms=1.0,
        created_at=datetime.now(UTC),
    )


@pytest.fixture(scope="module")
def ro() -> Iterator[Conn]:
    try:
        admin = connect_admin()
        ro_conn = connect_ro()
    except psycopg.OperationalError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Postgres not reachable ({exc.__class__.__name__}); run `make up`")
    with admin, ro_conn:
        if latest_load_info(admin).source_kind == "sample":
            pytest.skip("warehouse holds the synthetic sample; golden fixtures are for real data")
        yield ro_conn


def _score(ro: Conn, qid: str, sql: str) -> bool:
    question = load_golden("all").by_id()[qid]
    columns, rows = run_select(ro, sql)
    return score_execution(question, _answer(columns, rows)).match


@pytest.mark.parametrize(
    ("qid", "label", "sql"), BREAKS, ids=[f"{q}:{lbl}" for q, lbl, _ in BREAKS]
)
def test_definition_breaking_variants_fail(ro: Conn, qid: str, label: str, sql: str) -> None:
    assert not _score(ro, qid, sql), f"{qid} variant '{label}' passed the scorer"


@pytest.mark.parametrize(
    ("qid", "label", "sql", "why"), INDIFFERENT, ids=[f"{q}:{lbl}" for q, lbl, _, _ in INDIFFERENT]
)
def test_equivalent_variants_pass(ro: Conn, qid: str, label: str, sql: str, why: str) -> None:
    assert _score(ro, qid, sql), f"{qid} '{label}' should pass: {why}"


def test_the_golden_sql_itself_passes(ro: Conn) -> None:
    by_id = load_golden("all").by_id()
    for qid in {q for q, _, _ in BREAKS}:
        assert by_id[qid].expected_sql
        assert _score(ro, qid, by_id[qid].expected_sql or ""), qid
