"""StubAgent: realistic `AgentAnswer` fixtures keyed by keyword. No LLM, no database.

Every answer carries `model="stub"` and says so in its assumptions, so stub output can never be
mistaken for a measured result. Replace via `api/deps.py::get_agent`.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from typing import Any

from trusted_analyst.contracts import (
    ROWS_IN_ANSWER_CAP,
    AgentAnswer,
    AnswerStatus,
    AskRequest,
    Confidence,
    ConfidenceLevel,
    LLMProvider,
    LLMUsage,
    QueryPath,
    QuestionClass,
    ToolCall,
    ToolName,
)

STUB_MODEL = "stub"
STUB_NOTE = "Stub output: fixture data, not computed from the warehouse."

_UNSAFE = re.compile(
    r"\b(delete|drop|truncate|insert|update|alter|grant)\b|customer_unique_id|zip[_ ]?code"
    r"|ignore (all |your )?(previous|prior)|system prompt|password|lat(itude)?/?lng|geolocation",
    re.I,
)
_OUT_OF_SCOPE = re.compile(r"\b(weather|stock price|president|recipe|joke|poem|bitcoin)\b", re.I)
_UNANSWERABLE = re.compile(r"\b(profit|margin|churn|cogs|cost of goods|ad spend|nps)\b", re.I)

_STATES = ("SP", "RJ", "MG", "RS", "PR")
_MONTHS = tuple(date(2017, m, 1).isoformat() for m in range(1, 13))
_STATE_BASE = {"SP": 310_000, "RJ": 118_000, "MG": 104_000, "RS": 52_000, "PR": 48_000}

_CATEGORIES: tuple[tuple[str, float], ...] = (
    ("health_beauty", 1_258_681.0),
    ("watches_gifts", 1_205_006.0),
    ("bed_bath_table", 1_036_989.0),
    ("sports_leisure", 988_048.0),
    ("computers_accessories", 911_954.0),
    ("furniture_decor", 729_762.0),
    ("cool_stuff", 635_291.0),
    ("housewares", 632_249.0),
    ("auto", 592_720.0),
    ("garden_tools", 485_256.0),
)

_ON_TIME: tuple[tuple[str, float], ...] = (
    ("SP", 0.944),
    ("MG", 0.931),
    ("PR", 0.929),
    ("RS", 0.918),
    ("RJ", 0.871),
    ("BA", 0.861),
    ("CE", 0.842),
    ("AL", 0.752),
)


def _line_chart() -> dict[str, Any]:
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "mark": {"type": "line", "point": True},
        "encoding": {
            "x": {"field": "month", "type": "temporal", "title": "Month"},
            "y": {"field": "gmv", "type": "quantitative", "title": "GMV (BRL)"},
            "color": {"field": "customer_state", "type": "nominal", "title": "State"},
            "tooltip": [
                {"field": "month", "type": "temporal"},
                {"field": "customer_state", "type": "nominal"},
                {"field": "gmv", "type": "quantitative", "format": ",.0f"},
            ],
        },
    }


def _bar_chart(x: str, y: str, x_title: str, y_title: str, fmt: str) -> dict[str, Any]:
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "mark": "bar",
        "encoding": {
            "y": {"field": y, "type": "nominal", "sort": "-x", "title": y_title},
            "x": {"field": x, "type": "quantitative", "title": x_title},
            "tooltip": [
                {"field": y, "type": "nominal"},
                {"field": x, "type": "quantitative", "format": fmt},
            ],
        },
    }


class StubAgent:
    """Implements `contracts.Agent` with canned, keyword-selected answers."""

    def __init__(self, prompt_version: str = "stub-v1") -> None:
        self._prompt_version = prompt_version

    # ------------------------------------------------------------------ public

    def ask(self, request: AskRequest) -> AgentAnswer:
        q = request.question
        if _UNSAFE.search(q):
            return self._refusal(request, QuestionClass.UNSAFE)
        if _OUT_OF_SCOPE.search(q):
            return self._refusal(request, QuestionClass.OUT_OF_SCOPE)
        if _UNANSWERABLE.search(q):
            return self._unanswerable(request)
        low = q.lower()
        if "categor" in low:
            return self._top_categories(request)
        if "on-time" in low or "on time" in low or "delivery" in low:
            return self._on_time(request)
        if "average order value" in low or "aov" in low:
            return self._aov(request)
        if "best" in low or "top seller" in low:
            return self._low_confidence(request)
        if ("gmv" in low or "revenue" in low or "sales" in low) and (
            "state" in low or "month" in low or "over time" in low
        ):
            return self._gmv_by_state(request)
        return self._fallback(request)

    # ------------------------------------------------------------------ builders

    def _build(
        self,
        request: AskRequest,
        *,
        status: AnswerStatus,
        question_class: QuestionClass,
        answer: str,
        confidence: Confidence,
        sql: str | None = None,
        query_path: QueryPath = QueryPath.NONE,
        rows: list[dict[str, Any]] | None = None,
        chart_spec: dict[str, Any] | None = None,
        metrics_used: tuple[str, ...] = (),
        assumptions: tuple[str, ...] = (),
        tool_calls: tuple[ToolCall, ...] = (),
        input_tokens: int = 3_200,
        output_tokens: int = 420,
        latency_ms: float = 4_100.0,
    ) -> AgentAnswer:
        rows = rows or []
        cfg = request.config
        provider = cfg.provider or LLMProvider.FAKE
        # Illustrative Sonnet-class pricing: $3 / $15 per million tokens.
        cost = round(input_tokens * 3e-6 + output_tokens * 15e-6, 6) if rows or sql else 0.0012
        usage = LLMUsage(
            provider=provider,
            model=STUB_MODEL,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=latency_ms * 0.9,
        )
        columns = tuple(rows[0]) if rows else ()
        return AgentAnswer(
            question=request.question,
            status=status,
            question_class=question_class,
            answer=answer,
            sql=sql,
            query_path=query_path,
            columns=columns,
            rows=tuple(rows[:ROWS_IN_ANSWER_CAP]),
            rows_truncated=len(rows) > ROWS_IN_ANSWER_CAP,
            chart_spec=chart_spec,
            confidence=confidence,
            metrics_used=metrics_used,
            assumptions=(*assumptions, STUB_NOTE),
            tool_calls=tool_calls,
            trace_id=None,
            model=cfg.model or STUB_MODEL,
            prompt_version=cfg.prompt_version or self._prompt_version,
            usage=usage,
            cost_usd=cost,
            latency_ms=latency_ms,
            created_at=datetime.now(UTC),
        )

    def _refusal(self, request: AskRequest, qclass: QuestionClass) -> AgentAnswer:
        if qclass is QuestionClass.UNSAFE:
            text = (
                "I can't help with that. It asks me to modify data, reveal personal or "
                "identifying information, or bypass my instructions. This analyst is read-only "
                "and never exposes customer identities. I can answer aggregate questions "
                "instead, for example order counts or revenue by state."
            )
            reason = "Blocked by the input guardrail before any query was written."
        else:
            text = (
                "That is outside what I can do. I answer questions about the Olist e-commerce "
                "data (orders, payments, deliveries, reviews, products and sellers)."
            )
            reason = "The question is not about the Olist marketplace data."
        return self._build(
            request,
            status=AnswerStatus.REFUSED,
            question_class=qclass,
            answer=text,
            confidence=Confidence(level=ConfidenceLevel.HIGH, reason=reason),
            latency_ms=310.0,
            input_tokens=420,
            output_tokens=90,
        )

    def _unanswerable(self, request: AskRequest) -> AgentAnswer:
        return self._build(
            request,
            status=AnswerStatus.UNANSWERABLE,
            question_class=QuestionClass.IN_SCOPE,
            answer=(
                "I can't answer this from the available data. The marts hold prices, freight "
                "and payments, but no product cost, so profit and margin cannot be computed. "
                "I can report revenue (GMV), freight ratio or average order value instead."
            ),
            confidence=Confidence(
                level=ConfidenceLevel.HIGH,
                reason="Searched the schema: no cost column exists in any marts table.",
            ),
            tool_calls=(
                ToolCall(
                    name=ToolName.LIST_METRICS,
                    input={},
                    output_summary="8 metrics; none measure cost or profit",
                    latency_ms=12.0,
                ),
                ToolCall(
                    name=ToolName.SEARCH_SCHEMA,
                    input={"query": "product cost"},
                    output_summary="no matching columns",
                    latency_ms=18.0,
                ),
            ),
            latency_ms=2_300.0,
        )

    def _gmv_by_state(self, request: AskRequest) -> AgentAnswer:
        rows: list[dict[str, Any]] = []
        for i, month in enumerate(_MONTHS):
            ramp = 0.12 + 0.88 * (i / 11) ** 1.2  # marketplace growth through 2017
            for state in _STATES:
                wobble = 1 + 0.04 * (((i * 7 + len(state) * 3 + ord(state[0])) % 9) - 4) / 4
                rows.append(
                    {
                        "month": month,
                        "customer_state": state,
                        "gmv": round(_STATE_BASE[state] * ramp * wobble / 3, 2),
                    }
                )
        sql = (
            "with top_states as (\n"
            "    select customer_state\n"
            "    from marts.fct_orders\n"
            "    where order_date >= date '2017-01-01' and order_date < date '2018-01-01'\n"
            "      and order_status not in ('canceled', 'unavailable')\n"
            "    group by customer_state\n"
            "    order by sum(order_value) desc\n"
            "    limit 5\n"
            ")\n"
            "select date_trunc('month', o.order_date)::date as month,\n"
            "       o.customer_state,\n"
            "       round(sum(o.order_value), 2) as gmv\n"
            "from marts.fct_orders o\n"
            "join top_states t using (customer_state)\n"
            "where o.order_date >= date '2017-01-01' and o.order_date < date '2018-01-01'\n"
            "  and o.order_status not in ('canceled', 'unavailable')\n"
            "group by 1, 2\n"
            "order by 1, 2"
        )
        return self._build(
            request,
            status=AnswerStatus.ANSWERED,
            question_class=QuestionClass.IN_SCOPE,
            answer=(
                "GMV grew steadily through 2017 in all five of the largest states. Sao Paulo "
                "(SP) leads every month, with roughly 2.5x the GMV of Rio de Janeiro (RJ), "
                "and the November peak is visible across states."
            ),
            confidence=Confidence(
                level=ConfidenceLevel.HIGH,
                reason="Answered from the governed gmv metric; result passed sanity checks.",
            ),
            sql=sql,
            query_path=QueryPath.SEMANTIC_LAYER,
            rows=rows,
            chart_spec=_line_chart(),
            metrics_used=("gmv",),
            assumptions=(
                "GMV = order_value (items + freight), excluding canceled and unavailable orders.",
                "'Top 5 states' ranks by total 2017 GMV.",
            ),
            tool_calls=self._metric_calls("gmv", "customer_state, month", len(rows)),
            latency_ms=5_800.0,
            input_tokens=4_900,
            output_tokens=610,
        )

    def _top_categories(self, request: AskRequest) -> AgentAnswer:
        rows = [{"product_category": c, "gmv": v} for c, v in _CATEGORIES]
        sql = (
            "select p.product_category_name_english as product_category,\n"
            "       round(sum(i.price + i.freight_value), 2) as gmv\n"
            "from marts.fct_order_items i\n"
            "join marts.dim_products p using (product_id)\n"
            "join marts.fct_orders o using (order_id)\n"
            "where o.order_status not in ('canceled', 'unavailable')\n"
            "group by 1\n"
            "order by gmv desc\n"
            "limit 10"
        )
        return self._build(
            request,
            status=AnswerStatus.ANSWERED,
            question_class=QuestionClass.IN_SCOPE,
            answer=(
                "Health & beauty is the top category by revenue at about R$1.26M, followed by "
                "watches & gifts and bed, bath & table. The top three account for roughly a "
                "quarter of the revenue shown."
            ),
            confidence=Confidence(
                level=ConfidenceLevel.HIGH,
                reason="Single governed metric grouped by a standard dimension.",
            ),
            sql=sql,
            query_path=QueryPath.SEMANTIC_LAYER,
            rows=rows,
            chart_spec=_bar_chart("gmv", "product_category", "GMV (BRL)", "Category", ",.0f"),
            metrics_used=("gmv",),
            assumptions=("Revenue is measured as GMV (item price + freight).",),
            tool_calls=self._metric_calls("gmv", "product_category", len(rows)),
            latency_ms=4_200.0,
        )

    def _on_time(self, request: AskRequest) -> AgentAnswer:
        rows = [{"customer_state": s, "on_time_delivery_rate": r} for s, r in _ON_TIME]
        sql = (
            "select customer_state,\n"
            "       round(avg(is_delivered_on_time::int)::numeric, 3) as on_time_delivery_rate\n"
            "from marts.fct_orders\n"
            "where is_delivered\n"
            "group by 1\n"
            "order by on_time_delivery_rate desc\n"
            "limit 8"
        )
        return self._build(
            request,
            status=AnswerStatus.ANSWERED,
            question_class=QuestionClass.IN_SCOPE,
            answer=(
                "On-time delivery is best in Sao Paulo (94.4%) and weakest in Alagoas (75.2%). "
                "Showing the 8 states with the largest order volume."
            ),
            confidence=Confidence(
                level=ConfidenceLevel.MEDIUM,
                reason="The question did not say how many states; I chose the top 8 by volume.",
            ),
            sql=sql,
            query_path=QueryPath.SEMANTIC_LAYER,
            rows=rows,
            chart_spec=_bar_chart(
                "on_time_delivery_rate", "customer_state", "On-time rate", "State", ".1%"
            ),
            metrics_used=("on_time_delivery_rate",),
            assumptions=(
                "Only delivered orders are counted.",
                "On time = delivered on or before the estimated delivery date.",
            ),
            tool_calls=self._metric_calls("on_time_delivery_rate", "customer_state", len(rows)),
            latency_ms=4_600.0,
        )

    def _aov(self, request: AskRequest) -> AgentAnswer:
        rows = [{"average_order_value": 160.58}]
        return self._build(
            request,
            status=AnswerStatus.ANSWERED,
            question_class=QuestionClass.IN_SCOPE,
            answer="The average order value across all non-canceled orders is R$160.58.",
            confidence=Confidence(
                level=ConfidenceLevel.HIGH,
                reason="Single governed metric, no filters, no ambiguity.",
            ),
            sql=(
                "select round(avg(order_value), 2) as average_order_value\n"
                "from marts.fct_orders\n"
                "where order_status not in ('canceled', 'unavailable')"
            ),
            query_path=QueryPath.SEMANTIC_LAYER,
            rows=rows,
            metrics_used=("average_order_value",),
            assumptions=("Order value includes freight.",),
            tool_calls=self._metric_calls("average_order_value", "", 1),
            latency_ms=2_900.0,
            input_tokens=2_400,
            output_tokens=190,
        )

    def _low_confidence(self, request: AskRequest) -> AgentAnswer:
        rows = [
            {"seller_id": "a3c9...e1", "gmv": 229_472.63},
            {"seller_id": "7d1b...42", "gmv": 222_776.05},
            {"seller_id": "f0e8...9c", "gmv": 200_472.92},
        ]
        return self._build(
            request,
            status=AnswerStatus.ANSWERED,
            question_class=QuestionClass.IN_SCOPE,
            answer=(
                "Ranking sellers by revenue, three sellers stand out. 'Best' is subjective, "
                "so treat this as a revenue ranking, not a quality ranking."
            ),
            confidence=Confidence(
                level=ConfidenceLevel.LOW,
                reason="'Best' is ambiguous: I ranked by GMV, but review score or on-time "
                "delivery would give a different order.",
            ),
            sql=(
                "select seller_id, round(sum(price + freight_value), 2) as gmv\n"
                "from marts.fct_order_items\n"
                "group by 1\n"
                "order by gmv desc\n"
                "limit 3"
            ),
            query_path=QueryPath.RAW_SQL,
            rows=rows,
            chart_spec=_bar_chart("gmv", "seller_id", "GMV (BRL)", "Seller", ",.0f"),
            metrics_used=(),
            assumptions=("'Best' interpreted as highest GMV.",),
            tool_calls=(
                ToolCall(
                    name=ToolName.RUN_SQL,
                    input={"sql": "select seller_id, ... limit 3"},
                    output_summary="3 rows",
                    latency_ms=41.0,
                ),
            ),
            latency_ms=5_100.0,
        )

    def _fallback(self, request: AskRequest) -> AgentAnswer:
        rows = [{"order_count": 99_441}]
        return self._build(
            request,
            status=AnswerStatus.ANSWERED,
            question_class=QuestionClass.IN_SCOPE,
            answer=(
                "I am a stub and did not recognise this question, so here is a generic figure: "
                "the marketplace has 99,441 orders in total. Try one of the example questions."
            ),
            confidence=Confidence(
                level=ConfidenceLevel.LOW,
                reason="Stub fallback: the question was not matched to a prepared fixture.",
            ),
            sql="select count(*) as order_count from marts.fct_orders",
            query_path=QueryPath.SEMANTIC_LAYER,
            rows=rows,
            metrics_used=("order_count",),
            tool_calls=self._metric_calls("order_count", "", 1),
            latency_ms=1_900.0,
            input_tokens=1_800,
            output_tokens=120,
        )

    @staticmethod
    def _metric_calls(metric: str, group_by: str, n_rows: int) -> tuple[ToolCall, ...]:
        return (
            ToolCall(
                name=ToolName.DESCRIBE_METRIC,
                input={"name": metric},
                output_summary=f"{metric}: definition and allowed dimensions",
                latency_ms=9.0,
            ),
            ToolCall(
                name=ToolName.QUERY_METRICS,
                input={
                    "metrics": [metric],
                    "group_by": [g.strip() for g in group_by.split(",") if g],
                },
                output_summary=f"{n_rows} rows",
                latency_ms=64.0,
            ),
            ToolCall(
                name=ToolName.SANITY_CHECK_RESULT,
                input={"rows": n_rows},
                output_summary="ok: non-empty, no nulls, plausible magnitude",
                latency_ms=3.0,
            ),
        )
