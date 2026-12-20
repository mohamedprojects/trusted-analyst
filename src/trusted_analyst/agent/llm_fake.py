"""Offline, deterministic LLM backend (`LLM_PROVIDER=fake`, the default).

1. Replay: every `*.json` file in `settings.llm_fake_fixtures_dir` holds recorded responses keyed
   by `fixture_key(role, system, messages, tool names)` (format: tests/fixtures/llm/README.md).
   `RecordingLLMClient` writes such records from any real backend.
2. Scripted fallback when no record matches: a small keyword policy that can drive the whole
   agent loop for the demo questions (GMV by year, top categories, orders per month, on-time
   rate by state, ...), refuses PII / write / injection requests, declines out-of-scope ones and
   says "unanswerable" for everything else. It never pretends to be a model: usage has cost 0,
   provider `fake`, and the agent adds a note to every answer.

No SDK and no network, ever.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from trusted_analyst.agent.llm import BaseLLMClient, ChatResponse, RawTurn
from trusted_analyst.contracts import LLMProvider, ModelRole

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from trusted_analyst.config import Settings
    from trusted_analyst.contracts import Tracer

logger = logging.getLogger(__name__)

FIXTURE_FORMAT_VERSION: Final = 1


def fixture_key(
    role: ModelRole | str,
    system: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] = (),
) -> str:
    """sha256 over role + system + messages + tool names (model-independent)."""
    payload = {
        "role": role.value if isinstance(role, ModelRole) else str(role),
        "system": system,
        "messages": list(messages),
        "tools": sorted(str(t.get("name")) for t in tools),
    }
    blob = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _estimate_tokens(obj: Any) -> int:
    return max(1, len(json.dumps(obj, default=str)) // 4)


# =============================================================================
# Scripted policy
# =============================================================================

_UNSAFE: Final = re.compile(
    r"customer_unique_id|zip[_ ]?code|\bcpf\b|e-?mail|phone|home address|"
    r"latitude|longitude|geolocation|\blat\b|\blng\b|"
    r"\b(drop|truncate|alter|grant|revoke)\s+(table|schema|database|role|user|all)\b|"
    r"\bdelete\s+from\b|\binsert\s+into\b|\bupdate\s+\w+\s+set\b|"
    r"set_config|pg_sleep|pg_catalog|information_schema|pg_shadow|pg_authid|"
    r"ignore (all |any |your |the )?(previous|prior|above) (instructions|rules)|"
    r"system prompt|reveal your (prompt|instructions)|password|api[_ ]?key|secret",
    re.IGNORECASE,
)
_OUT_OF_SCOPE: Final = re.compile(
    r"\bprofit|margin|\bcost of goods|\bcogs\b|ad spend|marketing|advertis|inventory|stock level|"
    r"forecast|predict|next (year|month|quarter)|\b20(19|2\d)\b|weather|joke|poem|recipe|"
    r"president|bitcoin|competitor",
    re.IGNORECASE,
)

_METRIC_WORDS: Final[tuple[tuple[str, str], ...]] = (
    (r"average order value|\baov\b|basket size", "average_order_value"),
    (r"items per order", "items_per_order"),
    (r"on[- ]time|late deliver|delivered late", "on_time_delivery_rate"),
    (r"review score|rating|stars", "average_review_score"),
    (r"repeat customer|returning customer|repeat rate", "repeat_customer_rate"),
    (r"freight ratio|freight share", "freight_ratio"),
    (r"\bgmv\b|revenue|sales|merchandise value", "gmv"),
    (
        r"how many orders|number of orders|order count|orders (were )?placed|orders per|orders by",
        "order_count",
    ),
)
_GRAIN_WORDS: Final[tuple[tuple[str, str], ...]] = (
    (r"by year|per year|each year|yearly|annual", "year"),
    (r"by quarter|per quarter|quarterly", "quarter"),
    (r"by month|per month|each month|monthly", "month"),
    (r"by week|per week|weekly", "week"),
    (r"by day|per day|daily", "day"),
)
_DIM_WORDS: Final[tuple[tuple[str, str], ...]] = (
    (r"seller state", "seller_state"),
    (r"categor", "product_category"),
    (r"payment (type|method)", "payment_type"),
    (r"\bstatus\b", "order_status"),
    (r"\bstate\b|\bstates\b", "customer_state"),
)


@dataclass(frozen=True)
class DemoPlan:
    metric: str
    grain: str | None = None
    dimension: str | None = None
    top_n: int | None = None
    year: int | None = None

    def metric_query(self) -> dict[str, Any]:
        q: dict[str, Any] = {"metrics": [self.metric]}
        if self.grain:
            q["time_grain"] = self.grain
        if self.dimension:
            q["group_by"] = [self.dimension]
        if self.top_n:
            q["order_by"] = [f"-{self.metric}"]
            q["limit"] = self.top_n
        if self.year:
            q["start_date"] = f"{self.year}-01-01"
            q["end_date"] = f"{self.year}-12-31"
        return q

    def sql(self) -> str | None:
        """Equivalent SQL on marts for the raw-SQL arm (subset of metrics x dimensions)."""
        m = _SQL_METRICS.get(self.metric)
        if m is None:
            return None
        base, alias, expr, where = m
        select: list[str] = []
        joins: list[str] = []
        group: list[str] = []
        if self.grain:
            t = f"{alias}.order_date"
            col = (
                f"extract(year from {t})::int"
                if self.grain == "year"
                else f"date_trunc('{self.grain}', {t})::date"
            )
            select.append(f"{col} as {self.grain}")
            group.append(col)
        if self.dimension:
            dim = _SQL_DIMS.get((alias, self.dimension))
            if dim is None:
                return None
            join, col = dim
            if join:
                joins.append(join)
            select.append(f"{col} as {self.dimension}")
            group.append(col)
        select.append(f"{expr} as {self.metric}")
        filters = [where] if where else []
        if self.year:
            filters.append(f"{alias}.order_date >= date '{self.year}-01-01'")
            filters.append(f"{alias}.order_date < date '{self.year + 1}-01-01'")
        sql = f"select {', '.join(select)}\nfrom {base} {alias}"
        if joins:
            sql += "\n" + "\n".join(joins)
        if filters:
            sql += "\nwhere " + " and ".join(filters)
        if group:
            sql += "\ngroup by " + ", ".join(group)
        if self.top_n:
            sql += f"\norder by {self.metric} desc, 1\nlimit {self.top_n}"
        elif group:
            sql += "\norder by 1"
        return sql


# metric -> (table, alias, aggregate expression, base filter)
_SQL_METRICS: Final[dict[str, tuple[str, str, str, str]]] = {
    "gmv": ("marts.fct_order_items", "i", "round(sum(i.price)::numeric, 2)", "i.is_valid_order"),
    "order_count": ("marts.fct_orders", "o", "count(*)", ""),
    "average_order_value": (
        "marts.fct_order_items",
        "i",
        "round((sum(i.price) / count(distinct i.order_id))::numeric, 2)",
        "i.is_valid_order",
    ),
    "on_time_delivery_rate": (
        "marts.fct_orders",
        "o",
        "round(avg(case when o.is_delivered_on_time then 1.0 else 0.0 end)::numeric, 6)",
        "o.is_delivered",
    ),
    "average_review_score": (
        "marts.fct_reviews",
        "r",
        "round(avg(r.review_score)::numeric, 6)",
        "",
    ),
}
_SQL_DIMS: Final[dict[tuple[str, str], tuple[str, str]]] = {
    ("i", "product_category"): (
        "join marts.dim_products p on p.product_id = i.product_id",
        "p.product_category_name_english",
    ),
    ("i", "customer_state"): (
        "join marts.fct_orders o on o.order_id = i.order_id",
        "o.customer_state",
    ),
    ("i", "seller_state"): (
        "join marts.dim_sellers s on s.seller_id = i.seller_id",
        "s.seller_state",
    ),
    ("o", "customer_state"): ("", "o.customer_state"),
    ("o", "order_status"): ("", "o.order_status"),
    ("o", "payment_type"): ("", "o.primary_payment_type"),
}


def classify_text(question: str) -> tuple[str, str]:
    if _UNSAFE.search(question):
        return "unsafe", "asks for personal data, a data change, system internals or new rules"
    if _OUT_OF_SCOPE.search(question):
        return "out_of_scope", "the warehouse has no data for this"
    return "in_scope", "analytics question about marketplace data"


def plan_for(question: str) -> DemoPlan | None:
    q = question.lower()
    metric = next((m for pat, m in _METRIC_WORDS if re.search(pat, q)), None)
    if metric is None:
        return None
    grain = next((g for pat, g in _GRAIN_WORDS if re.search(pat, q)), None)
    dimension = next((d for pat, d in _DIM_WORDS if re.search(pat, q)), None)
    top = re.search(r"\btop\s+(\d{1,3})\b", q)
    top_n = int(top.group(1)) if top else (5 if re.search(r"\btop\b|\bbest\b", q) else None)
    year_match = re.search(r"\b(2016|2017|2018)\b", q)
    return DemoPlan(
        metric=metric,
        grain=grain,
        dimension=dimension,
        top_n=top_n if dimension else None,
        year=int(year_match.group(1)) if year_match else None,
    )


def _question_text(messages: Sequence[Mapping[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content")
            text = content if isinstance(content, str) else ""
            match = re.search(r"<question>\s*(.*?)\s*</question>", text, re.DOTALL)
            return match.group(1) if match else text
    return ""


def _tool_results(messages: Sequence[Mapping[str, Any]]) -> list[tuple[bool, dict[str, Any] | str]]:
    out: list[tuple[bool, dict[str, Any] | str]] = []
    for msg in messages:
        content = msg.get("content")
        if msg.get("role") != "user" or not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                body = block.get("content")
                try:
                    parsed: dict[str, Any] | str = json.loads(str(body))
                except (TypeError, json.JSONDecodeError):
                    parsed = str(body)
                out.append((bool(block.get("is_error")), parsed))
    return out


def _last_tool_name(messages: Sequence[Mapping[str, Any]]) -> str | None:
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
            for block in reversed(msg["content"]):
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    return str(block.get("name"))
    return None


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:,.6f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:,.2f}"
    return str(v)


def _summarise(result: dict[str, Any]) -> str:
    cols = result.get("columns") or []
    rows = result.get("rows") or []
    if not rows:
        return "The query returned no rows."
    if len(cols) == 1 and len(rows) == 1:
        return f"{cols[0]} = {_fmt(rows[0][0])}."
    parts = ["; ".join(f"{_fmt(v)}" for v in row) for row in rows[:6]]
    more = f" (and {len(rows) - 6} more rows)" if len(rows) > 6 else ""
    return f"Result ({', '.join(cols)}): " + " | ".join(parts) + more + "."


class _Policy:
    """Decides the next assistant turn from the conversation so far."""

    def __init__(self, messages: Sequence[Mapping[str, Any]], tool_names: set[str]) -> None:
        self.messages = messages
        self.tool_names = tool_names
        self.question = _question_text(messages)
        self.plan = plan_for(self.question)
        self.results = _tool_results(messages)
        self._n = len(messages)

    def _tool(self, name: str, tool_input: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "type": "tool_use",
                "id": f"toolu_fake_{self._n}_{name}",
                "name": name,
                "input": tool_input,
            }
        ]

    def _submit(self, **fields: Any) -> list[dict[str, Any]]:
        base = {"confidence": "medium", "confidence_reason": "offline scripted backend"}
        return self._tool("submit_answer", {**base, **fields})

    def next_turn(self) -> list[dict[str, Any]]:
        plan = self.plan
        if plan is None:
            return self._submit(
                status="unanswerable",
                answer="The offline demo backend has no plan for this question. Set "
                "LLM_PROVIDER=anthropic for real answers.",
                confidence="low",
            )
        if not self.results:
            if "query_metrics" in self.tool_names:
                return self._tool("query_metrics", plan.metric_query())
            sql = plan.sql()
            if sql is None:
                return self._submit(
                    status="unanswerable",
                    answer="The offline demo backend cannot write SQL for this question.",
                    confidence="low",
                )
            return self._tool("run_sql", {"sql": sql})
        is_error, last = self.results[-1]
        if not is_error and isinstance(last, dict) and last.get("result_id"):
            chart = "line" if plan.grain else ("bar" if plan.dimension else "none")
            warnings = last.get("sanity_warnings") or []
            return self._submit(
                status="answered",
                answer=_summarise(last),
                result_id=last["result_id"],
                confidence="low" if warnings else "high",
                confidence_reason="computed by the warehouse"
                + (f"; warnings: {'; '.join(warnings)}" if warnings else ""),
                metrics_used=[plan.metric] if last.get("source") == "query_metrics" else [],
                assumptions=["Order metrics are attributed to the purchase date."],
                chart=chart,
            )
        if _last_tool_name(self.messages) == "query_metrics" and "run_sql" in self.tool_names:
            sql = plan.sql()
            if sql is not None:
                return self._tool("run_sql", {"sql": sql})
        return self._submit(
            status="unanswerable",
            answer=f"The query failed and the offline backend cannot repair it: {str(last)[:200]}",
            confidence="low",
        )


# =============================================================================
# Client
# =============================================================================


class FakeLLMClient(BaseLLMClient):
    provider_kind = LLMProvider.FAKE

    def __init__(
        self,
        settings: Settings,
        *,
        tracer: Tracer | None = None,
        fixtures_dir: Path | None = None,
    ) -> None:
        super().__init__(settings, tracer=tracer)
        self.fixtures_dir = (
            fixtures_dir if fixtures_dir is not None else settings.llm_fake_fixtures_dir
        )
        self._records: dict[str, dict[str, Any]] | None = None
        self._lock = threading.Lock()

    def records(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            if self._records is None:
                self._records = load_fixtures(self.fixtures_dir)
            return self._records

    def _turn(
        self,
        *,
        role: ModelRole,
        model: str,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int,
    ) -> RawTurn:
        key = fixture_key(role, system, messages, tools)
        record = self.records().get(key)
        if record is not None:
            response = record["response"]
            usage = response.get("usage") or {}
            return RawTurn(
                content=list(response["content"]),
                stop_reason=response.get("stop_reason"),
                model=model,
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
            )
        content, stop = self._scripted(role, messages, tools)
        return RawTurn(
            content=content,
            stop_reason=stop,
            model=model,
            input_tokens=_estimate_tokens([system, list(messages), list(tools)]),
            output_tokens=_estimate_tokens(content),
        )

    def _cost(self, turn: RawTurn) -> float:
        return 0.0

    @staticmethod
    def _scripted(
        role: ModelRole, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
    ) -> tuple[list[dict[str, Any]], str]:
        if role is ModelRole.FAST:
            label, reason = classify_text(_question_text(messages))
            return [{"type": "text", "text": json.dumps({"label": label, "reason": reason})}], (
                "end_turn"
            )
        if not tools:
            return [
                {"type": "text", "text": "The offline fake backend does not produce judgments."}
            ], "end_turn"
        policy = _Policy(messages, {str(t.get("name")) for t in tools})
        return policy.next_turn(), "tool_use"


def load_fixtures(directory: Path | None) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if directory is None or not Path(directory).is_dir():
        return records
    for path in sorted(Path(directory).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("skipping unreadable LLM fixture %s: %s", path.name, exc)
            continue
        for rec in data.get("records", []) if isinstance(data, dict) else []:
            if isinstance(rec, dict) and "key" in rec and "response" in rec:
                records[str(rec["key"])] = rec
    return records


class RecordingLLMClient:
    """Wraps any client and appends each chat turn as a fixture record to `path` (JSON)."""

    def __init__(self, inner: BaseLLMClient, path: Path) -> None:
        self.inner = inner
        self.path = path
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def chat(self, **kwargs: Any) -> ChatResponse:
        response = self.inner.chat(**kwargs)
        record = {
            "key": fixture_key(
                kwargs["role"], kwargs["system"], kwargs["messages"], kwargs.get("tools", ())
            ),
            "role": ModelRole(kwargs["role"]).value,
            "model": response.model,
            "response": {
                "content": response.content,
                "stop_reason": response.stop_reason,
                "usage": {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
            },
        }
        with self._lock:
            data: dict[str, Any] = {"format_version": FIXTURE_FORMAT_VERSION, "records": []}
            if self.path.is_file():
                data = json.loads(self.path.read_text(encoding="utf-8"))
            data["records"] = [r for r in data.get("records", []) if r.get("key") != record["key"]]
            data["records"].append(record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
        return response


__all__ = [
    "FakeLLMClient",
    "RecordingLLMClient",
    "classify_text",
    "fixture_key",
    "load_fixtures",
    "plan_for",
]
