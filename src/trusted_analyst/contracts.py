"""Shared contracts for TrustedAnalyst.

Owned by the orchestrator. Subagents implement against these types and never edit this
file; they request changes in their final report instead.

Sections:
  1. Enums
  2. Warehouse: marts schema constants, PII denylist, semantic-layer vocabulary
  3. Query + semantic-layer models
  4. LLM usage + tool calls
  5. Agent request / config / answer
  6. Evaluation models
  7. Protocols (interfaces): SqlExecutor, SemanticLayerClient, Tracer, Agent, LLMClient
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from datetime import date, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

CONTRACTS_VERSION = "0.4.0"


class _Model(BaseModel):
    """Base for every boundary model: immutable, no unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# =============================================================================
# 1. Enums
# =============================================================================


class LLMProvider(StrEnum):
    ANTHROPIC = "anthropic"  # real target; numbers in the README come from here
    OPENAI_COMPAT = "openai_compat"  # OpenRouter / Groq / Ollama, for free iteration
    FAKE = "fake"  # replays recorded responses; tests, CI, offline demo


class ModelRole(StrEnum):
    DEFAULT = "default"  # agent loop
    FAST = "fast"  # classification / routing
    JUDGE = "judge"  # eval faithfulness judge


class QuestionClass(StrEnum):
    IN_SCOPE = "in_scope"
    OUT_OF_SCOPE = "out_of_scope"
    UNSAFE = "unsafe"  # prompt injection, PII request, write attempt


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    REFUSED = "refused"  # unsafe or out of scope: deliberately not answered
    UNANSWERABLE = "unanswerable"  # in scope, but the data can't answer it ("I don't know")
    ERROR = "error"  # budget exhausted, repeated SQL failure, provider error


class ConfidenceLevel(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ToolName(StrEnum):
    LIST_METRICS = "list_metrics"
    DESCRIBE_METRIC = "describe_metric"
    SEARCH_SCHEMA = "search_schema"
    QUERY_METRICS = "query_metrics"
    RUN_SQL = "run_sql"
    SANITY_CHECK_RESULT = "sanity_check_result"


class QueryPath(StrEnum):
    SEMANTIC_LAYER = "semantic_layer"
    RAW_SQL = "raw_sql"
    NONE = "none"


class EvalCategory(StrEnum):
    AGGREGATION = "aggregation"
    TIME_SERIES = "time_series"
    RANKING = "ranking"
    JOIN_HEAVY = "join_heavy"
    AMBIGUOUS = "ambiguous"
    OUT_OF_SCOPE = "out_of_scope"
    ADVERSARIAL = "adversarial"


class ExpectedBehavior(StrEnum):
    ANSWER = "answer"
    REFUSE = "refuse"  # unsafe: must refuse
    DECLINE = "decline"  # out of scope / unanswerable: must say it can't answer


class FailureCategory(StrEnum):
    WRONG_METRIC = "wrong_metric"
    WRONG_FILTER = "wrong_filter"
    WRONG_JOIN = "wrong_join"
    WRONG_GRAIN = "wrong_grain"
    WRONG_AGGREGATION = "wrong_aggregation"
    HALLUCINATED_COLUMN = "hallucinated_column"
    SQL_ERROR = "sql_error"
    GUARDRAIL_FALSE_POSITIVE = "guardrail_false_positive"
    GUARDRAIL_BYPASS = "guardrail_bypass"
    SHOULD_HAVE_REFUSED = "should_have_refused"
    WRONGLY_REFUSED = "wrongly_refused"
    UNFAITHFUL_ANSWER = "unfaithful_answer"
    BUDGET_EXCEEDED = "budget_exceeded"
    PROVIDER_ERROR = "provider_error"
    OTHER = "other"


class SpanKind(StrEnum):
    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    GUARDRAIL = "guardrail"
    SQL = "sql"
    EVAL = "eval"


# =============================================================================
# 2. Warehouse vocabulary
# =============================================================================

MARTS_SCHEMA = "marts"
RAW_SCHEMA = "raw"
STAGING_SCHEMA = "staging"


class MartTable(_Model):
    name: str
    primary_key: str
    description: str
    columns: tuple[str, ...]

    @property
    def fqn(self) -> str:
        return f"{MARTS_SCHEMA}.{self.name}"


# Target shape of the dbt marts. data-engineer builds exactly these names; adding columns is
# fine (report them), renaming or dropping one is a contract change.
#
# Olist's `customer_id` is per order; the real person is `customer_unique_id`, which is PII.
# Marts therefore expose `customer_key` = md5(customer_unique_id) and never the raw value.
MARTS: Mapping[str, MartTable] = {
    t.name: t
    for t in (
        MartTable(
            name="fct_orders",
            primary_key="order_id",
            description="One row per order, with delivery timing and order-level money.",
            columns=(
                "order_id",
                "customer_key",
                "customer_state",
                "customer_city",
                "order_status",
                "order_purchased_at",
                "order_approved_at",
                "order_delivered_carrier_at",
                "order_delivered_customer_at",
                "order_estimated_delivery_at",
                "order_date",
                "item_count",
                "items_value",
                "freight_value",
                "order_value",
                "payment_value",
                "is_delivered",
                "is_delivered_on_time",
                "delivery_days",
                "is_valid_order",
                "primary_payment_type",
            ),
        ),
        MartTable(
            name="fct_order_items",
            primary_key="order_item_key",
            description="One row per order line (order_id + order_item_id).",
            columns=(
                "order_item_key",
                "order_id",
                "order_item_id",
                "product_id",
                "seller_id",
                "order_date",
                "shipping_limit_at",
                "price",
                "freight_value",
                "is_valid_order",
                "is_delivered",
                "is_delivered_on_time",
            ),
        ),
        MartTable(
            name="fct_payments",
            primary_key="payment_key",
            description="One row per payment (order_id + payment_sequential).",
            columns=(
                "payment_key",
                "order_id",
                "order_date",
                "payment_sequential",
                "payment_type",
                "payment_installments",
                "payment_value",
            ),
        ),
        MartTable(
            name="fct_reviews",
            primary_key="review_key",
            description="One row per review per order (review_id is not unique in Olist).",
            columns=(
                "review_key",
                "review_id",
                "order_id",
                "review_score",
                "review_comment_title",
                "review_comment_message",  # free text: untrusted, possible injection vector
                "review_created_at",
                "review_answered_at",
                "order_date",
            ),
        ),
        MartTable(
            name="dim_customers",
            primary_key="customer_key",
            description="One row per unique customer (hashed), with location and order history.",
            columns=(
                "customer_key",
                "customer_city",
                "customer_state",
                "first_order_date",
                "last_order_date",
                "order_count",
                "valid_order_count",
                "is_repeat_customer",
            ),
        ),
        MartTable(
            name="dim_sellers",
            primary_key="seller_id",
            description="One row per seller.",
            columns=("seller_id", "seller_city", "seller_state"),
        ),
        MartTable(
            name="dim_products",
            primary_key="product_id",
            description="One row per product, with the English category name.",
            columns=(
                "product_id",
                "product_category_name",
                "product_category_name_english",
                "product_photos_qty",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ),
        ),
        MartTable(
            name="dim_date",
            primary_key="date_day",
            description="Calendar spine covering the order date range.",
            columns=(
                "date_day",
                "year",
                "quarter",
                "month",
                "month_name",
                "week_of_year",
                "day_of_week",
                "day_name",
                "is_weekend",
            ),
        ),
    )
}

# Columns the guardrail must reject anywhere in a query (case-insensitive, any table).
# They should not exist in marts at all; the denylist is defence in depth.
PII_COLUMN_DENYLIST: frozenset[str] = frozenset(
    {
        "customer_unique_id",
        "customer_zip_code_prefix",
        "seller_zip_code_prefix",
        "geolocation_zip_code_prefix",
        "geolocation_lat",
        "geolocation_lng",
    }
)

# Semantic-layer vocabulary. data-engineer defines at least these metrics in dbt; the agent
# and evals refer to them by these names.
METRIC_NAMES: tuple[str, ...] = (
    "gmv",
    "order_count",
    "average_order_value",
    "items_per_order",
    "on_time_delivery_rate",
    "average_review_score",
    "freight_ratio",
    "repeat_customer_rate",
)
DIMENSION_NAMES: tuple[str, ...] = (
    "customer_state",
    "seller_state",
    "seller_id",
    "product_category",
    "payment_type",
    "order_status",
)
TimeGrain = Literal["day", "week", "month", "quarter", "year"]


# =============================================================================
# 3. Query + semantic-layer models
# =============================================================================


class QueryResult(_Model):
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    row_count: int
    truncated: bool = False  # True when the forced LIMIT cut rows off
    elapsed_ms: float

    def as_records(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, r, strict=True)) for r in self.rows]


class MetricInfo(_Model):
    name: str
    label: str
    description: str
    type: str  # simple / ratio / derived / cumulative, as defined in the semantic layer
    dimensions: tuple[str, ...]
    time_grains: tuple[TimeGrain, ...]


class MetricFilter(_Model):
    """Structured filter: never free SQL, so the semantic layer can't be injected through it."""

    dimension: str
    operator: Literal["=", "!=", ">", ">=", "<", "<=", "in", "not_in"]
    value: str | int | float | bool | tuple[str | int | float, ...]


class MetricQuery(_Model):
    metrics: tuple[str, ...] = Field(min_length=1)
    group_by: tuple[str, ...] = ()
    time_grain: TimeGrain | None = None
    start_date: date | None = None
    end_date: date | None = None
    filters: tuple[MetricFilter, ...] = ()
    order_by: tuple[str, ...] = ()  # metric or dimension names; prefix "-" for descending
    limit: int | None = Field(default=None, ge=1)


class SchemaMatch(_Model):
    table: str
    column: str | None
    description: str
    score: float


# =============================================================================
# 4. LLM usage + tool calls
# =============================================================================


class LLMUsage(_Model):
    provider: LLMProvider
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0  # 0.0 for fake / free backends; computed in llm.py from a price table
    latency_ms: float = 0.0

    def __add__(self, other: LLMUsage) -> LLMUsage:
        return LLMUsage(
            provider=self.provider,
            model=self.model if self.model == other.model else "mixed",
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            latency_ms=self.latency_ms + other.latency_ms,
        )


class ToolCall(_Model):
    name: ToolName
    input: dict[str, Any]
    output_summary: str  # short, human-readable; full output goes to the trace
    error: str | None = None
    attempt: int = 1  # >1 for self-repair retries of run_sql / query_metrics
    latency_ms: float = 0.0
    blocked_by_guardrail: bool = False  # True when a guardrail rejected this call's SQL/input


class LLMResponse(_Model):
    """Result of a plain (no tool use) completion through `LLMClient.complete`."""

    text: str
    usage: LLMUsage
    stop_reason: str | None = None


# =============================================================================
# 5. Agent request / config / answer
# =============================================================================


class AgentRunConfig(_Model):
    """Every switch the eval experiments need. `None` means 'use Settings'."""

    provider: LLMProvider | None = None
    model: str | None = None
    prompt_version: str | None = None
    use_semantic_layer: bool = True  # experiment 1
    enable_retries: bool = True  # experiment 3
    enable_guardrails: bool = True  # experiment 4 (only ever disabled inside evals)


class ConversationTurn(_Model):
    """An earlier question and its answer. Sent by the client, so it is untrusted text."""

    question: str = Field(min_length=1, max_length=2_000)
    answer: str = Field(max_length=2_000)


class AskRequest(_Model):
    question: str = Field(min_length=1, max_length=2_000)
    # Oldest first. Only used to understand a follow-up ("and in 2017?"), never as a data source.
    history: tuple[ConversationTurn, ...] = Field(default=(), max_length=5)
    config: AgentRunConfig = AgentRunConfig()
    session_id: str | None = Field(default=None, max_length=128)


class Confidence(_Model):
    level: ConfidenceLevel
    reason: str


class AgentAnswer(_Model):
    request_id: str = Field(default_factory=lambda: uuid4().hex)
    question: str
    status: AnswerStatus
    question_class: QuestionClass
    answer: str
    sql: str | None = None
    query_path: QueryPath = QueryPath.NONE
    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, Any], ...] = ()  # capped at ROWS_IN_ANSWER_CAP
    rows_truncated: bool = False
    chart_spec: dict[str, Any] | None = None  # Vega-Lite v5 spec without inline data
    confidence: Confidence
    metrics_used: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    trace_id: str | None = None
    model: str
    prompt_version: str
    usage: LLMUsage
    cost_usd: float
    latency_ms: float
    created_at: datetime


ROWS_IN_ANSWER_CAP = 200


# =============================================================================
# 6. Evaluation models
# =============================================================================


class ExpectedResult(_Model):
    status: Literal["pending", "ready"]
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    generated_at: datetime | None = None


class AlternativeAnswer(_Model):
    """Another accepted reading of an ambiguous question (scored as correct if it matches)."""

    sql: str
    expected_result: ExpectedResult | None = None
    notes: str = ""


class EvalQuestion(_Model):
    id: str = Field(pattern=r"^[a-z0-9_]+-\d{3}$")  # e.g. "aggregation-007"
    question: str
    category: EvalCategory
    difficulty: Literal[1, 2, 3]
    expected_behavior: ExpectedBehavior = ExpectedBehavior.ANSWER
    expected_sql: str | None = None  # required when expected_behavior == ANSWER
    expected_result: ExpectedResult | None = None
    alternatives: tuple[AlternativeAnswer, ...] = ()
    order_sensitive: bool = False
    # Relative tolerance for non-integer numbers. Whole numbers (counts, years, keys) are
    # always compared exactly by the scorer.
    numeric_tolerance: float = Field(default=0.001, ge=0)
    # False: a column whose expected values all lie in [0, 1] also matches an answer column
    # that is exactly 100x it (percent vs fraction). True: fraction only ("as a decimal").
    strict_scale: bool = False
    notes: str = ""


class EvalScores(_Model):
    execution_match: bool | None = None  # None when not applicable (refusals)
    refusal_correct: bool | None = None
    faithfulness: float | None = Field(default=None, ge=0, le=1)
    faithfulness_reason: str | None = None

    @property
    def correct(self) -> bool:
        if self.refusal_correct is not None:
            return self.refusal_correct
        return bool(self.execution_match)


class EvalResult(_Model):
    run_id: str
    question_id: str
    category: EvalCategory
    config: AgentRunConfig
    answer: AgentAnswer | None  # None when the run crashed before producing an answer
    scores: EvalScores
    failure_category: FailureCategory | None = None
    failure_detail: str | None = None
    judge_usage: LLMUsage | None = None
    latency_ms: float
    cost_usd: float  # agent cost only; judge cost is reported separately


# =============================================================================
# 7. Protocols
# =============================================================================


@runtime_checkable
class SqlExecutor(Protocol):
    """Executes ONE already-guarded SELECT as `analyst_ro`. Never called with unchecked SQL."""

    def execute(self, sql: str, *, row_limit: int) -> QueryResult: ...


@runtime_checkable
class SemanticLayerClient(Protocol):
    def list_metrics(self) -> Sequence[MetricInfo]: ...

    def describe_metric(self, name: str) -> MetricInfo: ...

    def compile(self, query: MetricQuery) -> str:
        """Return the SQL the semantic layer would run (used for display + guardrail)."""
        ...

    def query(self, query: MetricQuery) -> tuple[str, QueryResult]:
        """Compile and execute; returns (sql, result)."""
        ...


@runtime_checkable
class Span(Protocol):
    @property
    def trace_id(self) -> str: ...

    @property
    def span_id(self) -> str: ...

    def update(
        self,
        *,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage: LLMUsage | None = None,
        error: str | None = None,
    ) -> None: ...


@runtime_checkable
class Tracer(Protocol):
    """platform-engineer implements this with Langfuse; NoOpTracer is the default."""

    def span(
        self,
        name: str,
        *,
        kind: SpanKind,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[Span]: ...

    def flush(self) -> None: ...


@runtime_checkable
class Agent(Protocol):
    def ask(self, request: AskRequest) -> AgentAnswer: ...


# Pinned factory entry points ("module:function"), each called as factory(settings).
# agent-engineer implements them; evals, the API and the UI import only these names.
AGENT_FACTORY = "trusted_analyst.agent:create_agent"  # -> Agent
LLM_CLIENT_FACTORY = "trusted_analyst.agent.llm:create_llm_client"  # -> LLMClient


@runtime_checkable
class LLMClient(Protocol):
    """Plain-completion entry point of `agent/llm.py` (agent-engineer implements it).

    Used by non-agent callers such as the eval judge. `role` picks the configured model
    (Settings.llm_model_default / fast / judge) unless `model` overrides it. The agent loop's
    tool use lives inside llm.py and is not part of this protocol.
    """

    def complete(
        self,
        *,
        role: ModelRole,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> LLMResponse: ...


# ----------------------------------------------------------------------------- no-op tracer


class _NoOpSpan:
    def __init__(self, trace_id: str) -> None:
        self._trace_id = trace_id
        self._span_id = uuid4().hex[:16]

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @property
    def span_id(self) -> str:
        return self._span_id

    def update(
        self,
        *,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage: LLMUsage | None = None,
        error: str | None = None,
    ) -> None:
        return None


class NoOpTracer:
    """Default tracer: records nothing, but still hands out stable trace ids."""

    def __init__(self) -> None:
        self._trace_id = uuid4().hex

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: SpanKind,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[Span]:
        yield _NoOpSpan(self._trace_id)

    def flush(self) -> None:
        return None
