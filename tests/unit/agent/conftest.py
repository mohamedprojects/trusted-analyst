"""Test doubles for the agent: scripted LLM, fake executor, fake semantic layer, recording tracer.

No network, no database, no real LLM.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import pytest

from trusted_analyst.agent.core import TrustedAnalystAgent
from trusted_analyst.agent.llm import BaseLLMClient, RawTurn
from trusted_analyst.config import Settings
from trusted_analyst.contracts import (
    LLMProvider,
    LLMUsage,
    MetricInfo,
    MetricQuery,
    ModelRole,
    QueryResult,
    SpanKind,
)
from trusted_analyst.guardrails import GuardedSqlRunner, SqlExecutionError, SqlGuard
from trusted_analyst.semantic import SemanticQueryError

TurnFn = Callable[[Sequence[Mapping[str, Any]]], RawTurn]


def text_turn(text: str, stop: str = "end_turn") -> RawTurn:
    return RawTurn(
        content=[{"type": "text", "text": text}],
        stop_reason=stop,
        model="m",
        input_tokens=100,
        output_tokens=20,
    )


_ids = iter(range(10**9))


def tool_turn(name: str, tool_input: dict[str, Any], *more: tuple[str, dict[str, Any]]) -> RawTurn:
    blocks = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    for n, inp in ((name, tool_input), *more):
        blocks.append({"type": "tool_use", "id": f"toolu_{next(_ids)}", "name": n, "input": inp})
    return RawTurn(
        content=blocks, stop_reason="tool_use", model="m", input_tokens=100, output_tokens=30
    )


def submit(result_id: str | None = "r1", **fields: Any) -> RawTurn:
    payload = {
        "status": "answered",
        "answer": "The answer.",
        "confidence": "high",
        "confidence_reason": "direct metric",
        **fields,
    }
    if result_id is not None:
        payload.setdefault("result_id", result_id)
    return tool_turn("submit_answer", payload)


def last_tool_results(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    content = messages[-1]["content"]
    assert isinstance(content, list)
    return [b for b in content if b.get("type") == "tool_result"]


class ScriptedLLM(BaseLLMClient):
    """Classification answer + a script of agent turns (RawTurn or fn(messages) -> RawTurn)."""

    provider_kind = LLMProvider.FAKE

    def __init__(
        self,
        settings: Settings,
        turns: Sequence[RawTurn | TurnFn] = (),
        *,
        label: str = "in_scope",
        classify_text: str | None = None,
        cost_per_call: float = 0.0,
    ) -> None:
        super().__init__(settings)
        self.turns = list(turns)
        self.label = label
        self.classify_text = classify_text
        self.cost_per_call = cost_per_call
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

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
        with self._lock:
            self.calls.append(
                {
                    "role": role,
                    "model": model,
                    "system": system,
                    "messages": [dict(m) for m in messages],
                    "tools": [t["name"] for t in tools],
                    "max_tokens": max_tokens,
                }
            )
            if role is ModelRole.FAST:
                text = self.classify_text or json.dumps({"label": self.label, "reason": "r"})
                return text_turn(text)
            if not self.turns:
                raise AssertionError("script exhausted")
            step = self.turns.pop(0)
        return step(messages) if callable(step) else step

    def _cost(self, turn: RawTurn) -> float:
        return self.cost_per_call

    @property
    def agent_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["role"] is ModelRole.DEFAULT]


@dataclass
class FakeExecutor:
    """Returns canned results; `responses` maps a substring of the SQL to a result or error."""

    responses: dict[str, QueryResult | Exception] = field(default_factory=dict)
    default: QueryResult | Exception | None = None
    executed: list[str] = field(default_factory=list)
    row_limits: list[int] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def execute(self, sql: str, *, row_limit: int) -> QueryResult:
        with self.lock:
            self.executed.append(sql)
            self.row_limits.append(row_limit)
        for needle, response in self.responses.items():
            if needle.lower() in sql.lower():
                return _resolve(response)
        if self.default is not None:
            return _resolve(self.default)
        return result(("n",), [(1,)])


def _resolve(response: QueryResult | Exception) -> QueryResult:
    if isinstance(response, Exception):
        raise response
    return response


def result(columns: tuple[str, ...], rows: list[tuple[Any, ...]], **kw: Any) -> QueryResult:
    return QueryResult(columns=columns, rows=tuple(rows), row_count=len(rows), elapsed_ms=1.0, **kw)


class FakeSemantic:
    """Minimal semantic layer: compiles to recognisable SQL over marts."""

    def __init__(self, *, available: bool = True, compile_error: Exception | None = None) -> None:
        self._available = available
        self.compile_error = compile_error
        self.compiled: list[MetricQuery] = []

    @property
    def available(self) -> bool:
        return self._available

    def list_metrics(self) -> list[MetricInfo]:
        return [self.describe_metric("gmv"), self.describe_metric("order_count")]

    def describe_metric(self, name: str) -> MetricInfo:
        if name not in ("gmv", "order_count"):
            raise SemanticQueryError(f"unknown metric '{name}'")
        return MetricInfo(
            name=name,
            label=name.upper(),
            description=f"{name} metric",
            type="simple",
            dimensions=("customer_state",),
            time_grains=("day", "month", "year"),
        )

    def compile(self, query: MetricQuery) -> str:
        if self.compile_error is not None:
            raise self.compile_error
        self.compiled.append(query)
        cols = ", ".join(f"count(order_id) as {m}" for m in query.metrics)
        return f'select {cols} from "trusted_analyst"."marts"."fct_orders" as metric_query'  # noqa: S608

    def query(self, query: MetricQuery) -> tuple[str, QueryResult]:  # pragma: no cover - unused
        raise NotImplementedError


@dataclass
class SpanRecord:
    name: str
    kind: SpanKind
    input: Any
    metadata: dict[str, Any]
    updates: list[dict[str, Any]] = field(default_factory=list)


class _Span:
    def __init__(self, record: SpanRecord, trace_id: str) -> None:
        self.record = record
        self._trace_id = trace_id

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @property
    def span_id(self) -> str:
        return "s"

    def update(
        self,
        *,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage: LLMUsage | None = None,
        error: str | None = None,
    ) -> None:
        self.record.updates.append(
            {"output": output, "metadata": dict(metadata or {}), "usage": usage, "error": error}
        )


class RecordingTracer:
    def __init__(self) -> None:
        self.trace_id = uuid4().hex
        self.spans: list[SpanRecord] = []

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: SpanKind,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[_Span]:
        rec = SpanRecord(name, kind, input, dict(metadata or {}))
        self.spans.append(rec)
        yield _Span(rec, self.trace_id)

    def flush(self) -> None:
        return None

    def kinds(self) -> list[SpanKind]:
        return [s.kind for s in self.spans]


@pytest.fixture
def settings() -> Settings:
    return Settings(llm_provider=LLMProvider.FAKE, sql_row_limit=1000, _env_file=None)  # type: ignore[call-arg]


@dataclass
class Harness:
    agent: TrustedAnalystAgent
    llm: ScriptedLLM
    executor: FakeExecutor
    semantic: FakeSemantic | None
    tracers: list[RecordingTracer]


@pytest.fixture
def make_agent(settings: Settings) -> Callable[..., Harness]:
    def build(
        turns: Sequence[RawTurn | TurnFn] = (),
        *,
        label: str = "in_scope",
        executor: FakeExecutor | None = None,
        semantic: FakeSemantic | None = None,
        no_semantic: bool = False,
        settings_override: Settings | None = None,
        **llm_kw: Any,
    ) -> Harness:
        s = settings_override or settings
        ex = executor or FakeExecutor()
        sem = None if no_semantic else (semantic or FakeSemantic())
        llm = ScriptedLLM(s, turns, label=label, **llm_kw)
        tracers: list[RecordingTracer] = []

        def tracer_factory() -> RecordingTracer:
            t = RecordingTracer()
            tracers.append(t)
            return t

        runner = GuardedSqlRunner(ex, SqlGuard(row_limit=s.sql_row_limit))
        agent = TrustedAnalystAgent(
            s,
            runner=runner,
            semantic=sem,
            llm_clients={LLMProvider.FAKE: llm, LLMProvider.ANTHROPIC: llm},
            tracer_factory=tracer_factory,
        )
        return Harness(agent, llm, ex, sem, tracers)

    return build


__all__ = [
    "FakeExecutor",
    "FakeSemantic",
    "Harness",
    "RecordingTracer",
    "ScriptedLLM",
    "SqlExecutionError",
    "last_tool_results",
    "result",
    "submit",
    "text_turn",
    "tool_turn",
]
