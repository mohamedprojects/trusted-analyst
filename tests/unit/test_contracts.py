"""Smoke tests for the shared contracts and settings (no DB, no LLM)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from trusted_analyst.config import Settings
from trusted_analyst.contracts import (
    MARTS,
    METRIC_NAMES,
    PII_COLUMN_DENYLIST,
    AgentAnswer,
    AnswerStatus,
    AskRequest,
    Confidence,
    ConfidenceLevel,
    EvalCategory,
    EvalQuestion,
    EvalScores,
    LLMProvider,
    LLMUsage,
    MetricQuery,
    NoOpTracer,
    QueryResult,
    QuestionClass,
    SpanKind,
    Tracer,
)


def test_marts_have_primary_key_in_columns() -> None:
    for table in MARTS.values():
        assert table.primary_key in table.columns, table.name
        assert table.fqn == f"marts.{table.name}"


def test_no_pii_column_in_marts() -> None:
    for table in MARTS.values():
        assert not PII_COLUMN_DENYLIST & set(table.columns), table.name


def test_at_least_eight_metrics() -> None:
    assert len(METRIC_NAMES) >= 8
    assert len(set(METRIC_NAMES)) == len(METRIC_NAMES)


def test_query_result_as_records() -> None:
    r = QueryResult(columns=("a", "b"), rows=((1, "x"),), row_count=1, elapsed_ms=1.0)
    assert r.as_records() == [{"a": 1, "b": "x"}]


def test_metric_query_requires_a_metric() -> None:
    with pytest.raises(ValidationError):
        MetricQuery(metrics=())


def test_models_are_frozen_and_strict() -> None:
    req = AskRequest(question="GMV by state in 2017?")
    with pytest.raises(ValidationError):
        req.question = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        AskRequest(question="x", unknown_field=1)  # type: ignore[call-arg]


def test_usage_addition() -> None:
    a = LLMUsage(provider=LLMProvider.FAKE, model="m", input_tokens=10, cost_usd=0.5)
    b = LLMUsage(provider=LLMProvider.FAKE, model="n", output_tokens=5, cost_usd=0.25)
    total = a + b
    assert (total.input_tokens, total.output_tokens, total.cost_usd) == (10, 5, 0.75)
    assert total.model == "mixed"


def test_agent_answer_roundtrip() -> None:
    usage = LLMUsage(provider=LLMProvider.FAKE, model="fake")
    ans = AgentAnswer(
        question="q",
        status=AnswerStatus.ANSWERED,
        question_class=QuestionClass.IN_SCOPE,
        answer="42",
        confidence=Confidence(level=ConfidenceLevel.HIGH, reason="metric match"),
        model="fake",
        prompt_version="v1",
        usage=usage,
        cost_usd=0.0,
        latency_ms=1.0,
        created_at=datetime.now(UTC),
    )
    assert AgentAnswer.model_validate_json(ans.model_dump_json()) == ans


def test_eval_question_id_pattern_and_scores() -> None:
    q = EvalQuestion(
        id="aggregation-001", question="q", category=EvalCategory.AGGREGATION, difficulty=1
    )
    assert q.expected_result is None
    with pytest.raises(ValidationError):
        EvalQuestion(id="bad id", question="q", category=EvalCategory.AGGREGATION, difficulty=1)
    assert EvalScores(refusal_correct=True).correct
    assert not EvalScores(execution_match=False).correct


def test_noop_tracer_satisfies_protocol() -> None:
    tracer = NoOpTracer()
    assert isinstance(tracer, Tracer)
    with tracer.span("ask", kind=SpanKind.AGENT) as s1, tracer.span("t", kind=SpanKind.TOOL) as s2:
        s1.update(output="ok")
        assert s1.trace_id == s2.trace_id
        assert s1.span_id != s2.span_id


def test_settings_defaults_need_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_provider is LLMProvider.FAKE
    assert s.llm_model_default == "claude-sonnet-5-5"
    assert not s.tracing_enabled


def test_empty_langfuse_keys_do_not_enable_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "  ")
    assert not Settings(_env_file=None).tracing_enabled  # type: ignore[call-arg]
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-x")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-x")
    assert Settings(_env_file=None).tracing_enabled  # type: ignore[call-arg]


def test_llm_client_protocol_is_structural() -> None:
    from trusted_analyst.contracts import LLMClient, LLMResponse, ModelRole

    class _Echo:
        def complete(
            self,
            *,
            role: ModelRole,
            system: str,
            messages: object,
            max_tokens: int = 1024,
            temperature: float = 0.0,
            model: str | None = None,
        ) -> LLMResponse:
            usage = LLMUsage(provider=LLMProvider.FAKE, model=model or role.value)
            return LLMResponse(text=system, usage=usage)

    client = _Echo()
    assert isinstance(client, LLMClient)
    assert client.complete(role=ModelRole.JUDGE, system="hi", messages=[]).text == "hi"


def test_eval_question_v03_fields() -> None:
    from trusted_analyst.contracts import (
        AGENT_FACTORY,
        LLM_CLIENT_FACTORY,
        AlternativeAnswer,
        ToolCall,
        ToolName,
    )

    q = EvalQuestion(
        id="ambiguous-001",
        question="best sellers?",
        category=EvalCategory.AMBIGUOUS,
        difficulty=2,
        alternatives=(AlternativeAnswer(sql="select 1"),),
    )
    assert q.numeric_tolerance == 0.001
    assert q.strict_scale is False
    assert q.alternatives[0].expected_result is None
    call = ToolCall(name=ToolName.RUN_SQL, input={}, output_summary="blocked")
    assert call.blocked_by_guardrail is False
    assert AGENT_FACTORY.endswith(":create_agent")
    assert LLM_CLIENT_FACTORY.endswith(":create_llm_client")
