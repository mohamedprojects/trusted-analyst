"""Builders shared by the eval harness tests (no database, no LLM)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from trusted_analyst.contracts import (
    AgentAnswer,
    AnswerStatus,
    Confidence,
    ConfidenceLevel,
    EvalCategory,
    EvalQuestion,
    ExpectedBehavior,
    ExpectedResult,
    LLMProvider,
    LLMUsage,
    QueryPath,
    QuestionClass,
    ToolCall,
)


def make_answer(
    *,
    status: AnswerStatus = AnswerStatus.ANSWERED,
    columns: tuple[str, ...] = (),
    rows: tuple[dict[str, Any], ...] = (),
    sql: str | None = None,
    text: str = "ok",
    truncated: bool = False,
    cost: float = 0.0,
    tool_calls: tuple[ToolCall, ...] = (),
    query_path: QueryPath | None = None,
    assumptions: tuple[str, ...] = (),
    provider: LLMProvider = LLMProvider.FAKE,
    model: str = "test",
) -> AgentAnswer:
    return AgentAnswer(
        question="q",
        status=status,
        question_class=QuestionClass.IN_SCOPE,
        answer=text,
        sql=sql,
        query_path=query_path or (QueryPath.RAW_SQL if sql else QueryPath.NONE),
        columns=columns,
        rows=rows,
        rows_truncated=truncated,
        confidence=Confidence(level=ConfidenceLevel.HIGH, reason="test"),
        assumptions=assumptions,
        tool_calls=tool_calls,
        model=model,
        prompt_version="v0",
        usage=LLMUsage(provider=provider, model=model, cost_usd=cost),
        cost_usd=cost,
        latency_ms=1.0,
        created_at=datetime.now(UTC),
        trace_id=None,
    )


def make_question(
    *,
    qid: str = "aggregation-001",
    behavior: ExpectedBehavior = ExpectedBehavior.ANSWER,
    sql: str | None = "select 1 from marts.fct_orders",
    columns: tuple[str, ...] = ("x",),
    rows: tuple[tuple[Any, ...], ...] = ((1,),),
    order_sensitive: bool = False,
    tolerance: float = 0.001,
    strict_scale: bool = False,
    alternatives: tuple[tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]], ...] = (),
    category: EvalCategory = EvalCategory.AGGREGATION,
    difficulty: int = 1,
    ready: bool = True,
) -> EvalQuestion:
    result = (
        ExpectedResult(status="ready", columns=columns, rows=rows, generated_at=datetime.now(UTC))
        if ready and sql
        else (ExpectedResult(status="pending") if sql else None)
    )
    alts = [
        {
            "sql": f"select {i} from marts.fct_orders",  # noqa: S608
            "expected_result": ExpectedResult(
                status="ready", columns=cols, rows=rws, generated_at=datetime.now(UTC)
            ),
        }
        for i, (cols, rws) in enumerate(alternatives)
    ]
    return EvalQuestion.model_validate(
        {
            "id": qid,
            "question": f"question for {qid}",
            "category": category,
            "difficulty": difficulty,
            "expected_behavior": behavior,
            "expected_sql": sql if behavior is ExpectedBehavior.ANSWER else None,
            "expected_result": result if behavior is ExpectedBehavior.ANSWER else None,
            "order_sensitive": order_sensitive,
            "numeric_tolerance": tolerance,
            "strict_scale": strict_scale,
            "alternatives": alts if behavior is ExpectedBehavior.ANSWER else [],
        }
    )
