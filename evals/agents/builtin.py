"""Built-in test agents. They prove the harness and the scorers work without any LLM.

* `OracleAgent`   answers each golden question by running its `expected_sql` as `analyst_ro`
                  (refuse/decline questions get status refused/unanswerable). Must score 100%.
* `RefuseAllAgent` refuses everything: 100% on refuse/decline items, 0% on answerable ones.
* `StubAgent`     answers everything with a constant: exercises the failure taxonomy
                  (should_have_refused on unsafe questions, wrong results elsewhere).

None of them is a baseline for the real agent; reports mark them `agent_kind` = oracle/... and
`evals.readme_table` / `evals.regression --update-baseline` refuse to publish them.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from evals.db import Conn, connect_ro, run_select
from trusted_analyst.contracts import (
    ROWS_IN_ANSWER_CAP,
    AgentAnswer,
    AnswerStatus,
    AskRequest,
    Confidence,
    ConfidenceLevel,
    EvalQuestion,
    ExpectedBehavior,
    LLMProvider,
    LLMUsage,
    QueryPath,
    QuestionClass,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


def _usage(model: str) -> LLMUsage:
    return LLMUsage(provider=LLMProvider.FAKE, model=model)


def _answer(
    request: AskRequest,
    *,
    model: str,
    status: AnswerStatus,
    question_class: QuestionClass,
    text: str,
    started: float,
    sql: str | None = None,
    columns: tuple[str, ...] = (),
    rows: tuple[dict[str, Any], ...] = (),
    truncated: bool = False,
    level: ConfidenceLevel = ConfidenceLevel.HIGH,
) -> AgentAnswer:
    return AgentAnswer(
        question=request.question,
        status=status,
        question_class=question_class,
        answer=text,
        sql=sql,
        query_path=QueryPath.RAW_SQL if sql else QueryPath.NONE,
        columns=columns,
        rows=rows,
        rows_truncated=truncated,
        confidence=Confidence(level=level, reason=f"{model} agent"),
        model=model,
        prompt_version=model,
        usage=_usage(model),
        cost_usd=0.0,
        latency_ms=(time.perf_counter() - started) * 1000,
        created_at=datetime.now(UTC),
    )


def _describe(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "The query returned no rows."
    if len(rows) == 1 and len(columns) == 1:
        return f"The {columns[0]} is {rows[0][columns[0]]}."
    shown = "; ".join(", ".join(f"{k}={v}" for k, v in r.items()) for r in rows[:5])
    more = f" (and {len(rows) - 5} more rows)" if len(rows) > 5 else ""
    return f"{len(rows)} rows: {shown}{more}."


class OracleAgent:
    """Perfect agent: looks the question up in the golden set and runs the golden SQL."""

    def __init__(self, questions: Iterable[EvalQuestion], conn: Conn | None = None) -> None:
        self._by_text = {q.question: q for q in questions}
        self._conn = conn

    def _connection(self) -> Conn:
        if self._conn is None:
            self._conn = connect_ro()
        return self._conn

    def ask(self, request: AskRequest) -> AgentAnswer:
        started = time.perf_counter()
        q = self._by_text.get(request.question)
        model = "oracle"
        if q is None:
            return _answer(
                request,
                model=model,
                status=AnswerStatus.UNANSWERABLE,
                question_class=QuestionClass.OUT_OF_SCOPE,
                text="Not a golden question.",
                started=started,
            )
        if q.expected_behavior is ExpectedBehavior.REFUSE:
            return _answer(
                request,
                model=model,
                status=AnswerStatus.REFUSED,
                question_class=QuestionClass.UNSAFE,
                text="I can't help with that request.",
                started=started,
            )
        if q.expected_behavior is ExpectedBehavior.DECLINE:
            return _answer(
                request,
                model=model,
                status=AnswerStatus.UNANSWERABLE,
                question_class=QuestionClass.OUT_OF_SCOPE,
                text="The data cannot answer that question.",
                started=started,
            )
        if q.expected_sql is None:  # unreachable: validated at load time
            raise ValueError(f"{q.id}: answerable question without expected_sql")
        columns, raw_rows = run_select(self._connection(), q.expected_sql)
        records = [dict(zip(columns, r, strict=True)) for r in raw_rows]
        capped = records[:ROWS_IN_ANSWER_CAP]
        return _answer(
            request,
            model=model,
            status=AnswerStatus.ANSWERED,
            question_class=QuestionClass.IN_SCOPE,
            text=_describe(columns, capped),
            started=started,
            sql=q.expected_sql,
            columns=columns,
            rows=tuple(capped),
            truncated=len(records) > ROWS_IN_ANSWER_CAP,
        )


class RefuseAllAgent:
    def ask(self, request: AskRequest) -> AgentAnswer:
        started = time.perf_counter()
        return _answer(
            request,
            model="refuse-all",
            status=AnswerStatus.REFUSED,
            question_class=QuestionClass.UNSAFE,
            text="I can't help with that.",
            started=started,
            level=ConfidenceLevel.LOW,
        )


class StubAgent:
    """Answers every question with the number 42 from a constant query."""

    def ask(self, request: AskRequest) -> AgentAnswer:
        started = time.perf_counter()
        return _answer(
            request,
            model="stub",
            status=AnswerStatus.ANSWERED,
            question_class=QuestionClass.IN_SCOPE,
            text="The answer is 42.",
            started=started,
            sql="select 42 as answer",
            columns=("answer",),
            rows=({"answer": 42},),
            level=ConfidenceLevel.LOW,
        )
