"""Run a set of golden questions against an agent, concurrently, and score them."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from evals.scoring import score_question
from trusted_analyst.contracts import (
    Agent,
    AgentAnswer,
    AgentRunConfig,
    AskRequest,
    EvalQuestion,
    EvalResult,
    LLMClient,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@dataclass
class RunSettings:
    config: AgentRunConfig = field(default_factory=AgentRunConfig)
    concurrency: int = 4
    max_cost_usd: float | None = None  # stop starting new questions once exceeded
    judge: LLMClient | None = None
    judge_model: str | None = None
    progress: Callable[[int, int, EvalResult], None] | None = None


@dataclass
class RunOutput:
    run_id: str
    started_at: datetime
    finished_at: datetime
    results: list[EvalResult]
    skipped_ids: list[str]  # not run because max_cost_usd was exceeded


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def _ask(
    agent: Agent, question: EvalQuestion, config: AgentRunConfig
) -> tuple[AgentAnswer | None, float, str | None]:
    started = time.perf_counter()
    try:
        answer = agent.ask(AskRequest(question=question.question, config=config))
    except Exception as exc:
        return None, (time.perf_counter() - started) * 1000, f"{exc.__class__.__name__}: {exc}"
    return answer, (time.perf_counter() - started) * 1000, None


def run_questions(
    questions: Sequence[EvalQuestion],
    agent_factory: Callable[[], Agent],
    settings: RunSettings,
) -> RunOutput:
    """Ask every question (at most `settings.concurrency` at once) and score the answers.

    `agent_factory` is called once per worker thread, so agents holding a DB connection or an
    HTTP client need no locking. Results come back in input order. A question that raises is
    scored as incorrect with `failure_detail`, never aborts the run.
    """
    run_id = new_run_id()
    started_at = datetime.now(UTC)
    local = threading.local()
    lock = threading.Lock()
    spent = 0.0
    done = 0
    skipped: list[str] = []
    total = len(questions)

    def agent_for_thread() -> Agent:
        if not hasattr(local, "agent"):
            local.agent = agent_factory()
        agent: Agent = local.agent
        return agent

    def work(question: EvalQuestion) -> EvalResult | None:
        nonlocal spent, done
        with lock:
            if settings.max_cost_usd is not None and spent >= settings.max_cost_usd:
                skipped.append(question.id)
                return None
        answer, latency_ms, crash = _ask(agent_for_thread(), question, settings.config)
        result = score_question(
            run_id,
            question,
            settings.config,
            answer,
            latency_ms=latency_ms,
            crash=crash,
            judge=settings.judge,
            judge_model=settings.judge_model,
        )
        with lock:
            spent += result.cost_usd
            done += 1
            if settings.progress:
                settings.progress(done, total, result)
        return result

    workers = max(1, min(settings.concurrency, max(total, 1)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="eval") as pool:
        outcomes = list(pool.map(work, questions))
    results = [r for r in outcomes if r is not None]
    return RunOutput(run_id, started_at, datetime.now(UTC), results, skipped)


def check_ready(questions: Sequence[EvalQuestion]) -> list[str]:
    """Ids of answerable questions whose fixture is not ready."""
    return [
        q.id
        for q in questions
        if q.expected_sql and (q.expected_result is None or q.expected_result.status != "ready")
    ]


def agent_close(agent: Any) -> None:
    close = getattr(agent, "close", None)
    if callable(close):
        close()
