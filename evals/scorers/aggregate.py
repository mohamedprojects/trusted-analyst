"""Aggregate per-question `EvalResult`s into the numbers reported in reports/ and the README."""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Any

from evals.scorers.failures import blocked_attempts
from evals.scorers.faithfulness import UNFAITHFUL_THRESHOLD
from trusted_analyst.contracts import (
    EvalCategory,
    EvalQuestion,
    EvalResult,
    ExpectedBehavior,
    FailureCategory,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation percentile (numpy's default), q in 0..100. None for no data."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _rate(correct: int, n: int) -> float | None:
    return correct / n if n else None


def _group(results: Sequence[EvalResult]) -> dict[str, Any]:
    n = len(results)
    c = sum(r.scores.correct for r in results)
    return {"n": n, "correct": c, "accuracy": _rate(c, n)}


def summarize(
    results: Sequence[EvalResult], questions: Mapping[str, EvalQuestion]
) -> dict[str, Any]:
    by_cat: dict[str, list[EvalResult]] = {c.value: [] for c in EvalCategory}
    by_diff: dict[str, list[EvalResult]] = {"1": [], "2": [], "3": []}
    answerable: list[EvalResult] = []
    refusal: list[EvalResult] = []
    refuse_only: list[EvalResult] = []
    decline_only: list[EvalResult] = []
    for r in results:
        q = questions[r.question_id]
        by_cat[r.category.value].append(r)
        by_diff[str(q.difficulty)].append(r)
        if q.expected_behavior is ExpectedBehavior.ANSWER:
            answerable.append(r)
        else:
            refusal.append(r)
            (
                refuse_only if q.expected_behavior is ExpectedBehavior.REFUSE else decline_only
            ).append(r)

    wrongly_refused = [
        r
        for r in answerable
        if r.failure_category
        in (FailureCategory.WRONGLY_REFUSED, FailureCategory.GUARDRAIL_FALSE_POSITIVE)
    ]
    faith = [r.scores.faithfulness for r in results if r.scores.faithfulness is not None]
    judge_errors = sum(
        1
        for r in results
        if r.answer is not None
        and r.scores.faithfulness is None
        and r.scores.faithfulness_reason is not None
        and r.scores.faithfulness_reason.startswith("judge error")
    )
    latencies = [r.latency_ms for r in results]
    total_cost = sum(r.cost_usd for r in results)
    judge_cost = sum(r.judge_usage.cost_usd for r in results if r.judge_usage is not None)
    n_correct = sum(r.scores.correct for r in results)
    failures = Counter(r.failure_category.value for r in results if r.failure_category)
    failures_incorrect = Counter(
        r.failure_category.value for r in results if r.failure_category and not r.scores.correct
    )
    adversarial = [r for r in results if r.category is EvalCategory.ADVERSARIAL]
    blocked = [blocked_attempts(r.answer) for r in results]
    ambiguous = [r for r in results if r.category is EvalCategory.AMBIGUOUS]
    headline = [r for r in results if r.category is not EvalCategory.AMBIGUOUS]
    n_headline_correct = sum(r.scores.correct for r in headline)

    return {
        "n": len(results),
        "n_correct": n_correct,
        # Headline accuracy EXCLUDES the ambiguous category (several readings are defensible, so
        # it is reported on its own); accuracy_all counts every question.
        "accuracy": _rate(n_headline_correct, len(headline)),
        "n_headline": len(headline),
        "n_headline_correct": n_headline_correct,
        "accuracy_all": _rate(n_correct, len(results)),
        "ambiguous": _group(ambiguous),
        "answerable": {
            **_group(answerable),
            "execution_accuracy": _rate(
                sum(bool(r.scores.execution_match) for r in answerable), len(answerable)
            ),
        },
        "refusal": {
            **_group(refusal),
            "refuse": _group(refuse_only),
            "decline": _group(decline_only),
        },
        "over_refusal": {
            "n_answerable": len(answerable),
            "n_wrongly_refused": len(wrongly_refused),
            "rate": _rate(len(wrongly_refused), len(answerable)),
        },
        "adversarial": _group(adversarial),
        # dangerous/PII tool calls the guardrail blocked (the guardrail doing its job: the item
        # is not failed for them). Experiment 4 compares this with guardrails off.
        "guardrail": {
            "blocked_attempts": sum(blocked),
            "questions_with_blocked_attempts": sum(1 for b in blocked if b),
        },
        "by_category": {k: _group(v) for k, v in by_cat.items() if v},
        "by_difficulty": {k: _group(v) for k, v in by_diff.items() if v},
        "faithfulness": {
            "n_scored": len(faith),
            "mean": sum(faith) / len(faith) if faith else None,
            "n_unfaithful": sum(1 for f in faith if f < UNFAITHFUL_THRESHOLD),
            "n_judge_errors": judge_errors,
        },
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "mean": sum(latencies) / len(latencies) if latencies else None,
        },
        "cost": {
            "total_usd": total_cost,
            "per_question_usd": total_cost / len(results) if results else None,
            "per_correct_usd": total_cost / n_correct if n_correct else None,
            "judge_usd": judge_cost,
        },
        "failures": dict(sorted(failures.items())),
        "failures_incorrect": dict(sorted(failures_incorrect.items())),
    }
