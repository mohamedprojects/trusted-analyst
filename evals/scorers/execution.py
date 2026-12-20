"""Execution accuracy: does the agent's result set equal the golden result set?

Comparison rules (documented here and in evals/golden/README.md):

1. Cells are normalised (`evals.values.normalise`): numbers compare as floats with a RELATIVE
   tolerance (`EvalQuestion.numeric_tolerance`, default 1%) plus a 1e-9 absolute floor; dates,
   datetimes at midnight and strings like "2017-11" compare as dates; strings are stripped and
   case-folded; NaN equals NULL; NULL only equals NULL.
2. Column NAMES are ignored. Columns are matched by position first. If the column counts are
   equal but positional matching fails, or the answer has EXTRA columns, a search over column
   assignments (each expected column mapped to a distinct answer column whose values match) is
   tried, so reordered columns and additional label/helper columns do not fail an answer.
   Missing columns always fail. Limit: an extra column that happens to duplicate an expected one
   is accepted; this is deliberately lenient.
3. Row order is ignored unless `order_sensitive` (top-N lists, running totals). Rows are matched
   as a multiset, so duplicates must appear the same number of times.
4. The answer must contain exactly the expected rows. If the agent's rows were truncated at the
   answer cap and the expected result is longer, the answer fails ("truncated").
5. An expected result that is not `ready` is an error (run `python -m evals.fixtures`).
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from evals.values import Norm, normalise, norms_equal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trusted_analyst.contracts import AgentAnswer, EvalQuestion

MAX_COLUMN_ASSIGNMENTS = 500


@dataclass(frozen=True)
class ExecutionVerdict:
    match: bool
    reason: str
    column_mapping: tuple[int, ...] | None = None  # expected col j -> answer col mapping[j]
    expected_rows: int = 0
    actual_rows: int = 0


Table = tuple[tuple[str, ...], list[tuple[Any, ...]]]


def answer_table(answer: AgentAnswer) -> Table:
    """The agent's result as (columns, row tuples in column order)."""
    columns = answer.columns
    if not columns and answer.rows:
        columns = tuple(answer.rows[0].keys())
    rows = [tuple(r.get(c) for c in columns) for r in answer.rows]
    return columns, rows


def _norm_rows(rows: Sequence[Sequence[Any]]) -> list[tuple[Norm, ...]]:
    return [tuple(normalise(v) for v in r) for r in rows]


def _signature(row: tuple[Norm, ...]) -> tuple[tuple[str, Any], ...]:
    """Non-numeric cells identify a row; numeric cells are matched with tolerance."""
    return tuple((c.kind, c.value) for c in row if c.kind != "num")


def _rows_equal(a: tuple[Norm, ...], b: tuple[Norm, ...], tol: float) -> bool:
    return len(a) == len(b) and all(norms_equal(x, y, tol) for x, y in zip(a, b, strict=True))


def _multiset_equal(exp: list[tuple[Norm, ...]], act: list[tuple[Norm, ...]], tol: float) -> bool:
    if len(exp) != len(act):
        return False
    buckets: dict[tuple[tuple[str, Any], ...], list[tuple[Norm, ...]]] = defaultdict(list)
    for r in act:
        buckets[_signature(r)].append(r)
    for r in exp:
        candidates = buckets.get(_signature(r))
        if not candidates:
            return False
        for i, cand in enumerate(candidates):
            if _rows_equal(r, cand, tol):
                candidates.pop(i)
                break
        else:
            return False
    return True


def _ordered_equal(exp: list[tuple[Norm, ...]], act: list[tuple[Norm, ...]], tol: float) -> bool:
    return len(exp) == len(act) and all(
        _rows_equal(a, b, tol) for a, b in zip(exp, act, strict=True)
    )


def _column_profile_equal(a: list[Norm], b: list[Norm], tol: float) -> bool:
    if len(a) != len(b):
        return False
    sa = sorted(a, key=lambda n: (n.kind, float(n.value) if n.kind == "num" else 0.0, str(n.value)))
    sb = sorted(b, key=lambda n: (n.kind, float(n.value) if n.kind == "num" else 0.0, str(n.value)))
    return all(norms_equal(x, y, tol) for x, y in zip(sa, sb, strict=True))


def _project(rows: list[tuple[Norm, ...]], mapping: Sequence[int]) -> list[tuple[Norm, ...]]:
    return [tuple(r[i] for i in mapping) for r in rows]


def compare_tables(
    expected_columns: Sequence[str],
    expected_rows: Sequence[Sequence[Any]],
    actual_columns: Sequence[str],
    actual_rows: Sequence[Sequence[Any]],
    *,
    order_sensitive: bool,
    tolerance: float,
    actual_truncated: bool = False,
) -> ExecutionVerdict:
    n_exp, n_act = len(expected_columns), len(actual_columns)
    exp = _norm_rows(expected_rows)
    act = _norm_rows(actual_rows)
    base = {"expected_rows": len(exp), "actual_rows": len(act)}
    if actual_truncated and len(act) < len(exp):
        return ExecutionVerdict(False, "answer rows truncated at the cap", None, **base)
    if n_act < n_exp:
        return ExecutionVerdict(
            False, f"answer has {n_act} column(s), expected at least {n_exp}", None, **base
        )
    if len(exp) != len(act):
        return ExecutionVerdict(False, f"row count {len(act)} != expected {len(exp)}", None, **base)

    equal = _ordered_equal if order_sensitive else _multiset_equal

    if n_act == n_exp:
        identity = tuple(range(n_exp))
        if equal(exp, act, tolerance):
            return ExecutionVerdict(True, "match (positional)", identity, **base)

    # Column assignment search: reordered and/or extra columns.
    exp_cols = [[r[j] for r in exp] for j in range(n_exp)]
    act_cols = [[r[i] for r in act] for i in range(n_act)]
    candidates = [
        [i for i in range(n_act) if _column_profile_equal(exp_cols[j], act_cols[i], tolerance)]
        for j in range(n_exp)
    ]
    if any(not c for c in candidates):
        return ExecutionVerdict(
            False, "values differ (no answer column matches an expected column)", None, **base
        )
    tried = 0
    for combo in itertools.product(*candidates):
        if len(set(combo)) != len(combo):
            continue
        tried += 1
        if tried > MAX_COLUMN_ASSIGNMENTS:
            break
        if equal(exp, _project(act, combo), tolerance):
            kind = (
                "reordered/extra columns"
                if n_act != n_exp or combo != tuple(range(n_exp))
                else "positional"
            )
            return ExecutionVerdict(True, f"match ({kind})", tuple(combo), **base)
    return ExecutionVerdict(False, "column values match individually but rows differ", None, **base)


def score_execution(question: EvalQuestion, answer: AgentAnswer) -> ExecutionVerdict:
    """Compare `answer` with the question's ready fixture."""
    exp = question.expected_result
    if exp is None or exp.status != "ready":
        raise ValueError(f"{question.id}: expected_result is not ready (run evals.fixtures)")
    columns, rows = answer_table(answer)
    if not rows:
        return ExecutionVerdict(
            len(exp.rows) == 0 and len(columns) >= len(exp.columns),
            "answer returned no rows" if exp.rows else "match (both empty)",
            None,
            expected_rows=len(exp.rows),
            actual_rows=0,
        )
    return compare_tables(
        exp.columns,
        exp.rows,
        columns,
        rows,
        order_sensitive=question.order_sensitive,
        tolerance=question.numeric_tolerance,
        actual_truncated=answer.rows_truncated,
    )
