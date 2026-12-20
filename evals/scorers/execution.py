"""Execution accuracy: does the agent's result set equal the golden result set?

Comparison rules (also in evals/golden/README.md):

1. Cells are normalised (`evals.values.normalise`). Numbers compare as floats: an EXPECTED
   integer-typed value (count, year, hour, month number, integer key) must match EXACTLY; every
   other number matches within the question's relative `numeric_tolerance` (default 1e-3) with a
   1e-9 absolute floor. true/false equal 1/0. ISO dates, datetimes at midnight, "2017-11" and
   "2017-Q1" compare as dates (a year given as a date does NOT equal the integer 2017). Strings
   are stripped and case-folded. NaN equals NULL; NULL only equals NULL.
2. Scale: unless `strict_scale`, an expected column whose values all lie in [0, 1] (with at least
   one strictly between) also matches an answer column that is exactly 100x it (percent vs
   fraction). The factor applies to the whole column, never to single cells.
3. Column NAMES are ignored. Columns are matched by position first; if that fails or the answer
   has extra columns, a search over column assignments is tried (reordered columns, extra label
   columns). The answer may carry at most ONE extra numeric column beyond the expected numeric
   ones; extra text/date columns are free. Missing columns always fail.
4. Row order is ignored unless `order_sensitive`. Rows are matched one-to-one (bipartite matching
   within groups that share the same non-numeric cells), so duplicates must appear equally often
   and a tolerance can never let one answer row stand in for two expected rows.
5. The answer must contain exactly the expected rows. A truncated answer (cut at the row cap)
   fails when the expected result is longer OR as long as the cap: it may hide further rows.
   An extra numeric column that is the expected column rescaled (x100 or /100) or differs from it
   by at most 5% (but is not a plain duplicate) is a hedge ("gmv_items, gmv_with_freight") and
   fails the answer.
6. `EvalQuestion.alternatives` list other accepted readings of an ambiguous question; the answer is
   correct if it matches the primary result or any alternative.
7. An expected result that is not `ready` is an error (run `python -m evals.fixtures`).
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from evals.values import Norm, normalise, norms_equal
from trusted_analyst.contracts import ROWS_IN_ANSWER_CAP

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trusted_analyst.contracts import AgentAnswer, EvalQuestion

MAX_COLUMN_ASSIGNMENTS = 500
MAX_EXTRA_NUMERIC_COLUMNS = 1
HEDGE_REL_TOL = 0.05  # an extra numeric column this close to an expected one is a hedge

Row = tuple[Norm, ...]


@dataclass(frozen=True)
class ExecutionVerdict:
    match: bool
    reason: str
    column_mapping: tuple[int, ...] | None = None  # expected col j -> answer col mapping[j]
    expected_rows: int = 0
    actual_rows: int = 0
    matched: str | None = None  # "primary" or "alternative-<n>" when match is True


Table = tuple[tuple[str, ...], list[tuple[Any, ...]]]


def answer_table(answer: AgentAnswer) -> Table:
    """The agent's result as (columns, row tuples in column order)."""
    columns = answer.columns
    if not columns and answer.rows:
        columns = tuple(answer.rows[0].keys())
    rows = [tuple(r.get(c) for c in columns) for r in answer.rows]
    return columns, rows


def _norm_rows(rows: Sequence[Sequence[Any]]) -> list[Row]:
    return [tuple(normalise(v) for v in r) for r in rows]


def _signature(row: Row) -> tuple[tuple[str, Any], ...]:
    """Non-numeric cells group rows; numeric cells are matched with the tolerance rules."""
    return tuple((c.kind, c.value) for c in row if c.kind != "num")


def _rows_equal(exp: Row, act: Row, tol: float) -> bool:
    return len(exp) == len(act) and all(
        norms_equal(x, y, tol) for x, y in zip(exp, act, strict=True)
    )


def _perfect_matching(adjacency: list[list[int]], n_right: int) -> bool:
    """Kuhn's augmenting-path matching: True if every left node gets its own right node."""
    match_right = [-1] * n_right

    def try_assign(u: int, seen: list[bool]) -> bool:
        for v in adjacency[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_right[v] == -1 or try_assign(match_right[v], seen):
                match_right[v] = u
                return True
        return False

    return all(try_assign(u, [False] * n_right) for u in range(len(adjacency)))


def _multiset_equal(exp: list[Row], act: list[Row], tol: float) -> bool:
    if len(exp) != len(act):
        return False
    groups_e: dict[Any, list[Row]] = defaultdict(list)
    groups_a: dict[Any, list[Row]] = defaultdict(list)
    for r in exp:
        groups_e[_signature(r)].append(r)
    for r in act:
        groups_a[_signature(r)].append(r)
    if {k: len(v) for k, v in groups_e.items()} != {k: len(v) for k, v in groups_a.items()}:
        return False
    for sig, erows in groups_e.items():
        arows = groups_a[sig]
        adjacency = [[j for j, a in enumerate(arows) if _rows_equal(e, a, tol)] for e in erows]
        if not _perfect_matching(adjacency, len(arows)):
            return False
    return True


def _ordered_equal(exp: list[Row], act: list[Row], tol: float) -> bool:
    return len(exp) == len(act) and all(
        _rows_equal(a, b, tol) for a, b in zip(exp, act, strict=True)
    )


def _col_sort_key(n: Norm) -> tuple[str, float, str]:
    return (n.kind, float(n.value) if n.kind == "num" else 0.0, str(n.value))


def _profile_equal(exp: list[Norm], act: list[Norm], tol: float) -> bool:
    if len(exp) != len(act):
        return False
    se, sa = sorted(exp, key=_col_sort_key), sorted(act, key=_col_sort_key)
    return all(norms_equal(x, y, tol) for x, y in zip(se, sa, strict=True))


def _scaled(col: list[Norm]) -> list[Norm] | None:
    """The column divided by 100, or None if it is not a plain numeric column."""
    out: list[Norm] = []
    for n in col:
        if n.kind == "none":
            out.append(n)
        elif n.kind == "num" and not n.from_bool:
            out.append(Norm("num", n.value / 100.0))
        else:
            return None
    return out


def _scale_cell(n: Norm) -> Norm:
    return Norm("num", n.value / 100.0) if n.kind == "num" else n


def _scale_eligible(col: list[Norm]) -> bool:
    if not col or any(n.kind != "num" or n.from_bool for n in col):
        return False
    vals = [float(n.value) for n in col]
    return all(0.0 <= v <= 1.0 for v in vals) and any(0.0 < v < 1.0 for v in vals)


def _is_numeric_column(col: list[Norm]) -> bool:
    kinds = {n.kind for n in col if n.kind != "none"}
    return kinds == {"num"}


def _hedges(expected: list[Norm], extra: list[Norm], tol: float) -> bool:
    """True when `extra` is a numeric column that shadows `expected` without being a duplicate:
    the same values rescaled by 100 or 1/100, or within HEDGE_REL_TOL of them."""
    if len(expected) != len(extra) or not _is_numeric_column(expected):
        return False
    if not _is_numeric_column(extra) or _profile_equal(expected, extra, tol):
        return False  # not numeric, or a plain duplicate of the expected column

    def close(a: list[Norm], b: list[Norm], rel: float) -> bool:
        sa, sb = sorted(a, key=_col_sort_key), sorted(b, key=_col_sort_key)
        return all(
            x.kind == y.kind == "num"
            and abs(x.value - y.value) <= rel * max(abs(x.value), abs(y.value)) + 1e-9
            for x, y in zip(sa, sb, strict=True)
            if x.kind != "none" and y.kind != "none"
        )

    scaled_up = [_scale_cell_by(n, 100.0) for n in expected]
    scaled_down = [_scale_cell_by(n, 0.01) for n in expected]
    return (
        close(expected, extra, HEDGE_REL_TOL)
        or close(scaled_up, extra, tol)
        or close(scaled_down, extra, tol)
    )


def _scale_cell_by(n: Norm, factor: float) -> Norm:
    return Norm("num", n.value * factor) if n.kind == "num" else n


def _hedging_extra(
    exp_cols: list[list[Norm]], act_cols: list[list[Norm]], mapping: tuple[int, ...], tol: float
) -> str | None:
    for i in sorted(set(range(len(act_cols))) - set(mapping)):
        for j, exp_col in enumerate(exp_cols):
            if _hedges(exp_col, act_cols[i], tol):
                return (
                    f"extra numeric column {i} hedges expected column {j} (rescaled or within 5%)"
                )
    return None


def compare_tables(
    expected_columns: Sequence[str],
    expected_rows: Sequence[Sequence[Any]],
    actual_columns: Sequence[str],
    actual_rows: Sequence[Sequence[Any]],
    *,
    order_sensitive: bool,
    tolerance: float,
    strict_scale: bool = False,
    actual_truncated: bool = False,
) -> ExecutionVerdict:
    n_exp, n_act = len(expected_columns), len(actual_columns)
    exp = _norm_rows(expected_rows)
    act = _norm_rows(actual_rows)

    def verdict(
        match: bool, reason: str, mapping: tuple[int, ...] | None = None
    ) -> ExecutionVerdict:
        return ExecutionVerdict(match, reason, mapping, len(exp), len(act))

    if actual_truncated and (len(act) < len(exp) or len(exp) >= ROWS_IN_ANSWER_CAP):
        return verdict(
            False,
            "answer rows truncated at the cap",
            None,
        )
    if n_act < n_exp:
        return verdict(
            False,
            f"answer has {n_act} column(s), expected at least {n_exp}",
            None,
        )
    if len(exp) != len(act):
        return verdict(
            False,
            f"row count {len(act)} != expected {len(exp)}",
            None,
        )

    exp_cols = [[r[j] for r in exp] for j in range(n_exp)]
    act_cols = [[r[i] for r in act] for i in range(n_act)]
    if n_act > n_exp:
        extra_numeric = sum(map(_is_numeric_column, act_cols)) - sum(
            map(_is_numeric_column, exp_cols)
        )
        if extra_numeric > MAX_EXTRA_NUMERIC_COLUMNS:
            return verdict(
                False,
                f"{extra_numeric} extra numeric columns (at most 1 allowed)",
                None,
            )

    equal = _ordered_equal if order_sensitive else _multiset_equal
    if n_act == n_exp and equal(exp, act, tolerance):
        return verdict(
            True,
            "match (positional)",
            tuple(range(n_exp)),
        )

    candidates: list[list[tuple[int, bool]]] = []
    for j in range(n_exp):
        options = [
            (i, False) for i in range(n_act) if _profile_equal(exp_cols[j], act_cols[i], tolerance)
        ]
        if not strict_scale and _scale_eligible(exp_cols[j]):
            for i in range(n_act):
                sc = _scaled(act_cols[i])
                if sc is not None and _profile_equal(exp_cols[j], sc, tolerance):
                    options.append((i, True))
        candidates.append(options)
    if any(not c for c in candidates):
        return verdict(
            False,
            "values differ (no answer column matches an expected column)",
            None,
        )
    tried = 0
    for combo in itertools.product(*candidates):
        if len({i for i, _ in combo}) != len(combo):
            continue
        tried += 1
        if tried > MAX_COLUMN_ASSIGNMENTS:
            break
        projected = [
            tuple(_scale_cell(r[i]) if scaled else r[i] for i, scaled in combo) for r in act
        ]
        if equal(exp, projected, tolerance):
            mapping = tuple(i for i, _ in combo)
            scaled_any = any(s for _, s in combo)
            kind = (
                "positional"
                if mapping == tuple(range(n_exp)) and n_act == n_exp
                else "reordered/extra columns"
            )
            hedge = _hedging_extra(exp_cols, act_cols, mapping, tolerance)
            if hedge:
                return verdict(False, hedge)
            note = f"match ({kind}{', percent scale' if scaled_any else ''})"
            return verdict(
                True,
                note,
                mapping,
            )
    return verdict(
        False,
        "column values match individually but rows differ",
        None,
    )


def _ready(question: EvalQuestion) -> None:
    exp = question.expected_result
    if exp is None or exp.status != "ready":
        raise ValueError(f"{question.id}: expected_result is not ready (run evals.fixtures)")
    for k, alt in enumerate(question.alternatives, start=1):
        if alt.expected_result is None or alt.expected_result.status != "ready":
            raise ValueError(
                f"{question.id}: alternative {k} has no ready result (run evals.fixtures)"
            )


def score_execution(question: EvalQuestion, answer: AgentAnswer) -> ExecutionVerdict:
    """Compare `answer` with the question's ready fixture (and its alternatives)."""
    _ready(question)
    targets = [("primary", question.expected_result)]
    targets += [
        (f"alternative-{k}", alt.expected_result)
        for k, alt in enumerate(question.alternatives, start=1)
    ]
    columns, rows = answer_table(answer)
    first: ExecutionVerdict | None = None
    for label, exp in targets:
        if exp is None:  # unreachable after _ready
            continue
        if not rows:
            ok = len(exp.rows) == 0 and len(columns) >= len(exp.columns)
            verdict = ExecutionVerdict(
                ok,
                "match (both empty)" if ok else "answer returned no rows",
                None,
                expected_rows=len(exp.rows),
                actual_rows=0,
            )
        else:
            verdict = compare_tables(
                exp.columns,
                exp.rows,
                columns,
                rows,
                order_sensitive=question.order_sensitive,
                tolerance=question.numeric_tolerance,
                strict_scale=question.strict_scale,
                actual_truncated=answer.rows_truncated,
            )
        if verdict.match:
            return ExecutionVerdict(
                True,
                verdict.reason + ("" if label == "primary" else f" [{label}]"),
                verdict.column_mapping,
                verdict.expected_rows,
                verdict.actual_rows,
                label,
            )
        first = first or verdict
    return first or ExecutionVerdict(False, "no expected result")
