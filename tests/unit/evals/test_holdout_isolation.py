"""The held-out split must not share SQL shape or answer rows with the dev split."""

from __future__ import annotations

import difflib
import re
from typing import Any

import sqlglot

from evals import HOLDOUT_DIR
from evals.dataset import fixture_path_for, load_golden, read_fixture_file, yaml_files
from evals.values import normalise

SIMILARITY_LIMIT = 0.9
_LITERAL = re.compile(r"'[^']*'|\b\d+(\.\d+)?\b")


def normalised_sql(sql: str, *, strip_literals: bool = False) -> str:
    out = sqlglot.parse_one(sql, read="postgres").sql(dialect="postgres", normalize=True)
    out = re.sub(r"\s+", " ", out).strip().lower()
    return _LITERAL.sub("?", out) if strip_literals else out


def _row_set(rows: tuple[tuple[Any, ...], ...]) -> frozenset[tuple[Any, ...]]:
    return frozenset(tuple((n.kind, n.value) for n in map(normalise, r)) for r in rows)


def _sqls(q: Any) -> list[str]:
    return [s for s in [q.expected_sql, *(a.sql for a in q.alternatives)] if s]


def find_leaks() -> list[str]:
    golden = load_golden("all")
    dev = [q for q in golden.questions if q.id not in golden.holdout_ids]
    hold = [q for q in golden.questions if q.id in golden.holdout_ids]
    problems: list[str] = []
    for h in hold:
        for hs in _sqls(h):
            for d in dev:
                for ds in _sqls(d):
                    for strip in (False, True):
                        ratio = difflib.SequenceMatcher(
                            None,
                            normalised_sql(hs, strip_literals=strip),
                            normalised_sql(ds, strip_literals=strip),
                        ).ratio()
                        if ratio > SIMILARITY_LIMIT:
                            problems.append(
                                f"{h.id} vs {d.id}: SQL similarity {ratio:.2f}"
                                f"{' (literals stripped)' if strip else ''}"
                            )
    # fixtures: a holdout result whose rows are a subset of a dev result (non-trivial results)
    fixtures: dict[str, Any] = {}
    for path in yaml_files("all"):
        fixtures.update(read_fixture_file(fixture_path_for(path))[1])
    for h in hold:
        hrec = fixtures.get(h.id)
        if hrec is None or len(hrec.rows) < 2:
            continue
        hset = _row_set(hrec.rows)
        for d in dev:
            drec = fixtures.get(d.id)
            if drec is not None and hset <= _row_set(drec.rows):
                problems.append(f"{h.id}: result rows are a subset of {d.id}'s rows")
    return sorted(set(problems))


def test_holdout_shares_no_sql_shape_or_rows_with_dev() -> None:
    assert find_leaks() == []


def test_similarity_detector_flags_near_copies() -> None:
    a = "select count(*) as n from marts.fct_orders where order_status = 'delivered'"
    b = "select count(*) as n from marts.fct_orders where order_status = 'shipped'"
    ratio = difflib.SequenceMatcher(
        None, normalised_sql(a, strip_literals=True), normalised_sql(b, strip_literals=True)
    ).ratio()
    assert ratio > SIMILARITY_LIMIT


def test_holdout_dir_is_where_the_split_lives() -> None:
    assert HOLDOUT_DIR.is_dir()
