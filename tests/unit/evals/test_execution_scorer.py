from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from evals.scorers.execution import compare_tables, score_execution
from evals.values import normalise, to_jsonable
from tests.unit.evals.conftest import make_answer, make_question


def cmp(exp_rows, act_rows, *, exp_cols=("a",), act_cols=("a",), **kw):
    kw.setdefault("order_sensitive", False)
    kw.setdefault("tolerance", 0.01)
    return compare_tables(exp_cols, exp_rows, act_cols, act_rows, **kw)


def test_exact_match_and_column_names_ignored() -> None:
    v = cmp([(1, "SP")], [(1, "SP")], exp_cols=("n", "state"), act_cols=("anything", "else"))
    assert v.match


@pytest.mark.parametrize(
    ("expected", "actual", "tol", "ok"),
    [
        (100.0, 100.5, 0.01, True),  # within 1%
        (100.0, 102.0, 0.01, False),  # 2% off
        (100.0, 102.0, 0.05, True),
        (137.42, Decimal("137.4234"), 0.01, True),
        (0.000001, 0.000002, 0.01, False),  # relative, not absolute
        (0, 0.0, 0.01, True),
        (1_000_000.0, 1_005_000.0, 0.01, True),
    ],
)
def test_numeric_tolerance_is_relative(
    expected: float, actual: float, tol: float, ok: bool
) -> None:
    assert cmp([(expected,)], [(actual,)], tolerance=tol).match is ok


def test_int_float_decimal_are_the_same_number() -> None:
    assert cmp([(5,)], [(Decimal("5.00"),)]).match
    assert cmp([(5,)], [(5.0,)]).match
    assert cmp([(5,)], [("5",)]).match  # numeric string from an HTTP/JSON agent


def test_order_insensitive_by_default() -> None:
    assert cmp(
        [(1, "a"), (2, "b")], [(2, "b"), (1, "a")], exp_cols=("n", "k"), act_cols=("n", "k")
    ).match


def test_order_sensitive_rejects_reordering() -> None:
    v = cmp(
        [("a", 2), ("b", 1)],
        [("b", 1), ("a", 2)],
        exp_cols=("k", "n"),
        act_cols=("k", "n"),
        order_sensitive=True,
    )
    assert not v.match
    assert cmp(
        [("a", 2), ("b", 1)],
        [("a", 2), ("b", 1)],
        exp_cols=("k", "n"),
        act_cols=("k", "n"),
        order_sensitive=True,
    ).match


def test_duplicates_must_match_as_a_multiset() -> None:
    assert not cmp([(1,), (1,), (2,)], [(1,), (2,), (2,)]).match
    assert cmp([(1,), (1,), (2,)], [(1,), (2,), (1,)]).match


def test_row_count_mismatch() -> None:
    v = cmp([(1,), (2,)], [(1,)])
    assert not v.match
    assert "row count" in v.reason


def test_nulls() -> None:
    assert cmp([(None, 1)], [(None, 1)], exp_cols=("a", "b"), act_cols=("a", "b")).match
    assert not cmp([(None,)], [(0,)]).match
    assert not cmp([(None,)], [("",)]).match
    assert cmp([(float("nan"),)], [(None,)]).match  # NaN is null


def test_strings_are_trimmed_and_case_insensitive() -> None:
    assert cmp([("health_beauty",)], [("  Health_Beauty ",)]).match
    assert not cmp([("health_beauty",)], [("watches_gifts",)]).match


def test_dates_and_months_across_representations() -> None:
    assert cmp([("2017-11-01",)], [(date(2017, 11, 1),)]).match
    assert cmp([("2017-11-01",)], [(datetime(2017, 11, 1, 0, 0, tzinfo=UTC),)]).match
    assert cmp([("2017-11-01",)], [("2017-11-01T00:00:00",)]).match
    assert cmp([("2017-11-01",)], [("2017-11",)]).match  # yyyy-mm means the first of the month
    assert not cmp([("2017-11-01",)], [("2017-12-01",)]).match


def test_booleans_equal_one_and_zero() -> None:
    assert cmp([(True,)], [(True,)]).match
    assert cmp([(True,)], [(1,)]).match
    assert cmp([(1,)], [(True,)]).match
    assert cmp([(False,)], [("false",)]).match
    assert cmp([(False,)], [(0,)]).match
    assert cmp([("true",)], [(1,)]).match
    assert not cmp([(True,)], [(0,)]).match
    assert not cmp([(True,)], [(2,)]).match


def test_whole_numbers_are_compared_exactly_whatever_the_tolerance() -> None:
    assert not cmp([(2017,)], [(2018,)], tolerance=0.05).match  # a shifted year
    assert not cmp([(99441,)], [(99440,)], tolerance=0.01).match  # a count off by one
    assert not cmp([(1000,)], [(1004,)], tolerance=0.01).match
    assert cmp([(99441,)], [(99441.0,)], tolerance=0.01).match
    assert cmp([(13.0,)], [(13.1,)], tolerance=0.01).match  # a float is a measure, not a count


def test_whole_numbers_inside_rows_are_part_of_the_row_key() -> None:
    exp = [(2016, 10.0), (2017, 20.0), (2018, 30.0)]
    shifted = [(2017, 10.0), (2018, 20.0), (2019, 30.0)]
    assert not cmp(exp, shifted, exp_cols=("y", "g"), act_cols=("y", "g"), tolerance=0.05).match
    assert cmp(exp, list(reversed(exp)), exp_cols=("y", "g"), act_cols=("y", "g")).match


def test_default_tolerance_is_a_tenth_of_a_percent() -> None:
    q = make_question(columns=("x",), rows=((100.0,),))
    ok = make_answer(columns=("x",), rows=({"x": 100.05},), sql="select 1")
    bad = make_answer(columns=("x",), rows=({"x": 100.5},), sql="select 1")
    assert score_execution(q, ok).match
    assert not score_execution(q, bad).match


def test_percent_vs_fraction_scale() -> None:
    # fraction expected, percent answered: accepted unless strict_scale
    assert cmp([(0.215,)], [(21.5,)], exp_cols=("r",), act_cols=("r",)).match
    assert not cmp([(0.215,)], [(21.5,)], exp_cols=("r",), act_cols=("r",), strict_scale=True).match
    # the factor is applied to the whole column, never to single cells
    exp = [("a", 0.1), ("b", 0.2)]
    assert cmp(exp, [("a", 10.0), ("b", 20.0)], exp_cols=("k", "r"), act_cols=("k", "r")).match
    assert not cmp(exp, [("a", 10.0), ("b", 0.2)], exp_cols=("k", "r"), act_cols=("k", "r")).match
    # a percent column that is not 100x the expected values never matches
    assert not cmp([(0.215,)], [(22.5,)], exp_cols=("r",), act_cols=("r",)).match
    # expected values outside [0, 1] are not rescaled
    assert not cmp([(215.0,)], [(2.15,)], exp_cols=("v",), act_cols=("v",)).match
    # 0 and 1 alone are counts or flags, not shares
    assert not cmp([(0.0,)], [(0.0,), (1.0,)], exp_cols=("r",), act_cols=("r",)).match


def test_at_most_one_extra_numeric_column() -> None:
    exp = [("SP", 10.0)]
    assert cmp(exp, [("SP", 10.0, 3.5)], exp_cols=("s", "g"), act_cols=("s", "g", "x")).match
    v = cmp(exp, [("SP", 10.0, 3.5, 7.5)], exp_cols=("s", "g"), act_cols=("s", "g", "x", "y"))
    assert not v.match
    assert "extra numeric" in v.reason
    # extra text and date columns are free
    assert cmp(
        exp,
        [("SP", 10.0, "brazil", date(2017, 1, 1))],
        exp_cols=("s", "g"),
        act_cols=("s", "g", "c", "d"),
    ).match


def test_duplicate_rows_match_one_to_one() -> None:
    # the tolerance must never let one answer row stand for two expected rows
    assert not cmp([(1.0,), (5.0,)], [(1.0,), (1.0004,)], tolerance=0.001).match
    assert not cmp([(1.0,), (1.0004,)], [(1.0,), (7.0,)], tolerance=0.001).match
    assert cmp([(5.0,), (5.0,)], [(5.0,), (5.0,)]).match
    assert not cmp([(5.0,), (5.0,)], [(5.0,), (6.0,)]).match


def test_matching_is_bipartite_not_greedy() -> None:
    # expected A (1.001) fits both answer rows, expected B (0.9995) fits only the first. A greedy
    # pass that gives A the first answer row leaves B unmatched; the assignment exists.
    assert cmp([(1.001,), (0.9995,)], [(1.0,), (1.002,)], tolerance=0.001).match


def test_alternatives_are_accepted_readings() -> None:
    q = make_question(
        columns=("n",),
        rows=((10,),),
        alternatives=((("n",), ((5,),)), (("n",), ((20,),))),
    )
    for n, matched in ((10, "primary"), (5, "alternative-1"), (20, "alternative-2")):
        v = score_execution(q, make_answer(columns=("n",), rows=({"n": n},), sql="select 1"))
        assert v.match
        assert v.matched == matched
    assert not score_execution(
        q, make_answer(columns=("n",), rows=({"n": 7},), sql="select 1")
    ).match


def test_year_as_date_is_not_the_integer_year_and_quarters_are_dates() -> None:
    assert not cmp([(2017,)], [("2017-01-01",)]).match
    assert not cmp([(2017,)], [(date(2017, 1, 1),)]).match
    assert cmp([("2017-04-01",)], [("2017-Q2",)]).match
    assert cmp([("2017-04-01",)], [("Q2 2017",)]).match
    assert not cmp([("2017-04-01",)], [("2017-Q3",)]).match


def test_extra_columns_are_allowed_and_found_anywhere() -> None:
    v = cmp([(10.0,)], [("label", 10.0)], exp_cols=("gmv",), act_cols=("kind", "gmv"))
    assert v.match
    assert v.column_mapping == (1,)


def test_reordered_columns_match() -> None:
    v = cmp([("SP", 10.0)], [(10.0, "SP")], exp_cols=("s", "g"), act_cols=("g", "s"))
    assert v.match
    assert v.column_mapping == (1, 0)


def test_missing_columns_fail() -> None:
    v = cmp([("SP", 10.0)], [("SP",)], exp_cols=("s", "g"), act_cols=("s",))
    assert not v.match
    assert "column" in v.reason


def test_extra_column_does_not_hide_wrong_values() -> None:
    assert not cmp([(10.0,)], [("label", 11.0)], exp_cols=("g",), act_cols=("k", "g")).match


def test_column_values_match_individually_but_rows_do_not() -> None:
    exp = [("a", 1), ("b", 2)]
    act = [("a", 2), ("b", 1)]  # same columns, rows crossed
    assert not cmp(exp, act, exp_cols=("k", "n"), act_cols=("k", "n")).match


def test_truncated_answer_fails_when_expected_is_longer() -> None:
    v = cmp([(i,) for i in range(5)], [(i,) for i in range(3)], actual_truncated=True)
    assert not v.match
    assert "truncated" in v.reason


def test_empty_results() -> None:
    assert cmp([], []).match
    assert not cmp([(1,)], []).match


def test_long_digit_strings_are_ids_not_numbers() -> None:
    a = "4869f7a5dfa277a7dca6462dcf3b52b2"
    assert cmp([(a,)], [(a,)]).match
    big1, big2 = "123456789012345678901", "123456789012345678902"
    assert not cmp([(big1,)], [(big2,)]).match


def test_score_execution_uses_fixture_and_answer_rows() -> None:
    q = make_question(columns=("n",), rows=((99441,),))
    ans = make_answer(columns=("order_count",), rows=({"order_count": 99441},), sql="select 1")
    assert score_execution(q, ans).match
    bad = make_answer(columns=("order_count",), rows=({"order_count": 5},), sql="select 1")
    assert not score_execution(q, bad).match


def test_score_execution_requires_ready_fixture() -> None:
    q = make_question(ready=False)
    with pytest.raises(ValueError, match="not ready"):
        score_execution(q, make_answer())


def test_rows_without_declared_columns_use_dict_keys() -> None:
    q = make_question(columns=("n",), rows=((7,),))
    ans = make_answer(columns=(), rows=({"whatever": 7},), sql="select 7")
    assert score_execution(q, ans).match


def test_normalise_and_jsonable() -> None:
    assert normalise(Decimal("1.50")).value == 1.5
    assert (normalise(True).kind, normalise(True).value) == ("num", 1.0)
    assert normalise(False).value == 0.0
    assert normalise(5).is_int
    assert not normalise(5.0).is_int
    assert normalise("  Hello   World ").value == "hello world"
    assert to_jsonable(Decimal("6735.00")) == 6735.0
    assert to_jsonable(Decimal("12")) == 12
    assert to_jsonable(date(2017, 1, 2)) == "2017-01-02"
    assert to_jsonable(datetime(2017, 1, 2, 3, 4, 5, 6)) == "2017-01-02T03:04:05"
    assert to_jsonable(None) is None


def _answer_from_fixture(columns, rows):
    return make_answer(
        columns=tuple(columns),
        rows=tuple(dict(zip(columns, r, strict=True)) for r in rows),
        sql="select 1",
    )


def test_committed_fixtures_fail_when_every_year_or_count_is_shifted() -> None:
    from evals.dataset import load_golden

    by_id = load_golden("all").by_id()
    year_questions = ["time_series-004", "time_series-022", "time_series-020", "join_heavy-010"]
    for qid in year_questions:
        q = by_id[qid]
        exp = q.expected_result
        assert exp is not None
        assert score_execution(q, _answer_from_fixture(exp.columns, exp.rows)).match, qid
        year_col = next(i for i, c in enumerate(exp.columns) if "year" in c)
        shifted = [tuple(v + 1 if i == year_col else v for i, v in enumerate(r)) for r in exp.rows]
        assert not score_execution(q, _answer_from_fixture(exp.columns, shifted)).match, qid


def test_committed_count_fixtures_fail_when_off_by_one() -> None:
    from evals.dataset import load_golden

    by_id = load_golden("all").by_id()
    for qid in ("aggregation-001", "aggregation-010", "aggregation-014", "aggregation-011"):
        q = by_id[qid]
        exp = q.expected_result
        assert exp is not None
        (n,) = exp.rows[0]
        assert isinstance(n, int), qid
        off = _answer_from_fixture(exp.columns, [(n + 1,)])
        assert not score_execution(q, off).match, qid


def test_hedging_extra_numeric_column_fails() -> None:
    exp = [("a", 100.0), ("b", 200.0)]
    ok = cmp(exp, [("a", 100.0), ("b", 200.0)], exp_cols=("k", "g"), act_cols=("k", "g"))
    assert ok.match
    # gmv with and without freight side by side: within 5% of the expected column
    hedge = [("a", 100.0, 104.0), ("b", 200.0, 208.0)]
    v = cmp(exp, hedge, exp_cols=("k", "g"), act_cols=("k", "g", "g2"))
    assert not v.match
    assert "hedges" in v.reason
    # the expected column rescaled by 100 or 1/100 is a hedge too
    scaled = [("a", 100.0, 10000.0), ("b", 200.0, 20000.0)]
    assert not cmp(exp, scaled, exp_cols=("k", "g"), act_cols=("k", "g", "g2")).match
    down = [("a", 100.0, 1.0), ("b", 200.0, 2.0)]
    assert not cmp(exp, down, exp_cols=("k", "g"), act_cols=("k", "g", "g2")).match
    # an unrelated extra numeric column, and a plain duplicate, are fine
    other = [("a", 100.0, 7.0), ("b", 200.0, 3.0)]
    assert cmp(exp, other, exp_cols=("k", "g"), act_cols=("k", "g", "n")).match
    dup = [("a", 100.0, 100.0), ("b", 200.0, 200.0)]
    assert cmp(exp, dup, exp_cols=("k", "g"), act_cols=("k", "g", "again")).match
    # more than 5% away is not a hedge
    far = [("a", 100.0, 130.0), ("b", 200.0, 260.0)]
    assert cmp(exp, far, exp_cols=("k", "g"), act_cols=("k", "g", "x")).match


def test_truncated_answers_fail_when_the_expected_result_reaches_the_cap() -> None:
    from trusted_analyst.contracts import ROWS_IN_ANSWER_CAP

    n = ROWS_IN_ANSWER_CAP
    rows = [(i,) for i in range(n)]
    assert cmp(rows, rows).match
    assert not cmp(rows, rows, actual_truncated=True).match  # as long as the cap: may hide more
    short = [(i,) for i in range(5)]
    assert cmp(short, short, actual_truncated=True).match  # shorter than the cap: complete
