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


def test_booleans_are_not_numbers() -> None:
    assert cmp([(True,)], [(True,)]).match
    assert not cmp([(True,)], [(1,)]).match
    assert cmp([(False,)], [("false",)]).match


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
    assert normalise(True).kind == "bool"
    assert normalise("  Hello   World ").value == "hello world"
    assert to_jsonable(Decimal("6735.00")) == 6735.0
    assert to_jsonable(Decimal("12")) == 12
    assert to_jsonable(date(2017, 1, 2)) == "2017-01-02"
    assert to_jsonable(datetime(2017, 1, 2, 3, 4, 5, 6)) == "2017-01-02T03:04:05"
    assert to_jsonable(None) is None
