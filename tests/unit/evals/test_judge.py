"""Faithfulness judge: rubric file, strict JSON parsing, role/model pinning, fake judge."""

from __future__ import annotations

import json

import pytest

from evals.scorers.faithfulness import (
    RUBRIC_PATH,
    DeterministicJudge,
    JudgeParseError,
    build_judge_message,
    judge_faithfulness,
    load_rubric,
    parse_judge_reply,
    rubric_sha256,
    score_to_faithfulness,
)
from tests.unit.evals.conftest import make_answer
from trusted_analyst.contracts import LLMClient, ModelRole

GOOD = '{"score": 5, "unsupported_claims": [], "reason": "all numbers occur in the rows"}'


def answer(text: str = "GMV was 13,494,400.74 BRL.") -> object:
    return make_answer(
        text=text,
        columns=("gmv",),
        rows=({"gmv": 13494400.74},),
        sql="select sum(price) as gmv from marts.fct_order_items",
    )


def test_rubric_is_a_versioned_file_with_a_stable_hash() -> None:
    assert RUBRIC_PATH.name == "rubric_v1.md"
    text = load_rubric()
    assert "score" in text
    assert "JSON" in text
    assert "data" in text.lower()
    assert len(rubric_sha256()) == 64


@pytest.mark.parametrize(
    ("score", "expected"), [(1, 0.0), (2, 0.25), (3, 0.5), (4, 0.75), (5, 1.0)]
)
def test_score_mapping(score: int, expected: float) -> None:
    assert score_to_faithfulness(score) == expected


def test_parse_accepts_plain_and_fenced_json() -> None:
    assert parse_judge_reply(GOOD).score == 5
    assert parse_judge_reply(f"```json\n{GOOD}\n```").score == 5
    assert parse_judge_reply(f"  {GOOD}\n").score == 5


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "The answer is faithful.",
        f"Sure! {GOOD}",
        f"{GOOD} Hope that helps.",
        '{"score": 6, "reason": "x"}',
        '{"score": 0, "reason": "x"}',
        '{"score": "5", "reason": "x"}',
        '{"score": 4.5, "reason": "x"}',
        '{"score": 4}',
        '{"score": 4, "reason": ""}',
        '{"score": 4, "reason": "x", "extra": 1}',
        "[1, 2]",
        "{not json}",
    ],
)
def test_parse_is_strict(bad: str) -> None:
    with pytest.raises(JudgeParseError):
        parse_judge_reply(bad)


def test_judge_uses_judge_role_the_pinned_model_and_the_rubric() -> None:
    judge = DeterministicJudge()
    assert isinstance(judge, LLMClient)
    out = judge_faithfulness(judge, "What was GMV?", answer(), model="claude-opus-5-5")
    call = judge.calls[0]
    assert call["role"] is ModelRole.JUDGE
    assert call["model"] == "claude-opus-5-5"
    assert call["system"] == load_rubric()
    assert out.faithfulness == 1.0
    assert out.usage is not None
    assert out.usage.model == "claude-opus-5-5"


def test_fake_judge_flags_numbers_missing_from_the_rows() -> None:
    out = judge_faithfulness(DeterministicJudge(), "q", answer("GMV was 99,999 BRL."))
    assert out.faithfulness == 0.25
    assert out.unsupported_claims == ("99999.0",)


def test_fake_judge_accepts_rounded_and_percent_forms() -> None:
    a = make_answer(
        text="The on-time rate is 93.2%.",
        columns=("rate",),
        rows=({"rate": 0.932269},),
        sql="select 1",
    )
    assert judge_faithfulness(DeterministicJudge(), "q", a).faithfulness == 1.0


def test_unparseable_reply_is_a_judge_error_not_a_guess() -> None:
    out = judge_faithfulness(DeterministicJudge(replies=["looks good to me"]), "q", answer())
    assert out.faithfulness is None
    assert out.error
    assert "JSON" in out.error


def test_provider_failure_is_a_judge_error() -> None:
    class Boom:
        def complete(self, **kwargs: object) -> object:
            raise TimeoutError("judge timed out")

    out = judge_faithfulness(Boom(), "q", answer())
    assert out.faithfulness is None
    assert out.error == "TimeoutError: judge timed out"


def test_judge_message_wraps_evidence_and_caps_rows() -> None:
    rows = tuple({"i": i, "t": "x" * 500} for i in range(100))
    msg = build_judge_message("q?", make_answer(columns=("i", "t"), rows=rows, sql="select 1"))
    evidence = json.loads(msg.split("<evidence>")[1].split("</evidence>")[0])
    assert evidence["rows_shown"] == 40
    assert evidence["rows_total_returned"] == 100
    assert evidence["rows_truncated"] is True
    assert len(evidence["rows"][0]["t"]) < 300
    assert "<answer>" in msg
    assert "<question>q?</question>" in msg
