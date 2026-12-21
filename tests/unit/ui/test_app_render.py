"""Render the real Streamlit page via AppTest with the API client monkeypatched."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import ta_client
import ta_content
from streamlit.testing.v1 import AppTest

from trusted_analyst.api.stub import StubAgent
from trusted_analyst.contracts import AgentAnswer, AskRequest

if TYPE_CHECKING:
    from collections.abc import Callable

APP = str(Path(__file__).resolve().parents[3] / "ui" / "app.py")
TRACE = "0123456789abcdef0123456789abcdef"


def run_app(
    monkeypatch: pytest.MonkeyPatch,
    answer_for: Callable[[str], AgentAnswer],
    question: str,
    *,
    overrides_allowed: bool = False,
) -> AppTest:
    monkeypatch.setattr(ta_client, "ask", lambda q, _cfg=None, **_kw: answer_for(q))
    monkeypatch.setattr(
        ta_client, "fetch_health", lambda **_kw: {"config_overrides_allowed": overrides_allowed}
    )
    monkeypatch.setenv("LANGFUSE_HOST", "http://lf.test:3000")
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["pending"] = question
    at.run()
    assert not at.exception
    return at


def stub_answer(question: str) -> AgentAnswer:
    return StubAgent().ask(AskRequest(question=question)).model_copy(update={"trace_id": TRACE})


def all_markdown(at: AppTest) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])


@pytest.mark.parametrize("question", ta_content.EXAMPLE_QUESTIONS)
def test_every_example_renders(monkeypatch: pytest.MonkeyPatch, question: str) -> None:
    expected = stub_answer(question)
    at = run_app(monkeypatch, stub_answer, question)
    text = all_markdown(at)
    assert "Langfuse trace" in text
    assert f'href="http://lf.test:3000/project/trusted-analyst/traces/{TRACE}"' in text
    assert "Model fake: stub" in text  # non-Anthropic answers name their backend
    if expected.rows:
        assert len(at.dataframe) == 1
    else:
        assert len(at.dataframe) == 0
    if expected.sql:
        assert [c.value for c in at.code] == [expected.sql]
    if expected.chart_spec and expected.rows:
        assert len(at.get("arrow_vega_lite_chart")) + len(at.get("vega_lite_chart")) == 1
    assert expected.confidence.level.value.title() + " confidence" in text


def test_hostile_answer_renders_nothing_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    from trusted_analyst.contracts import Confidence, ConfidenceLevel, ToolCall, ToolName

    evil: Any = "![x](http://evil.example/p.png) <img src=x onerror=alert(1)> [c](javascript:1)"
    base = stub_answer("average order value")
    hostile = base.model_copy(
        update={
            "answer": evil,
            "model": '<img src=x onerror="alert(1)">',
            "assumptions": (evil,),
            "metrics_used": ("<script>alert(1)</script>",),
            "confidence": Confidence(level=ConfidenceLevel.LOW, reason=evil),
            "tool_calls": (
                ToolCall(name=ToolName.RUN_SQL, input={}, output_summary=evil, error="<b>boom</b>"),
            ),
        }
    )
    at = run_app(monkeypatch, lambda _q: hostile, "average order value")
    values = [m.value for m in at.markdown] + [c.value for c in at.caption]
    joined = "\n".join(values)
    assert "<img" not in joined
    assert "<script>" not in joined
    assert "<b>" not in joined
    assert "![" not in joined
    assert "](" not in joined
    assert "&lt;img" in joined  # the meta line shows the escaped model name
    assert "&lt;script&gt;" in joined


def test_api_down_shows_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*_a: object, **_k: object) -> AgentAnswer:
        raise ta_client.ApiError("Cannot reach the API at http://x. Start it with `make api`.")

    at = run_app(monkeypatch, down, ta_content.EXAMPLE_QUESTIONS[0])
    assert any("Cannot reach the API" in e.value for e in at.error)


def test_examples_are_buttons_and_advanced_panel_follows_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ta_client, "fetch_health", lambda **_kw: {"config_overrides_allowed": False}
    )
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert len([b for b in at.button if str(b.key).startswith("example_")]) == 6
    assert not at.text_input  # no model/prompt override boxes when the API forbids overrides

    monkeypatch.setattr(ta_client, "fetch_health", lambda **_kw: {"config_overrides_allowed": True})
    at = AppTest.from_file(APP, default_timeout=30).run()
    labels = [t.label for t in at.text_input]
    assert labels == ["Prompt version"]  # never a free-text model box


def test_failed_health_lookup_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def failing(**_kw: object) -> None:
        calls.append(1)

    monkeypatch.setattr(ta_client, "fetch_health", failing)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.run()
    at.run()
    assert len(calls) == 1
