"""Unit tests for the UI's pure helpers and API client (no streamlit, no network)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import ta_client
import ta_content
import ta_format
from fastapi.testclient import TestClient

from trusted_analyst.api.main import create_app
from trusted_analyst.api.settings import ApiSettings
from trusted_analyst.api.stub import StubAgent
from trusted_analyst.contracts import AnswerStatus, AskRequest, ConfidenceLevel

UI_DIR = Path(__file__).resolve().parents[3] / "ui"


def stub(question: str):  # type: ignore[no-untyped-def]
    return StubAgent().ask(AskRequest(question=question))


def test_six_examples_and_five_line_panel() -> None:
    assert len(ta_content.EXAMPLE_QUESTIONS) == 6
    assert len(set(ta_content.EXAMPLE_QUESTIONS)) == 6
    assert len(ta_content.HOW_IT_WORKS) == 5


def test_every_example_gets_a_distinct_sensible_stub_answer() -> None:
    statuses = [stub(q).status for q in ta_content.EXAMPLE_QUESTIONS]
    assert statuses.count(AnswerStatus.ANSWERED) >= 4
    assert AnswerStatus.UNANSWERABLE in statuses


def test_vega_spec_injects_rows_and_does_not_mutate_answer() -> None:
    a = stub("Show monthly GMV for the top 5 states in 2017")
    spec = ta_format.build_vega_spec(a)
    assert spec is not None
    assert spec["data"]["values"] == [dict(r) for r in a.rows]
    assert spec["$schema"].endswith("v5.json")
    assert spec["width"] == "container"
    assert a.chart_spec is not None
    assert "data" not in a.chart_spec  # original untouched


def test_vega_spec_replaces_preexisting_data_and_handles_missing() -> None:
    a = stub("Show monthly GMV for the top 5 states in 2017")
    dirty = a.model_copy(update={"chart_spec": {**(a.chart_spec or {}), "data": {"url": "x"}}})
    spec = ta_format.build_vega_spec(dirty)
    assert spec is not None
    assert "url" not in spec["data"]
    assert ta_format.build_vega_spec(stub("average order value")) is None  # no chart
    assert ta_format.build_vega_spec(a.model_copy(update={"rows": ()})) is None


@pytest.mark.parametrize(
    ("question", "level", "needle"),
    [
        ("average order value", ConfidenceLevel.HIGH, "#d1e7dd"),
        ("on-time delivery by state", ConfidenceLevel.MEDIUM, "#fff3cd"),
        ("Which sellers are the best?", ConfidenceLevel.LOW, "#f8d7da"),
    ],
)
def test_confidence_badge_mapping(question: str, level: ConfidenceLevel, needle: str) -> None:
    a = stub(question)
    assert a.confidence.level is level
    html = ta_format.confidence_badge(a)
    assert needle in html
    assert f"{level.value.title()} confidence" in html


def test_badges_escape_html() -> None:
    a = stub("average order value")
    evil = a.model_copy(
        update={"confidence": a.confidence.model_copy(update={"reason": '"><script>x</script>'})}
    )
    assert "<script>" not in ta_format.confidence_badge(evil)


def test_status_badges_cover_all_statuses() -> None:
    for status in AnswerStatus:
        assert ta_format.status_badge(status)


def test_trace_url() -> None:
    assert ta_format.trace_url(None) is None
    assert ta_format.trace_url("") is None
    assert (
        ta_format.trace_url("abc", host="http://lf:3000/")
        == "http://lf:3000/project/trusted-analyst/traces/abc"
    )


def test_trace_url_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    assert ta_format.trace_url("t1") == "http://localhost:3000/project/trusted-analyst/traces/t1"
    monkeypatch.setenv("LANGFUSE_HOST", "https://lf.example")
    assert ta_format.trace_url("t1") == "https://lf.example/project/trusted-analyst/traces/t1"


def test_cost_and_latency_formatting() -> None:
    assert ta_format.format_cost(0) == "$0.00"
    assert ta_format.format_cost(0.0123456) == "$0.0123"
    assert ta_format.format_cost(1.5) == "$1.50"
    assert ta_format.format_latency(420) == "420 ms"
    assert ta_format.format_latency(4100) == "4.1 s"


def test_request_overrides() -> None:
    assert ta_format.request_overrides("", " ") == {}
    assert ta_format.request_overrides(" m ", "v2") == {"model": "m", "prompt_version": "v2"}


# ------------------------------------------------------------------ client


def _client_against_app(**settings: object) -> httpx.Client:
    app = create_app(ApiSettings(**settings))  # type: ignore[arg-type]
    return TestClient(app)  # type: ignore[return-value]


def test_client_roundtrip_against_real_app() -> None:
    http = _client_against_app(rate_limit_requests=100)
    answer = ta_client.ask("average order value", {"prompt_version": "v7"}, client=http)
    assert answer.prompt_version == "v7"
    assert answer.status is AnswerStatus.ANSWERED


def test_client_friendly_errors() -> None:
    def handler_for(status: int, headers: dict[str, str] | None = None) -> httpx.Client:
        return httpx.Client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(status, headers=headers))
        )

    assert "Too many" in _msg(handler_for(429, {"Retry-After": "12"}))
    assert "12" in _msg(handler_for(429, {"Retry-After": "12"}))
    assert "invalid" in _msg(handler_for(422))
    assert "HTTP 500" in _msg(handler_for(500))


def _msg(http: httpx.Client) -> str:
    with pytest.raises(ta_client.ApiError) as err:
        ta_client.ask("q", client=http, base_url="http://x")
    return str(err.value)


def test_client_api_down_is_friendly() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    http = httpx.Client(transport=httpx.MockTransport(boom))
    assert "Cannot reach the API" in _msg(http)

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    assert "too long" in _msg(httpx.Client(transport=httpx.MockTransport(slow)))


def test_streamlit_app_renders_with_api_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Smoke test: the page renders, shows 6 examples, and fails gracefully without an API."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")  # nothing listens here
    at = AppTest.from_file(str(UI_DIR / "app.py"), default_timeout=30).run()
    assert not at.exception
    examples = [b for b in at.button if str(b.key).startswith("example_")]
    assert len(examples) == 6
    examples[0].click().run()
    assert not at.exception
    assert any("Cannot reach the API" in e.value for e in at.error)
