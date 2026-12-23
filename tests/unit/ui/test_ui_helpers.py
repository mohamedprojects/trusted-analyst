"""Unit tests for the UI's pure helpers and API client (no streamlit, no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import ta_client
import ta_content
import ta_format
from fastapi.testclient import TestClient

from trusted_analyst.api.main import create_app
from trusted_analyst.api.stub import StubAgent
from trusted_analyst.config import Settings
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


TRACE = "0123456789abcdef0123456789abcdef"


def test_trace_url() -> None:
    assert ta_format.trace_url(None) is None
    assert ta_format.trace_url("") is None
    assert (
        ta_format.trace_url(TRACE, host="http://lf:3000/")
        == f"http://lf:3000/project/trusted-analyst/traces/{TRACE}"
    )


@pytest.mark.parametrize("bad", ["abc", "../../x", TRACE + "0", TRACE.upper(), '"><script>'])
def test_trace_url_rejects_malformed_ids(bad: str) -> None:
    assert ta_format.trace_url(bad, host="http://lf") is None


def test_trace_url_rejects_non_http_host() -> None:
    assert ta_format.trace_url(TRACE, host="javascript:alert(1)//") is None


def test_trace_url_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    assert ta_format.trace_url(TRACE) == (
        f"http://localhost:3000/project/trusted-analyst/traces/{TRACE}"
    )
    monkeypatch.setenv("LANGFUSE_HOST", "https://lf.example")
    assert ta_format.trace_url(TRACE, host=None) == (
        f"https://lf.example/project/trusted-analyst/traces/{TRACE}"
    )


def test_meta_line_has_anchor_only_with_trace_and_escapes_everything() -> None:
    a = stub("average order value")
    assert "<a " not in ta_format.meta_line_html(a)
    hostile = a.model_copy(
        update={
            "model": '<img src=x onerror=alert(1)>"',
            "metrics_used": ("<script>",),
            "trace_id": TRACE,
        }
    )
    line = ta_format.meta_line_html(hostile, host="http://lf:3000")
    assert "<img" not in line
    assert "<script>" not in line
    assert "&lt;img" in line
    assert f'<a href="http://lf:3000/project/trusted-analyst/traces/{TRACE}"' in line
    assert 'rel="noopener noreferrer"' in line


HOSTILE_TEXT = (
    "![x](http://evil.example/p.png) [click](javascript:alert(1)) <img src=x onerror=1> "
    "http://evil.example $x$ `c` *b*"
)


def test_safe_text_neutralises_markdown_html_and_links() -> None:
    out = ta_format.safe_text(HOSTILE_TEXT)
    assert "<img" not in out
    assert "![" not in out
    assert "](" not in out
    assert "http://evil" not in out  # bare URL broken so it cannot auto-link
    for ch in "!`*$":
        assert f"\\{ch}" in out
    assert ta_format.safe_text("R$1.26M") == r"R\$1.26M"


def test_cost_and_latency_formatting() -> None:
    assert ta_format.format_cost(0) == "$0.00"
    assert ta_format.format_cost(0.0123456) == "$0.0123"
    assert ta_format.format_cost(1.5) == "$1.50"
    assert ta_format.format_latency(420) == "420 ms"
    assert ta_format.format_latency(4100) == "4.1 s"


def test_request_overrides() -> None:
    assert ta_format.request_overrides(" ") == {}
    assert ta_format.request_overrides(" v2 ") == {"prompt_version": "v2"}


def test_sanitize_vega_allowlists_and_drops_data_keys() -> None:
    spec = {
        "mark": {"type": "bar", "href": "http://evil"},
        "encoding": {
            "x": {"field": "a", "type": "quantitative", "href": "http://x"},
            "href": {"field": "a"},
            "url": {"field": "a"},
        },
        "data": {"url": "http://evil/data.json"},
        "datasets": {"d": []},
        "usermeta": {"k": 1},
        "params": [{"name": "p"}],
        "title": "ok",
    }
    out = ta_format.sanitize_vega(spec)
    assert out is not None
    assert set(out) == {"mark", "encoding", "title"}
    assert "href" not in json.dumps(out)
    assert "evil" not in json.dumps(out)


@pytest.mark.parametrize(
    "spec",
    [
        {"layer": [{"mark": "bar"}]},
        {"mark": "bar", "hconcat": []},
        {"facet": {"field": "a"}, "spec": {"mark": "bar"}},
        {"repeat": ["a"], "spec": {"mark": "bar"}},
        {"mark": "image", "encoding": {}},
        {"mark": {"type": "image", "url": "http://x"}},
        {"encoding": {}},
        {"mark": "bar", "transform": [{"lookup": "a", "from": {"data": {"url": "http://x"}}}]},
    ],
)
def test_sanitize_vega_rejects_unsafe_specs(spec: dict[str, object]) -> None:
    assert ta_format.sanitize_vega(spec) is None


def test_unsafe_chart_spec_means_table_without_chart() -> None:
    a = stub("Show monthly GMV for the top 5 states in 2017")
    bad = a.model_copy(update={"chart_spec": {"layer": []}})
    assert ta_format.build_vega_spec(bad) is None


def test_nested_data_url_never_reaches_final_spec() -> None:
    a = stub("Show monthly GMV for the top 5 states in 2017")
    spec = dict(a.chart_spec or {})
    spec["encoding"] = {**spec["encoding"], "href": {"value": "http://evil"}}
    spec["transform"] = [{"filter": "true", "data": {"url": "http://evil"}}]
    final = ta_format.build_vega_spec(a.model_copy(update={"chart_spec": spec}))
    assert final is not None
    assert "evil" not in json.dumps(final)


# ------------------------------------------------------------------ client


def test_client_roundtrip_against_real_app() -> None:
    from trusted_analyst.api.deps import get_agent

    app = create_app(Settings(_env_file=None, api_rate_limit_requests=100))  # type: ignore[call-arg]
    app.dependency_overrides[get_agent] = StubAgent  # the real agent needs a database
    http = TestClient(app)
    answer = ta_client.ask("average order value", client=http)  # type: ignore[arg-type]
    assert answer.status is AnswerStatus.ANSWERED
    health = ta_client.fetch_health(client=http)  # type: ignore[arg-type]
    assert health is not None
    assert health["config_overrides_allowed"] is False


def test_fetch_health_none_when_down() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    assert (
        ta_client.fetch_health(
            base_url="http://x", client=httpx.Client(transport=httpx.MockTransport(boom))
        )
        is None
    )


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


def test_safe_text_breaks_gfm_autolinks() -> None:
    out = ta_format.safe_text("see www.evil.example or mail me@evil.example")
    assert "www.evil" not in out
    assert "me@evil" not in out
    assert "www\u200b." in out


def test_non_dict_config_is_dropped_not_crashed() -> None:
    a = stub("Show monthly GMV for the top 5 states in 2017")
    spec = {**(a.chart_spec or {}), "config": "x"}
    final = ta_format.build_vega_spec(a.model_copy(update={"chart_spec": spec}))
    assert final is not None
    assert isinstance(final["config"], dict)


def test_ui_timeout_exceeds_api_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_REQUEST_TIMEOUT_S", raising=False)
    assert ta_client.request_timeout() == 130.0
    monkeypatch.setenv("API_REQUEST_TIMEOUT_S", "30")
    assert ta_client.request_timeout() == 40.0
    monkeypatch.setenv("API_REQUEST_TIMEOUT_S", "junk")
    assert ta_client.request_timeout() == 130.0


def test_model_label_names_the_backend_unless_it_is_anthropic() -> None:
    from trusted_analyst.contracts import LLMProvider, LLMUsage

    base = stub("What is the average order value?")
    fake = base.model_copy(
        update={
            "model": "claude-sonnet-5-5",
            "usage": LLMUsage(provider=LLMProvider.FAKE, model="claude-sonnet-5-5"),
        }
    )
    real = fake.model_copy(
        update={"usage": LLMUsage(provider=LLMProvider.ANTHROPIC, model="claude-sonnet-5-5")}
    )
    assert ta_format.model_label(fake) == "fake: claude-sonnet-5-5"
    assert ta_format.model_label(real) == "claude-sonnet-5-5"


def _exchange(question: str, status: AnswerStatus, text: str = "A.") -> list[dict[str, Any]]:
    answer = StubAgent().ask(AskRequest(question=question))
    answer = answer.model_copy(update={"status": status, "answer": text})
    return [{"role": "user", "content": question}, {"role": "assistant", "answer": answer}]


def test_history_keeps_the_last_useful_exchanges() -> None:
    messages = [
        *_exchange("one", AnswerStatus.ANSWERED),
        *_exchange("two", AnswerStatus.ANSWERED, "x" * 5000),
        *_exchange("bad", AnswerStatus.REFUSED),
        {"role": "user", "content": "lost"},
        {"role": "assistant", "error": "API down"},
        *_exchange("three", AnswerStatus.UNANSWERABLE),
        *_exchange("four", AnswerStatus.ANSWERED),
    ]
    history = ta_format.conversation_history(messages)
    assert [t["question"] for t in history] == ["two", "three", "four"]
    assert len(history[0]["answer"]) == ta_format.MAX_HISTORY_ANSWER_CHARS


def test_history_and_question_fit_the_api_body_limit() -> None:
    wide = "\u20ac" * 2000  # 3 bytes each
    messages = [m for _ in range(3) for m in _exchange(wide, AnswerStatus.ANSWERED, wide)]
    history = ta_format.conversation_history(messages)
    body = json.dumps({"question": wide, "history": history}, ensure_ascii=False).encode()
    assert len(body) < Settings(_env_file=None).api_max_body_bytes  # type: ignore[call-arg]


@pytest.mark.parametrize(("code", "words"), [(503, "busy"), (504, "took too long")])
def test_busy_and_timeout_are_explained(code: int, words: str) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(code)))
    with pytest.raises(ta_client.ApiError, match=words):
        ta_client.ask("q", base_url="http://x", client=client)
