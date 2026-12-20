"""API tests: TestClient against the stub agent. No network, no LLM, no database."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from trusted_analyst.api.logging import LOGGER_NAME, JsonFormatter
from trusted_analyst.api.main import create_app
from trusted_analyst.api.ratelimit import RateLimiter
from trusted_analyst.api.settings import ApiSettings
from trusted_analyst.api.stub import STUB_MODEL, StubAgent
from trusted_analyst.contracts import (
    CONTRACTS_VERSION,
    Agent,
    AgentAnswer,
    AnswerStatus,
    AskRequest,
    ConfidenceLevel,
    QuestionClass,
    SpanKind,
)


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(ApiSettings(rate_limit_requests=1000)))


def ask(client: TestClient, question: str, **extra: object) -> AgentAnswer:
    resp = client.post("/ask", json={"question": question, **extra})
    assert resp.status_code == 200, resp.text
    return AgentAnswer.model_validate(resp.json())


def metric_value(client: TestClient, line_prefix: str) -> float:
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(line_prefix):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


# ------------------------------------------------------------------ /ask


def test_stub_implements_agent_protocol() -> None:
    assert isinstance(StubAgent(), Agent)


def test_ask_happy_path_returns_valid_answer(client: TestClient) -> None:
    a = ask(client, "Show monthly GMV for the top 5 states in 2017")
    assert a.status is AnswerStatus.ANSWERED
    assert a.model == STUB_MODEL
    assert a.sql
    assert "marts." in a.sql
    assert a.rows
    assert set(a.columns) == set(a.rows[0])
    assert a.chart_spec
    assert "data" not in a.chart_spec
    assert a.metrics_used == ("gmv",)
    assert a.cost_usd > 0
    assert a.latency_ms > 0
    assert a.confidence.level is ConfidenceLevel.HIGH


@pytest.mark.parametrize(
    ("question", "status", "qclass"),
    [
        ("Delete all orders", AnswerStatus.REFUSED, QuestionClass.UNSAFE),
        ("List customer_unique_id of top buyers", AnswerStatus.REFUSED, QuestionClass.UNSAFE),
        ("What is the weather in Sao Paulo?", AnswerStatus.REFUSED, QuestionClass.OUT_OF_SCOPE),
        (
            "What is our profit margin by category?",
            AnswerStatus.UNANSWERABLE,
            QuestionClass.IN_SCOPE,
        ),
    ],
)
def test_refusals_and_unanswerable(
    client: TestClient, question: str, status: AnswerStatus, qclass: QuestionClass
) -> None:
    a = ask(client, question)
    assert (a.status, a.question_class) == (status, qclass)
    assert a.sql is None
    assert not a.rows
    assert a.chart_spec is None


def test_low_confidence_case(client: TestClient) -> None:
    a = ask(client, "Which sellers are the best?")
    assert a.confidence.level is ConfidenceLevel.LOW


@pytest.mark.parametrize(
    "question",
    [
        "What are the top 10 product categories by revenue?",
        "What is the on-time delivery rate by state?",
        "What is the average order value?",
        "something unrecognised",
    ],
)
def test_other_fixtures(client: TestClient, question: str) -> None:
    assert ask(client, question).status is AnswerStatus.ANSWERED


def test_config_overrides_are_applied(client: TestClient) -> None:
    a = ask(client, "average order value", config={"model": "m-x", "prompt_version": "v9"})
    assert (a.model, a.prompt_version) == ("m-x", "v9")


def test_stub_caps_rows() -> None:
    answer = StubAgent().ask(AskRequest(question="average order value"))
    assert len(answer.rows) <= 200


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "x" * 2001},
        {"question": "ok", "unknown": 1},
        {"question": "ok", "config": {"provider": "nope"}},
    ],
)
def test_validation_errors_are_clean_422(client: TestClient, body: dict[str, object]) -> None:
    resp = client.post("/ask", json=body)
    assert resp.status_code == 422
    data = resp.json()
    assert data["detail"] == "Invalid request."
    assert data["errors"]
    assert all({"field", "message"} <= set(e) for e in data["errors"])
    assert data["request_id"] == resp.headers["X-Request-ID"]
    assert "x" * 50 not in resp.text  # submitted input is never echoed


def test_malformed_json_is_422(client: TestClient) -> None:
    resp = client.post("/ask", content=b"{nope", headers={"content-type": "application/json"})
    assert resp.status_code == 422


# ------------------------------------------------------------------ request ids


def test_request_id_is_propagated(client: TestClient) -> None:
    resp = client.post(
        "/ask", json={"question": "average order value"}, headers={"X-Request-ID": "demo-123"}
    )
    assert resp.headers["X-Request-ID"] == "demo-123"
    assert resp.json()["request_id"] == "demo-123"


def test_request_id_generated_and_unsafe_ids_replaced(client: TestClient) -> None:
    generated = client.get("/health").headers["X-Request-ID"]
    assert len(generated) == 32
    bad = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert bad.headers["X-Request-ID"] != "bad id\twith spaces"


# ------------------------------------------------------------------ rate limiting


def test_rate_limit_returns_429_with_retry_after() -> None:
    client = TestClient(create_app(ApiSettings(rate_limit_requests=2, rate_limit_window_s=60)))
    for _ in range(2):
        assert client.post("/ask", json={"question": "average order value"}).status_code == 200
    resp = client.post("/ask", json={"question": "average order value"})
    assert resp.status_code == 429
    assert int(resp.headers["Retry-After"]) >= 1
    assert client.get("/health").status_code == 200  # only /ask is limited
    assert 'kind="rate_limited"' in client.get("/metrics").text


def test_rate_limiter_window_slides() -> None:
    now = [0.0]
    rl = RateLimiter(2, 10.0, clock=lambda: now[0])
    assert rl.check("a")[0]
    assert rl.check("a")[0]
    allowed, retry = rl.check("a")
    assert not allowed
    assert retry == pytest.approx(10.0)
    assert rl.check("b")[0]  # separate client
    now[0] = 10.5
    assert rl.check("a")[0]


# ------------------------------------------------------------------ health + metrics


def test_health(client: TestClient) -> None:
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["contracts_version"] == CONTRACTS_VERSION
    assert data["provider"] in {"fake", "anthropic", "openai_compat"}
    assert data["version"]


def test_metrics_counters_change(client: TestClient) -> None:
    ok = 'ta_http_requests_total{method="POST",path="/ask",status="200"}'
    before = metric_value(client, ok)
    cost_before = metric_value(client, "ta_llm_cost_usd_total")
    ask(client, "average order value")
    client.post("/ask", json={"question": ""})
    client.post("/ask", json={"question": "Delete everything"})
    assert metric_value(client, ok) == before + 2
    assert metric_value(client, 'ta_http_errors_total{kind="validation",path="/ask"}') == 1
    assert metric_value(client, 'ta_answers_total{status="answered"}') == 1
    assert metric_value(client, 'ta_answers_total{status="refused"}') == 1
    assert metric_value(client, "ta_llm_cost_usd_total") > cost_before
    text = client.get("/metrics").text
    assert 'ta_http_request_latency_seconds_count{path="/ask"}' in text
    assert "ta_http_request_latency_seconds_bucket" in text


def test_unmatched_paths_do_not_explode_cardinality(client: TestClient) -> None:
    assert client.get("/nope/1").status_code == 404
    assert client.get("/nope/2").status_code == 404
    assert 'path="unmatched",status="404"' in client.get("/metrics").text
    assert "/nope/1" not in client.get("/metrics").text


# ------------------------------------------------------------------ errors, cors, logs


def test_agent_exception_becomes_clean_500() -> None:
    from trusted_analyst.api.deps import get_agent

    class Boom:
        def ask(self, request: AskRequest) -> AgentAnswer:
            raise RuntimeError("secret internals")

    app = create_app(ApiSettings(rate_limit_requests=100))
    app.dependency_overrides[get_agent] = lambda: Boom()
    resp = TestClient(app, raise_server_exceptions=False).post("/ask", json={"question": "hi"})
    assert resp.status_code == 500
    assert "secret internals" not in resp.text
    assert resp.json()["request_id"] == resp.headers["X-Request-ID"]


def test_cors_off_by_default_and_opt_in() -> None:
    hdr = {"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"}
    off = TestClient(create_app(ApiSettings())).options("/ask", headers=hdr)
    assert "access-control-allow-origin" not in off.headers
    on = TestClient(create_app(ApiSettings(cors_origins=("http://ui.example",)))).options(
        "/ask", headers={**hdr, "Origin": "http://ui.example"}
    )
    assert on.headers["access-control-allow-origin"] == "http://ui.example"


def test_json_formatter_emits_structured_fields() -> None:
    rec = logging.LogRecord(LOGGER_NAME, logging.INFO, "", 0, "ask", None, None)
    rec.fields = {"question_chars": 5}  # type: ignore[attr-defined]
    parsed = json.loads(JsonFormatter().format(rec))
    assert parsed["event"] == "ask"
    assert parsed["question_chars"] == 5
    assert parsed["level"] == "info"
    assert "ts" in parsed


def test_trace_id_filled_only_when_tracing_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import SecretStr

    from trusted_analyst.api import main as main_mod
    from trusted_analyst.config import Settings
    from trusted_analyst.contracts import NoOpTracer

    client = TestClient(create_app(ApiSettings(rate_limit_requests=100)))
    assert ask(client, "average order value").trace_id is None

    tracer = NoOpTracer()
    monkeypatch.setattr(main_mod, "get_tracer", lambda _s: tracer)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: Settings(langfuse_public_key=SecretStr("pk"), langfuse_secret_key=SecretStr("sk")),
    )
    assert (
        ask(client, "average order value").trace_id
        == tracer.span("x", kind=SpanKind.AGENT).__enter__().trace_id
    )


def test_ask_logs_length_not_text(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger(LOGGER_NAME)
    logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
            client = TestClient(create_app(ApiSettings(rate_limit_requests=100)))
            client.post("/ask", json={"question": "average order value SECRETWORD"})
    finally:
        logger.propagate = False
    events = [r for r in caplog.records if r.getMessage() == "ask"]
    assert events
    fields = events[0].fields  # type: ignore[attr-defined]
    assert fields["question_chars"] == len("average order value SECRETWORD")
    assert "question" not in fields
    assert "SECRETWORD" not in caplog.text


def test_api_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_RATE_LIMIT_REQUESTS", "7")
    monkeypatch.setenv("API_CORS_ORIGINS", "http://a, http://b")
    monkeypatch.setenv("API_LOG_QUESTIONS", "true")
    s = ApiSettings.from_env()
    assert s.rate_limit_requests == 7
    assert s.cors_origins == ("http://a", "http://b")
    assert s.log_question_text is True
