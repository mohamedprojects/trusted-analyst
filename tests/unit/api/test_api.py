"""API tests: TestClient against the stub agent. No network, no LLM, no database.

The production `get_agent` returns the real agent; every app built here overrides it with the
keyword stub (tests that need a specific agent override it again).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from trusted_analyst.api import main as main_mod
from trusted_analyst.api.deps import get_agent, get_database_check
from trusted_analyst.api.logging import LOGGER_NAME, JsonFormatter
from trusted_analyst.api.main import create_app as _create_app
from trusted_analyst.api.main import enforce_run_config
from trusted_analyst.api.ratelimit import RateLimiter, client_key
from trusted_analyst.api.stub import STUB_MODEL, StubAgent
from trusted_analyst.config import Settings
from trusted_analyst.contracts import (
    CONTRACTS_VERSION,
    Agent,
    AgentAnswer,
    AgentRunConfig,
    AnswerStatus,
    AskRequest,
    ConfidenceLevel,
    LLMProvider,
    QuestionClass,
)


def create_app(settings: Settings) -> Any:
    app = _create_app(settings)
    app.dependency_overrides[get_agent] = StubAgent
    app.dependency_overrides[get_database_check] = lambda: None
    return app


def make_settings(**kw: Any) -> Settings:
    kw.setdefault("api_rate_limit_requests", 1000)
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(make_settings()))


class Recorder:
    """Agent that records what reaches it, delegating to the stub."""

    def __init__(self, cost: float = 0.0) -> None:
        self.requests: list[AskRequest] = []
        self.cost = cost

    def ask(self, request: AskRequest) -> AgentAnswer:
        self.requests.append(request)
        return StubAgent().ask(request).model_copy(update={"cost_usd": self.cost})


def recorded_client(rec: Recorder, **kw: Any) -> TestClient:
    app = create_app(make_settings(**kw))
    app.dependency_overrides[get_agent] = lambda: rec
    return TestClient(app)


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
    assert a.cost_usd == 0.0  # fake provider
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
    assert ask(client, "Which sellers are the best?").confidence.level is ConfidenceLevel.LOW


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


def test_stub_ignores_model_override_and_caps_rows() -> None:
    answer = StubAgent().ask(
        AskRequest(question="average order value", config=AgentRunConfig(model="x"))
    )
    assert answer.model == STUB_MODEL
    assert answer.usage.provider is LLMProvider.FAKE
    assert len(answer.rows) <= 200


# ------------------------------------------------------------------ run-config policy


HOSTILE_CONFIG = {
    "provider": "anthropic",
    "model": "claude-opus-5-5",
    "prompt_version": "evil",
    "enable_guardrails": False,
    "use_semantic_layer": False,
    "enable_retries": False,
}


def test_overrides_are_stripped_by_default() -> None:
    rec = Recorder()
    client = recorded_client(rec)
    resp = client.post("/ask", json={"question": "average order value", "config": HOSTILE_CONFIG})
    assert resp.status_code == 200
    assert resp.headers["X-Config-Overrides"] == "ignored"
    assert rec.requests[0].config == AgentRunConfig()
    assert rec.requests[0].config.enable_guardrails is True


def test_default_config_does_not_set_ignored_header() -> None:
    rec = Recorder()
    resp = recorded_client(rec).post("/ask", json={"question": "average order value"})
    assert "X-Config-Overrides" not in resp.headers


def test_overrides_pass_through_when_flag_is_on() -> None:
    rec = Recorder()
    client = recorded_client(rec, api_allow_run_config_overrides=True)
    resp = client.post("/ask", json={"question": "average order value", "config": HOSTILE_CONFIG})
    assert resp.status_code == 200
    sent = rec.requests[0].config
    assert (sent.model, sent.prompt_version, sent.use_semantic_layer) == (
        "claude-opus-5-5",
        "evil",
        False,
    )
    assert sent.enable_guardrails is True  # never disabled over HTTP


def test_enforce_run_config_unit() -> None:
    cfg = AgentRunConfig(model="m")
    assert enforce_run_config(cfg, allow_overrides=True) == (cfg, False)
    assert enforce_run_config(cfg, allow_overrides=False) == (AgentRunConfig(), True)


def test_health_reports_override_policy() -> None:
    assert (
        TestClient(create_app(make_settings())).get("/health").json()["config_overrides_allowed"]
        is False
    )
    on = TestClient(create_app(make_settings(api_allow_run_config_overrides=True)))
    assert on.get("/health").json()["config_overrides_allowed"] is True


# ------------------------------------------------------------------ validation


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "x" * 2001},
        {"question": "ok", "unknown": 1},
        {"question": "ok", "session_id": "s" * 129},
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


# ------------------------------------------------------------------ body size


def test_oversized_content_length_is_413() -> None:
    client = TestClient(create_app(make_settings(api_max_body_bytes=1024)))
    resp = client.post("/ask", json={"question": "a" * 1900})
    assert resp.status_code == 413
    assert resp.headers["X-Request-ID"]
    assert 'kind="too_large"' in client.get("/metrics").text


def test_oversized_streamed_body_is_413() -> None:
    client = TestClient(create_app(make_settings(api_max_body_bytes=1024)))

    def chunks() -> Any:
        for _ in range(10):
            yield b'{"question": "' + b"a" * 400  # no Content-Length: chunked

    resp = client.post("/ask", content=chunks(), headers={"content-type": "application/json"})
    assert resp.status_code == 413


def test_body_within_limit_is_fine() -> None:
    client = TestClient(create_app(make_settings(api_max_body_bytes=1024)))
    assert client.post("/ask", json={"question": "average order value"}).status_code == 200


# ------------------------------------------------------------------ request ids


def test_request_id_is_propagated(client: TestClient) -> None:
    resp = client.post(
        "/ask", json={"question": "average order value"}, headers={"X-Request-ID": "demo-123"}
    )
    assert resp.headers["X-Request-ID"] == "demo-123"
    assert resp.json()["request_id"] == "demo-123"


def test_request_id_generated_and_unsafe_ids_replaced(client: TestClient) -> None:
    assert len(client.get("/health").headers["X-Request-ID"]) == 32
    bad = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert bad.headers["X-Request-ID"] != "bad id\twith spaces"


# ------------------------------------------------------------------ rate limiting


def test_rate_limit_returns_429_with_retry_after() -> None:
    client = TestClient(
        create_app(make_settings(api_rate_limit_requests=2, api_rate_limit_window_s=60))
    )
    for _ in range(2):
        assert client.post("/ask", json={"question": "average order value"}).status_code == 200
    resp = client.post("/ask", json={"question": "average order value"})
    assert resp.status_code == 429
    assert int(resp.headers["Retry-After"]) >= 1
    assert client.get("/health").status_code == 200  # only /ask is limited
    assert 'kind="rate_limited"' in client.get("/metrics").text


def test_rate_limiter_window_slides_and_evicts() -> None:
    now = [0.0]
    rl = RateLimiter(2, 10.0, clock=lambda: now[0], max_clients=2)
    assert rl.check("a")[0]
    assert rl.check("a")[0]
    allowed, retry = rl.check("a")
    assert not allowed
    assert retry == pytest.approx(10.0)
    assert rl.check("b")[0]
    now[0] = 10.5
    assert rl.check("a")[0]
    rl.check("c")  # exceeds max_clients=2: least recently used ("b") is evicted
    assert len(rl._hits) == 2
    assert "b" not in rl._hits


def test_client_key_groups_ipv6_by_slash_64() -> None:
    assert client_key("2001:db8:1:2:aaaa::1") == client_key("2001:db8:1:2:bbbb::2")
    assert client_key("2001:db8:1:3::1") != client_key("2001:db8:1:2::1")
    assert client_key("10.0.0.1") == "10.0.0.1"
    assert client_key("testclient") == "testclient"
    assert client_key(None) == "unknown"


# ------------------------------------------------------------------ timeout / saturation


def test_slow_agent_times_out_with_504() -> None:
    class Slow:
        def ask(self, request: AskRequest) -> AgentAnswer:
            time.sleep(0.6)
            return StubAgent().ask(request)

    app = create_app(make_settings(api_request_timeout_s=0.1))
    app.dependency_overrides[get_agent] = lambda: Slow()
    resp = TestClient(app).post("/ask", json={"question": "average order value"})
    assert resp.status_code == 504


def test_saturated_server_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_mod, "MAX_CONCURRENT_ASKS", 0)
    resp = TestClient(create_app(make_settings())).post(
        "/ask", json={"question": "average order value"}
    )
    assert resp.status_code == 503


# ------------------------------------------------------------------ health + metrics


def test_health(client: TestClient) -> None:
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["contracts_version"] == CONTRACTS_VERSION
    assert data["provider"] in {"fake", "anthropic", "openai_compat"}
    assert data["version"]


def test_metrics_counters_change() -> None:
    client = recorded_client(Recorder(cost=0.05))
    ok = 'ta_http_requests_total{method="POST",path="/ask",status="200"}'
    before = metric_value(client, ok)
    ask(client, "average order value")
    client.post("/ask", json={"question": ""})
    client.post("/ask", json={"question": "Delete everything"})
    assert metric_value(client, ok) == before + 2
    assert metric_value(client, 'ta_http_errors_total{kind="validation",path="/ask"}') == 1
    assert metric_value(client, 'ta_answers_total{status="answered"}') == 1
    assert metric_value(client, 'ta_answers_total{status="refused"}') == 1
    assert metric_value(client, "ta_llm_cost_usd_total") == pytest.approx(0.10)
    text = client.get("/metrics").text
    assert 'ta_http_request_latency_seconds_count{path="/ask"}' in text
    assert "ta_http_request_latency_seconds_bucket" in text


def test_unmatched_paths_and_odd_methods_do_not_explode_cardinality(client: TestClient) -> None:
    assert client.get("/nope/1").status_code == 404
    assert client.get("/nope/2").status_code == 404
    client.request("BREW", "/health")
    text = client.get("/metrics").text
    assert 'path="unmatched",status="404"' in text
    assert "/nope/1" not in text
    assert "BREW" not in text
    assert 'method="other"' in text


# ------------------------------------------------------------------ errors, cors, logs


def test_agent_exception_becomes_clean_500_with_traceback_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Boom:
        def ask(self, request: AskRequest) -> AgentAnswer:
            raise RuntimeError("secret internals")

    app = create_app(make_settings())
    app.dependency_overrides[get_agent] = lambda: Boom()
    logger = logging.getLogger(LOGGER_NAME)
    logger.propagate = True
    try:
        with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
            resp = TestClient(app, raise_server_exceptions=False).post(
                "/ask", json={"question": "SECRETQUESTION"}
            )
    finally:
        logger.propagate = False
    assert resp.status_code == 500
    assert "secret internals" not in resp.text
    assert resp.json()["request_id"] == resp.headers["X-Request-ID"]
    record = next(r for r in caplog.records if r.getMessage() == "unhandled_error")
    assert record.exc_info is not None
    formatted = json.loads(JsonFormatter().format(record))
    assert "RuntimeError" in formatted["traceback"]
    assert "SECRETQUESTION" not in formatted["traceback"]


def test_cors_off_by_default_and_opt_in() -> None:
    hdr = {"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"}
    off = TestClient(create_app(make_settings())).options("/ask", headers=hdr)
    assert "access-control-allow-origin" not in off.headers
    on = TestClient(create_app(make_settings(api_cors_origins="http://ui.example"))).options(
        "/ask", headers={**hdr, "Origin": "http://ui.example"}
    )
    assert on.headers["access-control-allow-origin"] == "http://ui.example"


def test_json_formatter_core_fields_cannot_be_overwritten() -> None:
    rec = logging.LogRecord(LOGGER_NAME, logging.INFO, "", 0, "ask", None, None)
    rec.fields = {"question_chars": 5, "event": "forged", "ts": "x", "level": "x"}  # type: ignore[attr-defined]
    parsed = json.loads(JsonFormatter().format(rec))
    assert parsed["event"] == "ask"
    assert parsed["question_chars"] == 5
    assert parsed["level"] == "info"
    assert parsed["ts"] != "x"


@pytest.mark.parametrize("log_questions", [False, True])
def test_ask_logs_length_not_text_by_default(
    caplog: pytest.LogCaptureFixture, log_questions: bool
) -> None:
    logger = logging.getLogger(LOGGER_NAME)
    logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
            client = TestClient(create_app(make_settings(api_log_questions=log_questions)))
            client.post("/ask", json={"question": "average order value SECRETWORD"})
    finally:
        logger.propagate = False
    fields = next(r for r in caplog.records if r.getMessage() == "ask").fields  # type: ignore[attr-defined]
    assert fields["question_chars"] == len("average order value SECRETWORD")
    assert ("question" in fields) is log_questions
    if not log_questions:
        assert "SECRETWORD" not in caplog.text


def test_guardrails_forced_on_even_when_overrides_allowed() -> None:
    rec = Recorder()
    client = recorded_client(rec, api_allow_run_config_overrides=True)
    resp = client.post(
        "/ask",
        json={
            "question": "average order value",
            "config": {"enable_guardrails": False, "model": "m"},
        },
    )
    assert resp.status_code == 200
    assert resp.headers["X-Config-Overrides"] == "ignored"
    sent = rec.requests[0].config
    assert sent.enable_guardrails is True
    assert sent.model == "m"  # other overrides still honoured


def test_inflight_agent_calls_never_exceed_cap_after_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = 2
    monkeypatch.setattr(main_mod, "MAX_CONCURRENT_ASKS", cap)
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    class Slow:
        def ask(self, request: AskRequest) -> AgentAnswer:
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            try:
                time.sleep(0.6)
                return StubAgent().ask(request).model_copy(update={"cost_usd": 0.5})
            finally:
                with lock:
                    state["now"] -= 1

    app = create_app(make_settings(api_request_timeout_s=0.2))
    app.dependency_overrides[get_agent] = lambda: Slow()
    client = TestClient(app)
    codes: list[int] = []

    def fire() -> None:
        codes.append(client.post("/ask", json={"question": "average order value"}).status_code)

    for _wave in range(2):
        threads = [threading.Thread(target=fire) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        time.sleep(0.1)  # second wave starts while wave-one workers are still running

    assert state["peak"] <= cap
    assert 503 in codes
    assert 504 in codes
    time.sleep(0.8)  # let abandoned workers finish
    assert metric_value(client, "ta_abandoned_asks_total") >= 1
    assert metric_value(client, "ta_abandoned_cost_usd_total") >= 0.5


def test_logged_traceback_has_no_exception_message() -> None:
    from pydantic import ValidationError

    try:
        AskRequest(question="SECRETQUESTION" * 300)
    except ValidationError:
        import sys

        rec = logging.LogRecord(
            LOGGER_NAME, logging.ERROR, "", 0, "unhandled_error", None, sys.exc_info()
        )
    parsed = json.loads(JsonFormatter().format(rec))
    assert "SECRETQUESTION" not in parsed["traceback"]
    assert "ValidationError" in parsed["traceback"]
    assert ".py:" in parsed["traceback"]


def test_get_agent_is_the_real_agent_unless_the_stub_is_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trusted_analyst.agent import core
    from trusted_analyst.api import deps

    monkeypatch.setattr(deps, "get_settings", lambda: make_settings(api_use_stub_agent=True))
    deps.get_agent.cache_clear()
    try:
        assert isinstance(deps.get_agent(), StubAgent)
        deps.get_agent.cache_clear()
        built: list[Settings] = []

        def fake_create_agent(settings: Settings) -> object:
            built.append(settings)
            return object.__new__(core.TrustedAnalystAgent)

        import trusted_analyst.agent as agent_pkg

        monkeypatch.setattr(agent_pkg, "create_agent", fake_create_agent)
        monkeypatch.setattr(deps, "get_settings", lambda: make_settings())
        assert isinstance(deps.get_agent(), core.TrustedAnalystAgent)
        assert len(built) == 1
    finally:
        deps.get_agent.cache_clear()


def _health_with(check: Any) -> Any:
    app = create_app(make_settings())
    app.dependency_overrides[get_database_check] = lambda: check
    return TestClient(app)


def test_health_reports_the_database_and_caches_the_check() -> None:
    calls: list[int] = []

    def up() -> bool:
        calls.append(1)
        return True

    client = _health_with(up)
    for _ in range(3):
        data = client.get("/health").json()
        assert (data["status"], data["database"]) == ("ok", "ok")
    assert len(calls) == 1


def test_health_is_degraded_but_200_when_the_database_is_down() -> None:
    resp = _health_with(lambda: False).get("/health")
    assert resp.status_code == 200
    assert (resp.json()["status"], resp.json()["database"]) == ("degraded", "unavailable")


def test_health_does_not_hang_on_a_silent_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_mod, "HEALTH_DB_TIMEOUT_S", 0.1)
    release = threading.Event()
    data = _health_with(lambda: release.wait(2)).get("/health").json()
    release.set()
    assert data["database"] == "unavailable"


def test_history_reaches_the_agent_and_is_bounded() -> None:
    rec = Recorder()
    client = recorded_client(rec)
    turn = {"question": "GMV in 2018?", "answer": "7.3M"}
    ask(client, "And in 2017?", history=[turn])
    assert rec.requests[0].history[0].question == "GMV in 2018?"
    too_many = client.post("/ask", json={"question": "q", "history": [turn] * 6})
    assert too_many.status_code == 422
