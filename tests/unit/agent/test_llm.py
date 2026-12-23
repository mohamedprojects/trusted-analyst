"""llm.py: cost accounting, Anthropic + openai_compat backends with mocked SDK clients, tracing."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import openai
import pytest
from anthropic.types import Message
from tenacity import wait_none

from tests.unit.agent.conftest import RecordingTracer
from trusted_analyst.agent.llm import (
    OPENAI_EXTRA_KEY,
    AnthropicLLMClient,
    LLMProviderError,
    OpenAICompatLLMClient,
    anthropic_is_retryable,
    build_llm_client,
    create_llm_client,
    estimate_cost_usd,
    from_openai_message,
    openai_is_retryable,
    price_for,
    provider_wait_s,
    supports_effort,
    time_limit,
    to_openai_messages,
    to_openai_tools,
)
from trusted_analyst.agent.llm_fake import FakeLLMClient
from trusted_analyst.config import Settings
from trusted_analyst.contracts import LLMClient, LLMProvider, ModelRole, SpanKind

REQ = httpx2.Request("POST", "https://api.example.invalid/v1/messages")


def _settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


# ----------------------------------------------------------------------------- cost


def test_cost_from_price_table() -> None:
    # sonnet 5.5: $2 in / $10 out / $0.10 cache read / $2.50 cache write per MTok
    cost = estimate_cost_usd(
        "claude-sonnet-5-5",
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_tokens=500_000,
        cache_write_tokens=200_000,
    )
    assert cost == pytest.approx(2.0 + 1.0 + 0.05 + 0.5)


def test_haiku_long_context_tier_and_unknown_models() -> None:
    short = estimate_cost_usd("claude-haiku-5-5", input_tokens=50_000, output_tokens=1_000)
    long = estimate_cost_usd("claude-haiku-5-5", input_tokens=150_000, output_tokens=1_000)
    assert short == pytest.approx((50_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert long == pytest.approx((150_000 * 0.50 + 1_000 * 2.50) / 1e6)
    assert estimate_cost_usd("openai/gpt-oss-120b:free", input_tokens=10, output_tokens=10) == 0
    assert price_for("claude-opus-5-5-20270101") == price_for("claude-opus-5-5")
    assert price_for("anthropic/claude-opus-5") is not None


def test_effort_support() -> None:
    assert supports_effort("claude-haiku-5-5")
    assert not supports_effort("claude-3-haiku")


# ----------------------------------------------------------------------------- anthropic


def _message(**kw: Any) -> Message:
    data: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Let me look."},
            {"type": "tool_use", "id": "toolu_1", "name": "run_sql", "input": {"sql": "select 1"}},
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 200,
            "cache_read_input_tokens": 3000,
            "cache_creation_input_tokens": 0,
        },
    }
    data.update(kw)
    return Message.model_validate(data)


class FakeMessages:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AnthropicLLMClient, "retry_wait", wait_none())
    monkeypatch.setattr(OpenAICompatLLMClient, "retry_wait", wait_none())


def _anthropic(outcomes: list[Any], **settings_kw: Any) -> tuple[AnthropicLLMClient, FakeMessages]:
    messages = FakeMessages(outcomes)
    client = AnthropicLLMClient(
        _settings(llm_provider=LLMProvider.ANTHROPIC, **settings_kw),
        client=SimpleNamespace(messages=messages),
    )
    return client, messages


def test_anthropic_tool_turn_blocks_usage_and_request_shape() -> None:
    client, sdk = _anthropic([_message()])
    tracer = RecordingTracer()
    tools = [{"name": "run_sql", "description": "d", "input_schema": {"type": "object"}}]
    resp = client.chat(
        role=ModelRole.DEFAULT,
        system="sys",
        messages=[{"role": "user", "content": "q"}],
        tools=tools,
        max_tokens=2048,
        tracer=tracer,
    )
    assert resp.content[0] == {"type": "thinking", "thinking": "", "signature": "sig"}
    assert resp.tool_uses[0]["input"] == {"sql": "select 1"}
    assert resp.text == "Let me look."
    assert resp.usage.provider is LLMProvider.ANTHROPIC
    assert resp.usage.cache_read_tokens == 3000
    assert resp.usage.cost_usd == pytest.approx((1000 * 2 + 200 * 10 + 3000 * 0.10) / 1e6)
    call = sdk.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["output_config"] == {"effort": "medium"}
    assert call["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in call
    span = tracer.spans[0]
    assert span.kind is SpanKind.LLM
    assert span.metadata["model"] == "claude-sonnet-5-5"
    assert span.updates[-1]["usage"] == resp.usage


def test_anthropic_complete_uses_role_models_and_low_effort_for_fast() -> None:
    plain = _message(content=[{"type": "text", "text": "hello"}], stop_reason="end_turn")
    client, sdk = _anthropic([plain, plain])
    assert isinstance(client, LLMClient)
    r = client.complete(
        role=ModelRole.FAST, system="s", messages=[{"role": "user", "content": "x"}]
    )
    assert r.text == "hello"
    assert r.stop_reason == "end_turn"
    assert sdk.calls[0]["model"] == "claude-haiku-5-5"
    assert sdk.calls[0]["output_config"] == {"effort": "low"}
    assert "tools" not in sdk.calls[0]
    client.complete(role=ModelRole.JUDGE, system="s", messages=[], model="claude-3-old")
    assert sdk.calls[1]["model"] == "claude-3-old"
    assert "output_config" not in sdk.calls[1]


def test_anthropic_retries_transient_errors() -> None:
    client, sdk = _anthropic([anthropic.APIConnectionError(request=REQ), _message()])
    client.chat(role=ModelRole.DEFAULT, system="s", messages=[{"role": "user", "content": "q"}])
    assert len(sdk.calls) == 2


def test_anthropic_gives_up_after_max_retries() -> None:
    errors = [anthropic.APITimeoutError(request=REQ) for _ in range(3)]
    client, sdk = _anthropic(errors, llm_max_retries=2)
    tracer = RecordingTracer()
    with pytest.raises(LLMProviderError, match="APITimeoutError"):
        client.chat(role=ModelRole.DEFAULT, system="s", messages=[], tracer=tracer)
    assert len(sdk.calls) == 3
    assert tracer.spans[0].updates[-1]["error"]


def test_anthropic_does_not_retry_bad_requests() -> None:
    bad = anthropic.BadRequestError(
        "invalid", response=httpx2.Response(400, request=REQ), body=None
    )
    client, sdk = _anthropic([bad, _message()])
    with pytest.raises(LLMProviderError, match="HTTP 400"):
        client.chat(role=ModelRole.DEFAULT, system="s", messages=[])
    assert len(sdk.calls) == 1


def test_retryable_predicates() -> None:
    overloaded = anthropic.APIStatusError(
        "overloaded", response=httpx2.Response(529, request=REQ), body=None
    )
    assert anthropic_is_retryable(overloaded)
    assert not anthropic_is_retryable(ValueError("x"))
    assert openai_is_retryable(openai.APIConnectionError(request=_openai_request()))
    assert not openai_is_retryable(ValueError("x"))


def test_unexpected_backend_exception_is_wrapped() -> None:
    client, _ = _anthropic([])

    def broken(**_: Any) -> None:
        raise KeyError("boom")

    client._turn = broken  # type: ignore[method-assign]
    with pytest.raises(LLMProviderError, match="KeyError"):
        client.chat(role=ModelRole.DEFAULT, system="s", messages=[])


# ----------------------------------------------------------------------------- openai_compat


def _openai_request() -> Any:
    import httpx

    return httpx.Request("POST", "https://openrouter.invalid/v1/chat/completions")


def test_anthropic_history_translates_to_chat_completions() -> None:
    history = [
        {"role": "user", "content": "<question>q</question>"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "text", "text": "checking"},
                {"type": "tool_use", "id": "t1", "name": "run_sql", "input": {"sql": "select 1"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "boom", "is_error": True},
                {"type": "text", "text": "budget note"},
            ],
        },
        {"role": "assistant", "content": "plain"},
    ]
    out = to_openai_messages("sys", history)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1] == {"role": "user", "content": "<question>q</question>"}
    assert out[2]["content"] == "checking"
    assert out[2]["tool_calls"][0]["function"] == {
        "name": "run_sql",
        "arguments": '{"sql": "select 1"}',
    }
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "ERROR: boom"}
    assert out[4] == {"role": "user", "content": "budget note"}
    assert out[5] == {"role": "assistant", "content": "plain"}
    tools = to_openai_tools([{"name": "x", "description": "d", "input_schema": {"type": "object"}}])
    assert tools[0]["function"]["parameters"] == {"type": "object"}


def test_openai_tool_calls_translate_back() -> None:
    msg = SimpleNamespace(
        content="ok",
        tool_calls=[
            SimpleNamespace(
                id="c1", function=SimpleNamespace(name="run_sql", arguments='{"sql":"s"}')
            ),
            SimpleNamespace(id=None, function=SimpleNamespace(name="x", arguments="not json")),
            SimpleNamespace(id="c3", function=SimpleNamespace(name="y", arguments="[1]")),
        ],
    )
    blocks = from_openai_message(msg)
    assert blocks[0] == {"type": "text", "text": "ok"}
    assert blocks[1] == {"type": "tool_use", "id": "c1", "name": "run_sql", "input": {"sql": "s"}}
    assert blocks[2]["id"] == "call_1"
    assert "_invalid_json" in blocks[2]["input"]
    assert blocks[3]["input"] == {"value": [1]}


def test_provider_extras_on_tool_calls_are_sent_back() -> None:
    """Gemini 3 rejects the next turn (HTTP 400) unless each call's thought_signature returns."""
    from openai.types.chat import ChatCompletionMessage

    extra = {"extra_content": {"google": {"thought_signature": "sig=="}}}
    msg = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "list_metrics", "arguments": "{}"},
                    **extra,
                }
            ],
        }
    )
    blocks = from_openai_message(msg)
    assert blocks[0][OPENAI_EXTRA_KEY] == extra
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": blocks},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "[]"}],
        },
    ]
    call = to_openai_messages("sys", history)[2]["tool_calls"][0]
    assert call["extra_content"] == extra["extra_content"]
    assert call["id"] == "c1"
    assert call["function"] == {"name": "list_metrics", "arguments": "{}"}
    assert OPENAI_EXTRA_KEY not in call
    plain = from_openai_message(
        ChatCompletionMessage.model_validate(
            {
                "role": "assistant",
                "tool_calls": [{**msg.tool_calls[0].model_dump(exclude={"extra_content"})}],
            }  # type: ignore[index]
        )
    )
    assert OPENAI_EXTRA_KEY not in plain[0]


class FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _completion(finish: str = "tool_calls") -> Any:
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="run_sql", arguments="{}"))
    return SimpleNamespace(
        model="openai/gpt-oss-120b:free",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=[call]), finish_reason=finish
            )
        ],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=7),
    )


def test_openai_compat_backend_round_trip() -> None:
    completions = FakeCompletions(
        [openai.APIConnectionError(request=_openai_request()), _completion()]
    )
    client = OpenAICompatLLMClient(
        _settings(llm_provider=LLMProvider.OPENAI_COMPAT, llm_model_default="openai/gpt-oss"),
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    resp = client.chat(
        role=ModelRole.DEFAULT,
        system="s",
        messages=[{"role": "user", "content": "q"}],
        tools=[{"name": "run_sql", "input_schema": {"type": "object"}}],
    )
    assert resp.stop_reason == "tool_use"
    assert resp.tool_uses[0]["name"] == "run_sql"
    assert resp.usage.provider is LLMProvider.OPENAI_COMPAT
    assert resp.usage.input_tokens == 50
    assert resp.usage.cost_usd == 0.0
    call = completions.calls[-1]
    assert call["model"] == "openai/gpt-oss"
    assert call["tool_choice"] == "auto"
    assert call["messages"][0] == {"role": "system", "content": "s"}


def _rate_limited(headers: dict[str, str] | None = None, body: Any = None) -> openai.APIError:
    response = httpx2.Response(429, headers=headers or {}, request=_openai_request())
    return openai.RateLimitError("Error code: 429", response=response, body=body)


GEMINI_429 = [{"error": {"code": 429, "details": [{"@type": "RetryInfo", "retryDelay": "31.5s"}]}}]


def test_provider_wait_is_read_from_header_or_body() -> None:
    assert provider_wait_s(_rate_limited({"retry-after": "7"})) == 7
    assert provider_wait_s(_rate_limited(body=GEMINI_429)) == 31.5
    assert provider_wait_s(_rate_limited({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})) is None
    assert provider_wait_s(_rate_limited({"retry-after": "nan"})) is None
    assert provider_wait_s(_rate_limited()) is None
    assert provider_wait_s(None) is None


def _compat(outcomes: list[Any]) -> tuple[OpenAICompatLLMClient, FakeCompletions]:
    fake = FakeCompletions(outcomes)
    client = OpenAICompatLLMClient(
        _settings(), client=SimpleNamespace(chat=SimpleNamespace(completions=fake))
    )
    return client, fake


def test_rate_limit_waits_as_long_as_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr("tenacity.nap.time.sleep", slept.append)
    monkeypatch.setattr(OpenAICompatLLMClient, "retry_wait", wait_none())
    client, fake = _compat([_rate_limited(body=GEMINI_429), _completion()])
    client.chat(role=ModelRole.DEFAULT, system="s", messages=[])
    assert slept == [31.5]
    assert len(fake.calls) == 2


def test_rate_limit_gives_up_when_the_wait_is_too_long() -> None:
    client, fake = _compat([_rate_limited({"retry-after": "3600"}), _completion()])
    with pytest.raises(LLMProviderError) as info:
        client.chat(role=ModelRole.DEFAULT, system="s", messages=[])
    assert len(fake.calls) == 1
    assert info.value.status_code == 429
    assert "wait a minute" in info.value.user_message


def test_user_messages_hide_technical_detail() -> None:
    down = LLMProviderError("InternalServerError (HTTP 503)", status_code=503).user_message
    other = LLMProviderError("BadRequestError (HTTP 400)", status_code=400).user_message
    assert "temporarily unavailable" in down
    assert "could not be answered" in other
    assert "HTTP" not in down + other


def test_openai_compat_empty_choices() -> None:
    completions = FakeCompletions([SimpleNamespace(choices=[], usage=None)])
    client = OpenAICompatLLMClient(
        _settings(), client=SimpleNamespace(chat=SimpleNamespace(completions=completions))
    )
    with pytest.raises(LLMProviderError, match="no choices"):
        client.chat(role=ModelRole.DEFAULT, system="s", messages=[])


# --------------------------------------------------------------------------- time limit


def _chat(client: OpenAICompatLLMClient) -> Any:
    return client.chat(role=ModelRole.DEFAULT, system="s", messages=[])


def test_retries_stop_when_the_question_has_no_time_left(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr("trusted_analyst.agent.llm.time.monotonic", lambda: now[0])
    monkeypatch.setattr("time.sleep", lambda s: now.__setitem__(0, now[0] + s))
    client, fake = _compat([_rate_limited({"retry-after": "45"}) for _ in range(4)])
    with time_limit(90), pytest.raises(LLMProviderError) as info:
        _chat(client)
    assert now[0] - 1000 <= 90  # four attempts would have waited 135 s
    assert len(fake.calls) == 2
    assert "too many requests" in info.value.user_message


def test_each_request_timeout_fits_in_the_time_left() -> None:
    client, fake = _compat([_completion(), _completion()])
    with time_limit(20):
        _chat(client)
    _chat(client)
    assert 0 < fake.calls[0]["timeout"] <= 20
    assert "timeout" not in fake.calls[1]  # no limit outside a question


def test_provider_timeout_is_explained() -> None:
    client, _ = _compat([openai.APITimeoutError(request=_openai_request()) for _ in range(9)])
    with time_limit(6), pytest.raises(LLMProviderError) as info:
        _chat(client)
    assert "took too long" in info.value.user_message


def test_question_budget_stays_below_the_api_timeout() -> None:
    assert _settings().question_time_budget_s == 90
    assert _settings(api_request_timeout_s=40).question_time_budget_s == 30


# ----------------------------------------------------------------------------- factory


def test_factory_builds_each_backend_without_network() -> None:
    assert isinstance(create_llm_client(_settings()), FakeLLMClient)
    anth = build_llm_client(_settings(), LLMProvider.ANTHROPIC)
    assert isinstance(anth, AnthropicLLMClient)
    assert anth.provider is LLMProvider.ANTHROPIC
    oai = build_llm_client(_settings(), LLMProvider.OPENAI_COMPAT)
    assert isinstance(oai, OpenAICompatLLMClient)
    assert oai.model_for(ModelRole.JUDGE) == "claude-opus-5-5"


# ----------------------------------------------------------------------------- review item 10

# Verified against the platform pricing page on 2026-12-20 (orchestrator):
# input / 5m cache write / 1h cache write / cache read / output, USD per MTok.
VERIFIED = {
    "claude-opus-5-5": (4.00, 5.00, 8.00, 0.20, 20.00),
    "claude-sonnet-5-5": (2.00, 2.50, 4.00, 0.10, 10.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.20, 0.01, 0.50),
    "claude-haiku-4-5": (1.00, 1.25, 2.00, 0.10, 5.00),
}


@pytest.mark.parametrize("model", sorted(VERIFIED))
def test_verified_prices_are_pinned(model: str) -> None:
    p = price_for(model)
    assert p is not None
    assert (p.input, p.cache_write, p.cache_write_1h, p.cache_read, p.output) == VERIFIED[model]


def test_haiku_long_context_tier_covers_the_whole_request() -> None:
    p = price_for("claude-haiku-5-5")
    assert p is not None
    long_tier = (p.long_input, p.long_cache_write, p.long_cache_read, p.long_output)
    assert long_tier == (0.50, 0.625, 0.05, 2.50)
    # cache reads count toward the 100k threshold, and are then billed at the long rate too
    cost = estimate_cost_usd(
        "claude-haiku-5-5",
        input_tokens=10_000,
        output_tokens=1_000,
        cache_read_tokens=95_000,
        cache_write_tokens=0,
    )
    assert cost == pytest.approx((10_000 * 0.50 + 1_000 * 2.50 + 95_000 * 0.05) / 1e6)


def test_unknown_models_are_never_priced_by_guess(caplog: pytest.LogCaptureFixture) -> None:
    for model in ("claude-opus-5-9", "claude-sonnet-5-5x", "claude-haiku-6", "gpt-5"):
        assert price_for(model) is None, model
    with caplog.at_level("WARNING"):
        cost = estimate_cost_usd("claude-opus-9-9", input_tokens=10, output_tokens=10)
    assert cost == 0.0
    assert "no price for model 'claude-opus-9-9'" in caplog.text
    # dated snapshots and provider version tags still resolve
    assert price_for("claude-sonnet-5-5-20261101") == price_for("claude-sonnet-5-5")
    assert price_for("anthropic.claude-haiku-4-5-v1:0") == price_for("claude-haiku-4-5")
