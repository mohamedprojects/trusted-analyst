"""Langfuse tracer tests against a fake client (no network, no SDK calls)."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import SecretStr

from trusted_analyst.config import Settings
from trusted_analyst.contracts import LLMProvider, LLMUsage, NoOpTracer, SpanKind, Tracer
from trusted_analyst.observability import LangfuseTracer, get_tracer
from trusted_analyst.observability import factory as factory_mod
from trusted_analyst.observability.langfuse_tracer import usage_to_langfuse

if TYPE_CHECKING:
    from collections.abc import Iterator


class FakeObservation:
    def __init__(self, idx: int, kwargs: dict[str, Any]) -> None:
        self.id = f"obs{idx}"
        self.open_kwargs = kwargs
        self.updates: list[dict[str, Any]] = []
        self.closed = False

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class FakeClient:
    def __init__(self, *, fail_open: bool = False, fail_flush: bool = False) -> None:
        self.observations: list[FakeObservation] = []
        self.fail_open = fail_open
        self.fail_flush = fail_flush
        self.flushed = 0
        self.trace_count = 0

    def create_trace_id(self) -> str:
        self.trace_count += 1
        return f"{self.trace_count:032x}"

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Iterator[FakeObservation]:
        if self.fail_open:
            raise RuntimeError("exporter down")
        obs = FakeObservation(len(self.observations), kwargs)
        self.observations.append(obs)
        try:
            yield obs
        finally:
            obs.closed = True

    def flush(self) -> None:
        self.flushed += 1
        if self.fail_flush:
            raise RuntimeError("flush boom")


TRACE_1 = f"{1:032x}"


def _usage(**kw: Any) -> LLMUsage:
    base: dict[str, Any] = {
        "provider": LLMProvider.ANTHROPIC,
        "model": "claude-sonnet-5-5",
        "input_tokens": 100,
        "output_tokens": 20,
        "cost_usd": 0.0123,
        "latency_ms": 850.0,
    }
    return LLMUsage(**{**base, **kw})


def test_tracer_satisfies_protocol() -> None:
    assert isinstance(LangfuseTracer(FakeClient()), Tracer)


def test_root_span_carries_trace_id_and_children_do_not() -> None:
    client = FakeClient()
    tracer = LangfuseTracer(client, prompt_version="v7")
    with tracer.span("ask", kind=SpanKind.AGENT, input="q") as root:
        assert root.trace_id == TRACE_1
        with tracer.span("run_sql", kind=SpanKind.TOOL) as child:
            assert child.trace_id == root.trace_id
            assert child.span_id != root.span_id
    root_kw, child_kw = (o.open_kwargs for o in client.observations)
    assert root_kw["trace_context"] == {"trace_id": TRACE_1}
    assert "trace_context" not in child_kw
    assert root_kw["as_type"] == "agent"
    assert child_kw["as_type"] == "tool"
    assert child_kw["metadata"]["prompt_version"] == "v7"
    assert all(o.closed for o in client.observations)


def test_second_root_after_close_is_root_again() -> None:
    client = FakeClient()
    tracer = LangfuseTracer(client)
    for _ in range(2):
        with tracer.span("ask", kind=SpanKind.AGENT):
            pass
    assert all("trace_context" in o.open_kwargs for o in client.observations)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (SpanKind.LLM, "generation"),
        (SpanKind.GUARDRAIL, "guardrail"),
        (SpanKind.SQL, "span"),
        (SpanKind.EVAL, "evaluator"),
    ],
)
def test_kind_mapping(kind: SpanKind, expected: str) -> None:
    client = FakeClient()
    with LangfuseTracer(client).span("x", kind=kind):
        pass
    assert client.observations[0].open_kwargs["as_type"] == expected
    assert client.observations[0].open_kwargs["metadata"]["kind"] == str(kind)


def test_update_records_usage_cost_latency_model() -> None:
    client = FakeClient()
    tracer = LangfuseTracer(client, prompt_version="v1")
    with tracer.span("llm", kind=SpanKind.LLM) as span:
        span.update(output="hi", usage=_usage(cache_read_tokens=5))
    upd = client.observations[0].updates[0]
    assert upd["model"] == "claude-sonnet-5-5"
    assert upd["usage_details"] == {
        "input": 100,
        "output": 20,
        "total": 120,
        "cache_read_input_tokens": 5,
    }
    assert upd["cost_details"] == {"total": 0.0123}
    assert upd["output"] == "hi"
    assert upd["metadata"]["latency_ms"] == 850.0
    assert upd["metadata"]["prompt_version"] == "v1"


def test_update_error_sets_error_level() -> None:
    client = FakeClient()
    with LangfuseTracer(client).span("t", kind=SpanKind.TOOL) as span:
        span.update(error="boom")
    upd = client.observations[0].updates[0]
    assert upd["level"] == "ERROR"
    assert upd["status_message"] == "boom"


def test_exception_in_body_is_recorded_and_reraised() -> None:
    client = FakeClient()
    with (
        pytest.raises(ValueError, match="bad"),
        LangfuseTracer(client).span("t", kind=SpanKind.TOOL),
    ):
        raise ValueError("bad")
    upd = client.observations[0].updates[0]
    assert upd["level"] == "ERROR"
    assert upd["status_message"].startswith("ValueError: bad")


def test_sdk_failure_never_breaks_the_request() -> None:
    client = FakeClient(fail_open=True, fail_flush=True)
    tracer = LangfuseTracer(client)
    with tracer.span("ask", kind=SpanKind.AGENT) as span:
        span.update(output="ok", usage=_usage())
        assert span.trace_id == TRACE_1
    tracer.flush()  # must not raise


def test_failing_update_is_swallowed() -> None:
    client = FakeClient()
    with LangfuseTracer(client).span("t", kind=SpanKind.TOOL) as span:
        client.observations[0].update = lambda **_: (_ for _ in ()).throw(RuntimeError("x"))  # type: ignore[method-assign]
        span.update(output="ok")


def test_flush_delegates() -> None:
    client = FakeClient()
    LangfuseTracer(client).flush()
    assert client.flushed == 1


def test_usage_mapping_omits_zero_cache_fields() -> None:
    details, cost = usage_to_langfuse(_usage())
    assert "cache_read_input_tokens" not in details
    assert cost == {"total": 0.0123}


# ---------------------------------------------------------------- factory


def _settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, **kw)


def test_factory_noop_without_keys() -> None:
    assert isinstance(get_tracer(_settings()), NoOpTracer)


def test_factory_noop_with_only_one_key() -> None:
    assert isinstance(get_tracer(_settings(langfuse_public_key=SecretStr("pk"))), NoOpTracer)


def test_factory_builds_langfuse_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str] = {}

    def fake_client(public_key: str, secret_key: str, host: str) -> FakeClient:
        seen.update(public_key=public_key, host=host)
        return FakeClient()

    monkeypatch.setattr(factory_mod, "_client", fake_client)
    tracer = get_tracer(
        _settings(
            langfuse_public_key=SecretStr("pk-test"),
            langfuse_secret_key=SecretStr("sk-test"),
            agent_prompt_version="v9",
        )
    )
    assert isinstance(tracer, LangfuseTracer)
    assert seen == {"public_key": "pk-test", "host": "http://localhost:3000"}


def test_factory_noop_when_sdk_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    factory_mod._client.cache_clear()
    monkeypatch.setitem(sys.modules, "langfuse", None)  # makes `import langfuse` raise ImportError
    tracer = get_tracer(
        _settings(langfuse_public_key=SecretStr("pk"), langfuse_secret_key=SecretStr("sk"))
    )
    assert isinstance(tracer, NoOpTracer)


def test_factory_noop_when_client_init_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(public_key: str, secret_key: str, host: str) -> Any:
        raise RuntimeError("nope")

    monkeypatch.setattr(factory_mod, "_client", boom)
    tracer = get_tracer(
        _settings(langfuse_public_key=SecretStr("pk"), langfuse_secret_key=SecretStr("sk"))
    )
    assert isinstance(tracer, NoOpTracer)


def test_secrets_not_in_logs(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "sk-lf-SENTINEL"

    class LeakyClient(FakeClient):
        def start_as_current_observation(self, **kwargs: Any) -> Any:
            raise RuntimeError("exporter down")

    monkeypatch.setattr(factory_mod, "_client", lambda *_: LeakyClient())
    tracer = get_tracer(
        _settings(
            langfuse_public_key=SecretStr("pk-lf-SENTINEL"),
            langfuse_secret_key=SecretStr(sentinel),
        )
    )
    with caplog.at_level("DEBUG"), tracer.span("t", kind=SpanKind.TOOL) as span:
        span.update(output="x")
        tracer.flush()
    assert "exporter down" in caplog.text  # the failure was logged...
    assert "SENTINEL" not in caplog.text  # ...without any key material


def test_factory_noop_with_blank_keys() -> None:
    blank = _settings(langfuse_public_key=SecretStr(""), langfuse_secret_key=SecretStr("  "))
    assert isinstance(get_tracer(blank), NoOpTracer)


def test_prompt_version_reaches_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient()
    monkeypatch.setattr(factory_mod, "_client", lambda *_: client)
    tracer = get_tracer(
        _settings(
            langfuse_public_key=SecretStr("pk"),
            langfuse_secret_key=SecretStr("sk"),
            agent_prompt_version="v9",
        )
    )
    with tracer.span("ask", kind=SpanKind.AGENT):
        pass
    assert client.observations[0].open_kwargs["metadata"]["prompt_version"] == "v9"


def test_failed_open_logs_warning_and_returns_null_span(caplog: pytest.LogCaptureFixture) -> None:
    client = FakeClient(fail_open=True)
    with caplog.at_level("WARNING"), LangfuseTracer(client).span("t", kind=SpanKind.TOOL) as span:
        assert type(span).__name__ == "_NullSpan"
    assert any("span open failed" in r.message for r in caplog.records)


def test_failed_flush_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        LangfuseTracer(FakeClient(fail_flush=True)).flush()
    assert any("flush failed" in r.message for r in caplog.records)


def test_failed_open_does_not_consume_root_slot() -> None:
    client = FakeClient(fail_open=True)
    tracer = LangfuseTracer(client)
    with tracer.span("a", kind=SpanKind.AGENT):
        pass
    client.fail_open = False
    with tracer.span("b", kind=SpanKind.AGENT):
        pass
    assert "trace_context" in client.observations[0].open_kwargs


def test_tracer_created_inside_another_tracers_span_is_its_own_root() -> None:
    client = FakeClient()
    outer = LangfuseTracer(client)
    with outer.span("outer", kind=SpanKind.AGENT):
        inner = LangfuseTracer(client)
        with inner.span("inner", kind=SpanKind.AGENT) as span:
            assert span.trace_id == inner.trace_id != outer.trace_id
    inner_kw = client.observations[1].open_kwargs
    assert inner_kw["trace_context"] == {"trace_id": inner.trace_id}


def test_trace_attributes_set_once_with_expected_args(monkeypatch: pytest.MonkeyPatch) -> None:
    langfuse = pytest.importorskip("langfuse")
    calls: list[dict[str, Any]] = []

    @contextmanager
    def fake_propagate(**kwargs: Any) -> Iterator[None]:
        calls.append(kwargs)
        yield

    monkeypatch.setattr(langfuse, "propagate_attributes", fake_propagate)
    tracer = LangfuseTracer(FakeClient(), prompt_version="v3")
    with (
        tracer.span("ask", kind=SpanKind.AGENT, metadata={"session_id": "s1"}),
        tracer.span("child", kind=SpanKind.TOOL),
    ):
        pass
    with tracer.span("again", kind=SpanKind.AGENT):
        pass
    assert calls == [
        {
            "trace_name": "ask",
            "version": "v3",
            "metadata": {"prompt_version": "v3"},
            "session_id": "s1",
        }
    ]


def test_reserved_metadata_keys_win() -> None:
    client = FakeClient()
    tracer = LangfuseTracer(client, prompt_version="v1")
    with tracer.span("t", kind=SpanKind.TOOL, metadata={"kind": "evil", "prompt_version": "x"}):
        pass
    meta = client.observations[0].open_kwargs["metadata"]
    assert meta["kind"] == "tool"
    assert meta["prompt_version"] == "v1"


def test_nested_tracer_does_not_touch_outer_root_attributes() -> None:
    """Real SDK + in-memory exporter (no server): trace attrs stay on their own root."""
    pytest.importorskip("langfuse")
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key="pk-test",
        secret_key="sk-test",
        host="http://127.0.0.1:9",
        span_exporter=exporter,
    )
    outer = LangfuseTracer(client, prompt_version="v1")
    inner = LangfuseTracer(client, prompt_version="v1")
    with outer.span("outer_ask", kind=SpanKind.AGENT), inner.span("inner_ask", kind=SpanKind.AGENT):
        pass
    client.flush()
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["outer_ask"].attributes is not None
    assert spans["inner_ask"].attributes is not None
    assert spans["outer_ask"].attributes.get("langfuse.trace.name") == "outer_ask"
    assert spans["inner_ask"].attributes.get("langfuse.trace.name") == "inner_ask"
    assert spans["outer_ask"].context.trace_id == int(outer.trace_id, 16)
    assert spans["inner_ask"].context.trace_id == int(inner.trace_id, 16)
