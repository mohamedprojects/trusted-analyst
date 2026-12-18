"""Langfuse implementation of the `Tracer` protocol.

Design rules:
  * One tracer instance = one trace (one question). The first span opened with no parent is the
    trace root; later spans nest through the OpenTelemetry context the Langfuse SDK uses.
  * Tracing never breaks a request. Every SDK call is wrapped; failures are logged (class name
    and a truncated message, never keys) and the caller gets a working no-op span instead.
  * Secrets are never logged or attached to spans.
"""

from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Final
from uuid import uuid4

from trusted_analyst.contracts import LLMUsage, Span, SpanKind

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

logger = logging.getLogger(__name__)

_MAX_ERROR_CHARS: Final = 500
_MAX_PROPAGATED_CHARS: Final = 200  # Langfuse limit for propagated metadata values

# Langfuse observation types per SpanKind. SQL has no dedicated type: it is a plain span
# tagged with metadata["kind"] == "sql".
_AS_TYPE: Final[Mapping[SpanKind, str]] = {
    SpanKind.AGENT: "agent",
    SpanKind.LLM: "generation",
    SpanKind.TOOL: "tool",
    SpanKind.GUARDRAIL: "guardrail",
    SpanKind.SQL: "span",
    SpanKind.EVAL: "evaluator",
}


# Trace ids that have an open span in the current context (shared by all tracer instances).
_open_traces: ContextVar[frozenset[str]] = ContextVar("ta_open_traces", default=frozenset())


def _safe_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]


def usage_to_langfuse(usage: LLMUsage) -> tuple[dict[str, int], dict[str, float]]:
    """Map `LLMUsage` to Langfuse `usage_details` / `cost_details` (cost is reported as total)."""
    details = {
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "total": usage.input_tokens + usage.output_tokens,
    }
    if usage.cache_read_tokens:
        details["cache_read_input_tokens"] = usage.cache_read_tokens
    if usage.cache_write_tokens:
        details["cache_creation_input_tokens"] = usage.cache_write_tokens
    return details, {"total": usage.cost_usd}


class _LangfuseSpan:
    def __init__(self, observation: Any, trace_id: str, prompt_version: str | None) -> None:
        self._obs = observation
        self._prompt_version = prompt_version
        self._trace_id = trace_id
        self._span_id: str = _observation_id(observation)

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @property
    def span_id(self) -> str:
        return self._span_id

    def update(
        self,
        *,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage: LLMUsage | None = None,
        error: str | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        meta: dict[str, Any] = dict(metadata) if metadata else {}
        if output is not None:
            kwargs["output"] = output
        if usage is not None:
            details, cost = usage_to_langfuse(usage)
            kwargs.update(model=usage.model, usage_details=details, cost_details=cost)
            meta.update(
                provider=str(usage.provider),
                latency_ms=usage.latency_ms,
                cost_usd=usage.cost_usd,
            )
            if self._prompt_version:
                meta.setdefault("prompt_version", self._prompt_version)
        if error is not None:
            kwargs.update(level="ERROR", status_message=error[:_MAX_ERROR_CHARS])
        if meta:
            kwargs["metadata"] = meta
        if not kwargs:
            return
        try:
            self._obs.update(**kwargs)
        except Exception as exc:
            logger.warning("langfuse span update failed: %s", _safe_error(exc))


class _NullSpan:
    """Handed out when the SDK fails to open a span; keeps the request path alive."""

    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self.span_id = uuid4().hex[:16]

    def update(
        self,
        *,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage: LLMUsage | None = None,
        error: str | None = None,
    ) -> None:
        return None


def _observation_id(observation: Any) -> str:
    value = getattr(observation, "id", None)
    return value if isinstance(value, str) else uuid4().hex[:16]


class LangfuseTracer:
    """`Tracer` backed by a Langfuse client. Create one per question."""

    def __init__(
        self,
        client: Any,
        *,
        prompt_version: str | None = None,
    ) -> None:
        self._client = client
        self._prompt_version = prompt_version
        self._trace_id: str = self._new_trace_id()
        self._trace_attrs_set = False

    def _new_trace_id(self) -> str:
        try:
            trace_id = self._client.create_trace_id()
            if isinstance(trace_id, str):
                return trace_id
        except Exception as exc:
            logger.warning("langfuse create_trace_id failed: %s", _safe_error(exc))
        return uuid4().hex

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: SpanKind,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[Span]:
        # caller metadata first so reserved keys can never be overridden
        meta: dict[str, Any] = dict(metadata) if metadata else {}
        meta["kind"] = str(kind)
        if self._prompt_version:
            meta["prompt_version"] = self._prompt_version
        # root = no span of THIS trace is open in the current context; a tracer created inside
        # another tracer's span therefore still starts its own trace.
        is_root = self._trace_id not in _open_traces.get()

        stack = ExitStack()
        wrapper: Span
        opened = False
        try:
            wrapper = self._open(stack, name, kind, input, meta, is_root)
            opened = True
        except Exception as exc:
            logger.warning("langfuse span open failed: %s", _safe_error(exc))
            stack.close()
            wrapper = _NullSpan(self._trace_id)

        token = _open_traces.set(_open_traces.get() | {self._trace_id}) if opened else None
        try:
            yield wrapper
        except BaseException as exc:
            wrapper.update(error=_safe_error(exc))
            raise
        finally:
            if token is not None:
                _open_traces.reset(token)
            try:
                stack.close()
            except Exception as exc:
                logger.warning("langfuse span close failed: %s", _safe_error(exc))

    def _open(
        self,
        stack: ExitStack,
        name: str,
        kind: SpanKind,
        input: Any,
        meta: dict[str, Any],
        is_root: bool,
    ) -> Span:
        kwargs: dict[str, Any] = {
            "name": name,
            "as_type": _AS_TYPE[kind],
            "input": input,
            "metadata": meta,
        }
        if is_root:
            kwargs["trace_context"] = {"trace_id": self._trace_id}
        observation = stack.enter_context(self._client.start_as_current_observation(**kwargs))
        if is_root and not self._trace_attrs_set:
            # After opening: propagate_attributes writes onto the *current* span, which must be
            # this tracer's new root and not an outer tracer's span.
            self._trace_attrs_set = True
            propagated = self._propagated(name, meta)
            if propagated is not None:
                stack.enter_context(propagated)
        return _LangfuseSpan(observation, self._trace_id, self._prompt_version)

    def _propagated(self, name: str, meta: Mapping[str, Any]) -> Any:
        """Trace-level attributes copied onto every child span (prompt version, session)."""
        try:
            from langfuse import propagate_attributes
        except ImportError:
            return None
        attrs: dict[str, Any] = {"trace_name": name}
        if self._prompt_version:
            attrs["version"] = self._prompt_version[:_MAX_PROPAGATED_CHARS]
            attrs["metadata"] = {"prompt_version": self._prompt_version[:_MAX_PROPAGATED_CHARS]}
        session_id = meta.get("session_id")
        if isinstance(session_id, str) and session_id:
            attrs["session_id"] = session_id[:_MAX_PROPAGATED_CHARS]
        return propagate_attributes(**attrs)

    def flush(self) -> None:
        try:
            self._client.flush()
        except Exception as exc:
            logger.warning("langfuse flush failed: %s", _safe_error(exc))
