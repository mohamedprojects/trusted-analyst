"""The single place where TrustedAnalyst talks to an LLM.

`create_llm_client(settings)` (pinned as `contracts.LLM_CLIENT_FACTORY`) returns a client for
`settings.llm_provider`:

* `anthropic`     Anthropic Messages API with tool use (the only backend whose numbers are
                  reported). Retries with exponential backoff (tenacity; the SDK's own retries
                  are off so there is one policy), timeout from settings, prompt caching on the
                  stable tools + system prefix, token and USD accounting per call.
* `openai_compat` OpenRouter / Groq / Ollama through the `openai` SDK. Messages, tool definitions
                  and tool calls are translated between the Anthropic shape used everywhere in
                  the agent and Chat Completions. Cost is 0 unless the model is in the price table.
* `fake`          Offline and deterministic (`agent/llm_fake.py`): replays recorded responses,
                  falls back to a scripted policy. No SDK, no network.

Every client implements `contracts.LLMClient.complete` (plain completion, e.g. the eval judge)
plus `chat()` for the agent's tool-use loop. Each call opens one `SpanKind.LLM` span on the
tracer it is given (a `NoOpTracer` by default) and reports `LLMUsage` on it.

Model choice: `role` picks `settings.llm_model_default / fast / judge` unless `model` overrides
it. No model id is hard-coded outside `config.py` except in the price table below.

Sampling: current Claude models reject `temperature` (400 on API version 2026-10-21), so the
Anthropic backend ignores the `temperature` argument; depth is controlled with
`output_config.effort` per role instead. Refusals (`stop_reason == "refusal"`) are returned to
the caller, which records them; no server-side model fallback is configured, so a reported
accuracy always belongs to the model that was asked.
"""

from __future__ import annotations

import json
import logging
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Final, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from trusted_analyst.contracts import (
    LLMClient,
    LLMProvider,
    LLMResponse,
    LLMUsage,
    ModelRole,
    NoOpTracer,
    SpanKind,
    Tracer,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from tenacity.wait import wait_base

    from trusted_analyst.config import Settings

logger = logging.getLogger(__name__)


# =============================================================================
# Price table (approximate, USD per million tokens)
# =============================================================================


@dataclass(frozen=True)
class ModelPrice:
    """USD per million tokens. `cache_write` is the 5-minute cache write, `cache_write_1h` the
    1-hour one (billed from the response's `usage.cache_creation` split)."""

    input: float
    output: float
    cache_read: float
    cache_write: float
    cache_write_1h: float
    # Long-context tier: applies to the WHOLE request when input + cache reads + cache writes
    # exceed `long_context_threshold` tokens.
    long_context_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None
    long_cache_read: float | None = None
    long_cache_write: float | None = None
    long_cache_write_1h: float | None = None


# The ONE place model ids map to prices. First-party Anthropic API, USD per MTok:
# input / output / cache read / 5m cache write / 1h cache write.
# Verified against the platform pricing page 2026-12-20 for claude-opus-5-5, claude-sonnet-5-5,
# claude-haiku-5-5 (both tiers) and claude-haiku-4-5. Cache-read multiplier: 0.05x input for
# Opus 5.5 and Sonnet 5.5, 0.1x for the others; cache writes 1.25x (5m) and 2x (1h) input.
# The remaining ids use their published input/output list prices with those standard
# multipliers. An id not in this table costs 0 with a warning: never a guessed price.
PRICES_PER_MTOK: Final[Mapping[str, ModelPrice]] = {
    "claude-opus-5-5": ModelPrice(4.00, 20.00, 0.20, 5.00, 8.00),
    "claude-sonnet-5-5": ModelPrice(2.00, 10.00, 0.10, 2.50, 4.00),
    "claude-haiku-5-5": ModelPrice(
        0.10,
        0.50,
        0.01,
        0.125,
        0.20,
        long_context_threshold=100_000,
        long_input=0.50,
        long_output=2.50,
        long_cache_read=0.05,
        long_cache_write=0.625,
        long_cache_write_1h=1.00,
    ),
    "claude-haiku-4-5": ModelPrice(1.00, 5.00, 0.10, 1.25, 2.00),
    "claude-opus-5": ModelPrice(5.00, 25.00, 0.50, 6.25, 10.00),
    "claude-opus-4-8": ModelPrice(5.00, 25.00, 0.50, 6.25, 10.00),
    "claude-opus-4-7": ModelPrice(5.00, 25.00, 0.50, 6.25, 10.00),
    "claude-opus-4-6": ModelPrice(5.00, 25.00, 0.50, 6.25, 10.00),
    "claude-sonnet-5": ModelPrice(2.00, 10.00, 0.20, 2.50, 4.00),
    "claude-sonnet-4-6": ModelPrice(3.00, 15.00, 0.30, 3.75, 6.00),
}
# Suffixes that still name the same model: a date snapshot, optionally followed by a provider
# version tag (`-20251001-v1:0`), a bare version tag, or an `@` / `:` provider qualifier.
_ID_SUFFIX: Final = re.compile(r"^(-\d{8}(-v\d+(:\d+)?)?|[@:].*|-v\d+(:\d+)?)$")
_warned_unpriced: set[str] = set()

# Models that accept `output_config.effort` (Claude 4.6+ generation).
_EFFORT_MODEL_PREFIXES: Final = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
    "claude-fable-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
)
ROLE_EFFORT: Final[Mapping[ModelRole, str]] = {
    ModelRole.FAST: "low",
    ModelRole.DEFAULT: "medium",
    ModelRole.JUDGE: "medium",
}


def price_for(model: str) -> ModelPrice | None:
    """Exact id, or a table id followed only by a date / version suffix; else None."""
    key = model.lower().removeprefix("anthropic/").removeprefix("anthropic.")
    if key in PRICES_PER_MTOK:
        return PRICES_PER_MTOK[key]
    matches = [k for k in PRICES_PER_MTOK if key.startswith(k) and _ID_SUFFIX.match(key[len(k) :])]
    return PRICES_PER_MTOK[max(matches, key=len)] if matches else None


def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
) -> float:
    """USD for one call. `input_tokens` excludes cache reads/writes (Anthropic usage semantics).

    `cache_write_tokens` is ALL cache writes; `cache_write_1h_tokens` is the part of it written
    with the 1-hour TTL (billed at the 1h rate, the rest at the 5-minute rate).
    """
    price = price_for(model)
    if price is None:
        if model not in _warned_unpriced:
            _warned_unpriced.add(model)
            logger.warning("no price for model %r: its cost is recorded as 0", model)
        return 0.0
    prompt_total = input_tokens + cache_read_tokens + cache_write_tokens
    p_in, p_out = price.input, price.output
    p_read, p_write, p_write_1h = price.cache_read, price.cache_write, price.cache_write_1h
    if price.long_context_threshold is not None and prompt_total > price.long_context_threshold:
        p_in = price.long_input if price.long_input is not None else p_in
        p_out = price.long_output if price.long_output is not None else p_out
        p_read = price.long_cache_read if price.long_cache_read is not None else p_read
        p_write = price.long_cache_write if price.long_cache_write is not None else p_write
        if price.long_cache_write_1h is not None:
            p_write_1h = price.long_cache_write_1h
    write_1h = min(max(cache_write_1h_tokens, 0), cache_write_tokens)
    cost = (
        input_tokens * p_in
        + output_tokens * p_out
        + cache_read_tokens * p_read
        + (cache_write_tokens - write_1h) * p_write
        + write_1h * p_write_1h
    )
    return round(cost / 1_000_000, 8)


def supports_effort(model: str) -> bool:
    return model.lower().startswith(_EFFORT_MODEL_PREFIXES)


# =============================================================================
# Shared types
# =============================================================================


class ChatResponse(BaseModel):
    """One assistant turn in Anthropic shape: content blocks are plain dicts."""

    model_config = ConfigDict(frozen=True)

    content: list[dict[str, Any]]
    stop_reason: str | None
    usage: LLMUsage
    model: str

    @property
    def text(self) -> str:
        return "".join(
            str(b.get("text", "")) for b in self.content if b.get("type") == "text"
        ).strip()

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]


class LLMProviderError(RuntimeError):
    """The provider failed after retries (or the request was invalid).

    `str(exc)` is the technical detail; `user_message` is what an end user should read.
    """

    def __init__(
        self, detail: str, *, status_code: int | None = None, timed_out: bool = False
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.timed_out = timed_out

    @property
    def user_message(self) -> str:
        if self.status_code == 429:
            return (
                "The AI model is receiving too many requests right now. "
                "Please wait a minute and ask again."
            )
        if self.status_code is not None and self.status_code >= 500:
            return "The AI model is temporarily unavailable. Please try again in a few minutes."
        if self.timed_out:
            return "The AI model took too long to respond. Please try again in a few minutes."
        return "The AI model returned an error, so this question could not be answered."


@runtime_checkable
class ToolLLMClient(LLMClient, Protocol):
    """`LLMClient` plus the tool-use turn the agent loop needs."""

    @property
    def provider(self) -> LLMProvider: ...

    def model_for(self, role: ModelRole, model: str | None = None) -> str: ...

    def chat(
        self,
        *,
        role: ModelRole,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] = (),
        max_tokens: int = 4096,
        model: str | None = None,
        tracer: Tracer | None = None,
        name: str | None = None,
    ) -> ChatResponse: ...


@dataclass(frozen=True)
class RawTurn:
    """What a backend returns before accounting: Anthropic-shaped blocks + raw token counts."""

    content: list[dict[str, Any]]
    stop_reason: str | None
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0  # all cache writes (5-minute + 1-hour)
    cache_write_1h_tokens: int = 0  # the 1-hour part of cache_write_tokens


def _summarise_for_trace(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    last = messages[-1] if messages else {}
    content = last.get("content")
    if isinstance(content, list):
        preview: Any = [
            {k: (str(v)[:1500] if k in ("text", "content") else v) for k, v in b.items()}
            for b in content
            if isinstance(b, dict)
        ]
    else:
        preview = str(content)[:1500]
    return {"n_messages": len(messages), "last_message": preview}


class BaseLLMClient:
    """Model routing, tracing and accounting shared by every backend."""

    provider_kind: ClassVar[LLMProvider]

    def __init__(self, settings: Settings, *, tracer: Tracer | None = None) -> None:
        self.settings = settings
        self._default_tracer: Tracer = tracer or NoOpTracer()

    @property
    def provider(self) -> LLMProvider:
        return self.provider_kind

    def model_for(self, role: ModelRole, model: str | None = None) -> str:
        if model:
            return model
        return {
            ModelRole.DEFAULT: self.settings.llm_model_default,
            ModelRole.FAST: self.settings.llm_model_fast,
            ModelRole.JUDGE: self.settings.llm_model_judge,
        }[role]

    def _call(
        self,
        create: Callable[..., Any],
        kwargs: dict[str, Any],
        *,
        is_retryable: Callable[[BaseException], bool],
        wait: wait_base,
    ) -> Any:
        """One SDK request with retries, inside the current `time_limit` when there is one."""

        def attempt() -> Any:
            left = time_left_s()
            if left is None:
                return create(**kwargs)
            if left <= 0:
                raise LLMProviderError("no time left for this question", timed_out=True)
            return create(**kwargs, timeout=min(self.settings.llm_timeout_s, left))

        try:
            return _retrying(self.settings.llm_max_retries, is_retryable, wait)(attempt)
        except LLMProviderError:
            raise
        except Exception as exc:
            raise _provider_error(exc) from exc

    # -- backend hook --------------------------------------------------------
    def _turn(
        self,
        *,
        role: ModelRole,
        model: str,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int,
    ) -> RawTurn:
        raise NotImplementedError

    def _cost(self, turn: RawTurn) -> float:
        return estimate_cost_usd(
            turn.model,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            cache_read_tokens=turn.cache_read_tokens,
            cache_write_tokens=turn.cache_write_tokens,
            cache_write_1h_tokens=turn.cache_write_1h_tokens,
        )

    # -- public API ------------------------------------------------------------
    def chat(
        self,
        *,
        role: ModelRole,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] = (),
        max_tokens: int = 4096,
        model: str | None = None,
        tracer: Tracer | None = None,
        name: str | None = None,
    ) -> ChatResponse:
        model_id = self.model_for(role, model)
        tr = tracer or self._default_tracer
        with tr.span(
            name or f"llm.{role.value}",
            kind=SpanKind.LLM,
            input=_summarise_for_trace(messages),
            metadata={
                "provider": self.provider.value,
                "model": model_id,
                "role": role.value,
                "tools": [str(t.get("name")) for t in tools],
                "max_tokens": max_tokens,
            },
        ) as span:
            start = time.perf_counter()
            try:
                turn = self._turn(
                    role=role,
                    model=model_id,
                    system=system,
                    messages=messages,
                    tools=tools,
                    max_tokens=max_tokens,
                )
            except Exception as exc:
                span.update(error=f"{type(exc).__name__}: {str(exc)[:300]}")
                if isinstance(exc, LLMProviderError):
                    raise
                raise LLMProviderError(f"{type(exc).__name__}: {str(exc)[:300]}") from exc
            usage = LLMUsage(
                provider=self.provider,
                model=turn.model,
                input_tokens=turn.input_tokens,
                output_tokens=turn.output_tokens,
                cache_read_tokens=turn.cache_read_tokens,
                cache_write_tokens=turn.cache_write_tokens,
                cost_usd=self._cost(turn),
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            response = ChatResponse(
                content=turn.content, stop_reason=turn.stop_reason, usage=usage, model=turn.model
            )
            span.update(
                output={
                    "stop_reason": response.stop_reason,
                    "text": response.text[:2000],
                    "tool_calls": [
                        {"name": b.get("name"), "input": b.get("input")} for b in response.tool_uses
                    ],
                },
                usage=usage,
            )
            return response

    def complete(
        self,
        *,
        role: ModelRole,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> LLMResponse:
        """Plain completion (no tools). `temperature` is ignored where the model rejects it."""
        response = self.chat(
            role=role, system=system, messages=messages, max_tokens=max_tokens, model=model
        )
        return LLMResponse(
            text=response.text, usage=response.usage, stop_reason=response.stop_reason
        )


_deadline: ContextVar[float | None] = ContextVar("llm_deadline", default=None)
# A retry with less time than this left cannot realistically finish.
MIN_CALL_S: Final = 5.0


@contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Bound every model call made in this thread, retries and waits included."""
    token = _deadline.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def time_left_s() -> float | None:
    """Seconds left in the current `time_limit`, or None when there is none."""
    deadline = _deadline.get()
    return None if deadline is None else deadline - time.monotonic()


# Longest pause a provider may ask for before we give up instead of keeping the user waiting.
MAX_PROVIDER_WAIT_S: Final = 60.0
_RETRY_DELAY_IN_BODY: Final = re.compile(r"""retryDelay['"]?\s*:\s*['"](\d+(?:\.\d+)?)s""")


def provider_wait_s(exc: BaseException | None) -> float | None:
    """How long the provider asked us to wait, or None when it did not say.

    Reads the `Retry-After` header in seconds (Anthropic, OpenAI-style APIs; an HTTP date is
    ignored), else Gemini's `retryDelay: "31s"` in the error body.
    """
    headers = getattr(getattr(exc, "response", None), "headers", None)
    raw = headers.get("retry-after") if headers is not None else None
    if raw is not None:
        try:
            seconds = float(raw)
        except ValueError:
            seconds = -1.0
        if 0 <= seconds < float("inf"):
            return seconds
    found = _RETRY_DELAY_IN_BODY.search(str(getattr(exc, "body", None) or ""))
    return float(found.group(1)) if found else None


def _retrying(
    max_retries: int, is_retryable: Callable[[BaseException], bool], wait: wait_base
) -> Retrying:
    def failure(state: RetryCallState) -> BaseException | None:
        return state.outcome.exception() if state.outcome is not None else None

    def wait_at_least_what_was_asked(state: RetryCallState) -> float:
        return max(wait(state), provider_wait_s(failure(state)) or 0.0)

    out_of_attempts = stop_after_attempt(max_retries + 1)

    def give_up(state: RetryCallState) -> bool:
        asked = provider_wait_s(failure(state)) or 0.0
        left = time_left_s()
        too_late = left is not None and state.upcoming_sleep + MIN_CALL_S > left
        return out_of_attempts(state) or asked > MAX_PROVIDER_WAIT_S or too_late

    return Retrying(
        stop=give_up,
        wait=wait_at_least_what_was_asked,
        retry=retry_if_exception(is_retryable),
        reraise=True,
    )


_RETRY_STATUS: Final = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


# =============================================================================
# Anthropic
# =============================================================================


def anthropic_is_retryable(exc: BaseException) -> bool:
    import anthropic

    if isinstance(exc, anthropic.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code in _RETRY_STATUS
    return False


class AnthropicLLMClient(BaseLLMClient):
    provider_kind = LLMProvider.ANTHROPIC
    retry_wait: ClassVar[wait_base] = wait_exponential_jitter(initial=1, max=20)

    def __init__(
        self, settings: Settings, *, tracer: Tracer | None = None, client: Any = None
    ) -> None:
        super().__init__(settings, tracer=tracer)
        if client is None:
            import anthropic

            key = settings.anthropic_api_key
            client = anthropic.Anthropic(
                api_key=key.get_secret_value() if key is not None else None,
                timeout=settings.llm_timeout_s,
                max_retries=0,  # tenacity owns retries
            )
        self._client = client

    def _turn(
        self,
        *,
        role: ModelRole,
        model: str,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int,
    ) -> RawTurn:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [dict(m) for m in messages],
        }
        if tools:
            kwargs["tools"] = [dict(t) for t in tools]
            kwargs["cache_control"] = {"type": "ephemeral"}  # tools + system are stable
        if supports_effort(model):
            kwargs["output_config"] = {"effort": ROLE_EFFORT[role]}
        response = self._call(
            self._client.messages.create,
            kwargs,
            is_retryable=anthropic_is_retryable,
            wait=self.retry_wait,
        )
        usage = response.usage
        return RawTurn(
            content=[_block_to_dict(b) for b in response.content],
            stop_reason=response.stop_reason,
            model=str(getattr(response, "model", None) or model),
            input_tokens=int(usage.input_tokens or 0),
            output_tokens=int(usage.output_tokens or 0),
            cache_read_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
            cache_write_1h_tokens=_cache_write_1h(usage),
        )


def _cache_write_1h(usage: Any) -> int:
    """1-hour cache writes from `usage.cache_creation.ephemeral_1h_input_tokens` (0 if absent)."""
    creation = getattr(usage, "cache_creation", None)
    if creation is None:
        return 0
    value = (
        creation.get("ephemeral_1h_input_tokens")
        if isinstance(creation, dict)
        else getattr(creation, "ephemeral_1h_input_tokens", 0)
    )
    return int(value or 0)


def _block_to_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    to_dict = getattr(block, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    return dict(block.model_dump(exclude_none=True))  # pragma: no cover - older SDKs


def _provider_error(exc: BaseException) -> LLMProviderError:
    status = getattr(exc, "status_code", None)
    return LLMProviderError(
        _describe_error(exc),
        status_code=status if isinstance(status, int) else None,
        timed_out=type(exc).__name__ == "APITimeoutError",  # same name in both SDKs
    )


def _describe_error(exc: BaseException) -> str:
    status = getattr(exc, "status_code", None)
    label = f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "")
    message = getattr(exc, "message", None) or str(exc)
    return f"{label}: {str(message)[:300]}"


# =============================================================================
# OpenAI-compatible (Chat Completions) translation
# =============================================================================

_FINISH_TO_STOP: Final = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


# Key on a tool_use block holding the Chat Completions tool call's non-standard fields, echoed back
# to the same provider on the next turn. Only the openai_compat backend sets or reads it.
OPENAI_EXTRA_KEY: Final = "_openai_extra"


def _extras_of(block: Mapping[str, Any]) -> dict[str, Any]:
    extra = block.get(OPENAI_EXTRA_KEY)
    return dict(extra) if isinstance(extra, dict) else {}


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(b.get("text", "")) if isinstance(b, dict) and b.get("type") == "text" else ""
            for b in content
        )
    return "" if content is None else str(content)


def to_openai_messages(system: str, messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Anthropic-shaped history -> Chat Completions messages (thinking blocks are dropped)."""
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "assistant":
            blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
            text = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
            calls = [
                {
                    **_extras_of(b),
                    "id": str(b["id"]),
                    "type": "function",
                    "function": {
                        "name": str(b["name"]),
                        "arguments": json.dumps(b.get("input") or {}, default=str),
                    },
                }
                for b in blocks
                if b.get("type") == "tool_use"
            ]
            entry: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        if isinstance(content, list):
            texts: list[str] = []
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_result":
                    body = _text_of(b.get("content"))
                    if b.get("is_error"):
                        body = f"ERROR: {body}"
                    out.append(
                        {"role": "tool", "tool_call_id": str(b.get("tool_use_id")), "content": body}
                    )
                elif b.get("type") == "text":
                    texts.append(str(b.get("text", "")))
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
        else:
            out.append({"role": "user", "content": _text_of(content)})
    return out


def to_openai_tools(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": str(t["name"]),
                "description": str(t.get("description", "")),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        }
        for t in tools
    ]


def from_openai_message(message: Any) -> list[dict[str, Any]]:
    """Chat Completions assistant message -> Anthropic content blocks."""
    blocks: list[dict[str, Any]] = []
    text = getattr(message, "content", None)
    if text:
        blocks.append({"type": "text", "text": str(text)})
    for i, call in enumerate(getattr(message, "tool_calls", None) or []):
        fn = getattr(call, "function", None)
        raw_args = getattr(fn, "arguments", None) or "{}"
        try:
            args = json.loads(raw_args)
            if not isinstance(args, dict):
                args = {"value": args}
        except (TypeError, json.JSONDecodeError):
            args = {"_invalid_json": str(raw_args)[:2000]}
        block: dict[str, Any] = {
            "type": "tool_use",
            "id": str(getattr(call, "id", None) or f"call_{i}"),
            "name": str(getattr(fn, "name", "")),
            "input": args,
        }
        extra = getattr(call, "model_extra", None)
        if isinstance(extra, dict) and extra:
            # Provider fields the model needs back verbatim (Gemini 3: extra_content.google.
            # thought_signature, without which the next request is rejected with HTTP 400).
            block[OPENAI_EXTRA_KEY] = dict(extra)
        blocks.append(block)
    return blocks


def openai_is_retryable(exc: BaseException) -> bool:
    import openai

    if isinstance(exc, openai.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in _RETRY_STATUS
    return False


class OpenAICompatLLMClient(BaseLLMClient):
    provider_kind = LLMProvider.OPENAI_COMPAT
    retry_wait: ClassVar[wait_base] = wait_exponential_jitter(initial=1, max=20)

    def __init__(
        self, settings: Settings, *, tracer: Tracer | None = None, client: Any = None
    ) -> None:
        super().__init__(settings, tracer=tracer)
        if client is None:
            import openai

            key = settings.openai_compat_api_key
            client = openai.OpenAI(
                base_url=settings.openai_compat_base_url,
                api_key=key.get_secret_value() if key is not None else "not-needed",
                timeout=settings.llm_timeout_s,
                max_retries=0,
            )
        self._client = client

    def _turn(
        self,
        *,
        role: ModelRole,
        model: str,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int,
    ) -> RawTurn:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": to_openai_messages(system, messages),
            "temperature": 0.0,
        }
        if tools:
            kwargs["tools"] = to_openai_tools(tools)
            kwargs["tool_choice"] = "auto"
        response = self._call(
            self._client.chat.completions.create,
            kwargs,
            is_retryable=openai_is_retryable,
            wait=self.retry_wait,
        )
        if not getattr(response, "choices", None):
            raise LLMProviderError("openai_compat: response has no choices")
        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        return RawTurn(
            content=from_openai_message(choice.message),
            stop_reason=_FINISH_TO_STOP.get(str(choice.finish_reason), str(choice.finish_reason)),
            model=str(getattr(response, "model", None) or model),
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )


# =============================================================================
# Factory
# =============================================================================


def build_llm_client(
    settings: Settings, provider: LLMProvider | None = None, *, tracer: Tracer | None = None
) -> ToolLLMClient:
    """A fresh client for `provider` (default `settings.llm_provider`)."""
    kind = provider or settings.llm_provider
    if kind is LLMProvider.ANTHROPIC:
        return AnthropicLLMClient(settings, tracer=tracer)
    if kind is LLMProvider.OPENAI_COMPAT:
        return OpenAICompatLLMClient(settings, tracer=tracer)
    from trusted_analyst.agent.llm_fake import FakeLLMClient

    return FakeLLMClient(settings, tracer=tracer)


def create_llm_client(settings: Settings) -> ToolLLMClient:
    """Pinned entry point (`contracts.LLM_CLIENT_FACTORY`): the client for settings.llm_provider.

    The returned client is thread-safe; callers keep it for as long as they need it.
    """
    return build_llm_client(settings)


__all__ = [
    "PRICES_PER_MTOK",
    "AnthropicLLMClient",
    "BaseLLMClient",
    "ChatResponse",
    "LLMProviderError",
    "ModelPrice",
    "OpenAICompatLLMClient",
    "RawTurn",
    "ToolLLMClient",
    "build_llm_client",
    "create_llm_client",
    "estimate_cost_usd",
    "from_openai_message",
    "price_for",
    "supports_effort",
    "time_left_s",
    "time_limit",
    "to_openai_messages",
    "to_openai_tools",
]
