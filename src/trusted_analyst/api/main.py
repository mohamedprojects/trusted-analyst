"""FastAPI app: `POST /ask`, `GET /health`, `GET /metrics`.

Run: `uvicorn trusted_analyst.api.main:app`. The agent comes from `api/deps.py::get_agent`.

Policy notes
* Run-config overrides: unless `API_ALLOW_RUN_CONFIG_OVERRIDES=true`, the client-supplied
  `AgentRunConfig` is discarded and rebuilt server-side (provider/model/prompt_version unset,
  guardrails, semantic layer and retries forced on). The request still succeeds with HTTP 200 and
  the response carries `X-Config-Overrides: ignored` when something was dropped.
* Single worker: rate limiter and metrics are per process (see `ratelimit.py`).
* Proxy headers: uvicorn's default `--proxy-headers` trusts X-Forwarded-For from 127.0.0.1 (which
  feeds the rate limiter's client key); run behind a proxy that sets it, or pass
  `--no-proxy-headers`.
* Concurrency: a `threading.BoundedSemaphore` is held INSIDE the worker thread, so a slot frees
  only when `agent.ask` returns, even if the request already timed out (those calls are logged
  and counted as abandoned, with their cost).
* Health: `/health` stays HTTP 200 while the process serves requests; a database outage is reported
  as `status: degraded`, so an orchestrator does not restart an API that is not the problem.
* Tracing: the agent owns its trace; the API passes `answer.trace_id` through untouched.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Annotated, Any

import anyio
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from trusted_analyst.api.deps import get_agent, get_database_check
from trusted_analyst.api.limits import BodySizeLimitMiddleware
from trusted_analyst.api.logging import configure_logging, log_event
from trusted_analyst.api.metrics import CONTENT_TYPE, ApiMetrics
from trusted_analyst.api.ratelimit import RateLimiter, client_key
from trusted_analyst.config import Settings, get_settings
from trusted_analyst.contracts import (
    CONTRACTS_VERSION,
    Agent,
    AgentAnswer,
    AgentRunConfig,
    AskRequest,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

try:
    _pkg_version = version("trusted-analyst")
except PackageNotFoundError:  # pragma: no cover - running from a bare checkout
    _pkg_version = "0.0.0"

REQUEST_ID_HEADER = "X-Request-ID"
MAX_CONCURRENT_ASKS = 8
HEALTH_DB_TIMEOUT_S = 2.5  # below the 3 s the compose healthcheck allows
HEALTH_DB_CACHE_S = 5.0  # /health is public: do not let it open a connection per request
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._\-]{1,64}$")
_KNOWN_METHODS = {"GET", "POST", "HEAD", "OPTIONS"}


def _clean_validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    """Field/message pairs only: never echo the submitted input back or leak internals."""
    return [
        {"field": ".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]), "message": e["msg"]}
        for e in exc.errors()
    ]


def enforce_run_config(
    config: AgentRunConfig, *, allow_overrides: bool
) -> tuple[AgentRunConfig, bool]:
    """Return (config to use, whether client-supplied values were discarded)."""
    if allow_overrides:
        if not config.enable_guardrails:  # guardrails can never be disabled over HTTP
            return config.model_copy(update={"enable_guardrails": True}), True
        return config, False
    safe = AgentRunConfig()  # all defaults: Settings values, guardrails/semantic layer/retries on
    return safe, config != safe


class _Busy(Exception):  # noqa: N818
    """All worker slots are taken."""


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging()
    metrics = ApiMetrics()
    limiter = RateLimiter(cfg.api_rate_limit_requests, cfg.api_rate_limit_window_s)
    worker_slots = threading.BoundedSemaphore(MAX_CONCURRENT_ASKS)

    app = FastAPI(
        title="TrustedAnalyst API",
        version=_pkg_version,
        description="Ask questions about the Olist e-commerce data; get audited answers.",
    )
    app.state.metrics = metrics
    app.state.limiter = limiter

    origins = [o.strip() for o in cfg.api_cors_origins.split(",") if o.strip()]
    if origins:  # CORS is off unless origins are configured
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=cfg.api_max_body_bytes)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = supplied if _VALID_REQUEST_ID.match(supplied) else uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            log_event(
                "unhandled_error",
                logging.ERROR,
                exc_info=exc,
                request_id=request_id,
                error_type=type(exc).__name__,
            )
            response = JSONResponse(
                status_code=500,
                content={"detail": "Internal server error.", "request_id": request_id},
            )
        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        method = request.method if request.method in _KNOWN_METHODS else "other"
        status = response.status_code
        metrics.requests.labels(method, path, str(status)).inc()
        metrics.latency.labels(path).observe(elapsed)
        if status >= 400:
            kind = {422: "validation", 429: "rate_limited", 413: "too_large", 504: "timeout"}.get(
                status, "server" if status >= 500 else "client"
            )
            metrics.errors.labels(path, kind).inc()
        response.headers[REQUEST_ID_HEADER] = request_id
        log_event(
            "request",
            logging.ERROR if status >= 500 else logging.INFO,
            request_id=request_id,
            method=method,
            path=request.url.path,
            status=status,
            duration_ms=round(elapsed * 1000, 1),
            client=client_key(request.client.host if request.client else None),
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Invalid request.",
                "errors": _clean_validation_errors(exc),
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    async def rate_limit(request: Request) -> None:
        allowed, retry_after = limiter.check(
            client_key(request.client.host if request.client else None)
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please slow down.",
                headers={"Retry-After": str(max(int(retry_after) + 1, 1))},
            )

    db_state: dict[str, Any] = {"at": None, "value": ""}
    db_lock = anyio.Lock()

    async def database_state(check: Callable[[], bool]) -> str:
        async with db_lock:  # concurrent health calls share one connection attempt
            if db_state["at"] is None or time.monotonic() - db_state["at"] > HEALTH_DB_CACHE_S:
                reachable = False
                with anyio.move_on_after(HEALTH_DB_TIMEOUT_S):
                    reachable = await anyio.to_thread.run_sync(check, abandon_on_cancel=True)
                db_state.update(at=time.monotonic(), value="ok" if reachable else "unavailable")
            return str(db_state["value"])

    @app.get("/health")
    async def health(
        check: Annotated[Any, Depends(get_database_check)],
    ) -> dict[str, Any]:
        database = "not_used" if check is None else await database_state(check)
        return {
            "status": "degraded" if database == "unavailable" else "ok",
            "database": database,
            "version": _pkg_version,
            "contracts_version": CONTRACTS_VERSION,
            "provider": cfg.llm_provider.value,
            "config_overrides_allowed": cfg.api_allow_run_config_overrides,
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(content=metrics.render(), media_type=CONTENT_TYPE)

    @app.post("/ask", response_model=AgentAnswer, dependencies=[Depends(rate_limit)])
    async def ask(
        body: AskRequest,
        request: Request,
        response: Response,
        agent: Annotated[Agent, Depends(get_agent)],
    ) -> AgentAnswer:
        request_id: str = request.state.request_id
        run_config, dropped = enforce_run_config(
            body.config, allow_overrides=cfg.api_allow_run_config_overrides
        )
        if dropped:
            response.headers["X-Config-Overrides"] = "ignored"
        body = body.model_copy(update={"config": run_config})

        abandoned = threading.Event()

        def work() -> AgentAnswer:
            if not worker_slots.acquire(blocking=False):
                raise _Busy
            try:
                result = agent.ask(body)
            finally:
                worker_slots.release()  # frees only when the agent really returned
            if abandoned.is_set():  # the request already got its 504
                metrics.abandoned.inc()
                metrics.abandoned_cost.inc(max(result.cost_usd, 0.0))
                log_event(
                    "abandoned_ask_finished",
                    logging.WARNING,
                    request_id=request_id,
                    cost_usd=result.cost_usd,
                    status=result.status.value,
                )
            return result

        started = time.perf_counter()
        try:
            with anyio.fail_after(cfg.api_request_timeout_s):
                answer = await anyio.to_thread.run_sync(work, abandon_on_cancel=True)
        except TimeoutError:
            abandoned.set()
            raise HTTPException(status_code=504, detail="The agent took too long.") from None
        except _Busy:
            raise HTTPException(
                status_code=503, detail="Server is busy. Try again shortly."
            ) from None
        answer = answer.model_copy(update={"request_id": request_id})

        metrics.answers.labels(answer.status.value).inc()
        metrics.cost.inc(max(answer.cost_usd, 0.0))
        fields: dict[str, Any] = {
            "request_id": request_id,
            "status": answer.status.value,
            "question_class": answer.question_class.value,
            "confidence": answer.confidence.level.value,
            "question_chars": len(body.question),
            "cost_usd": answer.cost_usd,
            "agent_latency_ms": answer.latency_ms,
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
            "trace_id": answer.trace_id,
        }
        if cfg.api_log_questions:
            fields["question"] = body.question
        log_event("ask", **fields)
        return answer

    return app


app = create_app()
