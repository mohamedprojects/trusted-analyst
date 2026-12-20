"""FastAPI app: `POST /ask`, `GET /health`, `GET /metrics`.

Run: `uvicorn trusted_analyst.api.main:app`. The agent comes from `api/deps.py::get_agent`.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from trusted_analyst.api.deps import get_agent
from trusted_analyst.api.logging import configure_logging, log_event
from trusted_analyst.api.metrics import CONTENT_TYPE, ApiMetrics
from trusted_analyst.api.ratelimit import RateLimiter
from trusted_analyst.api.settings import ApiSettings
from trusted_analyst.config import get_settings
from trusted_analyst.contracts import (
    CONTRACTS_VERSION,
    Agent,
    AgentAnswer,
    AskRequest,
    SpanKind,
)
from trusted_analyst.observability import get_tracer

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

try:
    _pkg_version = version("trusted-analyst")
except PackageNotFoundError:  # pragma: no cover - running from a bare checkout
    _pkg_version = "0.0.0"

REQUEST_ID_HEADER = "X-Request-ID"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._\-]{1,64}$")


def _clean_validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    """Field/message pairs only: never echo the submitted input back or leak internals."""
    return [
        {"field": ".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]), "message": e["msg"]}
        for e in exc.errors()
    ]


def create_app(api_settings: ApiSettings | None = None) -> FastAPI:
    cfg = api_settings or ApiSettings.from_env()
    configure_logging()
    metrics = ApiMetrics()
    limiter = RateLimiter(cfg.rate_limit_requests, cfg.rate_limit_window_s)

    app = FastAPI(
        title="TrustedAnalyst API",
        version=_pkg_version,
        description="Ask questions about the Olist e-commerce data; get audited answers.",
    )
    app.state.metrics = metrics
    app.state.limiter = limiter

    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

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
        status = response.status_code
        metrics.requests.labels(request.method, path, str(status)).inc()
        metrics.latency.labels(path).observe(elapsed)
        if status >= 400:
            kind = {422: "validation", 429: "rate_limited"}.get(
                status, "server" if status >= 500 else "client"
            )
            metrics.errors.labels(path, kind).inc()
        response.headers[REQUEST_ID_HEADER] = request_id
        client = request.client.host if request.client else "unknown"
        log_event(
            "request",
            logging.ERROR if status >= 500 else logging.INFO,
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status=status,
            duration_ms=round(elapsed * 1000, 1),
            client=client,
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

    def rate_limit(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        allowed, retry_after = limiter.check(client)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please slow down.",
                headers={"Retry-After": str(max(int(retry_after) + 1, 1))},
            )

    @app.get("/health")
    def health() -> dict[str, str]:
        settings = get_settings()
        return {
            "status": "ok",
            "version": _pkg_version,
            "contracts_version": CONTRACTS_VERSION,
            "provider": settings.llm_provider.value,
        }

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(content=metrics.render(), media_type=CONTENT_TYPE)

    @app.post("/ask", response_model=AgentAnswer, dependencies=[Depends(rate_limit)])
    def ask(
        body: AskRequest,
        request: Request,
        agent: Annotated[Agent, Depends(get_agent)],
    ) -> AgentAnswer:
        settings = get_settings()
        request_id: str = request.state.request_id
        tracer = get_tracer(settings)
        started = time.perf_counter()
        with tracer.span(
            "api.ask",
            kind=SpanKind.AGENT,
            input={"question_chars": len(body.question)},
            metadata={"request_id": request_id},
        ) as span:
            answer = agent.ask(body)
            update: dict[str, Any] = {"request_id": request_id}
            # Only link traces that really exist: the no-op tracer's ids lead nowhere.
            if answer.trace_id is None and settings.tracing_enabled:
                update["trace_id"] = span.trace_id
            answer = answer.model_copy(update=update)
            span.update(output={"status": answer.status.value, "cost_usd": answer.cost_usd})
        tracer.flush()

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
        if cfg.log_question_text:
            fields["question"] = body.question
        log_event("ask", **fields)
        return answer

    return app


app = create_app()
