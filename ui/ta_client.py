"""Thin HTTP client for the TrustedAnalyst API."""

from __future__ import annotations

import os
from typing import Any

import httpx

from trusted_analyst.contracts import AgentAnswer

DEFAULT_API_URL = "http://localhost:8000"
API_TIMEOUT_MARGIN_S = 10.0
DEFAULT_API_TIMEOUT_S = 120.0  # keep in step with the API's API_REQUEST_TIMEOUT_S default


def request_timeout() -> float:
    """UI read timeout: always longer than the API's own request timeout."""
    try:
        api_timeout = float(os.environ.get("API_REQUEST_TIMEOUT_S", DEFAULT_API_TIMEOUT_S))
    except ValueError:
        api_timeout = DEFAULT_API_TIMEOUT_S
    return api_timeout + API_TIMEOUT_MARGIN_S


class ApiError(Exception):
    """Raised with a user-presentable message."""


def api_url() -> str:
    return os.environ.get("API_URL", DEFAULT_API_URL).rstrip("/")


def fetch_health(
    *, base_url: str | None = None, client: httpx.Client | None = None
) -> dict[str, Any] | None:
    """`GET /health` as a dict, or None when the API is unreachable."""
    base = (base_url or api_url()).rstrip("/")
    try:
        resp = client.get(f"{base}/health") if client else httpx.get(f"{base}/health", timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def ask(
    question: str,
    config: dict[str, Any] | None = None,
    history: list[dict[str, str]] | None = None,
    *,
    base_url: str | None = None,
    client: httpx.Client | None = None,
    timeout: float | None = None,
) -> AgentAnswer:
    base = (base_url or api_url()).rstrip("/")
    payload: dict[str, Any] = {"question": question}
    if config:
        payload["config"] = config
    if history:
        payload["history"] = history
    owns = client is None
    http = client or httpx.Client(timeout=timeout or request_timeout())
    try:
        resp = http.post(f"{base}/ask", json=payload)
    except httpx.ConnectError as exc:
        raise ApiError(
            f"Cannot reach the API at {base}. Start it with `make api` and try again."
        ) from exc
    except httpx.TimeoutException as exc:
        raise ApiError("The API took too long to answer. Please try again.") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"Network error talking to the API ({type(exc).__name__}).") from exc
    finally:
        if owns:
            http.close()
    if resp.status_code == 429:
        wait = resp.headers.get("Retry-After", "a few")
        raise ApiError(f"Too many questions in a short time. Try again in {wait} seconds.")
    if resp.status_code == 422:
        raise ApiError("The question was rejected as invalid (1 to 2000 characters).")
    if resp.status_code == 503:
        raise ApiError("The service is busy right now. Please try again in a moment.")
    if resp.status_code == 504:
        raise ApiError("This question took too long to answer. Please try again.")
    if resp.status_code >= 400:
        raise ApiError(f"The API returned an error (HTTP {resp.status_code}).")
    return AgentAnswer.model_validate(resp.json())
