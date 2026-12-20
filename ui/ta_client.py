"""Thin HTTP client for the TrustedAnalyst API."""

from __future__ import annotations

import os
from typing import Any

import httpx

from trusted_analyst.contracts import AgentAnswer

DEFAULT_API_URL = "http://localhost:8000"
TIMEOUT_S = 90.0


class ApiError(Exception):
    """Raised with a user-presentable message."""


def api_url() -> str:
    return os.environ.get("API_URL", DEFAULT_API_URL).rstrip("/")


def ask(
    question: str,
    config: dict[str, Any] | None = None,
    *,
    base_url: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = TIMEOUT_S,
) -> AgentAnswer:
    base = (base_url or api_url()).rstrip("/")
    payload: dict[str, Any] = {"question": question}
    if config:
        payload["config"] = config
    owns = client is None
    http = client or httpx.Client(timeout=timeout)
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
    if resp.status_code >= 400:
        raise ApiError(f"The API returned an error (HTTP {resp.status_code}).")
    return AgentAnswer.model_validate(resp.json())
