"""HTTP target: POST {API_URL}/ask with an `AskRequest`, parse the `AgentAnswer`."""

from __future__ import annotations

import os

import httpx

from trusted_analyst.contracts import AgentAnswer, AskRequest

DEFAULT_API_URL = "http://localhost:8000"


def default_api_url() -> str:
    return os.environ.get("API_URL", DEFAULT_API_URL)


class HttpAgent:
    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=(base_url or default_api_url()).rstrip("/"),
            timeout=timeout_s,
            transport=transport,
        )

    def ask(self, request: AskRequest) -> AgentAnswer:
        resp = self._client.post("/ask", json=request.model_dump(mode="json"))
        resp.raise_for_status()
        return AgentAnswer.model_validate(resp.json())

    def close(self) -> None:
        self._client.close()
