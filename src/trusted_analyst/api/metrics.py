"""Prometheus metrics. One registry per app instance so tests stay isolated."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

CONTENT_TYPE = CONTENT_TYPE_LATEST


class ApiMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "ta_http_requests",
            "HTTP requests handled.",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.errors = Counter(
            "ta_http_errors",
            "HTTP requests that ended in a 4xx/5xx response, by kind.",
            ["path", "kind"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "ta_http_request_latency_seconds",
            "HTTP request latency.",
            ["path"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60),
            registry=self.registry,
        )
        self.answers = Counter(
            "ta_answers",
            "Answers returned by /ask, by status.",
            ["status"],
            registry=self.registry,
        )
        self.cost = Counter(
            "ta_llm_cost_usd",
            "Cumulative LLM cost in USD reported by answers.",
            registry=self.registry,
        )

        self.abandoned = Counter(
            "ta_abandoned_asks",
            "Agent calls that finished after their HTTP request had timed out.",
            registry=self.registry,
        )
        self.abandoned_cost = Counter(
            "ta_abandoned_cost_usd",
            "LLM cost in USD of abandoned agent calls.",
            registry=self.registry,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)
