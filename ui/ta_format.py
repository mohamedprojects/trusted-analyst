"""Pure formatting helpers for the Streamlit UI (no streamlit import: unit-testable)."""

from __future__ import annotations

import html
import os
from typing import Any

from trusted_analyst.contracts import AgentAnswer, AnswerStatus, ConfidenceLevel

DEFAULT_LANGFUSE_HOST = "http://localhost:3000"
LANGFUSE_PROJECT_ID = "trusted-analyst"  # LANGFUSE_INIT_PROJECT_ID in docker-compose.yml
VEGA_LITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"

# (foreground, background)
_CONFIDENCE_COLORS: dict[ConfidenceLevel, tuple[str, str]] = {
    ConfidenceLevel.HIGH: ("#0f5132", "#d1e7dd"),
    ConfidenceLevel.MEDIUM: ("#664d03", "#fff3cd"),
    ConfidenceLevel.LOW: ("#842029", "#f8d7da"),
}
_STATUS_BADGES: dict[AnswerStatus, tuple[str, str, str]] = {
    AnswerStatus.ANSWERED: ("Answered", "#0f5132", "#d1e7dd"),
    AnswerStatus.REFUSED: ("Refused", "#842029", "#f8d7da"),
    AnswerStatus.UNANSWERABLE: ("Can't answer from this data", "#664d03", "#fff3cd"),
    AnswerStatus.ERROR: ("Error", "#ffffff", "#b02a37"),
}


def badge_html(label: str, fg: str, bg: str, title: str | None = None) -> str:
    tip = f' title="{html.escape(title, quote=True)}"' if title else ""
    return (
        f'<span{tip} style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f"font-size:0.8rem;font-weight:600;color:{fg};background:{bg};"
        f'border:1px solid {fg}33;">{html.escape(label)}</span>'
    )


def confidence_badge(answer: AgentAnswer) -> str:
    fg, bg = _CONFIDENCE_COLORS[answer.confidence.level]
    label = f"{answer.confidence.level.value.title()} confidence"
    return badge_html(label, fg, bg, title=answer.confidence.reason)


def status_badge(status: AnswerStatus) -> str:
    label, fg, bg = _STATUS_BADGES[status]
    return badge_html(label, fg, bg)


def format_cost(cost_usd: float) -> str:
    if cost_usd <= 0:
        return "$0.00"
    if cost_usd < 0.1:
        return f"${cost_usd:.4f}"
    return f"${cost_usd:.2f}"


def format_latency(latency_ms: float) -> str:
    return f"{latency_ms:.0f} ms" if latency_ms < 1000 else f"{latency_ms / 1000:.1f} s"


def langfuse_host() -> str:
    return os.environ.get("LANGFUSE_HOST", DEFAULT_LANGFUSE_HOST).rstrip("/")


def trace_url(trace_id: str | None, host: str | None = None) -> str | None:
    """Langfuse trace link, or None when the answer has no trace."""
    if not trace_id:
        return None
    base = (host or langfuse_host()).rstrip("/")
    return f"{base}/project/{LANGFUSE_PROJECT_ID}/traces/{trace_id}"


def build_vega_spec(answer: AgentAnswer) -> dict[str, Any] | None:
    """Vega-Lite spec with the answer's rows injected as inline data; None if not chartable."""
    if not answer.chart_spec or not answer.rows:
        return None
    spec = {k: v for k, v in answer.chart_spec.items() if k not in {"data", "datasets"}}
    spec.setdefault("$schema", VEGA_LITE_SCHEMA)
    spec["data"] = {"values": [dict(r) for r in answer.rows]}
    spec["width"] = "container"
    spec.setdefault("height", 320)
    spec["config"] = {
        "font": "sans-serif",
        "axis": {"labelFontSize": 12, "titleFontSize": 12, "grid": True, "gridColor": "#e9ecef"},
        "view": {"stroke": "transparent"},
        **spec.get("config", {}),
    }
    return spec


def request_overrides(model: str, prompt_version: str) -> dict[str, Any]:
    """Optional AgentRunConfig overrides from the sidebar (blank means 'use server default')."""
    cfg: dict[str, Any] = {}
    if model.strip():
        cfg["model"] = model.strip()
    if prompt_version.strip():
        cfg["prompt_version"] = prompt_version.strip()
    return cfg
