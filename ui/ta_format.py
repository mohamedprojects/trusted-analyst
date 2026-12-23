"""Pure formatting helpers for the Streamlit UI (no streamlit import: unit-testable)."""

from __future__ import annotations

import html
import json
import os
import re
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
    return badge_html(label, fg, bg)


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


_TRACE_ID = re.compile(r"^[0-9a-f]{32}$")
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-!|~>$<])")
_URL_SCHEME = re.compile(r"\b(https?|ftp)://", re.I)


def esc(value: object) -> str:
    """HTML-escape any dynamic value placed inside an `unsafe_allow_html` string."""
    return html.escape(str(value), quote=True)


def safe_text(text: str) -> str:
    """Make untrusted (LLM-derived) text safe for `st.markdown` (no HTML, links, images, LaTeX).

    HTML is escaped, every markdown control character is backslash-escaped (so `![x](url)` and
    `[x](url)` render literally), and bare URLs are broken so they do not auto-link.
    """
    escaped = html.escape(text, quote=False)
    escaped = _MD_SPECIAL.sub(r"\\\1", escaped)
    escaped = _URL_SCHEME.sub(lambda m: f"{m.group(1)}:\u200b//", escaped)
    escaped = re.sub(r"\bwww\.", "www\u200b.", escaped, flags=re.I)  # GFM www. autolinks
    return escaped.replace("@", "@\u200b")  # GFM email autolinks


def trace_url(trace_id: str | None, host: str | None = None) -> str | None:
    """Langfuse trace link, or None when there is no (well-formed) trace id or host."""
    if not trace_id or not _TRACE_ID.match(trace_id):
        return None
    base = (host or langfuse_host()).rstrip("/")
    if not base.startswith(("http://", "https://")):
        return None
    return f"{base}/project/{LANGFUSE_PROJECT_ID}/traces/{trace_id}"


def model_label(answer: AgentAnswer) -> str:
    """The model name, prefixed with the backend unless it is Anthropic, so an answer from the
    offline `fake` backend (or a free `openai_compat` model) is never mistaken for Claude's."""
    provider = answer.usage.provider.value
    if provider == "anthropic" or answer.model.startswith(f"{provider}:"):
        return answer.model
    return f"{provider}: {answer.model}"


def meta_line_html(answer: AgentAnswer, host: str | None = None) -> str:
    """Footer line (cost, latency, model, path, metrics, trace link) as escaped HTML."""
    parts = [
        f"Cost {esc(format_cost(answer.cost_usd))}",
        f"Latency {esc(format_latency(answer.latency_ms))}",
        f"Model {esc(model_label(answer))}",
        f"Path {esc(answer.query_path.value)}",
    ]
    if answer.metrics_used:
        parts.append("Metrics " + esc(", ".join(answer.metrics_used)))
    url = trace_url(answer.trace_id, host)
    if url:
        parts.append(
            f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">Langfuse trace</a>'
        )
    return " &nbsp;|&nbsp; ".join(parts)


_ALLOWED_VEGA_KEYS = frozenset(
    {
        "$schema",
        "mark",
        "encoding",
        "title",
        "transform",
        "width",
        "height",
        "config",
        "description",
    }
)
_DROPPED_VEGA_KEYS = frozenset({"data", "url", "href", "datasets", "usermeta", "from"})


def _scrub(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _scrub(v) for k, v in node.items() if k not in _DROPPED_VEGA_KEYS}
    if isinstance(node, list):
        return [_scrub(v) for v in node]
    return node


def sanitize_vega(chart_spec: dict[str, Any]) -> dict[str, Any] | None:
    """Allowlist an LLM-written spec; None when it is unsafe or not a simple single view.

    Rejects composite views (layer/concat/facet/repeat/spec), image marks and lookup transforms,
    keeps only known top-level keys and drops any data/url/href/datasets/usermeta key anywhere.
    """
    if _COMPOSITE_KEYS & chart_spec.keys():
        return None
    mark = chart_spec.get("mark")
    mark_type = mark.get("type") if isinstance(mark, dict) else mark
    if mark_type is None or mark_type == "image":
        return None
    transforms = chart_spec.get("transform", [])
    if not isinstance(transforms, list) or any(
        isinstance(t, dict) and "lookup" in t for t in transforms
    ):
        return None
    kept = {k: v for k, v in chart_spec.items() if k in _ALLOWED_VEGA_KEYS}
    if not isinstance(kept.get("config", {}), dict):
        del kept["config"]
    scrubbed: dict[str, Any] = _scrub(kept)
    return scrubbed


_COMPOSITE_KEYS = frozenset({"layer", "hconcat", "vconcat", "concat", "facet", "repeat", "spec"})


def build_vega_spec(answer: AgentAnswer) -> dict[str, Any] | None:
    """Vega-Lite spec with the answer's rows injected as inline data; None if not chartable."""
    if not answer.chart_spec or not answer.rows:
        return None
    spec = sanitize_vega(answer.chart_spec)
    if spec is None:
        return None
    spec["$schema"] = VEGA_LITE_SCHEMA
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


MAX_HISTORY_TURNS = 3
MAX_HISTORY_ANSWER_CHARS = 600
MAX_HISTORY_BYTES = 7_000  # with a 2,000-character question this stays under the API's body cap


def conversation_history(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The last few exchanges, oldest first, so the agent can understand a follow-up.

    Refused questions and errors are left out: they add nothing a follow-up can refer to.
    """
    usable = (AnswerStatus.ANSWERED, AnswerStatus.UNANSWERABLE)
    answers = [m["answer"] for m in messages if "answer" in m and m["answer"].status in usable]
    turns = [
        {"question": a.question, "answer": a.answer[:MAX_HISTORY_ANSWER_CHARS]}
        for a in answers[-MAX_HISTORY_TURNS:]
    ]
    while turns and len(json.dumps(turns, ensure_ascii=False).encode()) > MAX_HISTORY_BYTES:
        turns.pop(0)
    return turns


def request_overrides(prompt_version: str) -> dict[str, Any]:
    """Optional AgentRunConfig overrides (only used when the API allows them)."""
    return {"prompt_version": prompt_version.strip()} if prompt_version.strip() else {}
