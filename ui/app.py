"""TrustedAnalyst chat UI (Streamlit). Logic lives in ta_*.py; this file only lays things out.

Run: `streamlit run ui/app.py` (API at $API_URL, default http://localhost:8000).
"""

from __future__ import annotations

import time
from typing import Any

import streamlit as st
import ta_client
import ta_content
import ta_format

from trusted_analyst.contracts import AgentAnswer, AnswerStatus

st.set_page_config(page_title=ta_content.APP_TITLE, layout="wide", initial_sidebar_state="expanded")

_CSS = """
<style>
  .block-container {padding-top: 2rem; max-width: 1100px;}
  h1 {font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0;}
  .ta-tagline {color: #6c757d; margin: 0 0 1.2rem 0; font-size: 1.05rem;}
  .ta-meta {color: #6c757d; font-size: 0.85rem;}
  section[data-testid="stSidebar"] li {margin-bottom: 0.45rem; font-size: 0.92rem;}
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


HEALTH_RETRY_S = 30.0


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending", None)


def _queue_question(question: str) -> None:
    st.session_state["pending"] = question


def _overrides_allowed() -> bool:
    """Ask the API once per session whether run-config overrides are allowed."""
    cached = st.session_state.get("health")
    checked = st.session_state.get("health_checked_at")
    if cached is None and (
        checked is None or time.monotonic() - checked > HEALTH_RETRY_S
    ):  # cache failures ~30 s
        st.session_state["health"] = ta_client.fetch_health()
        st.session_state["health_checked_at"] = time.monotonic()
    health = st.session_state["health"] or {}
    return bool(health.get("config_overrides_allowed", False))


def render_sidebar() -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    with st.sidebar:
        st.header("How it works")
        st.markdown("\n".join(f"{i}. {line}" for i, line in enumerate(ta_content.HOW_IT_WORKS, 1)))
        st.divider()
        if _overrides_allowed():
            with st.expander("Advanced"):
                prompt = st.text_input("Prompt version", placeholder="server default")
            overrides = ta_format.request_overrides(prompt)
        if st.button("Clear conversation", width="stretch"):
            st.session_state["messages"] = []
            st.rerun()
        st.caption(f"API: {ta_client.api_url()}")
    return overrides


def render_examples() -> None:
    st.markdown("**Try an example**")
    cols = st.columns(3)
    for i, question in enumerate(ta_content.EXAMPLE_QUESTIONS):
        cols[i % 3].button(
            question,
            key=f"example_{i}",
            on_click=_queue_question,
            args=(question,),
            width="stretch",
        )


def render_answer(answer: AgentAnswer) -> None:
    badges = ta_format.status_badge(answer.status) + " " + ta_format.confidence_badge(answer)
    st.markdown(badges, unsafe_allow_html=True)
    st.caption(ta_format.safe_text(answer.confidence.reason))
    if answer.status is AnswerStatus.ERROR:
        st.error(ta_format.safe_text(answer.answer))
    else:
        st.markdown(ta_format.safe_text(answer.answer))

    spec = ta_format.build_vega_spec(answer)
    if spec is not None:
        st.vega_lite_chart(spec, width="stretch")
    if answer.rows:
        height = min(35 * (len(answer.rows) + 1) + 3, 300)
        st.dataframe(list(answer.rows), width="stretch", height=height, hide_index=True)
        if answer.rows_truncated:
            st.caption("Showing the first rows only; the result was truncated.")
    if answer.sql:
        with st.expander("SQL", expanded=False):
            st.code(answer.sql, language="sql")
    if answer.assumptions:
        with st.expander(f"Assumptions ({len(answer.assumptions)})"):
            st.markdown("\n".join(f"- {ta_format.safe_text(a)}" for a in answer.assumptions))
    if answer.tool_calls:
        with st.expander(f"Agent steps ({len(answer.tool_calls)})"):
            for call in answer.tool_calls:
                err = f" (error: {call.error})" if call.error else ""
                line = ta_format.safe_text(f"{call.output_summary}{err}")
                st.markdown(f"- `{call.name.value}`: {line}")

    meta = ta_format.meta_line_html(answer)
    st.markdown(f"<div class='ta-meta'>{meta}</div>", unsafe_allow_html=True)


def render_history() -> None:
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(ta_format.safe_text(msg["content"]))
            elif "answer" in msg:
                render_answer(msg["answer"])
            else:
                st.error(ta_format.safe_text(msg["error"]))


def handle_question(question: str, overrides: dict[str, Any]) -> None:
    history = ta_format.conversation_history(st.session_state["messages"])
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(ta_format.safe_text(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Analysing the data..."):
                answer = ta_client.ask(question, overrides, history=history)
        except ta_client.ApiError as exc:
            st.error(ta_format.safe_text(str(exc)))
            st.session_state["messages"].append({"role": "assistant", "error": str(exc)})
            return
        render_answer(answer)
    st.session_state["messages"].append({"role": "assistant", "answer": answer})


def main() -> None:
    _init_state()
    overrides = render_sidebar()
    st.title(ta_content.APP_TITLE)
    st.markdown(f"<p class='ta-tagline'>{ta_content.APP_TAGLINE}</p>", unsafe_allow_html=True)
    if not st.session_state["messages"] and not st.session_state["pending"]:
        render_examples()
    render_history()

    typed = st.chat_input("Ask a question about orders, revenue, delivery, reviews...")
    question = typed or st.session_state["pending"]
    st.session_state["pending"] = None
    if question:
        handle_question(question, overrides)


main()
