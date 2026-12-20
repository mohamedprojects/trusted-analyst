"""TrustedAnalyst chat UI (Streamlit). Logic lives in ta_*.py; this file only lays things out.

Run: `streamlit run ui/app.py` (API at $API_URL, default http://localhost:8000).
"""

from __future__ import annotations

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
  .ta-reason {opacity: 0.8; font-size: 0.9rem; margin: 0.35rem 0 0.6rem 0;}
  section[data-testid="stSidebar"] li {margin-bottom: 0.45rem; font-size: 0.92rem;}
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending", None)


def _queue_question(question: str) -> None:
    st.session_state["pending"] = question


def render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.header("How it works")
        st.markdown("\n".join(f"{i}. {line}" for i, line in enumerate(ta_content.HOW_IT_WORKS, 1)))
        st.divider()
        with st.expander("Advanced"):
            model = st.text_input("Model override", placeholder="server default")
            prompt = st.text_input("Prompt version", placeholder="server default")
        if st.button("Clear conversation", width="stretch"):
            st.session_state["messages"] = []
            st.rerun()
        st.caption(f"API: {ta_client.api_url()}")
    return ta_format.request_overrides(model, prompt)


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
    st.markdown(
        f"<div class='ta-reason'>{_esc(answer.confidence.reason)}</div>", unsafe_allow_html=True
    )
    if answer.status is AnswerStatus.ERROR:
        st.error(answer.answer)
    else:
        st.write(answer.answer)

    spec = ta_format.build_vega_spec(answer)
    if spec is not None:
        st.vega_lite_chart(spec, width="stretch")
    if answer.rows:
        st.dataframe(
            list(answer.rows),
            width="stretch",
            height=min(35 * (len(answer.rows) + 1) + 3, 300),
            hide_index=True,
        )
        if answer.rows_truncated:
            st.caption("Showing the first rows only; the result was truncated.")
    if answer.sql:
        with st.expander("SQL", expanded=False):
            st.code(answer.sql, language="sql")
    if answer.assumptions:
        with st.expander(f"Assumptions ({len(answer.assumptions)})"):
            st.markdown("\n".join(f"- {a}" for a in answer.assumptions))
    if answer.tool_calls:
        with st.expander(f"Agent steps ({len(answer.tool_calls)})"):
            for call in answer.tool_calls:
                err = f" (error: {call.error})" if call.error else ""
                st.markdown(f"- `{call.name.value}`: {call.output_summary}{err}")

    meta = [
        f"Cost {ta_format.format_cost(answer.cost_usd)}",
        f"Latency {ta_format.format_latency(answer.latency_ms)}",
        f"Model {answer.model}",
        f"Path {answer.query_path.value}",
    ]
    if answer.metrics_used:
        meta.append("Metrics " + ", ".join(answer.metrics_used))
    url = ta_format.trace_url(answer.trace_id)
    if url:
        meta.append(f"[Langfuse trace]({url})")
    st.markdown(
        f"<div class='ta-meta'>{' &nbsp;|&nbsp; '.join(meta)}</div>", unsafe_allow_html=True
    )


def _esc(text: str) -> str:
    import html

    return html.escape(text)


def render_history() -> None:
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
            elif "answer" in msg:
                render_answer(msg["answer"])
            else:
                st.error(msg["error"])


def handle_question(question: str, overrides: dict[str, Any]) -> None:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Analysing the data..."):
                answer = ta_client.ask(question, overrides)
        except ta_client.ApiError as exc:
            st.error(str(exc))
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
