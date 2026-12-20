"""Static copy for the UI: example questions and the 'How it works' panel."""

from __future__ import annotations

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Show monthly GMV for the top 5 states in 2017",
    "What are the top 10 product categories by revenue?",
    "What is the on-time delivery rate by state?",
    "What is the average order value?",
    "Which sellers are the best?",
    "What is our profit margin by category?",
)

HOW_IT_WORKS: tuple[str, ...] = (
    "**Classify.** Each question is checked first: in scope, out of scope, or unsafe "
    "(prompt injection, personal data, write attempts).",
    "**Governed metrics first.** The agent prefers metrics defined once in the dbt semantic "
    "layer, so 'revenue' means the same thing every time.",
    "**Guarded SQL.** When no metric fits, it writes read-only SQL on the marts. Every query "
    "passes a guardrail and a read-only database role.",
    "**Self-check.** Errors are repaired automatically; results are sanity-checked for empty "
    "sets, nulls and absurd magnitudes.",
    "**Show the work.** You get the answer, SQL, data, chart, a confidence rating, cost and "
    "latency. Every step is traced in Langfuse, and the agent says 'I don't know' rather "
    "than guess.",
)

APP_TITLE = "TrustedAnalyst"
APP_TAGLINE = "Ask the Olist e-commerce data. Every answer shows its work."
