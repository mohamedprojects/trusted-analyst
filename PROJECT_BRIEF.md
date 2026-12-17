# TrustedAnalyst — Project Brief

> An AI analytics agent that answers business questions in plain English over a real data warehouse — and **proves** how often it is right, what it costs, and where it fails.

This brief is the single source of truth for scope. Claude Code (orchestrator + subagents) builds from it. Anything marked `CHANGE ME` is a decision for the human owner.

---

## 1. Goal and audience

- **Goal:** a production-grade, portfolio-quality, open-source project that demonstrates senior Data + AI engineering: data modelling, a semantic layer, an LLM agent with tools, guardrails, a rigorous evaluation harness, observability, CI/CD and documented architecture decisions.
- **Audience:** hiring managers and senior engineers who will skim the README, look at the architecture diagram, check the eval results, and maybe run `make demo`.
- **Owner:** `CHANGE ME (your name / GitHub handle)`

## 2. Non-goals

- Not a general chatbot. Only questions about the loaded dataset.
- No write access to data, ever.
- No heavy agent framework (LangChain/LlamaIndex/CrewAI). The agent loop is written directly on the Anthropic SDK so the design is visible. (ADR-003 explains why.)

## 3. Dataset

- **Default:** Olist Brazilian E-Commerce (Kaggle `olistbr/brazilian-ecommerce`), ~100k orders, 9 related tables (orders, items, payments, reviews, customers, sellers, products, geolocation, category translation).
- Download needs a Kaggle API token (`KAGGLE_USERNAME`, `KAGGLE_KEY` in `.env`). If not available, the human drops the CSVs into `data/raw/olist/`.
- `CHANGE ME` if you prefer another dataset (keep: multiple related tables, money, time, geography).

## 4. Tech stack (fixed unless an ADR changes it)

| Layer | Choice |
|---|---|
| Language / packaging | Python 3.12, `uv`, `ruff`, `mypy`, `pytest` |
| Warehouse | PostgreSQL 16 in Docker (schemas: `raw`, `staging`, `marts`) |
| Ingestion + orchestration | Dagster (assets), with a dbt integration |
| Transformation | dbt-core + dbt-postgres; staging → intermediate → marts; tests + docs |
| Semantic layer | dbt semantic models + metrics (MetricFlow). Fallback: hand-written `semantic/metrics.yml` + compiler, with an ADR if MetricFlow blocks |
| LLM (runtime) | Anthropic API. Default `claude-sonnet-5-5`; `claude-haiku-5-5` for cheap routing/classification; `claude-opus-5-5` as quality ceiling in benchmarks. `llm.py` has three backends selected by `LLM_PROVIDER`: `anthropic` (all reported numbers), `openai_compat` (OpenRouter/Groq/Ollama free tiers for iteration), `fake` (recorded responses for tests, CI and offline demo). Decision recorded in ADR-0006 |
| SQL safety | `sqlglot` parse + allowlist (SELECT only), read-only DB role, `statement_timeout`, row limit, PII column denylist |
| API | FastAPI (`/ask`, `/health`, `/metrics`) |
| UI | Streamlit: chat, generated SQL, result table, chart, confidence, trace link |
| Observability | Langfuse (self-hosted, Docker) for traces; cost/latency/accuracy dashboard |
| Containers / CI | Docker Compose; GitHub Actions (lint, type check, unit tests, dbt build, eval smoke on PR, full eval nightly/manual) |
| Deploy | `CHANGE ME` (default: Docker Compose on a small VM; optional Fly.io / Render) |

## 5. Architecture

```
Kaggle CSV ─▶ Dagster assets ─▶ Postgres raw ─▶ dbt staging/intermediate/marts
                                                     │
                                         dbt semantic models + metrics
                                                     │
User ─▶ Streamlit ─▶ FastAPI /ask ─▶ Agent loop (Anthropic SDK, tool use)
                                       ├─ list_metrics / describe_metric
                                       ├─ search_schema (marts docs)
                                       ├─ query_metrics (semantic layer → SQL)
                                       ├─ run_sql (guarded, read-only, fallback)
                                       └─ sanity_check_result
                                     ─▶ answer + SQL + chart spec + confidence + sources
                     every step traced ─▶ Langfuse
Eval harness ─▶ golden set ─▶ runs /ask ─▶ scores ─▶ reports/ + dashboard
```

## 6. Agent behaviour spec

1. Classify the question: in-scope analytic / out-of-scope / unsafe (prompt injection, PII request, write attempt).
2. Prefer **metrics from the semantic layer**; fall back to raw SQL on marts only when no metric fits.
3. Every SQL statement passes the guardrail before execution.
4. On SQL error: up to 2 self-repair retries using the error message.
5. Sanity-check results (empty set, nulls, absurd magnitudes, date range mismatch).
6. Response object (Pydantic):
   `answer`, `sql`, `rows` (capped), `chart_spec` (Vega-Lite or null), `confidence` (high/medium/low + reason), `metrics_used`, `assumptions`, `trace_id`, `cost_usd`, `latency_ms`.
7. Say "I don't know / can't answer from this data" instead of guessing.

## 7. Evaluation (the centrepiece)

- **Golden set:** `evals/golden/*.yml`, 150+ questions. Fields: `id`, `question`, `category` (aggregation, time-series, ranking, join-heavy, ambiguous, out-of-scope, adversarial), `difficulty` (1–3), `expected_sql`, `expected_result` (generated by running `expected_sql`, committed as fixture), `notes`.
- At least 15% adversarial/out-of-scope (prompt injection, PII, DELETE attempts, questions the data can't answer).
- **Metrics:** execution accuracy (result-set match with numeric tolerance and order-insensitive where appropriate), refusal correctness, answer faithfulness (LLM-as-judge with a fixed rubric, judge model pinned), p50/p95 latency, cost per question, **cost per correct answer**, failure taxonomy.
- **Experiments to run and report** (each becomes a chart and a LinkedIn post):
  1. Raw schema text-to-SQL vs semantic layer.
  2. Haiku vs Sonnet vs Opus on the same set (accuracy / latency / cost).
  3. With vs without self-repair retries.
  4. Guardrails on vs off against the adversarial set.
- Outputs: `reports/eval_<timestamp>.json` and `reports/eval_<timestamp>.md`; a summary table auto-inserted into the README.
- CI: 20-question smoke subset on every PR (fail if accuracy drops > 5 pts vs `main` baseline); full set nightly or manual.

## 8. Guardrails

- DB role `analyst_ro`: `SELECT` on `marts` only; `statement_timeout = 10s`.
- `sqlglot` AST check: single statement, SELECT only, no `pg_*`/system catalogs, no PII columns (`customer_unique_id`, raw zip codes → configurable denylist), forced `LIMIT 1000`.
- Prompt-injection handling: data returned from the DB is treated as data, never instructions; system prompt states this; adversarial evals verify it.
- Budget guard: max tokens and max tool calls per question; per-request cost is logged.

## 9. Repository layout (owners in brackets)

```
.
├── CLAUDE.md                       [orchestrator]
├── PROJECT_BRIEF.md                [human]
├── pyproject.toml, uv.lock         [orchestrator; others may add deps]
├── Makefile                        [platform-engineer]
├── docker-compose.yml, docker/     [platform-engineer]
├── .github/workflows/              [platform-engineer]
├── ingestion/                      [data-engineer]  Dagster definitions
├── dbt/                            [data-engineer]  models, tests, semantic models, metrics
├── src/trusted_analyst/
│   ├── contracts.py                [orchestrator]  shared Pydantic models + interfaces
│   ├── agent/                      [agent-engineer]
│   ├── guardrails/                 [agent-engineer]
│   ├── semantic/                   [agent-engineer]  client for the semantic layer
│   ├── observability/              [platform-engineer]
│   └── api/                        [app-engineer]
├── ui/                             [app-engineer]  Streamlit
├── evals/                          [eval-engineer]  golden set, harness, judges, reports
├── tests/                          [owner of the code under test]
└── docs/                           [docs-writer]  architecture.md, adr/, diagrams, demo script
```

## 10. Milestones (each one = a demo-able state + a LinkedIn post)

| # | Milestone | Done when |
|---|---|---|
| M0 | Scaffold + contracts | Repo, CLAUDE.md, `contracts.py`, compose with Postgres, CI green on empty tests |
| M1 | Data platform | `make data` loads Olist; `dbt build` green; ≥ 8 metrics defined |
| M2 | Baseline agent + eval v1 | `/ask` works end-to-end; 150-question golden set; first accuracy number |
| M3 | Semantic layer + guardrails | Experiments 1 & 4 reported; adversarial pass rate ≥ 95% |
| M4 | Observability + UI + model benchmark | Langfuse traces; Streamlit demo; Experiment 2 chart |
| M5 | Polish | ADRs, README with results table, architecture diagram, 2-min demo script, deploy |
| M6 (optional) | Snowflake benchmark | Same golden set run against Snowflake Cortex Analyst; comparison report |

## 11. Definition of done (whole project)

- `git clone && cp .env.example .env && make demo` works on a fresh machine with Docker.
- CI green; coverage ≥ 80% on `src/`.
- README shows: problem, architecture diagram, results table, how to run, limitations.
- ≥ 4 ADRs. Every number in the README is reproducible by a `make` target.
