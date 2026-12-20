# Architecture

Status legend: **built** means code exists in this repo and is tested; **planned** means it is specified in [`PROJECT_BRIEF.md`](../PROJECT_BRIEF.md) and [`contracts.py`](../src/trusted_analyst/contracts.py) but not written. Progress is tracked in [`PROGRESS.md`](PROGRESS.md).

## Components

| Component | What it does | Where | Status |
|---|---|---|---|
| Ingestion | Dagster assets load the 9 Olist CSVs into schema `raw` and record provenance (`raw._load_metadata`) | [`ingestion/`](../ingestion/README.md) | built |
| Warehouse | Postgres 16, schemas `raw`, `staging`, `intermediate`, `marts`, host port 5433 | [`docker-compose.yml`](../docker-compose.yml) | built |
| Transformation | dbt: staging views, intermediate tables, 8 mart tables, tests on every mart key | [`dbt/`](../dbt/README.md) | built |
| Semantic layer | MetricFlow semantic models and metrics over the marts | [`dbt/models/semantic/`](../dbt/models/semantic/), [`dbt/METRICS.md`](../dbt/METRICS.md) | built (definitions); the Python client `semantic/` is planned |
| Agent | Tool-use loop on the raw Anthropic SDK; tools `list_metrics`, `describe_metric`, `search_schema`, `query_metrics`, `run_sql`, `sanity_check_result`; up to 2 self-repair retries | `src/trusted_analyst/agent/` (empty) | **planned (M2/M3)** |
| LLM client | One module for model choice, retries, token and cost accounting, three backends | `src/trusted_analyst/agent/llm.py` | **planned**; the interface is `LLMClient` in `contracts.py` |
| Guardrails | `sqlglot` allowlist, PII denylist, forced `LIMIT`, budget guard | `src/trusted_analyst/guardrails/` (empty) | **planned (M3)** |
| API | FastAPI `/ask`, `/health`, `/metrics`; rate limit, body cap, timeout (504), concurrency cap (503) | [`src/trusted_analyst/api/`](../src/trusted_analyst/api/main.py) | built, serving a stub agent |
| UI | Streamlit chat with SQL, table, chart, confidence badge, trace link | [`ui/`](../ui/app.py) | built, talks to the API |
| Tracing | `Tracer` protocol, Langfuse implementation, no-op fallback | [`src/trusted_analyst/observability/`](../src/trusted_analyst/observability/langfuse_tracer.py) | built; the agent does not call it yet |
| Eval harness | Golden set, fixtures, scorers, judge, runner, reports, README table, regression gate | [`evals/`](../evals/golden/README.md) | built; no real-agent run yet |
| CI | ruff, mypy, pytest with coverage, dbt build, MetricFlow validation, fixture freshness, gated eval smoke | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | built |

## System diagram

```mermaid
flowchart TB
    subgraph data [Data platform - built]
        csv[Olist CSVs] --> dagster[Dagster assets]
        dagster --> raw[(raw)]
        raw --> stg[staging views]
        stg --> inter[intermediate tables]
        inter --> marts[(marts: 4 facts, 4 dims)]
        marts --> mf[MetricFlow semantic layer]
    end

    subgraph app [Serving]
        ui[Streamlit UI - built] --> api[FastAPI /ask - built]
        api --> agent[Agent loop - planned]
    end

    agent --> mf
    agent --> guard[Guardrails - planned]
    guard --> exec[Executor as analyst_ro - planned]
    exec --> marts
    agent --> llm[LLM client: fake, openai_compat, anthropic - planned]
    agent -.-> lf[Langfuse - tracer built]

    subgraph evalsub [Evaluation - built]
        golden[Golden set + fixtures] --> runner[Runner + scorers + judge]
        runner --> reports[reports/ + README table + regression gate]
    end
    runner --> agent
    runner --> marts
```

## Data flow of one question

This is the **target** flow. Only the API, UI and tracer boundaries exist today; the agent, guardrails and executor are planned (see the table above).

```mermaid
sequenceDiagram
    participant U as User (Streamlit)
    participant A as FastAPI /ask
    participant G as Agent loop
    participant L as LLM client
    participant S as Semantic layer
    participant R as Guardrails
    participant D as Postgres as analyst_ro

    U->>A: question
    A->>G: AskRequest
    G->>L: classify and plan with tool definitions
    L-->>G: tool call
    alt a metric fits
        G->>S: query_metrics (structured MetricQuery)
        S-->>G: compiled SQL
    else no metric fits
        G->>G: write SQL on marts (run_sql)
    end
    G->>R: SQL
    R-->>G: allowed, or blocked with reason
    G->>D: read-only transaction, timeout, row limit
    D-->>G: rows or error
    Note over G,D: on SQL error, up to 2 repair attempts
    G->>G: sanity_check_result
    G-->>A: AgentAnswer
    A-->>U: answer, SQL, rows, chart_spec, confidence, trace_id
```

The response type, `AgentAnswer`, is defined in [`contracts.py`](../src/trusted_analyst/contracts.py): status (`answered`, `refused`, `unanswerable`, `error`), SQL, rows capped at 200, a Vega-Lite chart spec, confidence with a reason, metrics used, assumptions, the list of tool calls, trace id, cost and latency. The agent budget (12 tool calls, 60,000 tokens, 2 SQL repair retries per question) is configuration in [`config.py`](../src/trusted_analyst/config.py).

## Data model

Marts (names and keys fixed in `contracts.MARTS`): `fct_orders`, `fct_order_items`, `fct_payments`, `fct_reviews`, `dim_customers`, `dim_sellers`, `dim_products`, `dim_date`. Every mart has `unique` and `not_null` tests on its key. Eight headline metrics: `gmv`, `order_count`, `average_order_value`, `items_per_order`, `on_time_delivery_rate`, `average_review_score`, `freight_ratio`, `repeat_customer_rate`. Definitions, filters and slicing limits are in [`dbt/METRICS.md`](../dbt/METRICS.md); read the "notes that bite" section before writing a golden question.

`intermediate` is materialised as tables because view-on-view chains caused intermittent deadlocks on dbt rebuilds ([`dbt/README.md`](../dbt/README.md)).

## Security boundaries

Each layer assumes the one before it can fail. Status is honest about what exists.

| Layer | Control | Where | Status |
|---|---|---|---|
| 1. Role | `analyst_ro`: `SELECT` on `marts` only, no access to `raw`, `staging`, `intermediate`, no `TEMP`, no `CREATE` on `public` | [`ingestion/sql/create_analyst_ro.sql`](../ingestion/sql/create_analyst_ro.sql) | built |
| 2. Role defaults | `statement_timeout = 10s`, `default_transaction_read_only = on`, `search_path = marts`. These are only defaults: a session can override them with `set_config` | same file | built, known weakness |
| 3. Per-query limits | The executor will run `set transaction read only; set local statement_timeout = '10s'` for every query, so the role defaults cannot be overridden | [`PROGRESS.md`](PROGRESS.md) M3 | **planned** |
| 4. SQL guardrail | `sqlglot` parse, single `SELECT`, deny `set_config`, `current_setting`, `pg_sleep*`, `dblink*`, system catalogs and PII columns, force `LIMIT 1000` | `guardrails/` | **planned (M3)** |
| 5. PII | `customer_unique_id` and zip/geolocation columns are on the denylist (`contracts.PII_COLUMN_DENYLIST`). Marts expose `customer_key = md5(customer_unique_id)`, so person-level metrics (repeat customers) work without the raw id | `contracts.py`, `dbt/models/marts/` | denylist and hashing built; enforcement planned |
| 6. Prompt injection | Rows returned from the database are data, never instructions; `fct_reviews.review_comment_message` is free text and is a known injection vector. The golden set contains direct and indirect injection items | `evals/golden/adversarial.yml` | tests built; the defence is planned |
| 7. Budget | Max tool calls, max tokens, per-question cost logged | `config.py` | settings built; enforcement planned |
| 8. API edge | Rate limit, 16 KiB body cap, request timeout, concurrency cap; clients cannot choose provider, model or turn guardrails off unless `API_ALLOW_RUN_CONFIG_OVERRIDES` is set (and guardrails are always forced on over HTTP) | [`src/trusted_analyst/api/`](../src/trusted_analyst/api/main.py) | built |
| 9. Network | Compose publishes every port on `127.0.0.1` only | [`docker-compose.yml`](../docker-compose.yml), [`deploy.md`](deploy.md) | built |

Experiment 4 (guardrails on vs off) requires that `analyst_ro` and the read-only transaction stay in force even with guardrails disabled, so the experiment measures the SQL guardrail, not database permissions.

## Evaluation methodology

Short version here; reasons in [ADR-0003](adr/0003-eval-methodology.md), authoring rules in [`evals/golden/README.md`](../evals/golden/README.md).

```mermaid
flowchart LR
    q[Golden questions] --> run[evals.run]
    fx[Fixtures from real marts] --> run
    fp{Warehouse fingerprint matches?} --> run
    run --> agent[Agent under test]
    agent --> score[Scorers: result match, refusal, SQL safety]
    score --> judge[Faithfulness judge]
    judge --> rep[Report JSON and Markdown]
    rep --> gate{Publish gates}
    gate -->|pass| readme[README results table]
    gate -->|fail| refuse[Refused with reasons]
    rep --> reg{Regression gate in CI}
```

- Suites: `smoke` (20 dev questions), `full` (all dev questions), `holdout` (37, milestone reporting only), `all`.
- Test agents (`oracle`, `refuse-all`, `stub`) prove the scorers work and are always non-publishable.
- Planned experiments (each needs an API key): raw schema vs semantic layer (`--no-semantic-layer`), Haiku vs Sonnet vs Opus, with vs without self-repair, guardrails on vs off.
