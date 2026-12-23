# Architecture

Status legend: **built** means code exists in this repo and is tested; **planned** means it is specified in [`PROJECT_BRIEF.md`](../PROJECT_BRIEF.md) but not written. Every component below is now built; what is missing is an eval run on Claude. Progress is tracked in [`PROGRESS.md`](PROGRESS.md).

## Components

| Component | What it does | Where | Status |
|---|---|---|---|
| Ingestion | Dagster assets load the 9 Olist CSVs into schema `raw` and record provenance (`raw._load_metadata`) | [`ingestion/`](../ingestion/README.md) | built |
| Warehouse | Postgres 16, schemas `raw`, `staging`, `intermediate`, `marts`, host port 5433 | [`docker-compose.yml`](../docker-compose.yml) | built |
| Transformation | dbt: staging views, intermediate tables, 8 mart tables, tests on every mart key | [`dbt/`](../dbt/README.md) | built |
| Semantic layer | MetricFlow semantic models and metrics over the marts | [`dbt/models/semantic/`](../dbt/models/semantic/), [`dbt/METRICS.md`](../dbt/METRICS.md) | built: definitions in dbt, Python client in [`semantic/`](../src/trusted_analyst/semantic/client.py) (catalog from the dbt YAML, SQL compiled by MetricFlow) |
| Agent | Hand-written tool-use loop on `ToolLLMClient.chat`, no framework ([ADR-0002](adr/0002-agent-loop-without-framework.md)). Classifies on the fast model, then a tool loop; ends with `submit_answer` | [`agent/core.py`](../src/trusted_analyst/agent/core.py), [`tools.py`](../src/trusted_analyst/agent/tools.py), [`classify.py`](../src/trusted_analyst/agent/classify.py), [`sanity.py`](../src/trusted_analyst/agent/sanity.py) | built |
| LLM client | One module for model choice, retries, token and cost accounting, three backends ([ADR-0006](adr/0006-multi-backend-llm.md)) | [`agent/llm.py`](../src/trusted_analyst/agent/llm.py), [`llm_fake.py`](../src/trusted_analyst/agent/llm_fake.py) | built |
| Guardrails | AST allowlist guard, guarded runner, read-only executor ([ADR-0004](adr/0004-sql-guardrails-defence-in-depth.md)) | [`guardrails/`](../src/trusted_analyst/guardrails/sql_guard.py) | built |
| API | FastAPI `/ask`, `/health`, `/metrics`; rate limit, body cap, timeout (504), concurrency cap (503) | [`src/trusted_analyst/api/`](../src/trusted_analyst/api/main.py) | built; serves the real agent, or the stub when `API_USE_STUB_AGENT=true` ([`deps.py`](../src/trusted_analyst/api/deps.py)) |
| UI | Streamlit chat with SQL, table, chart, confidence badge, trace link | [`ui/`](../ui/app.py) | built, talks to the API |
| Tracing | `Tracer` protocol, Langfuse implementation, no-op fallback | [`src/trusted_analyst/observability/`](../src/trusted_analyst/observability/langfuse_tracer.py) | built; the agent calls it once per question |
| Eval harness | Golden set, fixtures, scorers, judge, runner, reports, README table, regression gate | [`evals/`](../evals/golden/README.md) | built; no Claude run yet |
| CI | ruff, mypy, pytest with coverage, dbt build, MetricFlow validation, database tests on the sample, fixture freshness, gated eval smoke | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | built |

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
        ui[Streamlit UI] --> api[FastAPI /ask]
        api --> agent[Agent loop]
    end

    agent --> mf
    agent --> runner[Guarded runner: SQL guard]
    mf --> runner
    runner --> exec[Executor as analyst_ro]
    exec --> marts
    agent --> llm[LLM client: fake, openai_compat, anthropic]
    agent -.-> lf[Langfuse]

    subgraph evalsub [Evaluation - built]
        golden[Golden set + fixtures] --> runner[Runner + scorers + judge]
        runner --> reports[reports/ + README table + regression gate]
    end
    runner --> agent
    runner --> marts
```

## Data flow of one question

```mermaid
sequenceDiagram
    participant U as UI
    participant A as FastAPI /ask
    participant G as Agent loop
    participant L as LLM client
    participant S as Semantic layer
    participant R as Guarded runner
    participant D as Executor (analyst_ro)

    U->>A: question
    A->>G: AskRequest
    G->>L: classify (fast model)
    L-->>G: in scope, out of scope, or unsafe
    Note over G: unsafe: refused. out of scope: unanswerable. Neither enters the loop
    loop until submit_answer or a budget is hit
        G->>L: chat with tool definitions (default model)
        L-->>G: tool call
        alt list_metrics, describe_metric, search_schema
            G->>S: catalog lookup, no SQL
        else query_metrics
            G->>S: MetricQuery
            S->>R: compiled SQL
        else run_sql
            G->>R: SQL
        end
        R->>R: AST guard, force LIMIT
        R->>D: guarded SQL
        D-->>G: rows, a DB error, or a guardrail block
        G->>G: sanity_check_result
    end
    G-->>A: AgentAnswer from submit_answer
    A-->>U: answer, SQL, rows, chart_spec, confidence, trace_id
```

The tools are defined in [`agent/tools.py`](../src/trusted_analyst/agent/tools.py): `list_metrics`, `describe_metric`, `search_schema`, `query_metrics`, `run_sql`, `sanity_check_result` and the terminal `submit_answer`. With the semantic layer switched off (Experiment 1), only the raw tools and `submit_answer` are offered. Semantic-layer SQL is not trusted: `MetricFlowSemanticLayer.query()` runs it through the same `GuardedSqlRunner` ([`semantic/client.py`](../src/trusted_analyst/semantic/client.py)). Rows in the answer always come from an executed result referenced by `result_id`, never from model text, and confidence is the model's, capped by sanity-check signals ([`core.py`](../src/trusted_analyst/agent/core.py) docstring).

The response type, `AgentAnswer`, is defined in [`contracts.py`](../src/trusted_analyst/contracts.py): status (`answered`, `refused`, `unanswerable`, `error`), SQL, rows capped at 200, a Vega-Lite chart spec, confidence with a reason, metrics used, assumptions, the list of tool calls, trace id, cost and latency.

### Agent budgets

Settings in [`config.py`](../src/trusted_analyst/config.py) and `.env.example`; counters in [`core.py`](../src/trusted_analyst/agent/core.py).

| Budget | Value | Behaviour |
|---|---|---|
| Tool calls | `AGENT_MAX_TOOL_CALLS` = 12 | Hard cap on tool executions per question |
| Tokens | `AGENT_MAX_TOKENS_PER_QUESTION` = 60,000 | Input, output and cache tokens, classification included |
| Time | `AGENT_TIME_BUDGET_S` = 90 | Wall clock, model retries and waits included; never above 75% of `API_REQUEST_TIMEOUT_S`, so a slow question ends in a readable error, not a 504 |
| DB-error repair retries | `AGENT_SQL_REPAIR_RETRIES` = 2 | The database error text goes back to the model so it can repair the query. `1 + retries` failures allowed; 1 when retries are off (Experiment 3). Unknown-column guard rejections also count here |
| Guardrail blocks | `MAX_GUARDRAIL_BLOCKS` = 2 (1 with retries off) | Separate counter, so a blocked attempt never eats the repair budget. When either counter is exhausted, no more SQL is executed for that question |
| Infrastructure errors | `MAX_GUARD_UNAVAILABLE` = 2 | The guard timed out or the DB pool was busy. Not a block and not a repair: consumes neither budget, and allows one retry |

If the warehouse cannot be reached, the run ends at once with status `error`; `/health` then reports `"database": "unavailable"`.

Follow-up questions: the UI sends the last three exchanges as `AskRequest.history`. The agent uses them only to understand the new question; numbers always come from a new query.

If the semantic layer fails mid-question (`SemanticLayerUnavailable`), the run switches to the raw-SQL tools and the answer says so.

## Data model

Marts (names and keys fixed in `contracts.MARTS`): `fct_orders`, `fct_order_items`, `fct_payments`, `fct_reviews`, `dim_customers`, `dim_sellers`, `dim_products`, `dim_date`. Every mart has `unique` and `not_null` tests on its key. Eight headline metrics: `gmv`, `order_count`, `average_order_value`, `items_per_order`, `on_time_delivery_rate`, `average_review_score`, `freight_ratio`, `repeat_customer_rate`. Definitions, filters and slicing limits are in [`dbt/METRICS.md`](../dbt/METRICS.md); read the "notes that bite" section before writing a golden question.

`intermediate` is materialised as tables because view-on-view chains caused intermittent deadlocks on dbt rebuilds ([`dbt/README.md`](../dbt/README.md)).

## Security boundaries

Each layer assumes the one before it can fail. Status is honest about what exists.

| Layer | Control | Where | Status |
|---|---|---|---|
| 1. Role | `analyst_ro`: `SELECT` on `marts` only, no access to `raw`, `staging`, `intermediate`, no `TEMP`, no `CREATE` on `public` | [`ingestion/sql/create_analyst_ro.sql`](../ingestion/sql/create_analyst_ro.sql) | built |
| 2. Role defaults | `statement_timeout = 10s`, `default_transaction_read_only = on`, `search_path = marts`. These are only defaults: a session can override them with `set_config` | same file | built, known weakness |
| 3. Per-query limits | Every query is a server-side cursor in `set transaction read only` with `set local statement_timeout` re-set to the time left before each statement (one deadline per query); the role defaults cannot be overridden by `set_config`. Extended protocol refuses stacked statements even with the AST guard off | [`guardrails/executor.py`](../src/trusted_analyst/guardrails/executor.py) | built |
| 4. SQL guardrail | sqlglot AST allowlist: one read-only statement, marts tables only, allowlisted functions and cast types, every column resolved, structure caps, PII check, forced `LIMIT` | [`sql_guard.py`](../src/trusted_analyst/guardrails/sql_guard.py) | built |
| 4a. Safe parsing | All sqlglot work on untrusted SQL runs on 128 MB-stack worker threads, with input bounds (20,000 characters, 5,000 tokens) | [`safe_sqlglot.py`](../src/trusted_analyst/guardrails/safe_sqlglot.py) | built |
| 4b. Result bounds | Cells cut server-side, rows capped at the row limit, results over 5 MB refused | `executor.py` | built |
| 4c. Disk spill | `temp_file_limit = 1GB` on the role (superuser-only, so the role cannot change it) | [`create_analyst_ro.sql`](../ingestion/sql/create_analyst_ro.sql) | built |
| 5. PII | `customer_unique_id` and zip/geolocation columns are on the denylist (`contracts.PII_COLUMN_DENYLIST`). Marts expose `customer_key = md5(customer_unique_id)`, so person-level metrics (repeat customers) work without the raw id | `contracts.py`, `dbt/models/marts/` | built; the guard checks identifiers and expands `*` against mart columns |
| 6. Prompt injection | Rows from the database go back to the model with a note that they are untrusted data (`DATA_NOTE` in `core.py`); `fct_reviews.review_comment_message` is free text and a known injection vector. The golden set contains direct and indirect injection items | `evals/golden/adversarial.yml` | defence built, pass rate not measured (needs a real model) |
| 7. Budget | Max tool calls, max tokens, repair and block caps (see [Agent budgets](#agent-budgets)) | `core.py` | built |
| 8. API edge | Rate limit, 16 KiB body cap, request timeout, concurrency cap; clients cannot choose provider, model or turn guardrails off unless `API_ALLOW_RUN_CONFIG_OVERRIDES` is set (and guardrails are always forced on over HTTP, [`api/`](../src/trusted_analyst/api/main.py)) | [`src/trusted_analyst/api/`](../src/trusted_analyst/api/main.py) | built |
| 9. Network | Compose publishes every port on `127.0.0.1` only | [`docker-compose.yml`](../docker-compose.yml), [`deploy.md`](deploy.md) | built |

Layers 1 to 3 are the same with guardrails on or off. Experiment 4 (guardrails on vs off) requires that `analyst_ro` and the read-only transaction stay in force even with guardrails disabled, so the experiment measures the SQL guardrail, not database permissions.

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
