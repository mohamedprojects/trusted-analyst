# ADR-0001: Postgres + dbt + MetricFlow instead of a cloud warehouse

- Status: accepted
- Date: 2026-12-17 (stack fixed in [`PROJECT_BRIEF.md`](../../PROJECT_BRIEF.md) section 4; written down 2026-12-20)

## Context

The project must be runnable by a stranger with `git clone` and Docker, cost nothing to run in CI, and still demonstrate real data modelling and a governed semantic layer. The dataset (Olist, about 100k orders, 9 tables) is small. The agent needs two things from the warehouse: a narrow, safely queryable surface, and unambiguous business definitions.

## Decision

- **Warehouse:** PostgreSQL 16 in Docker Compose ([`docker-compose.yml`](../../docker-compose.yml)), schemas `raw`, `staging`, `intermediate`, `marts`. Host port 5433 because 5432 is often taken by a local install ([`PROGRESS.md`](../PROGRESS.md) decisions log).
- **Transformation:** dbt-core + dbt-postgres, staging (views) to intermediate (tables) to marts (tables), a `unique` + `not_null` test on every mart key ([`dbt/`](../../dbt/README.md)).
- **Semantic layer:** dbt semantic models and metrics served by MetricFlow ([`dbt/models/semantic/`](../../dbt/models/semantic/)), validated by `make semantic` (`mf validate-configs`) in CI ([`ci.yml`](../../.github/workflows/ci.yml)). Written definitions in [`dbt/METRICS.md`](../../dbt/METRICS.md).
- **Access:** the agent's only database identity is `analyst_ro`, `SELECT` on `marts` only ([`create_analyst_ro.sql`](../../ingestion/sql/create_analyst_ro.sql)). MetricFlow-generated SQL touches only `marts.*`, so it can run through that same role ([`dbt/METRICS.md`](../../dbt/METRICS.md)).
- **Orchestration and ingestion:** Dagster assets, one process, provenance recorded in `raw._load_metadata` ([`ingestion/README.md`](../../ingestion/README.md)).

## Consequences

- Positive: zero cloud cost, reproducible in CI on a Postgres service container, one `make demo`. The warehouse fingerprint used by the eval harness (order count, GMV, date range) is cheap to compute.
- Positive: metric definitions become code and tests, not prompt text (see a planned ADR on the semantic layer (number to be assigned)).
- Negative: Postgres is row-oriented and single node. This is fine at 100k orders; the results say nothing about warehouse-scale performance.
- Negative: MetricFlow is built for warehouses like Snowflake and BigQuery. On Postgres it works (`mf validate-configs` is clean) but each `mf` call takes about 10 seconds because it loads the manifest ([`dbt/METRICS.md`](../../dbt/METRICS.md)). The agent's semantic-layer client will need to cache or batch; that is not designed yet.
- Negative: MetricFlow SQL is database- and schema-qualified, so the guardrail must accept that form ([`PROGRESS.md`](../PROGRESS.md) M3).
- Negative: view-on-view dbt chains deadlocked on rebuilds; `intermediate` became tables ([`dbt/README.md`](../../dbt/README.md)).
- Neutral: a Snowflake comparison is the optional milestone M6, not a replacement.

## Alternatives considered

| Option | Why not |
|---|---|
| Snowflake, BigQuery or Databricks as the primary warehouse | Needs an account and credits, cannot run in a fork's CI, and hides the setup the demo should show. Kept as optional M6 comparison. |
| DuckDB | Great for local analytics, but gives no real role system, so the "read-only role on marts only" boundary could not be demonstrated at the database level. |
| Hand-written `semantic/metrics.yml` plus a compiler | This was the brief's documented fallback if MetricFlow blocked. It did not block, so the fallback was not needed. |
| No semantic layer, schema text only | Rejected for accuracy and safety reasons; this is to be tested as Experiment 1 and written up in a planned ADR. TODO: result pending. |
