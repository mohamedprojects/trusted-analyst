# ADR-0004: SQL guardrails as defence in depth

- Status: accepted
- Date: 2026-12-21

## Context

The agent writes SQL (directly via `run_sql`, or compiled by MetricFlow via `query_metrics`) against a warehouse that contains personal data (customer ids, zip codes, free-text reviews). The model can be wrong, can be talked into things by the user, and can read attacker-controlled text from review comments. No single check is trustworthy on its own, and Experiment 4 (guardrails on vs off) needs the database-level protection to stay in force while the AST guard is disabled, so that the experiment measures the guard and not database permissions.

## Options

1. A denylist of dangerous keywords or regexes on the SQL text. Easy, but trivially bypassed (comments, quoting, aliases, function-call syntax) and prone to false positives.
2. Database permissions only. Strong against writes, but not against PII exposure inside the allowed schema, resource abuse or an unbounded result.
3. Layers: an AST allowlist guard in front, and a least-privilege, read-only, resource-bounded executor behind it.

## Decision

Option 3. All SQL, including semantic-layer SQL, goes through `GuardedSqlRunner` ([`guardrails/runner.py`](../../src/trusted_analyst/guardrails/runner.py)): guard, then executor.

| Layer | Control | Enforced by | File |
|---|---|---|---|
| Role | `analyst_ro`: `SELECT` on `marts` only | database | [`create_analyst_ro.sql`](../../ingestion/sql/create_analyst_ro.sql) |
| Connection check | each pooled connection must be the read-only role, not superuser, no `USAGE` on raw/staging/intermediate, no write privilege on a mart; fail closed | executor | [`executor.py`](../../src/trusted_analyst/guardrails/executor.py) |
| Transaction | `set transaction read only`, `set local statement_timeout` re-set before every statement, one deadline per query | database, driven by executor | `executor.py` |
| One statement | query is declared as a server-side cursor via the extended protocol, which Postgres refuses for stacked statements and which accepts only SELECT/VALUES | database | `executor.py` |
| Result bounds | cells cut to a maximum length in the database, rows fetched in batches up to `row_limit + 1`, results over 5 MB refused | database and executor | `executor.py` |
| Disk spill | `temp_file_limit = 1GB`, a superuser-only setting the role cannot raise | database | `create_analyst_ro.sql` |
| AST guard | allowlists for statement shape, tables, functions, cast types; every column must resolve; PII identifiers rejected (including `*` expansion); forced `LIMIT` | guard | [`sql_guard.py`](../../src/trusted_analyst/guardrails/sql_guard.py) |
| Input and structure caps | 20,000 characters, 5,000 tokens, nesting 64, and caps on joins, subqueries, CTEs, set operations and `*` expansions checked before the expensive column resolution | guard | `sql_guard.py` (`STRUCTURE_CAPS`) |
| Safe parsing | all sqlglot work on untrusted SQL runs on large-stack workers | guard | [`safe_sqlglot.py`](../../src/trusted_analyst/guardrails/safe_sqlglot.py) |

Key choices:

- **Allowlist over denylist.** Functions and cast types are allowlisted; unknown ones are rejected, so new Postgres features are blocked by default. Decisions use parsed identifiers and node types, never string literals or comments, so `review_comment_message ilike '%delete%'` is fine. The SQL that runs is re-rendered from the checked AST without comments.
- **Why sqlglot runs on large-stack workers.** sqlglot is compiled with mypyc here, so deep syntax trees recurse on the native C stack. A few hundred chained casts or JSON operators overflow a default thread stack (1 MB on Windows) and kill the process; no `except` can catch that, and enumerating dangerous constructs does not scale. So parse, walk and render run on dedicated 128 MB-stack threads with a raised recursion limit, and a worker that exceeds its timeout is retired. A timeout means "guard unavailable", never a verdict on the SQL ([`safe_sqlglot.py`](../../src/trusted_analyst/guardrails/safe_sqlglot.py) docstring).
- **Structure caps** exist because sqlglot's column qualification is superlinear in joins and scopes. The caps are set at least 2x above the largest dev golden query and MetricFlow compile (`sql_guard.py` comment).
- **Server-side result bounding** means client memory is limited before data crosses the wire, not after.
- **Three separate outcomes.** A guardrail block, a database error and "guard or pool unavailable" are different exceptions with separate budgets in the agent ([architecture](../architecture.md#agent-budgets)).

## Consequences

- Positive: a bug in the AST guard still leaves a read-only, marts-only, time- and size-bounded session. The database-enforced layers are the same with guardrails off, which makes Experiment 4 valid.
- Positive: semantic-layer SQL gets the same checks, so MetricFlow is not a trusted bypass.
- Negative: the allowlist can reject legitimate SQL (a function not on the list), which costs an agent retry. Whether this hurts accuracy is not measured yet (Experiment 4 pending).
- Negative: non-fixed-width column types (arrays, json, bytea) arrive as Postgres text, not Python objects.
- Negative: large-stack threads reserve 128 MB of address space each, up to `SQLGLOT_MAX_THREADS` (12).

## Known limits

- Prompt-injection resistance rests on the layers above limiting what any injected SQL can do, plus a note on returned rows; the adversarial pass rate is TODO (needs a real-model run).
- The guard reasons about the marts schema known at build time; a new mart needs the column catalog updated.
- `statement_timeout` and the deadline bound time, not CPU shares; the concurrency cap is the API's, not the database's.
- Role defaults (`default_transaction_read_only`, `statement_timeout`) are overridable by the session; that is why the executor sets them per query instead of relying on them.
