# Progress

Maintained by the orchestrator. Each milestone is done when its "done when" line in `PROJECT_BRIEF.md` §10 holds.

## M0: Scaffold + contracts
- [x] git repo, folder skeleton (brief §9), `.gitignore`, `.gitattributes`
- [x] `pyproject.toml` (core deps + extras: data, ui, observability, eval; dev group)
- [x] `docker-compose.yml` with Postgres 16 + healthcheck
- [x] placeholder `Makefile`
- [x] `src/trusted_analyst/contracts.py` v0.1.0 and `config.py`
- [x] contract smoke tests, ruff + mypy --strict clean
- [ ] `.env.example`: add the new variables (blocked: the `Read(./.env.*)` deny rule also covers it)
- [ ] CI green on GitHub (no remote yet; platform-engineer writes the workflow in Phase 1)

## M1: Data platform
- [ ] Dagster assets: Olist CSV → `raw` (idempotent)
- [ ] dbt staging / intermediate / marts matching `contracts.MARTS`
- [ ] `dbt build` green; unique + not_null on every mart key
- [ ] ≥ 8 metrics in the semantic layer (`contracts.METRIC_NAMES`)
- [ ] `analyst_ro` role + `statement_timeout`

## M2: Baseline agent + eval v1
- [ ] `llm.py` with `anthropic`, `openai_compat`, `fake` backends
- [ ] agent loop + tools; `/ask` end to end
- [ ] 150+ golden questions, 20% holdout, 20 smoke; fixtures generated from marts
- [ ] first accuracy number (smoke on a free backend, then Claude once a key exists)

## M3: Semantic layer + guardrails
- [ ] guardrails (sqlglot allowlist, PII denylist, forced LIMIT, `analyst_ro`)
- [ ] Experiment 1 (raw schema vs semantic layer) reported
- [ ] Experiment 4 (guardrails on/off); adversarial pass rate ≥ 95%

## M4: Observability + UI + model benchmark
- [ ] Langfuse tracing behind the `Tracer` protocol
- [ ] Streamlit demo
- [ ] Experiment 2 chart (Haiku vs Sonnet vs Opus; needs an API key)

## M5: Polish
- [ ] ADRs 0001–0006, README with results table, architecture diagram
- [ ] 2-minute demo script; deploy (default: Docker Compose on a small VM)

## M6 (optional): Snowflake benchmark
- [ ] only when the owner says the trial account is ready

---

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-12-17 | `LLM_PROVIDER` with three backends: `fake` (default), `openai_compat`, `anthropic`. Only `anthropic` runs produce reported numbers. → ADR-0006 (docs-writer, Phase 1) | Owner has a Claude Pro plan, no API key yet. Build and iterate without a key; buy API credit only for reported eval runs. |
| 2026-12-17 | Marts expose `customer_key = md5(customer_unique_id)`, never the raw id | Repeat-customer rate needs a person-level id, but `customer_unique_id` is on the PII denylist. |
| 2026-12-17 | Deploy target and dataset stay at the brief defaults (Compose on a VM, Olist); owner name still `CHANGE ME` | No owner input yet. |

## Eval spend
| Date | Run | Provider / model | Questions | Cost (USD) |
|---|---|---|---|---|
| (none yet) | | | | |
