# Progress

Maintained by the orchestrator. Each milestone is done when its "done when" line in `PROJECT_BRIEF.md` §10 holds.

## M0: Scaffold + contracts
- [x] git repo, folder skeleton (brief §9), `.gitignore`, `.gitattributes`
- [x] `pyproject.toml` (core deps + extras: data, ui, observability, eval; dev group)
- [x] `docker-compose.yml` with Postgres 16 + healthcheck
- [x] placeholder `Makefile`
- [x] `src/trusted_analyst/contracts.py` v0.1.0 and `config.py`
- [x] contract smoke tests, ruff + mypy --strict clean
- [x] `.env.example` lists every variable in `config.py`
- [x] CI green on GitHub (2026-12-21, run 50886470714 on `eef3c2e`: lint/mypy/pytest + dbt/semantic on the sample; smoke eval skipped until the Anthropic and Kaggle secrets exist)

## M1: Data platform
- [x] Dagster assets: Olist CSV → `raw` (idempotent; source = `OLIST_DATA_DIR` → Kaggle → committed synthetic sample; provenance in `raw._load_metadata`)
- [x] dbt staging / intermediate / marts matching `contracts.MARTS` (22 models; extra columns listed in `dbt/METRICS.md`)
- [x] `dbt build` green on the sample: 141 pass, 1 expected warn (`assert_payments_cover_order_value`)
- [x] 8 contract metrics + building blocks in MetricFlow; `mf validate-configs` clean (`make semantic`)
- [x] `analyst_ro`: SELECT on marts only, no TEMP/CREATE/DML; timeout + read-only are role defaults only (see M3)
- [x] REAL Olist data loaded (2026-12-20): `raw._load_metadata.source_kind = local`; 99,441 orders, 112,650 items, 103,886 payments, 99,224 reviews; `dbt build` 141 pass, 1 expected warn (248 orders), 0 errors; `mf validate-configs` clean
  - spot checks (as `analyst_ro`): GMV 2016 44,726.06 / 2017 6,108,492.27 / 2018 7,341,182.41 BRL; top categories health_beauty, watches_gifts, bed_bath_table; on-time rate 0.9323 (96,470 delivered); avg review 4.086; repeat-customer rate 0.0304 (96,096 customers); orders 2016-09-04 → 2018-10-17
- [x] (fixed 2026-12-20: `intermediate` materialized as tables, see dbt/README.md; real warehouse rebuilt clean at 8 threads) data-engineer: intermittent `deadlock detected` on dbt REBUILDS over existing views (threads 4). dbt-postgres replaces a view via rename + `drop ... cascade`, so two staging views sharing a dependent intermediate view lock the same pg_rewrite rule. Fresh DB/CI unaffected; a re-run passes. Fix: break the cascade (e.g. materialize intermediate or staging as tables) and add a rebuild-twice check.

## Platform (Phase 1 Wave A)
- [x] compose: Postgres 16 on 127.0.0.1:5433, Langfuse v4 (profile `observability`), api/ui (profile `app`)
- [x] Makefile with every CLAUDE.md target + `semantic`; `.env` exported when present
- [x] CI (lint, mypy, pytest + 80% coverage, dbt + semantic on the sample) and opt-in nightly eval
- [x] `LangfuseTracer` + `get_tracer(settings)` (NoOp without keys); `docs/deploy.md`

## M2: Baseline agent + eval v1
- [x] `llm.py` with `anthropic`, `openai_compat`, `fake` backends (prices verified against the platform pricing page 2026-12-20)
- [x] agent loop + tools; `/ask` end to end (Phase 2; 3 review rounds; API serves the real agent, `API_USE_STUB_AGENT=true` for the stub)
- [x] 150+ golden questions, 20% holdout, 20 smoke; fixtures generated from marts (Wave B: 179 questions, 37 holdout, 20 smoke; 2 review rounds; oracle 100%, refuse-all = refusal share; `evals.fixtures --verify` 0 drift)
- [x] eval harness: scorers (exact integers, 1e-3 tolerance, percent policy, alternatives, Kuhn matching), AST safety check, LLM judge via `LLM_CLIENT_FACTORY`, runner, reports, charts, README table, regression gate; publish gates refuse non-anthropic, partial, fake-judge or fingerprint-mismatched runs
- [ ] first accuracy number (smoke on a free backend, then Claude once a key exists): a free Gemini smoke run was done (not publishable); the Claude number needs an API key
- [ ] record the regression baseline from the first real anthropic smoke run (`evals.regression --update-baseline`)
- [x] agent built (Phase 2): `AGENT_FACTORY`/`LLM_CLIENT_FACTORY` (`factory(settings)`); set `ToolCall.blocked_by_guardrail` and `ToolCall.input["sql"]` for run_sql; keep `analyst_ro` + read-only transaction even with `enable_guardrails=False` (Experiment 4)

## M3: Semantic layer + guardrails
- [x] guardrails (sqlglot allowlist, PII denylist, forced LIMIT, `analyst_ro`; sqlglot on 128 MB-stack workers, structure caps, server-side result bounds)
- [x] executor enforces per query: `set transaction read only; set local statement_timeout = '10s'` (role GUCs can be overridden with `set_config`)
- [x] guardrail denylist: `set_config`, `current_setting`, `pg_sleep*`, `dblink*`, system catalogs; MetricFlow SQL is db+schema qualified (`"trusted_analyst"."marts"...`)
- [ ] Experiment 1 (raw schema vs semantic layer) reported
- [ ] Experiment 4 (guardrails on/off); adversarial pass rate ≥ 95%

## M4: Observability + UI + model benchmark
- [x] Langfuse tracing behind the `Tracer` protocol (the agent calls `get_tracer(settings)` once per question)
- [x] app image ships MetricFlow (`semantic` extra), the parsed semantic manifest and the fake-LLM fixtures (verified: GMV by year from the container)
- [x] FastAPI `/ask` `/health` `/metrics` + Streamlit UI (Wave B; stub agent until the real factory exists; rate limit, body cap, timeout 504, in-thread concurrency cap 503, run-config overrides off by default, guardrails always forced on over HTTP)
- [x] Streamlit demo against the real agent (free Gemini model, screenshots in the README)
- [ ] Experiment 2 chart (Haiku vs Sonnet vs Opus; needs an API key)

## M5: Polish
- [x] first docs pass: README skeleton (results pending), `docs/architecture.md`, ADRs 0001/0003/0006 + index
- [x] docs for the built agent: README security section, architecture (real flow, budgets), ADR-0002 (agent loop, no framework), ADR-0004 (SQL guardrails defence in depth)
- [ ] ADR for the semantic layer (next free number), ADR-0005, README results table filled from a real anthropic run
- [x] demo checked in the browser on the fake backend (API + Streamlit, real agent and warehouse; injection refused)
- [x] LICENSE file: MIT, copyright `mohamedprojects`; README notes that the Olist data is CC BY-NC-SA 4.0
- [ ] 2-minute demo script; deploy (default: Docker Compose on a small VM)

## M6 (optional): Snowflake benchmark
- [ ] only when the owner says the trial account is ready

---

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-12-17 | `LLM_PROVIDER` with three backends: `fake` (default), `openai_compat`, `anthropic`. Only `anthropic` runs produce reported numbers. → ADR-0006 (docs-writer, Phase 1) | Owner has a Claude Pro plan, no API key yet. Build and iterate without a key; buy API credit only for reported eval runs. |
| 2026-12-17 | Marts expose `customer_key = md5(customer_unique_id)`, never the raw id | Repeat-customer rate needs a person-level id, but `customer_unique_id` is on the PII denylist. |
| 2026-12-18 | Project Postgres host port defaults to **5433** everywhere | The owner's machine runs a native Postgres on 5432. |
| 2026-12-18 | GMV = item price (no freight) on valid orders (status not canceled/unavailable); `order_count` = all statuses; `is_repeat_customer` = >1 valid order; `repeat_customer_rate` = customers with >1 valid order / customers with ≥1 valid order; `customer_count` renamed `new_customer_count` | Consistent definitions before the eval set locks metric names. Source of truth: `dbt/METRICS.md`. |
| 2026-12-18 | Full nightly eval is opt-in (`vars.NIGHTLY_EVAL == 'true'`) | CLAUDE.md cost discipline. |
| 2026-12-20 | Eval headline accuracy excludes the `ambiguous` category (reported separately with accepted alternatives); whole numbers compared exactly, other numbers at 1e-3 relative | Review found 1% tolerance let definition-breaking answers pass. |
| 2026-12-20 | CI smoke eval runs only with real data (Kaggle creds) + Anthropic key, then the regression gate | Fixtures come from the real data; the runner refuses on a warehouse fingerprint mismatch. |
| 2026-12-21 | Guard rejects square brackets nested > 4 deep on tokens (`MAX_BRACKET_NESTING`) | sqlglot parse time doubles per bracket level (pure-Python build on Linux: ~30 s at depth 20), so the 64-level nesting cap still let one query pin a guard worker. Found by CI. |
| 2026-12-22 | `submit_answer.interpretation`: a question with several reasonable readings is capped at medium confidence and lists the reading used | The model rated "Which sellers are the best?" high with no assumption. Prompt `v1` edited in place (no published number cites it). |
| 2026-12-22 | LLM retries wait as long as the provider asks (max 60 s, else give up); users see plain words, the technical error is in the confidence reason | Free-tier 429s were retried too early and shown raw. |
| 2026-12-22 | `ambiguous-011` also accepts the city of Sao Paulo | The question names a city and a state; found while reviewing a smoke run, but the reading is right whatever the model answered. |
| 2026-12-22 | CI runs `tests/db` on the sample with `REQUIRE_DB_TESTS=1`; the sample folder is always recorded as `sample` | The read-only role and executor tests never ran in CI. Loading the sample through `OLIST_DATA_DIR` was recorded as `local`. |
| 2026-12-23 | One time budget per question (`AGENT_TIME_BUDGET_S`, 90 s, never above 75% of the API timeout) covers model calls, retries and waits | Retries could wait 135 s while the API gave up at 120 s, so users got an HTTP 504 instead of the plain message. |
| 2026-12-23 | Contracts 0.4.0: `AskRequest.history` (max 5 exchanges); the UI sends the last 3. A follow-up without context is flagged by the classifier (`incomplete`) and asked back in code, not guessed | "And in 2017?" was answered with three guessed metrics at high confidence. History is untrusted text and never a source of numbers. Prompt `v1` edited in place (no published number cites it). |
| 2026-12-23 | An unreachable warehouse ends the run with status `error`; `/health` reports `database` but stays HTTP 200 | It took 46 s and was labelled "can't answer from this data". Restarting the API does not fix the database. |
| 2026-12-23 | Nightly eval is skipped without Kaggle credentials | It fell back to the sample, which `evals.run` refuses. |
| 2026-12-20 | dbt `intermediate` materialized as tables | Removes view→view deps that deadlocked concurrent rebuilds. |
| 2026-12-21 | Unknown-column guard rejections use the DB-error repair budget; guardrail blocks have their own cap (2, or 1 with retries off); guardrail/DB-pool unavailability is an infrastructure error, not a block | Keeps Experiments 3 and 4 measuring what they claim. |
| 2026-12-21 | `analyst_ro` gets `temp_file_limit = 1GB` (superuser-only, so enforced) | Caps disk spill of heavy guardrails-off queries. |
| 2026-12-17 | Deploy target and dataset stay at the brief defaults (Compose on a VM, Olist); owner name still `CHANGE ME` | No owner input yet. |

## Eval spend
| Date | Run | Provider / model | Questions | Cost (USD) |
|---|---|---|---|---|
| (none yet) | | | | |
