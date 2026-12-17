# CLAUDE.md — TrustedAnalyst

Read `PROJECT_BRIEF.md` first. It defines scope, stack, layout, milestones and definition of done.

## How work is organised

- The **main session is the orchestrator** (run on Opus). It plans, writes shared contracts, spawns subagents, merges their branches, and keeps `docs/PROGRESS.md` up to date.
- Specialist subagents live in `.claude/agents/`. Implementers run with `isolation: worktree`, so each works on its own branch from `main`.
- **Contracts before parallelism.** Nothing runs in parallel until `src/trusted_analyst/contracts.py`, `pyproject.toml`, `docker-compose.yml` (Postgres) and the folder skeleton are committed to `main`. Worktrees branch from `main`, so anything not committed there is invisible to subagents.
- **Directory ownership** (see brief §9) prevents merge conflicts. A subagent edits only its own directories plus tests for its code. If it needs a change elsewhere (a new dependency, a contract change), it says so in its final report instead of editing.
- `contracts.py` is changed only by the orchestrator.

## Subagent handoff protocol

Each implementer subagent must, before finishing:
1. Run `make lint test` (or the relevant subset) and fix failures.
2. Commit on its worktree branch with Conventional Commit messages (`feat(dbt): ...`).
3. End with a report: branch name, what was built, how to verify (exact commands), open issues, requested changes outside its ownership.

The orchestrator then: has `test-runner` check the branch, has `code-reviewer` review it, merges into `main`, and updates `docs/PROGRESS.md`.

## Conventions

- Python 3.12, `uv` for everything (`uv run ...`). Type hints everywhere; `ruff` + `mypy --strict` on `src/`.
- Pydantic v2 for all data crossing a boundary.
- No secrets in code or logs. Read config from env via `pydantic-settings`. `.env` is never read by agents and never committed; `.env.example` lists every variable.
- SQL: lowercase keywords in dbt models, CTE style, one model per file, every mart has `unique` + `not_null` tests on its key.
- Every LLM call goes through `src/trusted_analyst/agent/llm.py` (single place for model choice, retries, token/cost accounting, tracing).
- Model IDs are config, never hard-coded elsewhere: `LLM_MODEL_DEFAULT=claude-sonnet-5-5`, `LLM_MODEL_FAST=claude-haiku-5-5`, `LLM_MODEL_JUDGE=claude-opus-5-5`. All settings live in `src/trusted_analyst/config.py` (orchestrator-owned).
- `LLM_PROVIDER` selects the backend: `fake` (default; no key), `openai_compat` (free tiers, for iteration only), `anthropic` (the only source of numbers reported in README/docs). There is no Anthropic API key yet: build and test everything on `fake`; never block on a key.
- Tests: unit tests must not call the real LLM (use recorded fixtures/mocks). Tests that hit the real API are marked `@pytest.mark.live` and excluded by default.
- Keep the eval set honest: never tune prompts on the held-out split (`evals/golden/holdout/`).

## Common commands (Makefile targets, kept by platform-engineer)

```
make up          # docker compose up -d (postgres, langfuse)
make data        # download + load Olist, run dagster assets
make dbt         # dbt build (models + tests)
make lint        # ruff + mypy
make test        # pytest (no live LLM)
make eval-smoke  # 20-question eval
make eval        # full eval, writes reports/
make api / make ui
make demo        # up + data + dbt + api + ui
```

## Cost discipline

- Prefer Haiku for classification/routing and for repetitive generation of test fixtures.
- Full eval runs cost real money: run `eval-smoke` while iterating, full `eval` only at milestones, and report the cost of each run.
