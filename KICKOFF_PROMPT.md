# Kickoff prompt: paste this into Claude Code (started with `claude --model opus`)

---

You are the orchestrator for this project. Read `PROJECT_BRIEF.md` and `CLAUDE.md` fully, then list the subagents available in `.claude/agents/`.

Work in phases. Use parallel background subagents wherever tasks don't depend on each other, and keep to the directory ownership in the brief so branches merge cleanly. Use the subagent named for each task; its model is already set in its definition. Don't override it.

## Phase 0: you, alone (no subagents)
1. `git init` if needed. Create the folder skeleton from brief §9, `pyproject.toml` with all expected dependencies, a minimal `docker-compose.yml` with Postgres 16, `.gitignore` (including `.env`, `data/raw/`), and a `Makefile` with placeholder targets.
2. Write `src/trusted_analyst/contracts.py`: Pydantic models and Protocols for `AgentAnswer`, `Confidence`, `ToolCall`, `EvalQuestion`, `EvalResult`, `Tracer`, `SemanticLayerClient`, `SqlExecutor`, and the expected marts' table and column names (from the Olist schema) as constants.
3. Create `docs/PROGRESS.md` with milestones M0–M6 as checklists.
4. Commit everything to `main`. Worktrees branch from `main`, so this is required before Phase 1.
5. Show me the plan for Phases 1–3 and the contracts in under 40 lines, then continue without waiting unless something in the brief is contradictory.

## Phase 1: in parallel (background)
- `data-engineer`: M1 data platform.
- `platform-engineer`: compose (Postgres + Langfuse), Makefile, CI skeleton, tracing implementation of the `Tracer` protocol.
- `eval-engineer`: golden set questions + expected SQL + scorers + runner skeleton (fixtures may stay pending until marts merge).
- `app-engineer`: API + UI against a stub agent.
- `docs-writer`: README skeleton, architecture doc draft, ADR-0001 and ADR-0003.

When each one finishes: run `test-runner` on its branch, then `code-reviewer`. If the review says REQUEST CHANGES, resume that same subagent with the findings. Merge into `main` only after APPROVE. Merge `data-engineer` first, then regenerate eval fixtures.

## Phase 2: once the data platform is on main
- `agent-engineer`: the full agent (M2 + M3 guardrails).
- In parallel, `eval-engineer`: finalise fixtures against real marts and wire the runner to the real `/ask`.
- Then run the baseline eval (smoke first, then full) and record the numbers in `docs/PROGRESS.md`.

## Phase 3: experiments and polish (parallel where possible)
- `eval-engineer`: run the four experiments in brief §7 and produce charts.
- `agent-engineer`: improve the agent based on the failure taxonomy. Re-run the smoke eval after each change; never tune on the holdout split.
- `platform-engineer`: nightly eval workflow, dashboard, deploy path.
- `docs-writer`: remaining ADRs, final README with results, demo script, `docs/milestones/M*.md`.
- Final gate: `code-reviewer` reviews the whole of `main`, and `test-runner` confirms a clean `make demo` from a fresh clone.

## Rules for you as orchestrator
- Don't implement specialist work yourself. Delegate, verify, merge, track.
- Give each subagent a self-contained prompt: its milestone, its acceptance criteria, relevant paths and any decisions already made. Subagents don't see this conversation.
- Never run two implementers on the same directory at once.
- Report to me at the end of each phase in 10 lines or fewer: what merged, key numbers, total eval spend, blockers.
- Stop and ask me before: anything costing more than $5 in API calls in one go, changing the stack in the brief, or deleting data.
- M6 (Snowflake) only runs when I say the trial account is ready.
