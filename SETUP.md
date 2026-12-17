# Setup: what you (the human) do before starting

## 1. Install
- Claude Code (latest), Git, Docker Desktop, Python 3.12, `uv`, and the GitHub CLI `gh` (optional).

## 2. Accounts and keys
| What | Why | Where it goes |
|---|---|---|
| Claude subscription or API access for Claude Code | runs the orchestrator + subagents | your Claude Code login |
| Anthropic API key | used by the app at runtime and by evals | `.env` → `ANTHROPIC_API_KEY` |
| Kaggle API token (optional) | auto-download of Olist | `.env`, or download the CSVs by hand into `data/raw/olist/` |
| GitHub repo + Actions secret `ANTHROPIC_API_KEY` | CI eval smoke | GitHub repo settings |
| Snowflake trial (only for M6) | head-to-head benchmark | `.env` Snowflake vars |

Set a monthly spend limit on the API key. A full eval run across 3 models costs real money.

## 3. Create the repo
```bash
mkdir trusted-analyst && cd trusted-analyst
git init
# copy every file from this kit into the repo root, keeping the .claude/ folder
cp .env.example .env    # then fill it in
git add . && git commit -m "chore: project kit"
```
Edit the `CHANGE ME` lines in `PROJECT_BRIEF.md` first (your name, deploy target, dataset if different).

## 4. Start
```bash
claude --model opus
```
Paste the contents of `KICKOFF_PROMPT.md`. Watch the agent panel (arrow keys + Enter to open any subagent's transcript).

## 5. Your checkpoints (about 10 min each)
- After Phase 0: read `contracts.py`. This is your best chance to fix the design cheaply.
- After each phase: read the orchestrator's 10-line report, open `docs/PROGRESS.md`, and try `make demo`.
- After the experiments: read `docs/milestones/*.md`. That's your LinkedIn material.

## Model choices and why
| Role | Model | Reason |
|---|---|---|
| Orchestrator (main session) | Opus 5.5 | planning, integration and merge decisions; mistakes here cascade |
| agent-engineer | Opus 5.5 | the hardest, most design-heavy code (agent loop, guardrails) |
| code-reviewer | Opus 5.5 | independent, careful review catches what implementers miss |
| data-engineer, eval-engineer, app-engineer, platform-engineer, docs-writer, snowflake-benchmarker | Sonnet 5.5 | strong coding at lower cost and higher speed for well-specified work |
| test-runner | Haiku 5.5 | runs commands and summarises; speed and cost matter more than reasoning |

Optional: if your plan includes Claude Fable 5.2, you can set `model: fable` on `code-reviewer` for the final whole-repo review only. It's the most capable tier, and the most expensive.

## Parallelism, in short
- Subagents with `isolation: worktree` each get their own git branch, so up to 5 build in parallel without overwriting each other. Directory ownership in the brief keeps merges clean.
- The concurrency cap is set to 6 in `.claude/settings.json`.
- Alternative: Claude Code "agent teams" (experimental, `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1`) lets teammates message each other and share a task list. This kit uses plain subagents because they're stable, cheaper and enough here.
