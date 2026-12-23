# ADR-0006: Multi-backend LLM client (`fake`, `openai_compat`, `anthropic`)

- Status: accepted (implemented in `agent/llm.py`)
- Date: 2026-12-17

## Context

The project has no Anthropic API key yet. The owner has a Claude subscription, which does not provide API credit for the application's runtime. The agent, API, UI, CI and eval harness still have to be built and tested, and API spend should be reserved for runs whose numbers will be published.

## Decision

All model calls go through one module, `src/trusted_analyst/agent/llm.py`, which selects a backend with `LLM_PROVIDER` ([`config.py`](../../src/trusted_analyst/config.py), enum `LLMProvider` in [`contracts.py`](../../src/trusted_analyst/contracts.py)):

| Backend | Purpose | Key needed |
|---|---|---|
| `fake` (default) | Replays recorded responses from `LLM_FAKE_FIXTURES_DIR` (`tests/fixtures/llm`). Unit tests, CI, offline demo. | none |
| `openai_compat` | Any OpenAI-compatible endpoint (OpenRouter, Groq, Ollama) at `OPENAI_COMPAT_BASE_URL`. Free tiers for prompt and tool iteration. `LLM_MODEL_*` then hold that provider's model names. | provider key |
| `anthropic` | The real target. Claude models named by `LLM_MODEL_DEFAULT`, `LLM_MODEL_FAST`, `LLM_MODEL_JUDGE`. | `ANTHROPIC_API_KEY` |

Rule: **only `anthropic` runs produce numbers in the README or docs** ([`CLAUDE.md`](../../CLAUDE.md)). This is enforced in code, not by convention: reports take provider and model from the answers' own `usage.provider`, and `publish_blockers` refuses anything else ([`evals/report.py`](../../evals/report.py), see [ADR-0003](0003-eval-methodology.md)). The same check guards `evals.regression --update-baseline`. The faithfulness judge never uses the fake backend ([`evals/llm.py`](../../evals/llm.py)).

Model IDs are configuration and appear nowhere else in code. The usage record carries provider, model, token counts and cost (`LLMUsage`), with cost 0.0 for fake and free backends.

## Consequences

- Positive: development and CI never block on a key or cost money; `make test` makes no live calls, and tests that need the real API are marked `live` and excluded.
- Positive: provider is recorded in each answer, so a mixed or non-Anthropic run cannot be mistaken for a result.
- Negative: behaviour differs across models. Prompts tuned on a free model may transfer poorly to Claude, so `openai_compat` results say nothing about final quality, and the docs must not quote them.
- Negative: tool-use formats differ between the Anthropic and OpenAI-style APIs, so `llm.py` needs an adapter layer that must be kept equivalent. The `fake` backend replays one provider's recorded shape; its fixtures need re-recording when prompts change.
- Negative: no real-model (`anthropic`) run exists yet, so nothing is publishable (`PROGRESS.md` M2).
- Costs come from a price table in [`agent/llm.py`](../../src/trusted_analyst/agent/llm.py) (checked against the pricing page on 2026-12-20). A model that is not in it is recorded as costing 0, with a warning.

## Alternatives considered

| Option | Why not |
|---|---|
| Anthropic only, wait for a key | Blocks all agent, API and CI work, and tests would still need a fake. |
| An abstraction library (LangChain, LiteLLM) | The brief rules out heavy frameworks so the loop stays visible ([`PROJECT_BRIEF.md`](../../PROJECT_BRIEF.md) section 2). Three small adapters are less code than the dependency. |
| Fake backend only until release | Gives no evidence about real model behaviour and nothing to report. |
| Report free-tier numbers with a caveat | A caveat does not survive a screenshot. The gates refuse instead. |
