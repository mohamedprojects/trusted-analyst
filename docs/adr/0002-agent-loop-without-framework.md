# ADR-0002: Agent loop written directly on the LLM client, no framework

- Status: accepted
- Date: 2026-12-21

## Context

The agent has to classify a question, call tools (metric catalog, schema search, metric queries, guarded SQL, sanity checks), repair failed SQL within budgets, and return a typed `AgentAnswer`. The evaluation needs per-request switches (semantic layer on or off, retries on or off, guardrails on or off, model, prompt version) so that experiments change exactly one thing. Three LLM backends must behave the same ([ADR-0006](0006-multi-backend-llm.md)).

## Options

1. A framework (LangChain, LangGraph, an agent SDK). Less loop code, but the control flow, retry semantics and token accounting live in someone else's abstractions, and each backend needs an adapter to that framework's model interface.
2. A provider-specific tool-runner. Ties the loop to one backend and hides the budget logic.
3. A hand-written loop over a small protocol (`ToolLLMClient.chat`, Anthropic-shaped tool use), with the other backends adapted to that shape inside `llm.py`.

## Decision

Option 3. The loop is in [`agent/core.py`](../../src/trusted_analyst/agent/core.py): classify on the fast model, then a tool loop on the default model that ends when the model calls `submit_answer` or a budget is hit. Every LLM call goes through [`agent/llm.py`](../../src/trusted_analyst/agent/llm.py), the single place for model choice, retries and cost accounting.

- **Budgets are explicit code**, not framework defaults: tool-call cap, token cap, a DB-error repair counter, a separate guardrail-block counter and an infrastructure-error counter (see [architecture](../architecture.md#agent-budgets)). Keeping them separate is what lets Experiments 3 and 4 measure what they claim ([`PROGRESS.md`](../PROGRESS.md) decisions log, 2026-12-21).
- **Per-request `AgentRunConfig`** ([`contracts.py`](../../src/trusted_analyst/contracts.py)): `provider`, `model`, `prompt_version`, `use_semantic_layer`, `enable_retries`, `enable_guardrails`. `None` means "use Settings". The agent instance is thread-safe and per-question state lives in a `_Run`, so one process can serve evals with different configs concurrently. Over HTTP, clients cannot change these unless `API_ALLOW_RUN_CONFIG_OVERRIDES` is set, and guardrails are always forced on ([`api/main.py`](../../src/trusted_analyst/api/main.py)).
- **Prompts are versioned files** ([`agent/prompts/README.md`](../../src/trusted_analyst/agent/prompts/README.md)); each answer and trace records the version.
- **The answer is not model prose.** Rows always come from the executed result referenced by `result_id`; `metrics_used` lists only metrics computed by an executed semantic-layer query; confidence is capped by deterministic sanity warnings ([`agent/sanity.py`](../../src/trusted_analyst/agent/sanity.py)).
- **A deterministic fake backend** ([`agent/llm_fake.py`](../../src/trusted_analyst/agent/llm_fake.py)) replays recorded responses, so the whole loop, including guardrails and the warehouse, is testable and demoable without a key.

## Consequences

- Positive: control flow is readable in one file; experiments toggle one field of `AgentRunConfig`; token and cost accounting is uniform across backends.
- Positive: no framework dependency to track, and failure modes (budget exhaustion, guardrail blocks, semantic-layer fallback) are explicit and unit-tested.
- Negative: we own the loop, so retries, tool-result formatting and message-history handling are our bugs. `core.py` is large and needed three review rounds ([`PROGRESS.md`](../PROGRESS.md) M2).
- Negative: tool-use formats differ across providers, so `llm.py` must keep the adapters equivalent.
- Open: whether this loop beats a framework baseline is not measured and not claimed.
