# Agent prompts

Each version is a directory (`v1/`, `v2/`, ...) holding `system.md`, `semantic_on.md`,
`semantic_off.md` and `classify.md`. `AgentRunConfig.prompt_version` (setting
`AGENT_PROMPT_VERSION`) selects the version, and every answer and trace records which one ran, so
evals can compare versions.

Templates use `{{name}}` placeholders, filled in by `trusted_analyst.agent.prompts.PromptSet`:

| placeholder | value |
|---|---|
| `{{semantic_section}}` | `semantic_on.md` or `semantic_off.md`, depending on the "use semantic layer" switch |
| `{{row_limit}}` | the enforced row limit |
| `{{max_guardrail_blocks}}` | how many guardrail blocks a question may hit (2, or 1 with retries off) |

## Rules

- A version that a reported number cites is frozen: change prompts by adding a new version.
- Never tune prompts on the held-out split (`evals/golden/holdout/`).

## History

- `v1` was edited in place during development (review fixes: result_id guidance,
  metrics_used removed, the templated guardrail block limit; 2026-12-22: `interpretation`; 2026-12-23: follow-up questions). That was allowed because no
  real-model eval report cited `v1` yet. From the first real-model report on, `v1` is frozen.
