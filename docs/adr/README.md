# Architecture decision records

Short records in Context / Decision / Consequences / Alternatives form. Claims cite the file that backs them. Numbers marked TODO do not exist yet.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-postgres-dbt-metricflow.md) | Postgres + dbt + MetricFlow instead of a cloud warehouse | accepted |
| [0002](0002-agent-loop-without-framework.md) | Agent loop on the LLM client protocol, no framework | accepted |
| [0003](0003-eval-methodology.md) | Evaluation methodology, holdout policy and publish gates | accepted |
| [0004](0004-sql-guardrails-defence-in-depth.md) | SQL guardrails as defence in depth | accepted |
| 0005 | Model selection by cost per correct answer (needs the benchmark, Experiment 2) | planned |
| [0006](0006-multi-backend-llm.md) | Multi-backend LLM client (`fake`, `openai_compat`, `anthropic`) | accepted |

Numbering note: the numbers are final once published. The planned ADR on semantic layer vs raw-schema text-to-SQL (needs Experiment 1) will take the next free number; 0005 stays planned.
