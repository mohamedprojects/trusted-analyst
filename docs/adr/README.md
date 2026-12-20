# Architecture decision records

Short records in Context / Decision / Consequences / Alternatives form. Claims cite the file that backs them. Numbers marked TODO do not exist yet.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-postgres-dbt-metricflow.md) | Postgres + dbt + MetricFlow instead of a cloud warehouse | accepted |
| 0002 | Semantic layer instead of raw-schema text-to-SQL (result of Experiment 1 needed) | planned |
| [0003](0003-eval-methodology.md) | Evaluation methodology, holdout policy and publish gates | accepted |
| 0004 | Agent loop on the raw Anthropic SDK, no framework | planned |
| 0005 | Model selection by cost per correct answer (needs the benchmark, Experiment 2) | planned |
| [0006](0006-multi-backend-llm.md) | Multi-backend LLM client (`fake`, `openai_compat`, `anthropic`) | accepted |
