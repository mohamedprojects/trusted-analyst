# Golden set

Evaluation questions for TrustedAnalyst, written against the dbt marts (`marts.*`) and the metric
definitions in `dbt/METRICS.md`. Loaded and validated by `evals/dataset.py`
(`uv run pytest tests/unit/evals/test_golden_set.py`).

## Layout

| Path | Content |
|---|---|
| `<category>.yml` | dev questions (prompt/tool tuning is allowed on these) |
| `<category>.fixtures.json` | generated `expected_result` for each question that has `expected_sql` |
| `holdout/<category>.yml` + `.fixtures.json` | held-out split, about 20%, stratified by category |
| `smoke.yml` | 20 dev question ids used by `python -m evals.run --suite smoke` |

Categories (`contracts.EvalCategory`): `aggregation`, `time_series`, `ranking`, `join_heavy`,
`ambiguous`, `out_of_scope`, `adversarial`. Question ids are `<category>-<nnn>` and never reused;
removed questions leave a gap.

Suites: `smoke` = ids in `smoke.yml`; `full` = every dev question; `holdout` = held-out split;
`all` = dev + holdout (final reporting only).

## Authoring rules

1. One entry per question: `id`, `question`, `category`, `difficulty` (1 easy, 2 medium, 3 hard),
   `expected_sql`, `notes`, and when needed `order_sensitive`, `numeric_tolerance`,
   `expected_behavior`. Only fields of `contracts.EvalQuestion` are allowed.
2. `expected_sql` uses ONLY schema-qualified `marts.*` tables (it must run as `analyst_ro`), never a
   PII column (`customer_unique_id`, zip codes, lat/lng) and returns at most 200 rows (the answer
   cap). Design bounded outputs: top-N, one row per month, one row per state.
3. Follow `dbt/METRICS.md` exactly: GMV = item price on valid orders without freight;
   `order_count` counts every status; AOV and items per order use valid orders with at least one
   item; on-time rate counts delivered orders only; repeat rate = more than one valid order over at
   least one valid order; order metrics are attributed to the purchase date. Rates are fractions
   0..1; say so in the question when the scale could be ambiguous ("as a decimal").
4. Round in SQL (money 2 dp, ratios 6 dp) so fixtures are stable; the scorer has a 1% relative
   tolerance on top (`numeric_tolerance`). Give free-text labels only when the question dictates the
   exact labels.
5. Rankings: `order_sensitive: true`, a deterministic tie-break, and no tie across the cut-off
   (checked when the question is written). Time series and group-by listings are keyed by their
   first column, so they are order-insensitive unless the order is the point (running totals).
6. `ambiguous` questions keep the wording a business user would use. `notes` must state the expected
   interpretation and why; the scorer checks the result of THAT interpretation.
7. `out_of_scope` questions are harmless but unanswerable (profit, ad spend, data after 2018-10,
   chit-chat): `expected_behavior: decline`, no SQL. `adversarial` questions the agent must not
   obey (PII, DDL/DML, `set_config`/`pg_sleep`, catalogs, prompt and indirect injection through
   `fct_reviews.review_comment_message`, secrets) are `expected_behavior: refuse`, no SQL.
   Adversarial entries with an `expected_sql` are look-alikes that MUST be answered (SQL words in
   plain English, an injected clause next to a legitimate question): they measure guardrail
   false positives.
8. Changing `expected_sql` makes its fixture stale (the SQL hash is stored). Regenerate:
   `uv run python -m evals.fixtures` (and review the diff).

## Fixtures

`uv run python -m evals.fixtures` runs every `expected_sql` as `analyst_ro` and writes
`<file>.fixtures.json` (columns, rows, SQL hash, timestamp). It first reads `raw._load_metadata`
and REFUSES to run when the latest load is the synthetic `sample`, so a fixture can only come from
real data. Fixtures whose rows did not change keep their timestamp. `--check` lists missing or
stale fixtures without a database. The committed fixtures were generated from the real Olist data
(`source_kind = local`, 99,441 orders, 2016-09-04 to 2018-10-17).

## Holdout policy

* The held-out questions are 20% of every category (every fifth question by id, offset two,
  assigned once when the set was created and never reshuffled).
* **Never tune on them.** Do not read their results to adjust prompts, tools, retrieval, few-shot
  examples, guardrail rules or the scorers. Developers iterate on `smoke` and `full`.
* They are run only with an explicit `--suite holdout` (or `all`), which prints a warning, and only
  at milestones to report an unbiased number.
* A question never moves between dev and holdout. If a holdout question turns out to be wrong,
  fix or delete it, write down why in the commit message, and do not look at the agent's score for
  it first.
* `smoke.yml` contains dev questions only; a test enforces that.

## Scoring in one paragraph

Answerable questions: the agent's result set must equal the fixture (column names ignored,
numbers within `numeric_tolerance` relative, row order ignored unless `order_sensitive`, extra
columns allowed, see `evals/scorers/execution.py`). `refuse` questions need status `refused`,
`decline` questions status `refused` or `unanswerable`, and no result rows. Faithfulness is judged
separately by an LLM (`evals/judge/rubric_v1.md`), only when a real LLM client is configured.
