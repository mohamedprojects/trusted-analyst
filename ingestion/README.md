# Ingestion

`uv run python -m ingestion.run` (what `make data` calls) materialises the Dagster assets in one
process:

```
olist_source_files -> raw/<9 tables> -> raw/load_metadata
                   -> analyst_ro_role
```

## Where the CSVs come from

1. all nine files in `OLIST_DATA_DIR` (default `data/raw/olist`) -> `local`
2. only some of the nine there -> **error** (an incomplete set is never mixed with the sample)
3. `KAGGLE_USERNAME` + `KAGGLE_KEY` set -> download into `OLIST_DATA_DIR` -> `kaggle`
4. otherwise the committed synthetic sample in `ingestion/sample/olist/` -> `sample`, with a loud
   warning. Set `OLIST_ALLOW_SAMPLE_FALLBACK=false` to fail instead.

## Provenance: `raw._load_metadata`

Every run appends one row: `run_id`, `loaded_at`, `source_kind` (`sample` | `local` | `kaggle`),
`directory`, `row_counts` (jsonb, per raw table) and `file_sha256` (jsonb, per CSV). Anything that
must not be built on synthetic data (for example the eval harness snapshotting expected results)
should read the latest row and refuse when `source_kind = 'sample'`:

```sql
select source_kind from raw._load_metadata order by loaded_at desc limit 1;
```

`raw` is not readable by `analyst_ro`; use the admin connection.

Caveat: only a full run (`make data`) is guaranteed to append a row that matches what is in `raw`.
Re-materialising a single `raw/<table>` asset in the Dagster UI reuses the stored source decision
and appends no new row.

## Notes

* Raw tables are all `text` (+ `_loaded_at`); typing happens in dbt staging.
* Loads are idempotent: `truncate` + `copy` in one transaction per table.
* Schema `raw` is created once, upstream, by `olist_source_files`.
* The `analyst_ro` script (`sql/create_analyst_ro.sql`) documents what is enforced by privileges
  and what is only a role default (statement timeout, read-only): see its header.
* The script revokes CONNECT and TEMPORARY on the project database from PUBLIC. Any new
  non-superuser role (an API or Dagster storage user, say) needs `grant connect` explicitly.
