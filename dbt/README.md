# dbt project notes

## Materializations and why

| Layer | Materialization | Reason |
|---|---|---|
| `staging` | view | 1:1 cleaned/typed projections of `raw` tables; cheap, nothing at the catalog level depends on them (their consumers are tables). |
| `intermediate` | **table** | See below. |
| `marts` | table | Served to `analyst_ro` and the semantic layer; must be fast and stable. |

### Why `intermediate` is a table (rebuild deadlock fix)

dbt-postgres replaces an existing view by creating a temp relation, renaming the old view to a
`__dbt_backup` name and `drop ... cascade`-ing it. With view -> view dependencies
(`stg_*` -> `int_*` -> `int_*`), two concurrent cascades (threads >= 4) can both lock the same
`pg_rewrite` rules (lock class 2618) in opposite order, giving an intermittent
`deadlock detected` on `dbt build` over EXISTING objects (fresh databases are unaffected, and a
re-run passes). Making `intermediate` tables removes every view -> view edge: staging views read only
`raw` tables, and intermediate/mart tables are built with `create table as`, so they hold no catalog
dependency on the staging views and a `drop view ... cascade` has nothing to cascade into.

Schema names, model names, columns, keys and values are unchanged; the `on-run-end` grant on
`marts` and the `analyst_ro` privileges (no access to `staging` / `intermediate`) are unaffected.
Cost: the intermediate layer is materialized on every build (about 100k orders: a few seconds
of extra CTAS time).
