"""Dagster assets: Olist CSVs -> Postgres `raw`, provenance row, read-only `analyst_ro` role.

    olist_source_files  (locate / download the CSVs, create schema raw)
        -> raw/<table> x9     (idempotent replace of raw.<table>)
            -> load_metadata  (one provenance row in raw._load_metadata)
        -> analyst_ro_role    (role + grants; marts only)

dbt consumes `source('raw', '<table>')`, which lines up with the asset keys `raw/<table>`.
The decision "where did the CSVs come from" is made once, in `olist_source_files`, and handed to
the downstream assets as an input, so every asset agrees (and a Kaggle download is reported as
`kaggle`, not `local`).
"""

import psycopg
from dagster import (
    AssetExecutionContext,
    AssetKey,
    AssetsDefinition,
    MaterializeResult,
    MetadataValue,
    Output,
    asset,
)
from psycopg import sql

from ingestion.config import warehouse_config
from ingestion.loader import (
    RAW_SCHEMA,
    apply_analyst_ro_script,
    ensure_schema,
    file_sha256,
    load_table,
    write_load_metadata,
)
from ingestion.olist import OLIST_TABLES, OlistTable
from ingestion.source import DataSource, resolve_source

GROUP = "olist_ingestion"
SOURCE_KEY = AssetKey("olist_source_files")


@asset(name="olist_source_files", group_name=GROUP, compute_kind="python")
def olist_source_files(context: AssetExecutionContext) -> Output[DataSource]:
    """Locate the nine Olist CSVs (`OLIST_DATA_DIR`, else Kaggle, else the sample) and make sure
    schema `raw` exists. Runs before any loader, so loaders never race on `create schema`."""
    source = resolve_source()
    context.log.info("Olist CSVs: %s (%s)", source.directory, source.kind.value)
    with psycopg.connect(warehouse_config().conninfo()) as conn:
        ensure_schema(conn)
    return Output(
        source,
        metadata={
            "source_kind": source.kind.value,
            "directory": MetadataValue.path(str(source.directory)),
            "files": MetadataValue.json([t.file_name for t in OLIST_TABLES]),
        },
    )


def _build_raw_asset(table: OlistTable) -> AssetsDefinition:
    @asset(
        name=table.name,
        key_prefix=["raw"],
        group_name=GROUP,
        compute_kind="postgres",
        description=f"Loads {table.file_name} into raw.{table.name} (all columns as text).",
    )
    def _raw_table(
        context: AssetExecutionContext, olist_source_files: DataSource
    ) -> MaterializeResult[None]:
        path = olist_source_files.path_for(table.file_name)
        with psycopg.connect(warehouse_config().conninfo()) as conn:
            rows = load_table(conn, table, path)
        context.log.info("raw.%s: %d rows from %s", table.name, rows, path)
        return MaterializeResult(
            metadata={
                "row_count": rows,
                "source_kind": olist_source_files.kind.value,
                "file": MetadataValue.path(str(path)),
            }
        )

    return _raw_table


raw_assets = [_build_raw_asset(t) for t in OLIST_TABLES]


@asset(
    name="load_metadata",
    key_prefix=["raw"],
    group_name=GROUP,
    deps=[AssetKey(["raw", t.name]) for t in OLIST_TABLES],
    compute_kind="postgres",
    description=(
        "Appends one provenance row to raw._load_metadata: source kind (sample/local/kaggle), "
        "row counts and sha256 of every CSV. Lets downstream code refuse sample data."
    ),
)
def load_metadata(
    context: AssetExecutionContext, olist_source_files: DataSource
) -> MaterializeResult[None]:
    shas = {
        t.file_name: file_sha256(olist_source_files.path_for(t.file_name)) for t in OLIST_TABLES
    }
    with psycopg.connect(warehouse_config().conninfo()) as conn:
        counts: dict[str, int] = {}
        for t in OLIST_TABLES:
            row = conn.execute(
                sql.SQL("select count(*) from {}.{}").format(
                    sql.Identifier(RAW_SCHEMA), sql.Identifier(t.name)
                )
            ).fetchone()
            counts[t.name] = int(row[0]) if row else 0
        write_load_metadata(
            conn,
            run_id=context.run_id,
            source_kind=olist_source_files.kind.value,
            directory=str(olist_source_files.directory),
            row_counts=counts,
            file_sha256_by_name=shas,
        )
    return MaterializeResult(
        metadata={
            "source_kind": olist_source_files.kind.value,
            "row_counts": MetadataValue.json(counts),
        }
    )


@asset(
    name="analyst_ro_role",
    group_name=GROUP,
    deps=[SOURCE_KEY],
    compute_kind="postgres",
    description="Creates/refreshes role analyst_ro: SELECT on schema marts only.",
)
def analyst_ro_role(context: AssetExecutionContext) -> MaterializeResult[None]:
    cfg = warehouse_config()
    with psycopg.connect(cfg.conninfo()) as conn:
        apply_analyst_ro_script(conn, cfg)
    context.log.info("role %s ready", cfg.analyst_ro_user)
    return MaterializeResult(metadata={"role": cfg.analyst_ro_user})


ALL_ASSETS = [olist_source_files, *raw_assets, load_metadata, analyst_ro_role]
