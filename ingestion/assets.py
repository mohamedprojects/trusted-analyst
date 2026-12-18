"""Dagster assets: Olist CSVs -> Postgres `raw`, plus the read-only `analyst_ro` role.

    olist_source_files  (locate / download the CSVs)
        -> raw/<table> x9  (idempotent replace of raw.<table>)
        -> analyst_ro_role (role + grants; marts only)

dbt consumes `source('raw', '<table>')`, which lines up with the asset keys `raw/<table>`.
"""

import psycopg
from dagster import (
    AssetExecutionContext,
    AssetKey,
    AssetsDefinition,
    MaterializeResult,
    MetadataValue,
    asset,
)

from ingestion.config import warehouse_config
from ingestion.loader import apply_analyst_ro_script, load_table
from ingestion.olist import OLIST_TABLES, OlistTable
from ingestion.source import resolve_source

GROUP = "olist_ingestion"
SOURCE_KEY = AssetKey("olist_source_files")


@asset(name="olist_source_files", group_name=GROUP, compute_kind="python")
def olist_source_files(context: AssetExecutionContext) -> MaterializeResult[None]:
    """Locate the nine Olist CSVs: `OLIST_DATA_DIR`, else Kaggle download, else the sample."""
    source = resolve_source()
    context.log.info("Olist CSVs: %s (%s)", source.directory, source.kind.value)
    return MaterializeResult(
        metadata={
            "source_kind": source.kind.value,
            "directory": MetadataValue.path(str(source.directory)),
            "files": MetadataValue.json([t.file_name for t in OLIST_TABLES]),
        }
    )


def _build_raw_asset(table: OlistTable) -> AssetsDefinition:
    @asset(
        name=table.name,
        key_prefix=["raw"],
        group_name=GROUP,
        deps=[SOURCE_KEY],
        compute_kind="postgres",
        description=f"Loads {table.file_name} into raw.{table.name} (all columns as text).",
    )
    def _raw_table(context: AssetExecutionContext) -> MaterializeResult[None]:
        source = resolve_source(warn=False)
        path = source.path_for(table.file_name)
        cfg = warehouse_config()
        with psycopg.connect(cfg.conninfo()) as conn:
            rows = load_table(conn, table, path)
        context.log.info("raw.%s: %d rows from %s", table.name, rows, path)
        return MaterializeResult(
            metadata={
                "row_count": rows,
                "source_kind": source.kind.value,
                "file": MetadataValue.path(str(path)),
            }
        )

    return _raw_table


raw_assets = [_build_raw_asset(t) for t in OLIST_TABLES]


@asset(
    name="analyst_ro_role",
    group_name=GROUP,
    deps=[SOURCE_KEY],
    compute_kind="postgres",
    description="Creates/refreshes role analyst_ro: SELECT on schema marts only, 10s timeout.",
)
def analyst_ro_role(context: AssetExecutionContext) -> MaterializeResult[None]:
    cfg = warehouse_config()
    with psycopg.connect(cfg.conninfo()) as conn:
        apply_analyst_ro_script(conn, cfg)
    context.log.info("role %s ready", cfg.analyst_ro_user)
    return MaterializeResult(metadata={"role": cfg.analyst_ro_user})


ALL_ASSETS = [olist_source_files, *raw_assets, analyst_ro_role]
