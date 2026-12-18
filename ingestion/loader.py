"""Idempotent CSV -> Postgres `raw` loading with psycopg COPY.

Each table is replaced inside a single transaction (`truncate` + `copy`), so readers never see a
half-loaded table and re-running the load yields the same rows. `truncate` (rather than
`drop`) keeps the dbt staging views that depend on the raw tables intact.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

from psycopg import sql

if TYPE_CHECKING:
    import psycopg

    from ingestion.config import WarehouseConfig
    from ingestion.olist import OlistTable

RAW_SCHEMA = "raw"
COPY_CHUNK_BYTES = 1 << 20
SQL_DIR = Path(__file__).parent / "sql"
ANALYST_RO_SCRIPT = SQL_DIR / "create_analyst_ro.sql"


class HeaderMismatchError(ValueError):
    """The CSV header differs from the expected Olist columns."""


def read_header(path: Path) -> list[str]:
    """First CSV row; tolerates the UTF-8 BOM the Kaggle translation file ships with."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return next(csv.reader(fh), [])


def validate_header(table: OlistTable, header: list[str]) -> None:
    expected = list(table.columns)
    if [h.strip() for h in header] != expected:
        raise HeaderMismatchError(
            f"{table.file_name}: header {header} does not match expected {expected}"
        )


def create_table_sql(table: OlistTable, schema: str = RAW_SCHEMA) -> sql.Composed:
    cols = sql.SQL(", ").join(sql.SQL("{} text").format(sql.Identifier(c)) for c in table.columns)
    return sql.SQL(
        "create table if not exists {}.{} ({}, _loaded_at timestamptz not null default now())"
    ).format(sql.Identifier(schema), sql.Identifier(table.name), cols)


def load_table(
    conn: psycopg.Connection[tuple[object, ...]],
    table: OlistTable,
    path: Path,
    schema: str = RAW_SCHEMA,
) -> int:
    """Replace `<schema>.<table>` with the contents of `path`; returns the loaded row count."""
    validate_header(table, read_header(path))
    target = sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(table.name))
    columns = sql.SQL(", ").join(sql.Identifier(c) for c in table.columns)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(sql.SQL("create schema if not exists {}").format(sql.Identifier(schema)))
        cur.execute(create_table_sql(table, schema))
        cur.execute(sql.SQL("truncate table {}").format(target))
        copy_stmt = sql.SQL(
            "copy {} ({}) from stdin with (format csv, header true, encoding 'UTF8')"
        ).format(target, columns)
        with cur.copy(copy_stmt) as copy, path.open("rb") as fh:
            while chunk := fh.read(COPY_CHUNK_BYTES):
                copy.write(chunk)
        cur.execute(sql.SQL("select count(*) from {}").format(target))
        row = cur.fetchone()
    return int(row[0]) if row else 0  # type: ignore[call-overload]


def apply_analyst_ro_script(
    conn: psycopg.Connection[tuple[object, ...]],
    cfg: WarehouseConfig,
    script: Path = ANALYST_RO_SCRIPT,
) -> None:
    """Create/refresh the read-only `analyst_ro` role. Safe to re-run.

    The role name and password reach the script as custom settings (`ta.analyst_ro_user`,
    `ta.analyst_ro_password`) so the same file also works from psql:
    `PGOPTIONS="-c ta.analyst_ro_password=..." psql -f create_analyst_ro.sql`.
    """
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "select set_config('ta.analyst_ro_user', %s, true), "
            "set_config('ta.analyst_ro_password', %s, true)",
            (cfg.analyst_ro_user, cfg.analyst_ro_password.get_secret_value()),
        )
        cur.execute(script.read_text(encoding="utf-8"))
