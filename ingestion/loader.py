"""Idempotent CSV -> Postgres `raw` loading with psycopg COPY.

Each table is replaced inside a single transaction (`truncate` + `copy`), so readers never see a
half-loaded table and re-running the load yields the same rows. `truncate` (rather than
`drop`) keeps the dbt staging views that depend on the raw tables intact.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

if TYPE_CHECKING:
    from ingestion.config import WarehouseConfig
    from ingestion.olist import OlistTable

RAW_SCHEMA = "raw"
COPY_CHUNK_BYTES = 1 << 20
SQL_DIR = Path(__file__).parent / "sql"
ANALYST_RO_SCRIPT = SQL_DIR / "create_analyst_ro.sql"


class RoleSetupError(RuntimeError):
    """Creating/refreshing analyst_ro failed (message is sanitized: no secrets)."""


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


def ensure_schema(conn: psycopg.Connection[tuple[object, ...]], schema: str = RAW_SCHEMA) -> None:
    """Create the target schema. Call once, before any concurrent `load_table` calls: two
    sessions racing on `create schema if not exists` can fail with a unique violation."""
    with conn.transaction():
        conn.execute(sql.SQL("create schema if not exists {}").format(sql.Identifier(schema)))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(COPY_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


METADATA_TABLE = "_load_metadata"


def write_load_metadata(
    conn: psycopg.Connection[tuple[object, ...]],
    *,
    run_id: str,
    source_kind: str,
    directory: str,
    row_counts: dict[str, int],
    file_sha256_by_name: dict[str, str],
    schema: str = RAW_SCHEMA,
) -> None:
    """Append one provenance row per ingestion run to `raw._load_metadata`.

    Consumers (e.g. the eval harness) read the latest row and can refuse to snapshot fixtures
    when `source_kind = 'sample'`.
    """
    table = sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(METADATA_TABLE))
    with conn.transaction():
        conn.execute(
            sql.SQL(
                "create table if not exists {} ("
                "run_id text primary key, loaded_at timestamptz not null default now(), "
                "source_kind text not null check (source_kind in ('sample', 'local', 'kaggle')), "
                "directory text not null, row_counts jsonb not null, file_sha256 jsonb not null)"
            ).format(table)
        )
        conn.execute(
            sql.SQL(
                "insert into {} (run_id, source_kind, directory, row_counts, file_sha256) "
                "values (%s, %s, %s, %s, %s)"
            ).format(table),
            (
                run_id,
                source_kind,
                directory,
                Jsonb(row_counts),
                Jsonb(file_sha256_by_name),
            ),
        )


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

    Any database error is re-raised as `RoleSetupError` carrying only the SQLSTATE and the SQL
    script's own message: psycopg's original exception can embed statement text and parameters,
    which include the role password.
    """
    try:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "select set_config('ta.analyst_ro_user', %s, true), "
                "set_config('ta.analyst_ro_password', %s, true)",
                (cfg.analyst_ro_user, cfg.analyst_ro_password.get_secret_value()),
            )
            cur.execute(script.read_text(encoding="utf-8"))
    except psycopg.Error as exc:
        primary = exc.diag.message_primary or exc.__class__.__name__
        raise RoleSetupError(
            f"analyst_ro setup failed (sqlstate {exc.sqlstate}): {primary}"
        ) from None
