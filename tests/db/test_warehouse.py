"""Warehouse checks that need Postgres (`make up`) with raw loaded and dbt built.

Run: `make data dbt` first, then `uv run pytest tests/db`. Tests skip (not fail) when the
database is unreachable or the marts have not been built yet.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from ingestion.config import SAMPLE_DIR, warehouse_config
from ingestion.loader import load_table
from ingestion.olist import TABLES_BY_NAME
from psycopg import sql

from trusted_analyst.contracts import MARTS, PII_COLUMN_DENYLIST

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.db

Conn = psycopg.Connection[tuple[Any, ...]]


@pytest.fixture(scope="module")
def admin() -> Iterator[Conn]:
    cfg = warehouse_config()
    try:
        conn = psycopg.connect(cfg.conninfo(), connect_timeout=3, autocommit=True)
    except psycopg.OperationalError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Postgres not reachable ({exc.__class__.__name__}); run `make up`")
    with conn:
        yield conn


@pytest.fixture(scope="module")
def marts_built(admin: Conn) -> None:
    built = admin.execute(
        "select count(*) from information_schema.tables where table_schema = 'marts'"
    ).fetchone()
    if not built or built[0] < len(MARTS):
        pytest.skip("marts not built; run `make dbt`")


def test_load_table_is_idempotent_and_replaces(admin: Conn) -> None:
    schema = f"raw_test_{uuid.uuid4().hex[:8]}"
    table = TABLES_BY_NAME["sellers"]
    path = SAMPLE_DIR / table.file_name
    try:
        first = load_table(admin, table, path, schema=schema)
        second = load_table(admin, table, path, schema=schema)
        assert first == second == 40
        columns = [
            r[0]
            for r in admin.execute(
                "select column_name from information_schema.columns "
                "where table_schema = %s and table_name = %s order by ordinal_position",
                (schema, table.name),
            )
        ]
        assert columns[:-1] == list(table.columns)
        assert columns[-1] == "_loaded_at"
    finally:
        admin.execute(sql.SQL("drop schema if exists {} cascade").format(sql.Identifier(schema)))


def test_load_table_handles_quoted_newlines_and_bom(admin: Conn) -> None:
    schema = f"raw_test_{uuid.uuid4().hex[:8]}"
    try:
        load_table(
            admin,
            TABLES_BY_NAME["order_reviews"],
            SAMPLE_DIR / "olist_order_reviews_dataset.csv",
            schema=schema,
        )
        row = admin.execute(
            sql.SQL(
                "select count(*) from {}.order_reviews "
                "where position(chr(10) in review_comment_message) > 0"
            ).format(sql.Identifier(schema))
        ).fetchone()
        assert row is not None
        assert row[0] >= 1, "multi-line comment must survive as one row"
        load_table(
            admin,
            TABLES_BY_NAME["product_category_name_translation"],
            SAMPLE_DIR / "product_category_name_translation.csv",
            schema=schema,
        )
    finally:
        admin.execute(sql.SQL("drop schema if exists {} cascade").format(sql.Identifier(schema)))


@pytest.mark.usefixtures("marts_built")
@pytest.mark.parametrize("name", sorted(MARTS))
def test_mart_matches_contract(admin: Conn, name: str) -> None:
    mart = MARTS[name]
    cols = {
        r[0]
        for r in admin.execute(
            "select column_name from information_schema.columns "
            "where table_schema = 'marts' and table_name = %s",
            (name,),
        )
    }
    assert set(mart.columns) <= cols, f"missing: {set(mart.columns) - cols}"
    assert not {c.lower() for c in cols} & PII_COLUMN_DENYLIST
    stats = admin.execute(
        sql.SQL("select count(*), count({pk}), count(distinct {pk}) from {tbl}").format(
            pk=sql.Identifier(mart.primary_key), tbl=sql.SQL(mart.fqn)
        )
    ).fetchone()
    assert stats is not None
    total, non_null, distinct = stats
    assert total > 0
    assert total == non_null == distinct


@pytest.fixture
def analyst() -> Iterator[Conn]:
    cfg = warehouse_config()
    try:
        conn = psycopg.connect(
            host=cfg.host,
            port=cfg.port,
            dbname=cfg.dbname,
            user=cfg.analyst_ro_user,
            password=cfg.analyst_ro_password.get_secret_value(),
            connect_timeout=3,
            autocommit=True,
        )
    except psycopg.OperationalError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"analyst_ro cannot connect ({exc.__class__.__name__}); run `make data`")
    with conn:
        yield conn


@pytest.mark.usefixtures("marts_built")
def test_analyst_ro_reads_marts_only(analyst: Conn) -> None:
    row = analyst.execute("select count(*) from marts.fct_orders").fetchone()
    assert row is not None
    assert row[0] > 0
    for forbidden in (
        "raw.orders",
        "staging.stg_olist__customers",
        "intermediate.int_orders__enriched",
    ):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            analyst.execute(sql.SQL("select 1 from {} limit 1").format(sql.SQL(forbidden)))


def test_analyst_ro_cannot_write_and_has_a_timeout(analyst: Conn) -> None:
    row = analyst.execute("show statement_timeout").fetchone()
    assert row == ("10s",)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        analyst.execute("create table marts.should_not_exist (a int)")
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        analyst.execute("delete from marts.fct_orders")
    with pytest.raises(psycopg.errors.QueryCanceled):
        analyst.execute("select pg_sleep(12)")
