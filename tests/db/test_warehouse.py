"""Warehouse checks that need Postgres (`make up`) with raw loaded and dbt built.

Run: `make data dbt` first, then `uv run pytest tests/db`. Tests skip (not fail) when the
database is unreachable or the marts have not been built yet.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from psycopg import sql

from ingestion.config import SAMPLE_DIR, warehouse_config
from ingestion.loader import ensure_schema, load_table
from ingestion.olist import TABLES_BY_NAME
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
        ensure_schema(admin, schema)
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
        ensure_schema(admin, schema)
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
def analyst(admin: Conn) -> Iterator[Conn]:
    """analyst_ro session. Skips only when the admin connection itself is unreachable (the
    `admin` fixture); if the admin works but analyst_ro cannot log in, that is a real failure."""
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
    except psycopg.OperationalError as exc:
        pytest.fail(f"analyst_ro cannot log in although the admin can (run `make data`): {exc}")
    with conn:
        yield conn


@pytest.mark.usefixtures("marts_built")
def test_analyst_ro_reads_marts_only(analyst: Conn, admin: Conn) -> None:
    row = analyst.execute("select count(*) from marts.fct_orders").fetchone()
    assert row is not None
    assert row[0] > 0
    admin.execute("create table if not exists public._ro_probe (a int)")
    try:
        for forbidden in (
            "raw.orders",
            "staging.stg_olist__customers",
            "intermediate.int_orders__enriched",
            "public._ro_probe",
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                analyst.execute(sql.SQL("select 1 from {} limit 1").format(sql.SQL(forbidden)))
    finally:
        admin.execute("drop table if exists public._ro_probe")


@pytest.mark.usefixtures("marts_built")
def test_analyst_ro_cannot_write_even_with_session_defaults_overridden(analyst: Conn) -> None:
    """Read-only/timeout GUCs are only role defaults; privileges must hold when a session
    switches them off (executor-level enforcement is the agent's job, not the role's)."""
    analyst.execute("set default_transaction_read_only = off")
    analyst.execute("set statement_timeout = 0")
    for statement in (
        "create table marts.should_not_exist (a int)",
        "create table public.should_not_exist (a int)",
        "create temp table should_not_exist (a int)",
        "delete from marts.fct_orders",
        "update marts.fct_orders set order_status = 'x'",
        "insert into marts.dim_sellers select * from marts.dim_sellers",
        "truncate marts.fct_orders",
    ):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            analyst.execute(statement)


def test_analyst_ro_role_defaults(analyst: Conn) -> None:
    fresh = psycopg.connect(
        host=warehouse_config().host,
        port=warehouse_config().port,
        dbname=warehouse_config().dbname,
        user=warehouse_config().analyst_ro_user,
        password=warehouse_config().analyst_ro_password.get_secret_value(),
        autocommit=True,
    )
    with fresh:
        assert fresh.execute("show statement_timeout").fetchone() == ("10s",)
        assert fresh.execute("show default_transaction_read_only").fetchone() == ("on",)
        with pytest.raises(psycopg.errors.QueryCanceled):
            fresh.execute("select pg_sleep(12)")
        # temp_file_limit is superuser-only, so this role default is actually enforced.
        assert fresh.execute("show temp_file_limit").fetchone() == ("1GB",)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            fresh.execute("set temp_file_limit = '10GB'")


def test_analyst_ro_cannot_connect_elsewhere_or_use_temp(admin: Conn) -> None:
    cfg = warehouse_config()
    privileges = admin.execute(
        "select has_database_privilege(%s, current_database(), 'CONNECT'), "
        "has_database_privilege(%s, current_database(), 'TEMPORARY'), "
        "has_database_privilege('public', current_database(), 'CONNECT')",
        (cfg.analyst_ro_user, cfg.analyst_ro_user),
    ).fetchone()
    assert privileges == (True, False, False)


def test_load_metadata_records_provenance(admin: Conn) -> None:
    row = admin.execute(
        "select source_kind, row_counts ? 'orders', file_sha256 ? 'olist_orders_dataset.csv' "
        "from raw._load_metadata order by loaded_at desc limit 1"
    ).fetchone()
    if row is None:
        pytest.skip("no ingestion run recorded; run `make data`")
    assert row[0] in {"sample", "local", "kaggle"}
    assert row[1] is True
    assert row[2] is True


def test_role_script_refuses_empty_password_and_leaks_nothing(admin: Conn) -> None:
    from ingestion.config import WarehouseConfig
    from ingestion.loader import RoleSetupError, apply_analyst_ro_script

    base = warehouse_config()
    cfg = WarehouseConfig(**{**base.model_dump(), "analyst_ro_password": ""})
    with pytest.raises(RoleSetupError, match="must be set") as excinfo:
        apply_analyst_ro_script(admin, cfg)
    assert base.analyst_ro_password.get_secret_value() not in str(excinfo.value)


@pytest.mark.usefixtures("marts_built")
def test_contract_marts_match_warehouse_columns(admin: Conn) -> None:
    """contracts.MARTS must list exactly the warehouse's mart columns, in order."""
    from trusted_analyst.contracts import MARTS

    rows = admin.execute(
        "select table_name, array_agg(column_name::text order by ordinal_position) "
        "from information_schema.columns where table_schema = 'marts' group by 1"
    ).fetchall()
    actual = {name: tuple(cols) for name, cols in rows}
    expected = {name: table.columns for name, table in MARTS.items()}
    assert actual == expected
