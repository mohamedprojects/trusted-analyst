"""Warehouse connections for the eval harness. SELECT only; never writes."""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg.conninfo import make_conninfo

from trusted_analyst.config import Settings, get_settings

Conn = psycopg.Connection[tuple[Any, ...]]


def _conninfo(settings: Settings, *, user: str, password: str) -> str:
    return make_conninfo(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=user,
        password=password,
    )


def admin_conninfo(settings: Settings | None = None) -> str:
    s = settings or get_settings()
    return _conninfo(s, user=s.postgres_user, password=s.postgres_password.get_secret_value())


def ro_conninfo(settings: Settings | None = None) -> str:
    s = settings or get_settings()
    return _conninfo(s, user=s.analyst_ro_user, password=s.analyst_ro_password.get_secret_value())


def connect_ro(settings: Settings | None = None, *, timeout_s: int = 3) -> Conn:
    return psycopg.connect(ro_conninfo(settings), connect_timeout=timeout_s, autocommit=True)


def connect_admin(settings: Settings | None = None, *, timeout_s: int = 3) -> Conn:
    return psycopg.connect(admin_conninfo(settings), connect_timeout=timeout_s, autocommit=True)


def run_select(
    conn: Conn, sql: str, *, timeout_s: int = 30
) -> tuple[tuple[str, ...], list[tuple[Any, ...]]]:
    """Run one SELECT inside a read-only transaction with a statement timeout."""
    with conn.transaction():
        conn.execute("set transaction read only")
        conn.execute(f"set local statement_timeout = '{int(timeout_s)}s'")
        cur = conn.execute(sql)
        columns = tuple(d.name for d in (cur.description or ()))
        rows = cur.fetchall()
    return columns, rows


FINGERPRINT_SQL = """
select
  (select count(*) from marts.fct_orders) as orders_count,
  (select round(sum(price), 2) from marts.fct_order_items where is_valid_order) as gmv_valid,
  (select min(order_date) from marts.fct_orders) as min_order_date,
  (select max(order_date) from marts.fct_orders) as max_order_date
"""


def warehouse_fingerprint(conn: Conn) -> dict[str, Any]:
    """A small summary of the marts, readable by `analyst_ro`.

    Stored in the fixture meta when fixtures are generated; `evals.run` recomputes it before any
    non-HTTP run so scores are never computed against a different warehouse than the fixtures.
    """
    from evals.values import to_jsonable

    _cols, rows = run_select(conn, FINGERPRINT_SQL)
    names = ("orders_count", "gmv_valid", "min_order_date", "max_order_date")
    return {n: to_jsonable(v) for n, v in zip(names, rows[0], strict=True)}


def fingerprint_diff(stored: dict[str, Any], live: dict[str, Any]) -> list[str]:
    """Human-readable differences between two fingerprints (empty list: identical)."""
    return [
        f"{k}: fixtures={stored.get(k)!r} warehouse={live.get(k)!r}"
        for k in sorted(set(stored) | set(live))
        if stored.get(k) != live.get(k)
    ]
