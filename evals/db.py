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
