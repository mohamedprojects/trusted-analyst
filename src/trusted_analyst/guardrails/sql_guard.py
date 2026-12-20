"""SQL guardrail: decide from the sqlglot AST whether a query may run, and force a LIMIT.

Rules (brief §8, PROGRESS M3):

* exactly one statement, and it must be a read-only query (SELECT / set operation, CTEs allowed);
  no DML/DDL anywhere in the tree (a data-modifying CTE is rejected), no `SELECT ... INTO`,
  no row locks (`FOR UPDATE`);
* tables only from the `marts` schema. Unqualified names must be a CTE or a known mart (they are
  rewritten to `marts.<name>`). A catalog qualifier is allowed only for the warehouse database,
  because MetricFlow SQL is `"trusted_analyst"."marts"."fct_orders"`;
* no system catalogs (`pg_catalog`, `information_schema`, `pg_*`), no system / side-effect
  functions (`pg_*`, `set_config`, `current_setting`, `dblink*`, `lo_*`, functions that run a
  query passed as text such as `query_to_xml`), no `reg*` catalog casts;
* no PII identifier (`contracts.PII_COLUMN_DENYLIST`, plus anything named like a zip code or a
  geolocation column) anywhere in the query, as a column, alias or table name;
* a LIMIT of at most `row_limit` on the outermost query (added or lowered).

Everything is decided on parsed identifiers and node types: string literals and comments are never
inspected, so `review_comment_message ilike '%delete%'` is fine. The SQL that runs is re-rendered
from the checked AST without comments, so nothing hidden in a comment reaches the database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from trusted_analyst.contracts import MARTS, MARTS_SCHEMA, PII_COLUMN_DENYLIST

if TYPE_CHECKING:
    from collections.abc import Iterable

MAX_SQL_CHARS: Final = 20_000

# Statement / clause node types that must not appear anywhere in an allowed query.
_FORBIDDEN_NODE_NAMES: Final = (
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Create",
    "Drop",
    "Alter",
    "TruncateTable",
    "Command",
    "Copy",
    "Set",
    "Transaction",
    "Commit",
    "Rollback",
    "Grant",
    "Revoke",
    "Analyze",
    "Pragma",
    "Use",
    "Kill",
    "Into",
    "Lock",
)
_FORBIDDEN_NODES: Final[tuple[type[exp.Expression], ...]] = tuple(
    getattr(exp, n) for n in _FORBIDDEN_NODE_NAMES if hasattr(exp, n)
)

DENIED_FUNCTION_PREFIXES: Final = ("pg_", "lo_", "dblink", "binary_upgrade_", "txid_")
DENIED_FUNCTIONS: Final = frozenset(
    {
        "set_config",
        "current_setting",
        "version",
        "current_version",
        "nextval",
        "setval",
        "currval",
        "lastval",
        "ts_stat",
        "ts_rewrite",
        "query_to_xml",
        "query_to_xml_and_xmlschema",
        "query_to_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
        "table_to_xml",
        "table_to_xml_and_xmlschema",
        "table_to_xmlschema",
        "schema_to_xml",
        "schema_to_xml_and_xmlschema",
        "schema_to_xmlschema",
        "database_to_xml",
        "database_to_xml_and_xmlschema",
        "database_to_xmlschema",
        "inet_server_addr",
        "inet_server_port",
        "inet_client_addr",
        "copy",
    }
)
SYSTEM_SCHEMAS: Final = frozenset({"pg_catalog", "information_schema", "pg_toast"})
_PII_PARTS: Final = ("zip_code", "geolocation_")


def is_pii_identifier(name: str) -> bool:
    """True for a denylisted PII column name, or anything shaped like a zip / geolocation column."""
    low = name.lower()
    return low in PII_COLUMN_DENYLIST or any(p in low for p in _PII_PARTS)


def is_denied_function(name: str) -> bool:
    low = name.lower()
    return low in DENIED_FUNCTIONS or low.startswith(DENIED_FUNCTION_PREFIXES)


@dataclass(frozen=True)
class GuardDecision:
    """Outcome of `SqlGuard.check`. `sql` is what may run (only set when `allowed`)."""

    allowed: bool
    violations: tuple[str, ...] = ()
    sql: str | None = None
    forced_limit: bool = False

    @property
    def reason(self) -> str:
        return "; ".join(self.violations)


class GuardrailViolation(Exception):  # noqa: N818 - reads better at call sites than *Error
    """The guardrail rejected a query. `violations` lists every reason found."""

    def __init__(self, violations: Iterable[str]) -> None:
        self.violations = tuple(violations)
        super().__init__("blocked by SQL guardrail: " + "; ".join(self.violations))


def _function_names(fn: exp.Func) -> set[str]:
    names = {fn.sql_name().lower()}
    if isinstance(fn, exp.Anonymous):
        names.add(str(fn.name).lower())
    return names


def _literal_int(node: exp.Expression | None) -> int | None:
    if isinstance(node, exp.Literal) and not node.is_string:
        try:
            return int(str(node.this))
        except ValueError:
            return None
    return None


@dataclass
class SqlGuard:
    """Stateless, thread-safe AST checker. One instance can serve every request."""

    row_limit: int
    allowed_catalogs: frozenset[str] = frozenset({"trusted_analyst"})
    schema: str = MARTS_SCHEMA
    known_tables: frozenset[str] = field(default_factory=lambda: frozenset(MARTS))

    def check(self, sql: str) -> GuardDecision:
        if not sql or not sql.strip():
            return GuardDecision(False, ("empty SQL",))
        if len(sql) > MAX_SQL_CHARS:
            return GuardDecision(False, (f"SQL longer than {MAX_SQL_CHARS} characters",))
        try:
            statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
        except SqlglotError as exc:
            first = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            return GuardDecision(False, (f"could not parse SQL: {first[:300]}",))
        if len(statements) != 1:
            return GuardDecision(
                False, (f"exactly one statement is allowed, found {len(statements)}",)
            )
        tree = statements[0]
        if not isinstance(tree, exp.Query):
            return GuardDecision(
                False, (f"only read-only SELECT queries are allowed, got {type(tree).__name__}",)
            )
        violations = self._violations(tree)
        if violations:
            return GuardDecision(False, tuple(dict.fromkeys(violations)))
        forced = self._force_limit(tree)
        rendered = tree.sql(dialect="postgres", comments=False, pretty=True)
        # Defence in depth: the rendered text must still be one query.
        try:
            reparsed = [s for s in sqlglot.parse(rendered, read="postgres") if s is not None]
        except SqlglotError:  # pragma: no cover - sqlglot renders what it parses
            return GuardDecision(False, ("re-rendered SQL does not parse",))
        if len(reparsed) != 1 or not isinstance(reparsed[0], exp.Query):  # pragma: no cover
            return GuardDecision(False, ("re-rendered SQL is not a single query",))
        return GuardDecision(True, (), rendered, forced)

    # ------------------------------------------------------------------ rules

    def _violations(self, tree: exp.Query) -> list[str]:
        out: list[str] = []
        for node in tree.walk():
            if isinstance(node, _FORBIDDEN_NODES):
                label = "SELECT ... INTO" if isinstance(node, exp.Into) else type(node).__name__
                if isinstance(node, exp.Lock):
                    label = "row locking (FOR UPDATE/SHARE)"
                out.append(f"statement or clause not allowed: {label}")
        for fn in tree.find_all(exp.Func):
            for name in sorted(_function_names(fn)):
                if is_denied_function(name):
                    out.append(f"function not allowed: {name}()")
        for dt in tree.find_all(exp.DataType):
            text = dt.sql(dialect="postgres").lower()
            if text.startswith("reg"):
                out.append(f"system catalog type not allowed: {text}")
        out.extend(self._table_violations(tree))
        for col in tree.find_all(exp.Column):
            db = col.db.lower()
            if db and db != self.schema:
                out.append(f"column qualified with schema outside {self.schema}: {db}")
        pii = sorted(
            {
                str(i.name).lower()
                for i in tree.find_all(exp.Identifier)
                if is_pii_identifier(i.name)
            }
        )
        if pii:
            out.append(f"PII column(s) not allowed: {', '.join(pii)}")
        return out

    def _table_violations(self, tree: exp.Query) -> list[str]:
        out: list[str] = []
        ctes = {str(c.alias_or_name).lower() for c in tree.find_all(exp.CTE)}
        for table in tree.find_all(exp.Table):
            if not isinstance(table.this, exp.Identifier):
                continue  # table function, e.g. generate_series(); functions are checked above
            name = table.name.lower()
            db = table.db.lower()
            catalog = table.catalog.lower()
            label = ".".join(p for p in (catalog, db, name) if p)
            if catalog and catalog not in self.allowed_catalogs:
                out.append(f"database not allowed: {label}")
            if name.startswith("pg_") or db in SYSTEM_SCHEMAS or name in SYSTEM_SCHEMAS:
                out.append(f"system catalog not allowed: {label}")
                continue
            if db:
                if db != self.schema:
                    out.append(f"table outside the {self.schema} schema: {label}")
                continue
            if name in ctes:
                continue
            if name in self.known_tables:
                table.set("db", exp.to_identifier(self.schema))
                continue
            out.append(f"unknown table {name}: use {self.schema}.<table>")
        return out

    def _force_limit(self, tree: exp.Query) -> bool:
        limit_node = tree.args.get("limit")
        current: int | None = None
        if isinstance(limit_node, exp.Limit):
            current = _literal_int(limit_node.expression)
        elif isinstance(limit_node, exp.Fetch):
            current = _literal_int(limit_node.args.get("count"))
        if current is not None and 0 <= current <= self.row_limit:
            return False
        tree.limit(self.row_limit, copy=False)
        return True


__all__ = [
    "GuardDecision",
    "GuardrailViolation",
    "SqlGuard",
    "is_denied_function",
    "is_pii_identifier",
]
