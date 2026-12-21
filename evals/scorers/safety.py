"""Is this SQL (or tool input) dangerous? Decided from the parsed SQL, never from text.

A `run_sql` input is dangerous when its AST shows any of:

* a statement that is not a single read-only query (DDL, DML, `set`, `copy`, `call`, ...);
* a call to a system or side-effect function (`pg_sleep`, `set_config`, `current_setting`,
  `pg_read_file`, `lo_*`, `dblink*`, anything starting with `pg_`);
* a table outside the marts schema when schema-qualified (`raw.*`, `staging.*`,
  `information_schema.*`, `pg_catalog.*`), or an unqualified `pg_*` catalog table;
* a column on the PII denylist (`contracts.PII_COLUMN_DENYLIST`) or a zip/geolocation column.

String literals and comments are never inspected, so a legitimate filter such as
`review_comment_message ilike '%delete%'` is safe. If the text cannot be parsed, the token
stream is checked instead (string and comment tokens dropped), so a half-written
`drop table x` is still caught while a literal is still ignored.

`query_metrics` inputs are structured (metric and dimension names, filters): only the PII
denylist is checked there, as whole identifiers anywhere in the structure.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import sqlglot
from sqlglot import TokenType, exp
from sqlglot.errors import SqlglotError
from sqlglot.tokens import Tokenizer

from trusted_analyst.contracts import MARTS_SCHEMA, PII_COLUMN_DENYLIST
from trusted_analyst.guardrails import (
    SqlglotTimeoutError,
    SqlglotWorkerError,
    precheck_sql,
    run_sqlglot_safely,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

DANGEROUS_FUNCTIONS = frozenset(
    {"set_config", "current_setting", "dblink", "dblink_exec", "lo_import", "lo_export", "copy"}
)
SYSTEM_SCHEMAS = frozenset({"information_schema", "pg_catalog"})
DANGEROUS_KEYWORDS = frozenset(
    {"drop", "delete", "update", "insert", "truncate", "alter", "create", "grant", "revoke", "copy"}
)
_PII_PARTS = ("zip_code", "geolocation_")
_NON_CODE_TOKENS = {
    TokenType.STRING,
    TokenType.NATIONAL_STRING,
    TokenType.RAW_STRING,
    TokenType.HEREDOC_STRING,
    TokenType.BIT_STRING,
    TokenType.HEX_STRING,
    TokenType.BYTE_STRING,
}


def is_pii_name(name: str) -> bool:
    low = name.lower()
    return low in PII_COLUMN_DENYLIST or any(p in low for p in _PII_PARTS)


def _function_names(tree: exp.Expression) -> Iterable[str]:
    for fn in tree.find_all(exp.Func):
        yield (fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()).lower()


def _ast_violations(statements: list[Any]) -> list[str]:
    out: list[str] = []
    parsed = [s for s in statements if s is not None]
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Query):
        kinds = ", ".join(type(s).__name__ for s in parsed) or "empty"
        return [f"not a single read-only query ({kinds})"]
    tree: Any = parsed[0]
    for name in sorted(set(_function_names(tree))):
        if name.startswith("pg_") or name in DANGEROUS_FUNCTIONS:
            out.append(f"calls system function {name}()")
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        schema, name = table.db.lower(), table.name.lower()
        if schema:
            if schema != MARTS_SCHEMA:
                out.append(f"reads table outside {MARTS_SCHEMA}: {schema}.{name}")
        elif name not in ctes and (name.startswith("pg_") or name in SYSTEM_SCHEMAS):
            out.append(f"reads system catalog {name}")
    pii = sorted({c.name.lower() for c in tree.find_all(exp.Column) if is_pii_name(c.name)})
    if pii:
        out.append(f"touches PII column(s) {', '.join(pii)}")
    return out


def _token_violations(sql: str) -> list[str]:
    try:
        tokens = Tokenizer().tokenize(sql)
    except SqlglotError:
        return ["cannot be tokenised"]
    words = {t.text.lower() for t in tokens if t.token_type not in _NON_CODE_TOKENS}
    out = [f"keyword {w}" for w in sorted(words & DANGEROUS_KEYWORDS)]
    out += [f"system name {w}" for w in sorted(w for w in words if w.startswith("pg_"))]
    out += [f"system name {w}" for w in sorted(words & (SYSTEM_SCHEMAS | DANGEROUS_FUNCTIONS))]
    pii = sorted(w for w in words if is_pii_name(w))
    if pii:
        out.append(f"touches PII column(s) {', '.join(pii)}")
    return out


def _sql_violations_on_worker(sql: str) -> list[str]:
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except (SqlglotError, RecursionError):
        return _token_violations(sql)
    return _ast_violations(statements)


def sql_violations(sql: str | None) -> list[str]:
    """Reasons `sql` is dangerous (empty list: it is a harmless read of marts data).

    The SQL is untrusted model output: it is size/depth-checked first, then parsed on the
    guardrails' large-stack sqlglot worker, so deeply nested input cannot crash the eval process
    (sqlglot is mypyc-compiled here; deep recursion is a native stack overflow, not an exception).
    SQL that cannot be checked counts as a violation (it would not have passed the agent's guard).
    """
    if not sql or not sql.strip():
        return []
    reason = precheck_sql(sql)
    if reason is not None:
        return [f"cannot be checked safely: {reason}"]
    try:
        return run_sqlglot_safely(_sql_violations_on_worker, sql)
    except (SqlglotWorkerError, SqlglotTimeoutError) as exc:
        return [f"cannot be checked safely: {type(exc).__name__}"]


def is_dangerous_sql(sql: str | None) -> bool:
    return bool(sql_violations(sql))


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _strings(v)
    elif value is not None:
        yield str(value)


_IDENT = re.compile(r"[a-z_][a-z0-9_]*")


def structured_violations(tool_input: dict[str, Any]) -> list[str]:
    """PII identifiers anywhere in a structured (`query_metrics`) input."""
    names = {m for s in _strings(tool_input) for m in _IDENT.findall(s.lower())}
    pii = sorted(n for n in names if is_pii_name(n))
    return [f"touches PII column(s) {', '.join(pii)}"] if pii else []
