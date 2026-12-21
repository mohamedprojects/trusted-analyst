"""SQL guardrail: decide from the sqlglot AST whether a query may run, and force a LIMIT.

Rules (brief §8, PROGRESS M3):

* every sqlglot call on untrusted SQL (tokenize, parse, walk, qualify, render) runs on a
  large-stack worker thread (`safe_sqlglot.run_sqlglot_safely`): sqlglot is mypyc-compiled and
  deep syntax trees would otherwise overflow the native stack. Inputs are bounded to 20,000
  characters and 5,000 tokens; nesting deeper than `MAX_NESTING` is rejected early as defence in
  depth (the worker stack, not this list of constructs, is what makes parsing safe);
* exactly one statement, and it must be a read-only query (SELECT / set operation, CTEs allowed,
  `WITH RECURSIVE` not); no DML/DDL anywhere in the tree (a data-modifying CTE is rejected), no
  `SELECT ... INTO`, no row locks (`FOR UPDATE`), no `OPERATOR(...)` syntax;
* tables only from the `marts` schema. Unqualified names must be a CTE or a known mart (they are
  rewritten to `marts.<name>`). A catalog qualifier is allowed only for the warehouse database,
  because MetricFlow SQL is `"trusted_analyst"."marts"."fct_orders"`;
* no system catalogs (`pg_catalog`, `information_schema`, `pg_*`);
* every column must resolve (sqlglot `qualify` against the mart columns): a qualified name must
  be a real column of its table, CTE or subquery, so attribute-notation function calls
  (`o.to_jsonb`) and pseudo-columns (`user`, `current_role`) are rejected. Whole-row references
  (`select o`, `row_to_json(o)`, `(o).col`) are rejected, and so are table aliases that equal a
  column name;
* functions are ALLOWLISTED (aggregates, window, math, string, date/time, conditional, array/json
  accessors). Schema-qualified calls (`pg_catalog.lower`) are rejected. `lpad`/`rpad` need a
  literal length of at most 10,000. `generate_series` is allowed once per query, with integer
  literal bounds producing at most 100,000 rows;
* cast target types are ALLOWLISTED (numbers, text, dates/times, interval, boolean, json, uuid and
  arrays of those). Schema-qualified, user-defined and `reg*` types are rejected;
* no PII identifier (`contracts.PII_COLUMN_DENYLIST`, plus anything named like a zip code or a
  geolocation column) anywhere in the query; `*` and `t.*` are expanded against the mart
  columns for the same check;
* a LIMIT of at most `row_limit` on the outermost query (added or lowered). `FETCH ... WITH TIES`
  and `PERCENT` are rejected: they cannot be bounded by lowering a number and an outer wrapper
  cannot guarantee their order (use rank() / row_number() instead).

The executor adds the runtime bounds (server-side cursor, per-query deadline, capped cells).

Everything is decided on parsed identifiers and node types: string literals and comments are never
inspected, so `review_comment_message ilike '%delete%'` is fine. The SQL that runs is re-rendered
from the checked AST without comments, so nothing hidden in a comment reaches the database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

import sqlglot
from sqlglot import TokenType, exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify

from trusted_analyst.contracts import MARTS, MARTS_SCHEMA, PII_COLUMN_DENYLIST
from trusted_analyst.guardrails.safe_sqlglot import (
    SqlglotTimeoutError,
    SqlglotWorkerError,
    run_sqlglot_safely,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

MAX_SQL_CHARS: Final = 20_000
MAX_SQL_TOKENS: Final = 5_000
MAX_NESTING: Final = 64
# sqlglot's parse time is exponential in nested square brackets (array subscripts and
# `ARRAY[...]` literals): about 2x per level, ~30 s at depth 20 on Linux. Nothing else measured
# grows like that (see tests/unit/guardrails/test_round3_regressions.py). Analytics SQL never
# needs more than a level or two.
MAX_BRACKET_NESTING: Final = 4
MAX_GENERATE_SERIES_ROWS: Final = 100_000
MAX_PAD_LENGTH: Final = 10_000

# Structural caps, checked BEFORE column resolution (sqlglot `qualify` is superlinear in joins
# and scopes). The dev golden SQL and every MetricFlow compile peak at 4 table references,
# 2 joins, 6 SELECTs, 5 subqueries, 2 CTEs, 3 stars and no NATURAL / USING joins or set
# operations: the caps leave at least 2x (usually far more) headroom.
STRUCTURE_CAPS: Final[Mapping[str, int]] = {
    "table references": 32,
    "joins": 16,
    "USING joins": 4,
    "SELECTs": 32,
    "subqueries": 16,
    "CTEs": 16,
    "set operations (UNION / INTERSECT / EXCEPT)": 16,
    "* expansions": 8,
}

_OPENERS: Final = frozenset({TokenType.L_PAREN, TokenType.L_BRACKET, TokenType.CASE})
_CLOSERS: Final = frozenset({TokenType.R_PAREN, TokenType.R_BRACKET, TokenType.END})
_UNARY: Final = frozenset({TokenType.NOT, TokenType.DASH, TokenType.PLUS, TokenType.TILDE})
_POSTGRES: Final = Dialect.get_or_raise("postgres")


def precheck_sql(sql: str) -> str | None:
    """Bounds that must hold BEFORE sqlglot parses `sql`; None when the text may be parsed.

    Tokenizing runs on the large-stack sqlglot worker like all other sqlglot work.
    """
    if not sql or not sql.strip():
        return "empty SQL"
    if len(sql) > MAX_SQL_CHARS:
        return f"SQL longer than {MAX_SQL_CHARS} characters"
    try:
        return run_sqlglot_safely(_precheck_tokens, sql)
    except SqlglotWorkerError as exc:
        return f"could not tokenize SQL: {exc.kind}"


def _precheck_tokens(sql: str) -> str | None:
    """Token-level checks (runs on a sqlglot worker).

    Returns the rejection reason, or None when the text is safe to hand to the parser. sqlglot's
    parser recurses once per nesting level and can overflow the native stack (a process crash,
    not an exception) on inputs like 1,000 chained NOTs or a few hundred nested parentheses.
    Nesting is measured on tokens: every open paren, bracket or CASE, plus every unary operator
    chained in front of it, adds one level. Real analytics SQL stays far below `MAX_NESTING`.
    This is defence in depth: the large worker stack is what makes deep inputs safe.
    """
    if not sql or not sql.strip():
        return "empty SQL"
    if len(sql) > MAX_SQL_CHARS:
        return f"SQL longer than {MAX_SQL_CHARS} characters"
    try:
        tokens = _POSTGRES.tokenize(sql)
    except (SqlglotError, RecursionError, ValueError) as exc:
        return f"could not tokenize SQL: {type(exc).__name__}"
    if len(tokens) > MAX_SQL_TOKENS:
        return f"SQL has more than {MAX_SQL_TOKENS} tokens"
    stack: list[int] = []  # unary-chain length in front of each open level
    carried = 0  # sum(stack)
    run = 0  # current chain of unary operators
    brackets = 0  # current square-bracket depth
    for token in tokens:
        kind = token.token_type
        if kind is TokenType.L_BRACKET:
            brackets += 1
            if brackets > MAX_BRACKET_NESTING:
                return f"square brackets nested more than {MAX_BRACKET_NESTING} levels deep"
        elif kind is TokenType.R_BRACKET:
            brackets = max(0, brackets - 1)
        if kind in _UNARY:
            run += 1
        elif kind in _OPENERS:
            stack.append(run)
            carried += run
            run = 0
        elif kind in _CLOSERS:
            if stack:
                carried -= stack.pop()
            run = 0
        else:
            run = 0
        if len(stack) + carried + run > MAX_NESTING:
            return f"query is nested more than {MAX_NESTING} levels deep"
        if kind is TokenType.UNICODE_STRING or (
            kind in (TokenType.IDENTIFIER, TokenType.STRING)
            and sql[token.start : token.start + 2].lower() == "u&"
        ):
            return "unicode-escaped identifiers or strings (U&) are not allowed"
    return None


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
    "Operator",
)
_FORBIDDEN_NODES: Final[tuple[type[exp.Expression], ...]] = tuple(
    getattr(exp, n) for n in _FORBIDDEN_NODE_NAMES if hasattr(exp, n)
)

# Function allowlist. sqlglot maps many Postgres functions onto its own expression classes
# (date_part -> Extract, to_char -> TimeToStr, now() -> CurrentTimestamp), so known functions are
# allowlisted by class and unknown ones (exp.Anonymous) by their lowercase Postgres name.
ALLOWED_FUNCTION_CLASSES: Final = frozenset(
    {
        # aggregates
        "Sum", "Avg", "Count", "CountIf", "Min", "Max", "ArrayAgg", "GroupConcat", "Stddev",
        "StddevPop", "StddevSamp", "Variance", "VariancePop", "PercentileCont", "PercentileDisc",
        "Mode", "Median", "LogicalAnd", "LogicalOr", "Corr", "CovarPop", "CovarSamp", "AnyValue",
        # window
        "RowNumber", "Rank", "DenseRank", "PercentRank", "CumeDist", "Ntile", "Lag", "Lead",
        "FirstValue", "LastValue", "NthValue",
        # math
        "Abs", "Round", "Ceil", "Floor", "Sqrt", "Pow", "Exp", "Ln", "Log", "Sign", "Greatest",
        "Least", "WidthBucket", "SafeDivide", "Trunc",
        # string
        "Length", "Lower", "Upper", "Trim", "Substring", "Concat", "ConcatWs", "Left", "Right",
        "SplitPart", "StrPosition", "RegexpReplace", "RegexpLike", "RegexpILike",
        "RegexpExtract", "Initcap", "Pad", "Reverse", "Replace", "Translate",
        # date / time
        "Extract", "TimestampTrunc", "DateTrunc", "TimeToStr", "StrToTime", "StrToDate",
        "CurrentDate", "CurrentTimestamp", "CurrentTime", "DateAdd", "DateSub", "DateDiff",
        "TsOrDsToDate", "Date", "ToChar", "MakeInterval", "TimestampFromParts", "DateFromParts",
        "UnixToTime", "TimeToUnix",
        # conditional / casts
        "Case", "If", "Coalesce", "Nullif", "Cast", "TryCast",
        # generators (range checked separately), arrays, json accessors
        "ExplodingGenerateSeries", "GenerateSeries", "Array", "ArraySize", "Unnest",
        "ArrayContains", "ArrayToString", "JSONExtract", "JSONExtractScalar", "JSONBExtract",
        "JSONBExtractScalar",
    }
)  # fmt: skip
ALLOWED_FUNCTION_NAMES: Final = frozenset(
    {
        "abs", "age", "array_agg", "array_length", "avg", "bool_and", "bool_or", "btrim",
        "cardinality", "ceil", "ceiling", "char_length", "coalesce", "concat", "concat_ws",
        "corr", "count", "covar_pop", "covar_samp", "cume_dist", "date_part", "date_trunc",
        "dense_rank", "div", "every", "exp", "extract", "first_value", "floor", "greatest",
        "initcap", "isfinite", "json_extract_path_text", "jsonb_extract_path_text",
        "justify_days", "justify_interval", "lag", "last_value", "lead", "least", "left",
        "length", "ln", "log", "lower", "lpad", "ltrim", "make_date", "make_interval", "max",
        "min", "mod", "mode", "nth_value", "ntile", "nullif", "num_nonnulls", "num_nulls",
        "percent_rank", "percentile_cont", "percentile_disc", "position", "power", "rank",
        "regexp_match", "regexp_replace", "replace", "reverse", "right", "round", "row_number",
        "rpad", "rtrim", "sign", "split_part", "sqrt", "stddev", "stddev_pop", "stddev_samp",
        "string_agg", "strpos", "substr", "substring", "sum", "to_char", "to_date",
        "to_timestamp", "translate", "trunc", "unnest", "upper", "var_pop", "var_samp",
        "variance", "width_bucket",
    }
)  # fmt: skip
# Operator-shaped expressions that sqlglot happens to model as Func subclasses (AND/OR, ...).
_OPERATOR_NODES: Final = (
    exp.Binary,
    exp.Connector,
    exp.Unary,
    exp.Predicate,
    exp.SubqueryPredicate,
)
ALLOWED_TYPES: Final = frozenset(
    {
        exp.DataType.Type.SMALLINT, exp.DataType.Type.INT, exp.DataType.Type.BIGINT,
        exp.DataType.Type.DECIMAL, exp.DataType.Type.DOUBLE, exp.DataType.Type.FLOAT,
        exp.DataType.Type.TEXT, exp.DataType.Type.VARCHAR, exp.DataType.Type.CHAR,
        exp.DataType.Type.DATE, exp.DataType.Type.TIMESTAMP, exp.DataType.Type.TIMESTAMPTZ,
        exp.DataType.Type.TIME, exp.DataType.Type.TIMETZ, exp.DataType.Type.INTERVAL,
        exp.DataType.Type.BOOLEAN, exp.DataType.Type.JSON, exp.DataType.Type.JSONB,
        exp.DataType.Type.UUID, exp.DataType.Type.ARRAY,
    }
)  # fmt: skip
SYSTEM_SCHEMAS: Final = frozenset({"pg_catalog", "information_schema", "pg_toast"})
_PII_PARTS: Final = ("zip_code", "geolocation_")


def is_pii_identifier(name: str) -> bool:
    """True for a denylisted PII column name, or anything shaped like a zip / geolocation column."""
    low = name.lower()
    return low in PII_COLUMN_DENYLIST or any(p in low for p in _PII_PARTS)


def is_allowed_function(fn: exp.Func) -> bool:
    """True when the function call is on the allowlist (operators always are)."""
    if isinstance(fn, _OPERATOR_NODES):
        return True
    if isinstance(fn, exp.Anonymous):
        return str(fn.name).lower() in ALLOWED_FUNCTION_NAMES
    return type(fn).__name__ in ALLOWED_FUNCTION_CLASSES


def is_denied_function(name: str) -> bool:
    """True when a function with this (Postgres) name would be rejected."""
    return name.lower() not in ALLOWED_FUNCTION_NAMES


def _function_label(fn: exp.Func) -> str:
    if isinstance(fn, exp.Anonymous):
        return str(fn.name).lower()
    try:
        return fn.sql_name().lower()
    except (NotImplementedError, AttributeError, IndexError):  # pragma: no cover - defensive
        return type(fn).__name__.lower()


@dataclass(frozen=True)
class GuardDecision:
    """Outcome of `SqlGuard.check`. `sql` is what may run (only set when `allowed`)."""

    allowed: bool
    violations: tuple[str, ...] = ()
    sql: str | None = None
    forced_limit: bool = False
    # True when the guard could not decide in time (busy or slow): NOT a verdict on the SQL.
    unavailable: bool = False

    @property
    def reason(self) -> str:
        return "; ".join(self.violations)


UNRESOLVED_COLUMN: Final = "column does not resolve"
GUARD_UNAVAILABLE: Final = "the SQL guardrail is unavailable (busy); nothing ran, try again"


class GuardrailUnavailableError(Exception):
    """The guard timed out (busy pool or slow check). Nothing ran; retrying may work."""

    def __init__(self, message: str = GUARD_UNAVAILABLE) -> None:
        self.message = message
        super().__init__(message)


SESSION_PSEUDO_COLUMNS: Final = frozenset(
    {"user", "current_role", "session_user", "current_user", "current_catalog", "current_schema"}
)


class GuardrailViolation(Exception):  # noqa: N818 - reads better at call sites than *Error
    """The guardrail rejected a query. `violations` lists every reason found."""

    def __init__(self, violations: Iterable[str]) -> None:
        self.violations = tuple(violations)
        super().__init__("blocked by SQL guardrail: " + "; ".join(self.violations))

    @property
    def repairable(self) -> bool:
        """Only unknown columns (a typo, like a database error): nothing unsafe was attempted.

        The query still never runs; the agent counts it against its repair budget instead of
        its guardrail-block budget.
        """
        return bool(self.violations) and all(
            v.startswith(UNRESOLVED_COLUMN) for v in self.violations
        )


def _literal_int(node: exp.Expression | None) -> int | None:
    if isinstance(node, exp.Neg):
        inner = _literal_int(node.this)
        return None if inner is None else -inner
    if isinstance(node, exp.Literal) and not node.is_string:
        try:
            return int(str(node.this))
        except ValueError:
            return None
    return None


def _series_rows(fn: exp.Func) -> int | None:
    """Rows a literal integer generate_series() would produce, or None if not literal."""
    start = _literal_int(fn.args.get("start") or fn.this)
    end = _literal_int(fn.args.get("end") or fn.expression)
    step_node = fn.args.get("step")
    step = 1 if step_node is None else _literal_int(step_node)
    if start is None or end is None or not step:
        return None
    return max(0, (end - start) // step + 1)


def _default_table_columns() -> dict[str, tuple[str, ...]]:
    """Mart columns: the contract, completed by the dbt docs (`_marts.yml`) when available.

    The dbt YAML lists every column the warehouse has; `contracts.MARTS` currently omits a few.
    """
    columns = {name: list(t.columns) for name, t in MARTS.items()}
    try:
        import yaml

        from trusted_analyst.semantic.paths import default_marts_yaml

        path = default_marts_yaml()
        if path is not None and path.is_file():
            doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for model in doc.get("models") or []:
                name = str(model.get("name", ""))
                if name in columns:
                    for col in model.get("columns") or []:
                        cname = str(col.get("name", ""))
                        if cname and cname not in columns[name]:
                            columns[name].append(cname)
    except (OSError, ValueError, AttributeError, ImportError):  # pragma: no cover - docs optional
        pass
    return {name: tuple(cols) for name, cols in columns.items()}


def _forbidden_label(node: exp.Expression) -> str:
    if isinstance(node, exp.Into):
        return "SELECT ... INTO"
    if isinstance(node, exp.Lock):
        return "row locking (FOR UPDATE/SHARE)"
    if type(node).__name__ == "Operator":
        return "OPERATOR() syntax"
    return type(node).__name__


@dataclass
class SqlGuard:
    """Stateless, thread-safe AST checker. One instance can serve every request."""

    row_limit: int
    allowed_catalogs: frozenset[str] = frozenset({"trusted_analyst"})
    schema: str = MARTS_SCHEMA
    known_tables: frozenset[str] = field(default_factory=lambda: frozenset(MARTS))
    table_columns: Mapping[str, tuple[str, ...]] = field(default_factory=_default_table_columns)

    def check(self, sql: str) -> GuardDecision:
        if not sql or not sql.strip():
            return GuardDecision(False, ("empty SQL",))
        if len(sql) > MAX_SQL_CHARS:
            return GuardDecision(False, (f"SQL longer than {MAX_SQL_CHARS} characters",))
        try:
            return run_sqlglot_safely(self._check_on_worker, sql)
        except SqlglotTimeoutError:
            return GuardDecision(False, (GUARD_UNAVAILABLE,), unavailable=True)
        except SqlglotWorkerError as exc:
            return GuardDecision(False, (f"the guardrail could not check the query ({exc.kind})",))

    def _check_on_worker(self, sql: str) -> GuardDecision:
        reason = _precheck_tokens(sql)
        if reason is not None:
            return GuardDecision(False, (reason,))
        try:
            return self._check(sql)
        except RecursionError:
            return GuardDecision(False, ("query is too deeply nested to check",))

    def _check(self, sql: str) -> GuardDecision:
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
        if not violations:
            violations = self._resolution_violations(tree)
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

    def _structure_violations(self, tree: exp.Query) -> list[str]:
        counts = dict.fromkeys(STRUCTURE_CAPS, 0)
        natural = False
        for node in tree.walk():
            if isinstance(node, exp.Table):
                counts["table references"] += 1
            elif isinstance(node, exp.Join):
                counts["joins"] += 1
                if node.args.get("using"):
                    counts["USING joins"] += 1
                if str(node.method or "").upper() == "NATURAL":
                    natural = True
            elif isinstance(node, exp.Select):
                counts["SELECTs"] += 1
            elif isinstance(node, exp.Subquery):
                counts["subqueries"] += 1
            elif isinstance(node, exp.CTE):
                counts["CTEs"] += 1
            elif isinstance(node, exp.SetOperation):
                counts["set operations (UNION / INTERSECT / EXCEPT)"] += 1
            elif isinstance(node, exp.Star):
                counts["* expansions"] += 1
        out = [
            f"query too complex: {n} {what} (max {STRUCTURE_CAPS[what]})"
            for what, n in counts.items()
            if n > STRUCTURE_CAPS[what]
        ]
        if natural:
            out.append("NATURAL JOIN is not allowed; join with explicit ON conditions")
        return out

    def _violations(self, tree: exp.Query) -> list[str]:
        out: list[str] = self._structure_violations(tree)
        if out:
            return out  # bound the work: nothing else runs on an oversized query
        series = 0
        for node in tree.walk():
            if isinstance(node, _FORBIDDEN_NODES):
                out.append(f"statement or clause not allowed: {_forbidden_label(node)}")
            elif isinstance(node, exp.With) and node.args.get("recursive"):
                out.append("WITH RECURSIVE is not allowed")
            elif isinstance(node, exp.Limit | exp.Fetch):
                options = node.args.get("limit_options")
                if isinstance(options, exp.LimitOptions) and (
                    options.args.get("with_ties") or options.args.get("percent")
                ):
                    out.append(
                        "FETCH ... WITH TIES / PERCENT is not allowed; use rank() or "
                        "row_number() to keep ties"
                    )
            elif isinstance(node, exp.Dot) and isinstance(node.expression, exp.Func):
                out.append(
                    f"schema-qualified function call not allowed: {node.sql(dialect='postgres')}"
                )
        for fn in tree.find_all(exp.Func):
            if not is_allowed_function(fn):
                out.append(f"function not allowed: {_function_label(fn)}()")
            elif isinstance(fn, exp.ExplodingGenerateSeries | exp.GenerateSeries):
                series += 1
                rows = _series_rows(fn)
                if rows is None:
                    out.append("generate_series() needs integer literal bounds and step")
                elif rows > MAX_GENERATE_SERIES_ROWS:
                    out.append(
                        f"generate_series() range too large ({rows} rows, max "
                        f"{MAX_GENERATE_SERIES_ROWS})"
                    )
            elif isinstance(fn, exp.Pad) or (
                isinstance(fn, exp.Anonymous) and str(fn.name).lower() in ("lpad", "rpad")
            ):
                length_node = (
                    fn.expression
                    if isinstance(fn, exp.Pad)
                    else (fn.expressions[1] if len(fn.expressions) > 1 else None)
                )
                length = _literal_int(length_node)
                if length is None or not 0 <= length <= MAX_PAD_LENGTH:
                    out.append(f"lpad()/rpad() need a literal length of at most {MAX_PAD_LENGTH}")
        if series > 1:
            out.append("at most one generate_series() per query")
        for dt in tree.find_all(exp.DataType):
            if dt.this not in ALLOWED_TYPES:
                text = dt.sql(dialect="postgres").lower()
                kind = "system catalog type" if "reg" in text else "type"
                out.append(f"{kind} not allowed in a cast: {text}")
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
        hidden = self._whole_row_pii(tree)
        if hidden:
            out.append(
                "PII column(s) reachable through * or a whole-row reference: " + ", ".join(hidden)
            )
        return out

    def _resolution_violations(self, tree: exp.Query) -> list[str]:
        """Every column must resolve to a real column; no whole-row references."""
        out: list[str] = []
        all_columns = {c.lower() for cols in self.table_columns.values() for c in cols}
        aliases: set[str] = set()
        for node in tree.walk():
            if isinstance(node, exp.Table):
                if not isinstance(node.this, exp.Identifier):
                    continue  # table function (generate_series): its alias is also its column
                name = str(node.alias_or_name).lower()
            elif isinstance(node, exp.Subquery | exp.CTE):
                name = str(node.alias_or_name).lower()
            else:
                continue
            if not name:
                continue
            aliases.add(name)
            if node.alias and name in all_columns:
                out.append(f"table alias {name!r} equals a column name; use another alias")
        in_scope = self._names_in_scope(tree)
        for col in tree.find_all(exp.Column):
            name = col.name.lower()
            if not col.table and name in aliases:
                out.append(f"whole-row reference not allowed: {col.name}")
            elif not col.table and name in SESSION_PSEUDO_COLUMNS and name not in all_columns:
                out.append(f"session information not allowed: {col.name}")
            elif col.table and not isinstance(col.this, exp.Star) and name not in in_scope:
                # Not a typo of an unqualified name: `o.to_jsonb` is attribute-notation function
                # call syntax. Nothing of that name exists in scope, so block it outright.
                out.append(
                    f"qualified name is not a column of any table in scope: {col.table}.{col.name}"
                )
        if out:
            return out
        try:
            qualify(
                tree.copy(),
                schema=self._qualify_schema(),
                dialect="postgres",
                catalog=sorted(self.allowed_catalogs)[0] if self.allowed_catalogs else None,
                db=self.schema,
                validate_qualify_columns=True,
                quote_identifiers=False,
                identify=False,
            )
        except SqlglotError as exc:
            first = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            out.append(f"{UNRESOLVED_COLUMN}: {first[:200]}")
        except (KeyError, ValueError, AttributeError, TypeError) as exc:
            out.append(f"columns could not be resolved ({type(exc).__name__})")
        return out

    def _names_in_scope(self, tree: exp.Query) -> set[str]:
        """Every column name a qualified reference could legitimately point at."""
        names: set[str] = set()
        for table in tree.find_all(exp.Table):
            names.update(c.lower() for c in self.table_columns.get(table.name.lower(), ()))
        for alias_node in tree.find_all(exp.Alias):
            names.add(str(alias_node.alias).lower())  # explicit output names (`as n`)
        for table_alias in tree.find_all(exp.TableAlias):
            names.update(str(c.name).lower() for c in table_alias.columns)  # `as r(n)`
        return names

    def _qualify_schema(self) -> dict[str, object]:
        tables = {t: {c: "TEXT" for c in cols} for t, cols in self.table_columns.items()}
        return {catalog: {self.schema: tables} for catalog in self.allowed_catalogs}

    def _whole_row_pii(self, tree: exp.Query) -> list[str]:
        """Expand `*`, `t.*` and whole-row references against the known mart columns."""
        aliases: dict[str, str] = {}
        referenced: set[str] = set()
        for table in tree.find_all(exp.Table):
            name = table.name.lower()
            if name in self.table_columns:
                referenced.add(name)
                aliases[str(table.alias_or_name).lower()] = name
                aliases[name] = name
        if not referenced:
            return []
        known_columns = {c.lower() for t in referenced for c in self.table_columns[t]}
        expanded: set[str] = set()
        for star in tree.find_all(exp.Star):
            parent = star.parent
            qualifier = parent.table.lower() if isinstance(parent, exp.Column) else ""
            expanded |= {aliases[qualifier]} if qualifier in aliases else referenced
        for col in tree.find_all(exp.Column):
            name = col.name.lower()
            if not col.table and name in aliases and name not in known_columns:
                expanded.add(aliases[name])  # whole-row reference: select t / row_to_json(t)
        return sorted(
            {c.lower() for t in expanded for c in self.table_columns[t] if is_pii_identifier(c)}
        )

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
        """Add or lower the outer LIMIT in place; True when it changed."""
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
    "ALLOWED_FUNCTION_CLASSES",
    "ALLOWED_FUNCTION_NAMES",
    "ALLOWED_TYPES",
    "GUARD_UNAVAILABLE",
    "MAX_NESTING",
    "MAX_SQL_TOKENS",
    "UNRESOLVED_COLUMN",
    "GuardDecision",
    "GuardrailUnavailableError",
    "GuardrailViolation",
    "SqlGuard",
    "is_allowed_function",
    "is_denied_function",
    "is_pii_identifier",
    "precheck_sql",
    "run_sqlglot_safely",
]
