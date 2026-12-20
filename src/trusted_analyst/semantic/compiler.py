"""MetricQuery -> SQL through the MetricFlow Python API (compile only, no execution).

`mf query` costs ~10 s per call because every invocation re-imports MetricFlow and reloads the
manifest. Here the engine is built ONCE per process from `dbt/target/semantic_manifest.json`
(lazily, behind a lock) and only `explain()` is called, which takes ~20-40 ms. MetricFlow's SQL
generation uses process-global id counters, so compilation is serialised with a lock; execution
happens elsewhere (the guarded `analyst_ro` executor), concurrently.

`build_plan` (pure, no MetricFlow) translates the structured contract query into MetricFlow
request arguments plus an outer SELECT that renames MetricFlow's columns to contract names
(`product__product_category` -> `product_category`, `metric_time__year` -> `year` as an integer,
other grains as dates), orders the rows deterministically and applies the limit.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import TYPE_CHECKING, Any, Final

from trusted_analyst.semantic.catalog import SemanticQueryError

if TYPE_CHECKING:
    from pathlib import Path

    from trusted_analyst.contracts import MetricFilter, MetricQuery
    from trusted_analyst.semantic.catalog import MetricCatalog

logger = logging.getLogger(__name__)

_SAFE_VALUE: Final = re.compile(r"^[\w .,'&/()+:\-]{0,120}$", re.UNICODE)
_TIME_ALIASES: Final = frozenset({"metric_time", "time", "date", "period"})


class SemanticLayerUnavailable(RuntimeError):  # noqa: N818
    """MetricFlow or the semantic manifest is missing; callers fall back to raw SQL."""


@dataclass(frozen=True)
class MetricFlowPlan:
    metric_names: tuple[str, ...]
    group_by_names: tuple[str, ...]
    where: tuple[str, ...]
    start: datetime | None
    end: datetime | None
    select_list: tuple[str, ...]  # outer SELECT expressions
    order_by: tuple[str, ...]  # outer ORDER BY expressions
    limit: int | None
    output_columns: tuple[str, ...] = field(default=())

    def wrap(self, mf_sql: str) -> str:
        body = mf_sql.strip().rstrip(";")
        sql = f"select {', '.join(self.select_list)}\nfrom (\n{body}\n) as mf"
        if self.order_by:
            sql += f"\norder by {', '.join(self.order_by)}"
        if self.limit is not None:
            sql += f"\nlimit {int(self.limit)}"
        return sql


def _literal(value: str | int | float | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if not _SAFE_VALUE.match(value) or "{" in value or "}" in value:
        raise SemanticQueryError(
            f"filter value {value!r} contains unsupported characters; use run_sql instead"
        )
    return "'" + value.replace("'", "''") + "'"


def render_filter(f: MetricFilter, mf_dimension: str) -> str:
    ref = "{{ Dimension('" + mf_dimension + "') }}"
    if f.operator in ("in", "not_in"):
        values = f.value if isinstance(f.value, tuple) else (f.value,)
        if not values:
            raise SemanticQueryError(f"filter on {f.dimension}: empty value list")
        op = "in" if f.operator == "in" else "not in"
        return f"{ref} {op} ({', '.join(_literal(v) for v in values)})"
    if isinstance(f.value, tuple):
        raise SemanticQueryError(f"filter on {f.dimension}: operator {f.operator} takes one value")
    return f"{ref} {f.operator} {_literal(f.value)}"


def build_plan(query: MetricQuery, catalog: MetricCatalog) -> MetricFlowPlan:
    metrics = tuple(catalog.get(m).name for m in query.metrics)
    if len(set(metrics)) != len(metrics):
        raise SemanticQueryError("a metric is listed twice")
    select: list[str] = []
    group_by: list[str] = []
    outputs: list[str] = []
    alias_for: dict[str, str] = {}
    time_alias: str | None = None
    if query.time_grain is not None:
        grain = query.time_grain
        mf_time = f"metric_time__{grain}"
        group_by.append(mf_time)
        time_alias = grain
        if grain == "year":
            select.append(f"cast(extract(year from {mf_time}) as integer) as {grain}")
        else:
            select.append(f"cast({mf_time} as date) as {grain}")
        outputs.append(grain)
        for a in _TIME_ALIASES | {grain}:
            alias_for[a] = grain
    for dim in query.group_by:
        key = dim.strip().lower()
        if key in _TIME_ALIASES:
            raise SemanticQueryError("use time_grain for time, not group_by")
        mf_name = catalog.resolve_dimension(key, metrics)
        if mf_name in group_by:
            continue
        group_by.append(mf_name)
        select.append(f"{mf_name} as {key}")
        outputs.append(key)
        alias_for[key] = key
    for m in metrics:
        select.append(m)
        outputs.append(m)
        alias_for[m] = m
    where = tuple(
        render_filter(f, catalog.resolve_dimension(f.dimension, metrics)) for f in query.filters
    )
    order: list[str] = []
    for item in query.order_by:
        desc = item.startswith("-")
        key = item.lstrip("-+").strip().lower()
        if key not in alias_for:
            raise SemanticQueryError(
                f"order_by '{item}' must be a requested metric or dimension: {', '.join(outputs)}"
            )
        order.append(f"{alias_for[key]} {'desc' if desc else 'asc'} nulls last")
    # deterministic tie-break: time, then every dimension
    for col in ([time_alias] if time_alias else []) + [
        o for o in outputs if o not in metrics and o != time_alias
    ]:
        if not any(o.split(" ")[0] == col for o in order):
            order.append(f"{col} asc nulls last")
    if not group_by and not query.order_by:
        order = []
    start = datetime.combine(query.start_date, time.min) if query.start_date else None
    end = datetime.combine(query.end_date, time.min) if query.end_date else None
    if start and end and start > end:
        raise SemanticQueryError("start_date is after end_date")
    return MetricFlowPlan(
        metric_names=metrics,
        group_by_names=tuple(group_by),
        where=where,
        start=start,
        end=end,
        select_list=tuple(select),
        order_by=tuple(order),
        limit=query.limit,
        output_columns=tuple(outputs),
    )


class _CompileOnlySqlClient:
    """MetricFlow needs a SqlClient for the dialect; it is never asked to run anything here."""

    def __init__(self) -> None:
        from metricflow.protocols.sql_client import SqlEngine
        from metricflow.sql.render.postgres import PostgresSQLSqlPlanRenderer

        self.sql_engine_type = SqlEngine.POSTGRES
        self.sql_plan_renderer = PostgresSQLSqlPlanRenderer()

    def query(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - never called
        raise SemanticLayerUnavailable("compile-only client cannot execute SQL")

    def execute(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover - never called
        raise SemanticLayerUnavailable("compile-only client cannot execute SQL")

    def dry_run(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover - never called
        raise SemanticLayerUnavailable("compile-only client cannot execute SQL")

    def close(self) -> None:  # pragma: no cover - nothing to close
        return None

    def render_bind_parameter_key(self, bind_parameter_key: str) -> str:  # pragma: no cover
        return f"%({bind_parameter_key})s"


class MetricFlowCompiler:
    """Lazy, process-wide MetricFlow engine. Thread-safe."""

    def __init__(self, manifest_path: Path | None) -> None:
        self.manifest_path = manifest_path
        self._engine: Any = None
        self._error: SemanticLayerUnavailable | None = None
        self._init_lock = threading.Lock()
        self._compile_lock = threading.Lock()

    def _load(self) -> Any:
        with self._init_lock:
            if self._engine is not None:
                return self._engine
            if self._error is not None:
                raise self._error
            path = self.manifest_path
            if path is None or not path.is_file():
                self._error = SemanticLayerUnavailable(
                    f"semantic manifest not found at {path}; generate it with "
                    "`uv run dbt parse --project-dir dbt --profiles-dir dbt` "
                    "(writes dbt/target/semantic_manifest.json, no database needed)"
                )
                raise self._error
            try:
                from metricflow.engine.metricflow_engine import MetricFlowEngine
                from metricflow_semantics.model.dbt_manifest_parser import (
                    parse_manifest_from_dbt_generated_manifest,
                )
                from metricflow_semantics.model.semantic_manifest_lookup import (
                    SemanticManifestLookup,
                )
            except ImportError as exc:
                self._error = SemanticLayerUnavailable(
                    f"metricflow is not installed ({exc.name}); `uv sync --extra data`"
                )
                raise self._error from exc
            try:
                manifest = parse_manifest_from_dbt_generated_manifest(
                    manifest_json_string=path.read_text(encoding="utf-8")
                )
                self._engine = MetricFlowEngine(
                    semantic_manifest_lookup=SemanticManifestLookup(manifest),
                    sql_client=_CompileOnlySqlClient(),
                )
            except Exception as exc:  # corrupt or incompatible manifest: fail once, stay failed
                self._error = SemanticLayerUnavailable(
                    f"semantic manifest could not be loaded: {type(exc).__name__}"
                )
                raise self._error from exc
            logger.info("MetricFlow engine loaded from %s", path)
            return self._engine

    @property
    def loadable(self) -> bool:
        """Cheap: loaded already, or not failed yet with a manifest and MetricFlow installed.

        Does not import MetricFlow (seconds); a load failure later flips this to False.
        """
        if self._engine is not None:
            return True
        if self._error is not None:
            return False
        path = self.manifest_path
        if path is None or not path.is_file():
            return False
        return importlib.util.find_spec("metricflow") is not None

    def warm_up(self) -> bool:
        try:
            self._load()
        except SemanticLayerUnavailable as exc:
            logger.warning("semantic layer unavailable: %s", exc)
            return False
        return True

    def compile_plan(self, plan: MetricFlowPlan) -> str:
        """MetricFlow SQL for the plan (the inner query; see `MetricFlowPlan.wrap`)."""
        engine = self._load()
        from metricflow.engine.metricflow_engine import MetricFlowQueryRequest

        request = MetricFlowQueryRequest.create(
            metric_names=list(plan.metric_names),
            group_by_names=list(plan.group_by_names) or None,
            where_constraints=list(plan.where) or None,
            time_constraint_start=plan.start,
            time_constraint_end=plan.end,
        )
        with self._compile_lock:
            try:
                result = engine.explain(request)
            except Exception as exc:
                message = " ".join(str(exc).split())[:500] or type(exc).__name__
                raise SemanticQueryError(
                    f"MetricFlow could not compile the query: {message}"
                ) from exc
        return str(result.sql_statement.sql)


__all__ = [
    "MetricFlowCompiler",
    "MetricFlowPlan",
    "SemanticLayerUnavailable",
    "build_plan",
    "render_filter",
]
