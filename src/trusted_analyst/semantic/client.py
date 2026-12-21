"""`SemanticLayerClient` implementation: catalog from the dbt YAML, SQL from MetricFlow.

`compile()` returns the final SQL (MetricFlow's query wrapped in a SELECT with contract column
names). `query()` runs it through the same `GuardedSqlRunner` as every other query, so semantic
layer SQL is also AST-checked, LIMIT-capped and executed as `analyst_ro`.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from trusted_analyst.semantic.catalog import MetricCatalog, SemanticQueryError
from trusted_analyst.semantic.compiler import (
    MetricFlowCompiler,
    SemanticLayerUnavailable,
    build_plan,
)
from trusted_analyst.semantic.paths import default_manifest_path, default_semantic_yaml_dir

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from trusted_analyst.contracts import MetricInfo, MetricQuery, QueryResult
    from trusted_analyst.guardrails.runner import GuardedSqlRunner, SqlRun

logger = logging.getLogger(__name__)


class MetricFlowSemanticLayer:
    def __init__(
        self,
        *,
        runner: GuardedSqlRunner | None,
        yaml_dir: Path | None = None,
        manifest_path: Path | None = None,
        compiler: MetricFlowCompiler | None = None,
    ) -> None:
        self._runner = runner
        self._yaml_dir = yaml_dir if yaml_dir is not None else default_semantic_yaml_dir()
        self.compiler = compiler or MetricFlowCompiler(
            manifest_path if manifest_path is not None else default_manifest_path()
        )
        self._catalog: MetricCatalog | None = None
        self._catalog_error: str | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ catalog

    @property
    def catalog(self) -> MetricCatalog:
        with self._lock:
            if self._catalog is None:
                if self._catalog_error is not None:
                    raise SemanticLayerUnavailable(self._catalog_error)
                if self._yaml_dir is None or not self._yaml_dir.is_dir():
                    self._catalog_error = f"semantic layer YAML not found ({self._yaml_dir})"
                    raise SemanticLayerUnavailable(self._catalog_error)
                try:
                    self._catalog = MetricCatalog.from_yaml_dir(self._yaml_dir)
                except (OSError, ValueError, KeyError) as exc:
                    self._catalog_error = f"semantic layer YAML unreadable: {exc}"
                    raise SemanticLayerUnavailable(self._catalog_error) from exc
            return self._catalog

    @property
    def available(self) -> bool:
        """The catalog loads AND MetricFlow is loaded or loadable (manifest present, installed,
        no earlier load failure). Cheap: never imports MetricFlow itself."""
        try:
            self.catalog  # noqa: B018 - property access loads the catalog
        except SemanticLayerUnavailable:
            return False
        return self.compiler.loadable

    def warm_up(self) -> bool:
        return self.available and self.compiler.warm_up()

    # ------------------------------------------------------------------ protocol

    def list_metrics(self) -> Sequence[MetricInfo]:
        cat = self.catalog
        return [cat.info(m.name) for m in cat.public_metrics()]

    def describe_metric(self, name: str) -> MetricInfo:
        return self.catalog.info(name)

    def compile(self, query: MetricQuery) -> str:
        plan = build_plan(query, self.catalog)
        return plan.wrap(self.compiler.compile_plan(plan))

    def query(self, query: MetricQuery) -> tuple[str, QueryResult]:
        run = self.run(query)
        return run.sql, run.result

    def run(self, query: MetricQuery) -> SqlRun:
        if self._runner is None:
            raise SemanticLayerUnavailable("no SQL runner configured")
        return self._runner.run(self.compile(query), enable_guardrails=True)


__all__ = ["MetricFlowSemanticLayer", "SemanticLayerUnavailable", "SemanticQueryError"]
