"""Metric catalog read from the dbt semantic layer YAML (`dbt/models/semantic/*.yml`).

The catalog answers `list_metrics` / `describe_metric` without loading MetricFlow, and maps the
contract dimension names (`contracts.DIMENSION_NAMES`, plus a few extras) to MetricFlow's
entity-qualified names. Which dimensions a metric can be sliced by depends on the semantic model
that holds its measures (dbt/METRICS.md, "Dimensions"); the per-model table below encodes the
join paths MetricFlow allows, and `tests/unit/semantic` checks it against MetricFlow itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

import yaml

from trusted_analyst.contracts import METRIC_NAMES, MetricInfo, TimeGrain

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

TIME_GRAINS: Final[tuple[TimeGrain, ...]] = ("day", "week", "month", "quarter", "year")

_ORDER_DIMS: Final[dict[str, str]] = {
    "order_status": "order__order_status",
    "customer_state": "order__customer_state",
    "customer_city": "order__customer_city",
    "payment_type": "order__payment_type",
}
_ITEM_DIMS: Final[dict[str, str]] = {
    **_ORDER_DIMS,
    "product_category": "product__product_category",
    "product_category_pt": "product__product_category_pt",
    "seller_state": "seller__seller_state",
    "seller_city": "seller__seller_city",
    "seller_id": "seller__seller_id",
}
_CUSTOMER_DIMS: Final[dict[str, str]] = {
    "customer_state": "customer__customer_state",
    "customer_city": "customer__customer_city",
}
# semantic model -> {contract dimension name: MetricFlow group-by name}
DIMENSIONS_BY_MODEL: Final[Mapping[str, Mapping[str, str]]] = {
    "order_items": _ITEM_DIMS,
    "orders": _ORDER_DIMS,
    "reviews": _ORDER_DIMS,
    "payments": _ORDER_DIMS,
    "customers": _CUSTOMER_DIMS,
}


class SemanticQueryError(ValueError):
    """The metric query cannot be expressed (unknown metric, dimension not reachable, ...)."""


@dataclass(frozen=True)
class MetricDef:
    name: str
    label: str
    description: str
    type: str
    semantic_models: frozenset[str]
    building_block: bool

    @property
    def headline(self) -> bool:
        return self.name in METRIC_NAMES


@dataclass(frozen=True)
class SemanticModelDef:
    name: str
    primary_entity: str | None
    dimensions: frozenset[str]


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return cast("dict[str, Any]", data)


class MetricCatalog:
    def __init__(
        self, metrics: Mapping[str, MetricDef], models: Mapping[str, SemanticModelDef]
    ) -> None:
        self.metrics = dict(metrics)
        self.models = dict(models)

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_yaml_dir(cls, directory: Path) -> MetricCatalog:
        """Parse every `*.yml` in `directory` for `metrics:` and `semantic_models:`."""
        raw_metrics: dict[str, dict[str, Any]] = {}
        measure_to_model: dict[str, str] = {}
        models: dict[str, SemanticModelDef] = {}
        files = sorted(directory.glob("*.yml"))
        if not files:
            raise FileNotFoundError(f"no semantic layer YAML in {directory}")
        for path in files:
            doc = _load_yaml(path)
            for sm in doc.get("semantic_models") or []:
                name = str(sm["name"])
                primary = next(
                    (
                        str(e["name"])
                        for e in sm.get("entities") or []
                        if e.get("type") == "primary"
                    ),
                    None,
                )
                dims = frozenset(str(d["name"]) for d in sm.get("dimensions") or [])
                models[name] = SemanticModelDef(name, primary, dims)
                for m in sm.get("measures") or []:
                    measure_to_model[str(m["name"])] = name
            for metric in doc.get("metrics") or []:
                raw_metrics[str(metric["name"])] = metric

        def models_of(metric_name: str, seen: frozenset[str] = frozenset()) -> frozenset[str]:
            if metric_name in seen or metric_name not in raw_metrics:
                return frozenset()
            params = raw_metrics[metric_name].get("type_params") or {}
            out: set[str] = set()
            measure = params.get("measure")
            if isinstance(measure, dict):
                measure = measure.get("name")
            if measure and str(measure) in measure_to_model:
                out.add(measure_to_model[str(measure)])
            refs: list[Any] = [params.get("numerator"), params.get("denominator")]
            refs += list(params.get("metrics") or [])
            for ref in refs:
                ref_name = ref.get("name") if isinstance(ref, dict) else ref
                if ref_name:
                    out |= models_of(str(ref_name), seen | {metric_name})
            return frozenset(out)

        metrics = {
            name: MetricDef(
                name=name,
                label=str(m.get("label") or name),
                description=" ".join(str(m.get("description") or "").split()),
                type=str(m.get("type") or "simple"),
                semantic_models=models_of(name),
                building_block=str(m.get("description") or "")
                .strip()
                .lower()
                .startswith("building block"),
            )
            for name, m in raw_metrics.items()
        }
        return cls(metrics, models)

    # ------------------------------------------------------------------ lookups

    def public_metrics(self) -> list[MetricDef]:
        """Headline metrics first (contract order), then extras; building blocks are hidden."""
        headline = [self.metrics[n] for n in METRIC_NAMES if n in self.metrics]
        extras = sorted(
            (m for m in self.metrics.values() if not m.headline and not m.building_block),
            key=lambda m: m.name,
        )
        return headline + extras

    def get(self, name: str) -> MetricDef:
        key = name.strip().lower()
        if key not in self.metrics:
            known = ", ".join(m.name for m in self.public_metrics())
            raise SemanticQueryError(f"unknown metric '{name}'. Available metrics: {known}")
        return self.metrics[key]

    def dimension_map(self, metric_names: Iterable[str]) -> dict[str, str]:
        """Contract dimension -> MetricFlow name, usable by ALL of the given metrics together."""
        common: dict[str, str] | None = None
        for name in metric_names:
            metric = self.get(name)
            per_metric: dict[str, str] | None = None
            for model in metric.semantic_models:
                dims = dict(DIMENSIONS_BY_MODEL.get(model, {}))
                per_metric = (
                    dims
                    if per_metric is None
                    else {k: v for k, v in per_metric.items() if dims.get(k) == v}
                )
            per_metric = per_metric or {}
            common = (
                per_metric
                if common is None
                else {k: v for k, v in common.items() if per_metric.get(k) == v}
            )
        return common or {}

    def dimensions_for(self, metric_name: str) -> tuple[str, ...]:
        return tuple(sorted(self.dimension_map([metric_name])))

    def resolve_dimension(self, dimension: str, metric_names: Iterable[str]) -> str:
        names = list(metric_names)
        mapping = self.dimension_map(names)
        key = dimension.strip().lower()
        if key not in mapping:
            usable = ", ".join(sorted(mapping)) or "none (time only)"
            raise SemanticQueryError(
                f"dimension '{dimension}' cannot be used with metric(s) {', '.join(names)}; "
                f"usable dimensions: {usable}. Use run_sql on marts for other slices."
            )
        return mapping[key]

    def info(self, name: str) -> MetricInfo:
        metric = self.get(name)
        return MetricInfo(
            name=metric.name,
            label=metric.label,
            description=metric.description,
            type=metric.type,
            dimensions=self.dimensions_for(metric.name),
            time_grains=TIME_GRAINS,
        )


__all__ = [
    "DIMENSIONS_BY_MODEL",
    "TIME_GRAINS",
    "MetricCatalog",
    "MetricDef",
    "SemanticModelDef",
    "SemanticQueryError",
]
