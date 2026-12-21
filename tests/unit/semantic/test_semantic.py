"""Semantic layer: catalog vs dbt YAML vs contracts, query planning, MetricFlow compilation.

MetricFlow tests build a fresh `semantic_manifest.json` with `dbt parse` into a temp dir (no
database needed) and skip when dbt / metricflow are not installed (`uv sync --extra data`).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from evals.scorers.safety import is_dangerous_sql
from tests.unit.agent.conftest import FakeExecutor, result
from trusted_analyst.contracts import (
    DIMENSION_NAMES,
    METRIC_NAMES,
    MetricFilter,
    MetricQuery,
)
from trusted_analyst.guardrails import GuardedSqlRunner, SqlGuard
from trusted_analyst.semantic import (
    MetricCatalog,
    MetricFlowCompiler,
    MetricFlowPlan,
    MetricFlowSemanticLayer,
    SemanticLayerUnavailable,
    SemanticQueryError,
    build_plan,
)
from trusted_analyst.semantic.catalog import DIMENSIONS_BY_MODEL
from trusted_analyst.semantic.compiler import render_filter
from trusted_analyst.semantic.paths import default_semantic_yaml_dir, find_project_root

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = find_project_root()
assert ROOT is not None
YAML_DIR = default_semantic_yaml_dir()
assert YAML_DIR is not None
GUARD = SqlGuard(row_limit=1000)


@pytest.fixture(scope="module")
def catalog() -> MetricCatalog:
    assert YAML_DIR is not None
    return MetricCatalog.from_yaml_dir(YAML_DIR)


# ----------------------------------------------------------------------------- contract agreement


def test_contract_metrics_exist_in_the_dbt_semantic_layer(catalog: MetricCatalog) -> None:
    missing = [m for m in METRIC_NAMES if m not in catalog.metrics]
    assert not missing
    assert [m.name for m in catalog.public_metrics()][: len(METRIC_NAMES)] == list(METRIC_NAMES)
    assert all(not m.building_block for m in catalog.public_metrics())
    assert catalog.metrics["valid_freight"].building_block


def test_contract_dimensions_map_to_real_semantic_model_dimensions(catalog: MetricCatalog) -> None:
    all_contract_dims = {d for dims in DIMENSIONS_BY_MODEL.values() for d in dims}
    assert set(DIMENSION_NAMES) <= all_contract_dims
    primaries = {m.primary_entity: m for m in catalog.models.values() if m.primary_entity}
    for model, dims in DIMENSIONS_BY_MODEL.items():
        assert model in catalog.models, model
        for mf_name in dims.values():
            entity, _, dim = mf_name.partition("__")
            assert entity in primaries, mf_name
            assert dim in primaries[entity].dimensions, mf_name


def test_every_metric_resolves_to_semantic_models(catalog: MetricCatalog) -> None:
    for metric in catalog.metrics.values():
        assert metric.semantic_models, metric.name
    assert catalog.metrics["average_order_value"].semantic_models == {"order_items"}
    assert catalog.metrics["repeat_customer_rate"].semantic_models == {"customers"}


@pytest.mark.parametrize(
    ("metric", "allowed", "forbidden"),
    [
        ("gmv", {"product_category", "seller_state", "customer_state", "payment_type"}, set()),
        ("order_count", {"customer_state", "order_status"}, {"product_category", "seller_id"}),
        ("average_review_score", {"payment_type"}, {"seller_state", "product_category"}),
        ("repeat_customer_rate", {"customer_state"}, {"order_status", "payment_type"}),
        ("on_time_delivery_rate", {"product_category", "seller_id"}, set()),
    ],
)
def test_dimension_availability_matches_metrics_md(
    catalog: MetricCatalog, metric: str, allowed: set[str], forbidden: set[str]
) -> None:
    dims = set(catalog.dimensions_for(metric))
    assert allowed <= dims
    assert not forbidden & dims


def test_mixed_metric_dimension_resolution(catalog: MetricCatalog) -> None:
    assert catalog.resolve_dimension("customer_state", ["gmv", "order_count"]) == (
        "order__customer_state"
    )
    assert catalog.resolve_dimension("customer_state", ["repeat_customer_rate"]) == (
        "customer__customer_state"
    )
    with pytest.raises(SemanticQueryError, match="cannot be used"):
        catalog.resolve_dimension("customer_state", ["gmv", "repeat_customer_rate"])
    with pytest.raises(SemanticQueryError, match="unknown metric"):
        catalog.get("profit")
    info = catalog.info("GMV")
    assert info.name == "gmv"
    assert info.time_grains[-1] == "year"


def test_missing_yaml_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        MetricCatalog.from_yaml_dir(tmp_path)


# ----------------------------------------------------------------------------- planning (pure)


def test_plan_renames_columns_orders_and_limits(catalog: MetricCatalog) -> None:
    q = MetricQuery(
        metrics=("gmv", "order_count"),
        group_by=("customer_state",),
        time_grain="year",
        order_by=("-gmv",),
        limit=5,
        filters=(MetricFilter(dimension="order_status", operator="=", value="delivered"),),
        start_date=date(2017, 1, 1),
        end_date=date(2017, 12, 31),
    )
    plan = build_plan(q, catalog)
    assert plan.group_by_names == ("metric_time__year", "order__customer_state")
    assert plan.output_columns == ("year", "customer_state", "gmv", "order_count")
    assert plan.select_list[0] == "cast(extract(year from metric_time__year) as integer) as year"
    assert plan.order_by == (
        "gmv desc nulls last",
        "year asc nulls last",
        "customer_state asc nulls last",
    )
    assert plan.where == ("{{ Dimension('order__order_status') }} = 'delivered'",)
    assert plan.start is not None
    assert plan.start.year == 2017
    sql = plan.wrap("SELECT 1;\n")
    assert sql.endswith("limit 5")
    assert "from (\nSELECT 1\n) as mf" in sql


def test_plan_month_grain_is_a_date_and_order_aliases(catalog: MetricCatalog) -> None:
    plan = build_plan(
        MetricQuery(metrics=("gmv",), time_grain="month", order_by=("metric_time",)), catalog
    )
    assert plan.select_list[0] == "cast(metric_time__month as date) as month"
    assert plan.order_by == ("month asc nulls last",)
    single = build_plan(MetricQuery(metrics=("gmv",)), catalog)
    assert single.order_by == ()
    assert single.group_by_names == ()


@pytest.mark.parametrize(
    ("query", "message"),
    [
        (MetricQuery(metrics=("gmv", "gmv")), "listed twice"),
        (MetricQuery(metrics=("gmv",), group_by=("metric_time",)), "time_grain"),
        (MetricQuery(metrics=("gmv",), order_by=("-profit",)), "order_by"),
        (
            MetricQuery(metrics=("gmv",), start_date=date(2018, 1, 1), end_date=date(2017, 1, 1)),
            "after end_date",
        ),
        (MetricQuery(metrics=("order_count",), group_by=("seller_id",)), "cannot be used"),
    ],
)
def test_plan_errors(catalog: MetricCatalog, query: MetricQuery, message: str) -> None:
    with pytest.raises(SemanticQueryError, match=message):
        build_plan(query, catalog)


def test_duplicate_dimension_is_ignored(catalog: MetricCatalog) -> None:
    plan = build_plan(
        MetricQuery(metrics=("gmv",), group_by=("customer_state", "customer_state")), catalog
    )
    assert plan.group_by_names == ("order__customer_state",)


def test_filter_rendering_and_injection_resistance() -> None:
    def f(op: str, value: object) -> MetricFilter:
        return MetricFilter(dimension="customer_state", operator=op, value=value)  # type: ignore[arg-type]

    d = "order__customer_state"
    assert render_filter(f("in", ("SP", "RJ")), d).endswith("in ('SP', 'RJ')")
    assert render_filter(f("not_in", "SP"), d).endswith("not in ('SP')")
    assert render_filter(f(">=", 3), d).endswith(">= 3")
    assert render_filter(f("=", True), d).endswith("= true")
    assert render_filter(f("=", "d'oeste"), d).endswith("= 'd''oeste'")
    for evil in ("x' or 1=1 --", "{{ env_var('X') }}", "a;drop", "x\ny"):
        with pytest.raises(SemanticQueryError):
            render_filter(f("=", evil), d)
    with pytest.raises(SemanticQueryError):
        render_filter(f("in", ()), d)
    with pytest.raises(SemanticQueryError):
        render_filter(f("=", ("a", "b")), d)


# ----------------------------------------------------------------------------- MetricFlow


def _dbt_executable() -> str | None:
    if importlib.util.find_spec("metricflow") is None:
        return None
    return shutil.which("dbt", path=str(Path(sys.executable).parent))


@pytest.fixture(scope="session")
def manifest_path(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    dbt = _dbt_executable()
    if dbt is None:
        pytest.skip("dbt / metricflow not installed (uv sync --extra data)")
    assert ROOT is not None
    target = tmp_path_factory.mktemp("dbt_target")
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "DBT_SEND_ANONYMOUS_USAGE_STATS": "false",
    }
    proc = subprocess.run(  # noqa: S603 - fixed argv, local dbt
        [
            dbt,
            "parse",
            "--project-dir",
            str(ROOT / "dbt"),
            "--profiles-dir",
            str(ROOT / "dbt"),
            "--target-path",
            str(target),
            "--log-path",
            str(target / "logs"),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    manifest = target / "semantic_manifest.json"
    if proc.returncode != 0 or not manifest.is_file():
        pytest.fail(f"dbt parse failed: {proc.stdout[-2000:]} {proc.stderr[-2000:]}")
    return manifest


@pytest.fixture(scope="module")
def layer(manifest_path: Path) -> MetricFlowSemanticLayer:
    runner = GuardedSqlRunner(FakeExecutor(default=result(("x",), [(1,)])), GUARD)
    sl = MetricFlowSemanticLayer(runner=runner, manifest_path=manifest_path)
    assert sl.warm_up()
    return sl


def test_every_metric_and_allowed_dimension_compiles(
    layer: MetricFlowSemanticLayer, catalog: MetricCatalog
) -> None:
    for metric in catalog.public_metrics():
        for dim in (None, *catalog.dimensions_for(metric.name)):
            q = MetricQuery(
                metrics=(metric.name,),
                group_by=(dim,) if dim else (),
                time_grain="month" if dim is None else None,
            )
            sql = layer.compile(q)
            decision = GUARD.check(sql)
            assert decision.allowed, (metric.name, dim, decision.reason)
            assert not is_dangerous_sql(decision.sql)


@pytest.mark.parametrize(
    ("metric", "mf_dimension"),
    [
        ("order_count", "product__product_category"),
        ("average_review_score", "seller__seller_state"),
        ("repeat_customer_rate", "order__order_status"),
    ],
)
def test_metricflow_rejects_what_the_catalog_forbids(
    layer: MetricFlowSemanticLayer, metric: str, mf_dimension: str
) -> None:
    plan = MetricFlowPlan(
        metric_names=(metric,),
        group_by_names=(mf_dimension,),
        where=(),
        start=None,
        end=None,
        select_list=(metric,),
        order_by=(),
        limit=None,
    )
    with pytest.raises(SemanticQueryError, match="MetricFlow could not compile"):
        layer.compiler.compile_plan(plan)


def test_filters_time_range_and_query(layer: MetricFlowSemanticLayer) -> None:
    q = MetricQuery(
        metrics=("gmv",),
        group_by=("product_category",),
        filters=(MetricFilter(dimension="order_status", operator="in", value=("delivered",)),),
        start_date=date(2017, 1, 1),
        end_date=date(2017, 12, 31),
        order_by=("-gmv",),
        limit=3,
    )
    sql = layer.compile(q)
    assert "'delivered'" in sql
    assert "2017-01-01" in sql
    assert "limit 3" in sql
    executed_sql, res = layer.query(q)
    assert "LIMIT 3" in executed_sql
    assert res.columns == ("x",)
    assert [m.name for m in layer.list_metrics()][:2] == ["gmv", "order_count"]
    assert layer.describe_metric("freight_ratio").type == "ratio"


def test_unavailable_paths(tmp_path: Path) -> None:
    missing = MetricFlowCompiler(tmp_path / "nope.json")
    assert not missing.warm_up()
    with pytest.raises(SemanticLayerUnavailable, match="manifest not found"):
        missing.compile_plan(MetricFlowPlan(("gmv",), (), (), None, None, ("gmv",), (), None))
    sl = MetricFlowSemanticLayer(
        runner=None, yaml_dir=tmp_path / "none", manifest_path=tmp_path / "nope.json"
    )
    assert not sl.available
    assert not sl.warm_up()
    with pytest.raises(SemanticLayerUnavailable):
        sl.list_metrics()
    with pytest.raises(SemanticLayerUnavailable):
        sl.run(MetricQuery(metrics=("gmv",)))
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "m.yml").write_text("metrics:\n  - label: no name\n", encoding="utf-8")
    assert not MetricFlowSemanticLayer(runner=None, yaml_dir=bad).available


# ----------------------------------------------------------------------------- review item 8


def test_available_requires_a_manifest_not_just_the_yaml(tmp_path: Path) -> None:
    sl = MetricFlowSemanticLayer(runner=None, manifest_path=tmp_path / "missing.json")
    assert sl.catalog.metrics  # YAML catalog loads fine ...
    assert not sl.available  # ... but MetricFlow cannot, so the agent must not offer it


def test_available_with_a_real_manifest(manifest_path: Path) -> None:
    sl = MetricFlowSemanticLayer(runner=None, manifest_path=manifest_path)
    assert sl.available
    assert sl.compiler.loadable


def test_corrupt_manifest_flips_available_and_stays_failed(tmp_path: Path) -> None:
    pytest.importorskip("metricflow")
    broken = tmp_path / "semantic_manifest.json"
    broken.write_text('{"semantic_models": "not a list"}', encoding="utf-8")
    sl = MetricFlowSemanticLayer(runner=None, manifest_path=broken)
    assert sl.available  # cheap check: file exists, MetricFlow installed
    assert not sl.warm_up()  # the real load fails ...
    assert not sl.available  # ... and availability reflects it from then on
    with pytest.raises(SemanticLayerUnavailable, match="could not be loaded"):
        sl.compile(MetricQuery(metrics=("gmv",)))
