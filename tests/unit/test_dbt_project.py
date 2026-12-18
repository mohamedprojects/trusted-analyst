"""Static checks on the dbt project (no database, no dbt invocation).

These guard the conventions in CLAUDE.md and the contracts in `trusted_analyst.contracts`:
documented models and columns, keys tested, PII kept out of marts, metrics defined.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from trusted_analyst.contracts import (
    DIMENSION_NAMES,
    MARTS,
    METRIC_NAMES,
    PII_COLUMN_DENYLIST,
)

DBT_DIR = Path(__file__).resolve().parents[2] / "dbt"
MODELS_DIR = DBT_DIR / "models"
SQL_KEYWORDS = re.compile(
    r"\b(SELECT|FROM|WHERE|JOIN|GROUP BY|ORDER BY|LEFT JOIN|INNER JOIN|CASE WHEN|COALESCE)\b"
)


def _load_models() -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    for path in MODELS_DIR.rglob("*.yml"):
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for model in doc.get("models", []):
            models[model["name"]] = model
    return models


MODELS = _load_models()


def _test_names(column: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for test in column.get("data_tests", []):
        names.add(test if isinstance(test, str) else next(iter(test)))
    return names


def test_every_sql_model_is_documented_and_vice_versa() -> None:
    sql_models = {p.stem for p in MODELS_DIR.rglob("*.sql")}
    assert sql_models == set(MODELS)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_model_and_columns_have_descriptions(name: str) -> None:
    model = MODELS[name]
    assert str(model.get("description", "")).strip(), f"{name} lacks a description"
    assert model.get("columns"), f"{name} documents no columns"
    for column in model["columns"]:
        assert str(column.get("description", "")).strip(), f"{name}.{column['name']} undocumented"


@pytest.mark.parametrize("name", sorted(MARTS))
def test_mart_matches_contract_and_key_is_tested(name: str) -> None:
    mart = MARTS[name]
    model = MODELS[name]
    columns = {c["name"]: c for c in model["columns"]}
    assert set(mart.columns) <= set(columns), "contract columns missing from the YAML docs"
    assert {"unique", "not_null"} <= _test_names(columns[mart.primary_key])
    # the SQL selects every contract column (cheap textual check; the DB test verifies for real)
    sql = (MODELS_DIR / "marts" / f"{name}.sql").read_text(encoding="utf-8")
    for column in mart.columns:
        assert re.search(rf"\b{column}\b", sql), f"{name}.sql does not select {column}"


def test_no_mart_documents_a_pii_column() -> None:
    for name in MARTS:
        documented = {c["name"].lower() for c in MODELS[name]["columns"]}
        assert not documented & PII_COLUMN_DENYLIST, name


def test_every_fk_style_mart_column_has_a_relationship_test() -> None:
    expected = {
        ("fct_orders", "customer_key"),
        ("fct_order_items", "order_id"),
        ("fct_order_items", "product_id"),
        ("fct_order_items", "seller_id"),
        ("fct_payments", "order_id"),
        ("fct_reviews", "order_id"),
    }
    for model, column in expected:
        col = next(c for c in MODELS[model]["columns"] if c["name"] == column)
        assert "relationships" in _test_names(col), f"{model}.{column}"


@pytest.mark.parametrize("path", sorted(MODELS_DIR.rglob("*.sql")), ids=lambda p: p.stem)
def test_sql_uses_lowercase_keywords(path: Path) -> None:
    code = re.sub(r"--.*", "", path.read_text(encoding="utf-8"))
    code = re.sub(r"\{#.*?#\}", "", code, flags=re.DOTALL)
    assert not SQL_KEYWORDS.search(code), f"{path.name}: use lowercase SQL keywords"


def test_all_contract_metrics_are_defined_and_documented() -> None:
    doc = yaml.safe_load((MODELS_DIR / "semantic" / "metrics.yml").read_text(encoding="utf-8"))
    metrics = {m["name"]: m for m in doc["metrics"]}
    assert set(METRIC_NAMES) <= set(metrics)
    assert all(str(m.get("description", "")).strip() for m in metrics.values())
    prose = (DBT_DIR / "METRICS.md").read_text(encoding="utf-8")
    for name in METRIC_NAMES:
        assert f"`{name}`" in prose, f"METRICS.md does not define {name}"


def test_semantic_models_cover_contract_dimensions() -> None:
    doc = yaml.safe_load(
        (MODELS_DIR / "semantic" / "semantic_models.yml").read_text(encoding="utf-8")
    )
    dimension_names = {d["name"] for sm in doc["semantic_models"] for d in sm.get("dimensions", [])}
    assert set(DIMENSION_NAMES) <= dimension_names
    prose = (DBT_DIR / "METRICS.md").read_text(encoding="utf-8")
    for name in DIMENSION_NAMES:
        assert f"`{name}`" in prose


def test_profiles_have_no_secrets_and_read_env() -> None:
    text = (DBT_DIR / "profiles.yml").read_text(encoding="utf-8")
    assert "env_var('POSTGRES_HOST'" in text
    assert "env_var('POSTGRES_PASSWORD', 'change-me')" in text  # compose default only


def test_analyst_role_script_enforces_the_guardrails() -> None:
    script = (
        Path(__file__).resolve().parents[2] / "ingestion/sql/create_analyst_ro.sql"
    ).read_text(encoding="utf-8")
    assert "statement_timeout" in script
    assert "'10s'" in script
    assert "default_transaction_read_only" in script
    assert "grant select on all tables in schema marts" in script
    assert "alter default privileges" in script
    assert not re.search(r"grant\s+(insert|update|delete|all)", script, re.IGNORECASE)
    assert "revoke connect, temporary on database" in script
    assert "change-me" not in script, "no password fallback in SQL: the settings supply it"
    assert "must be set" in script
