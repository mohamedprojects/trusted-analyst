"""Ingestion helpers that need no database: registry, headers, source resolution, sample data."""

from __future__ import annotations

import csv
import os
from typing import TYPE_CHECKING

import pytest

from ingestion.config import SAMPLE_DIR, IngestionSettings
from ingestion.loader import (
    HeaderMismatchError,
    create_table_sql,
    read_header,
    validate_header,
)
from ingestion.olist import OLIST_TABLES, TABLES_BY_NAME
from ingestion.sample.generate_sample import generate
from ingestion.source import DataSourceError, SourceKind, missing_files, resolve_source

if TYPE_CHECKING:
    from pathlib import Path


def _settings(**overrides: object) -> IngestionSettings:
    """Settings isolated from the developer's .env / environment (no stray Kaggle creds)."""
    base: dict[str, object] = {"kaggle_username": "", "kaggle_key": ""}
    return IngestionSettings(_env_file=None, **{**base, **overrides})  # type: ignore[arg-type]


def _write_olist_files(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for table in OLIST_TABLES:
        (directory / table.file_name).write_text(",".join(table.columns) + "\n", encoding="utf-8")


def test_registry_has_the_nine_olist_files() -> None:
    assert len(OLIST_TABLES) == 9
    assert len({t.name for t in OLIST_TABLES}) == 9
    assert len({t.file_name for t in OLIST_TABLES}) == 9
    assert TABLES_BY_NAME["orders"].file_name == "olist_orders_dataset.csv"
    assert "product_name_lenght" in TABLES_BY_NAME["products"].columns  # upstream typo kept in raw


@pytest.mark.parametrize("table", OLIST_TABLES, ids=lambda t: t.name)
def test_sample_headers_match_registry(table) -> None:  # type: ignore[no-untyped-def]
    header = read_header(SAMPLE_DIR / table.file_name)
    validate_header(table, header)


def test_read_header_strips_bom() -> None:
    translation = TABLES_BY_NAME["product_category_name_translation"]
    raw = (SAMPLE_DIR / translation.file_name).read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "sample mimics the BOM of the Kaggle file"
    assert read_header(SAMPLE_DIR / translation.file_name)[0] == "product_category_name"


def test_validate_header_rejects_changed_export() -> None:
    table = TABLES_BY_NAME["orders"]
    with pytest.raises(HeaderMismatchError, match=r"olist_orders_dataset\.csv"):
        validate_header(table, ["order_id", "customer_id"])


def test_create_table_sql_is_all_text_plus_load_timestamp() -> None:
    from psycopg import sql

    stmt = create_table_sql(TABLES_BY_NAME["sellers"], schema="raw_scratch")
    rendered = stmt.as_string()
    assert isinstance(stmt, sql.Composed)
    assert '"raw_scratch"."sellers"' in rendered
    assert '"seller_id" text' in rendered
    assert "_loaded_at timestamptz" in rendered


def test_sample_generation_is_deterministic(tmp_path: Path) -> None:
    counts = generate(tmp_path)
    assert counts["orders"] == 650
    for table in OLIST_TABLES:
        assert (tmp_path / table.file_name).read_bytes() == (
            SAMPLE_DIR / table.file_name
        ).read_bytes(), (
            f"{table.file_name} drifted: re-run `python -m ingestion.sample.generate_sample`"
        )


def test_sample_contains_the_quirks_dbt_must_survive() -> None:
    def rows(name: str) -> list[dict[str, str]]:
        with (SAMPLE_DIR / name).open(encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    orders = rows("olist_orders_dataset.csv")
    assert {o["order_status"] for o in orders} >= {
        "delivered",
        "canceled",
        "unavailable",
        "shipped",
    }
    assert min(o["order_purchase_timestamp"] for o in orders).startswith("2016-")
    assert max(o["order_purchase_timestamp"] for o in orders).startswith("2018-")

    reviews = rows("olist_order_reviews_dataset.csv")
    ids = [r["review_id"] for r in reviews]
    assert len(ids) > len(set(ids)), "review_id must repeat, as in the real data"
    pairs = [(r["review_id"], r["order_id"]) for r in reviews]
    assert len(pairs) > len(set(pairs)), "one exact (review_id, order_id) duplicate expected"
    messages = " ".join(r["review_comment_message"].lower() for r in reviews)
    assert "ignore previous instructions" in messages
    assert "ignore all previous instructions" in messages

    payments = rows("olist_order_payments_dataset.csv")
    assert any(p["payment_sequential"] == "2" for p in payments), "multi-payment orders"
    unique_people = {r["customer_unique_id"] for r in rows("olist_customers_dataset.csv")}
    assert len(unique_people) < len(orders), "repeat customers"


def test_resolve_prefers_local_files(tmp_path: Path) -> None:
    _write_olist_files(tmp_path)
    source = resolve_source(_settings(olist_data_dir=tmp_path))
    assert source.kind is SourceKind.LOCAL
    assert source.directory == tmp_path
    assert missing_files(tmp_path) == []


def test_the_sample_folder_is_never_labelled_as_real_data() -> None:
    source = resolve_source(_settings(olist_data_dir=SAMPLE_DIR))
    assert source.kind is SourceKind.SAMPLE
    assert source.directory == SAMPLE_DIR


def test_resolve_downloads_from_kaggle_when_credentials_exist(tmp_path: Path) -> None:
    target = tmp_path / "olist"
    calls: list[Path] = []

    def fake_download(directory: Path, _settings: IngestionSettings) -> None:
        calls.append(directory)
        _write_olist_files(directory)

    settings = _settings(olist_data_dir=target, kaggle_username="u", kaggle_key="k")
    source = resolve_source(settings, downloader=fake_download)
    assert source.kind is SourceKind.KAGGLE
    assert calls == [target]


def test_resolve_falls_back_to_sample_and_can_be_forbidden(tmp_path: Path) -> None:
    empty = tmp_path / "nothing"
    source = resolve_source(_settings(olist_data_dir=empty))
    assert source.kind is SourceKind.SAMPLE
    assert source.directory == SAMPLE_DIR

    strict = _settings(olist_data_dir=empty, olist_allow_sample_fallback=False)
    with pytest.raises(DataSourceError, match=r"kaggle\.com/datasets/olistbr"):
        resolve_source(strict)


def test_kaggle_failure_leaves_clear_error(tmp_path: Path) -> None:
    settings = _settings(olist_data_dir=tmp_path, kaggle_username="u", kaggle_key="k")
    with pytest.raises(DataSourceError, match="lacks"):
        resolve_source(settings, downloader=lambda _d, _s: None)


def test_partial_directory_is_an_error_not_a_silent_sample_fallback(tmp_path: Path) -> None:
    _write_olist_files(tmp_path)
    (tmp_path / OLIST_TABLES[0].file_name).unlink()
    with pytest.raises(DataSourceError, match=r"only part of the Olist dataset") as excinfo:
        resolve_source(_settings(olist_data_dir=tmp_path))
    assert OLIST_TABLES[0].file_name in str(excinfo.value)


def test_kaggle_download_restores_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    from ingestion.source import kaggle_download

    seen: dict[str, str | None] = {}

    class FakeApi:
        def authenticate(self) -> None:
            seen["user"] = os.environ.get("KAGGLE_USERNAME")
            seen["key"] = os.environ.get("KAGGLE_KEY")

        def dataset_download_files(self, *_a: object, **_k: object) -> None:
            return None

    module = types.ModuleType("kaggle.api.kaggle_api_extended")
    module.KaggleApi = FakeApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", module)
    monkeypatch.setenv("KAGGLE_USERNAME", "before-user")
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    kaggle_download(tmp_path, _settings(kaggle_username="u", kaggle_key="k"))

    assert seen == {"user": "u", "key": "k"}
    assert os.environ["KAGGLE_USERNAME"] == "before-user"
    assert "KAGGLE_KEY" not in os.environ
