"""Fixture generation: refuses sample data, keeps diffs stable, never needs a real database."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from evals import GOLDEN_DIR, fixtures
from evals.dataset import (
    FixtureRecord,
    fixture_path_for,
    read_fixture_file,
    render_fixture_file,
    sql_fingerprint,
)
from evals.fixtures import (
    EXIT_NO_DB,
    EXIT_SAMPLE_DATA,
    LoadInfo,
    SampleDataError,
    assert_not_sample,
    latest_load_info,
)


class FakeCursor:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row


class FakeAdmin:
    """Stands in for the admin connection: answers the `raw._load_metadata` query only."""

    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self.row = row
        self.queries: list[str] = []

    def execute(self, sql: str) -> FakeCursor:
        self.queries.append(sql)
        assert "_load_metadata" in sql
        return FakeCursor(self.row)

    def __enter__(self) -> FakeAdmin:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def sample_row() -> tuple[Any, ...]:
    return ("run-1", datetime(2026, 1, 1, tzinfo=UTC), "sample", "ingestion/sample/olist")


def test_latest_load_info_reads_the_newest_row() -> None:
    admin = FakeAdmin(("run-9", datetime(2026, 2, 1, tzinfo=UTC), "local", "data/raw/olist"))
    info = latest_load_info(admin)  # type: ignore[arg-type]
    assert info.source_kind == "local"
    assert "order by loaded_at desc limit 1" in admin.queries[0]


def test_sample_data_is_refused() -> None:
    info = latest_load_info(FakeAdmin(sample_row()))  # type: ignore[arg-type]
    with pytest.raises(SampleDataError, match="sample"):
        assert_not_sample(info)


def test_sample_data_override_exists_for_tests_only() -> None:
    assert_not_sample(LoadInfo("r", "t", "sample"), allow_sample=True)


@pytest.mark.parametrize("kind", ["local", "kaggle"])
def test_real_data_is_accepted(kind: str) -> None:
    assert_not_sample(LoadInfo("r", "t", kind))


def test_missing_provenance_is_refused() -> None:
    with pytest.raises(SampleDataError, match="empty"):
        latest_load_info(FakeAdmin(None))  # type: ignore[arg-type]


def test_main_refuses_to_snapshot_sample_data_and_writes_nothing(monkeypatch) -> None:
    monkeypatch.setattr(fixtures, "connect_admin", lambda: FakeAdmin(sample_row()))
    monkeypatch.setattr(fixtures, "connect_ro", lambda: FakeAdmin(None))
    ran: list[str] = []
    monkeypatch.setattr(fixtures, "execute_question", lambda *a, **k: ran.append("x"))
    snapshot = {p: p.read_bytes() for p in GOLDEN_DIR.rglob("*.fixtures.json")}
    assert snapshot
    assert fixtures.main(["--all"]) == EXIT_SAMPLE_DATA
    assert ran == []  # not a single expected_sql was executed
    assert {p: p.read_bytes() for p in GOLDEN_DIR.rglob("*.fixtures.json")} == snapshot


def test_main_reports_unreachable_database(monkeypatch) -> None:
    def boom() -> None:
        raise OSError("connection refused")

    monkeypatch.setattr(fixtures, "connect_admin", boom)
    assert fixtures.main([]) == EXIT_NO_DB


def test_fixture_file_round_trips_and_is_diff_friendly(tmp_path) -> None:
    when = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    recs = {
        "b-002": FixtureRecord("b-002", "h2", when, ("a", "b"), ((1, "x"), (2.5, None))),
        "a-001": FixtureRecord("a-001", "h1", when, ("n",), ((3,),)),
    }
    text = render_fixture_file({"source_kind": "local"}, recs)
    assert text.index('"a-001"') < text.index('"b-002"')  # sorted ids
    assert "[2.5, null]" in text  # one row per line
    path = tmp_path / "x.fixtures.json"
    path.write_text(text, encoding="utf-8")
    meta, back = read_fixture_file(path)
    assert meta == {"source_kind": "local"}
    assert back == recs


def test_sql_fingerprint_ignores_whitespace_only() -> None:
    assert sql_fingerprint("select  1\nfrom marts.dim_date") == sql_fingerprint(
        "select 1 from marts.dim_date"
    )
    assert sql_fingerprint("select 1") != sql_fingerprint("select 2")


def test_build_records_keeps_generated_at_when_unchanged(monkeypatch, tmp_path) -> None:
    yml = tmp_path / "aggregation.yml"
    yml.write_text(
        "- id: aggregation-001\n  question: q\n  category: aggregation\n  difficulty: 1\n"
        "  expected_sql: select count(*) as n from marts.fct_orders\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(fixtures, "execute_question", lambda conn, sql: (("n",), ((5,),)))
    t1 = datetime(2026, 1, 1, tzinfo=UTC)
    recs, errors, empty, changed = fixtures.build_records(
        object(), yml, only=None, regenerate_all=False, now=t1
    )  # type: ignore[arg-type]
    assert changed == ["aggregation-001"]
    assert not errors
    assert not empty
    fixture_path_for(yml).write_text(render_fixture_file({}, recs), encoding="utf-8")
    t2 = datetime(2026, 2, 1, tzinfo=UTC)
    recs2, _e, _m, changed2 = fixtures.build_records(
        object(), yml, only=None, regenerate_all=True, now=t2
    )  # type: ignore[arg-type]
    assert changed2 == []  # identical result: untouched, so no diff
    assert recs2["aggregation-001"].generated_at == t1


def test_build_records_flags_empty_results_and_sql_errors(monkeypatch, tmp_path) -> None:
    yml = tmp_path / "ranking.yml"
    yml.write_text(
        "- id: ranking-001\n  question: q\n  category: ranking\n  difficulty: 1\n"
        "  expected_sql: select 1 from marts.dim_date where false\n"
        "- id: ranking-002\n  question: q\n  category: ranking\n  difficulty: 1\n"
        "  expected_sql: select nope from marts.dim_date\n",
        encoding="utf-8",
    )

    def fake(conn: object, sql: str) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]:
        if "nope" in sql:
            raise RuntimeError('column "nope" does not exist')
        return ("x",), ()

    monkeypatch.setattr(fixtures, "execute_question", fake)
    recs, errors, empty, _ = fixtures.build_records(
        object(), yml, only=None, regenerate_all=False, now=datetime.now(UTC)
    )  # type: ignore[arg-type]
    assert empty == ["ranking-001"]
    assert errors
    assert errors[0][0] == "ranking-002"
    assert "ranking-002" not in recs


def test_check_mode_passes_for_the_committed_set() -> None:
    assert fixtures.check_fixtures() == []


# ---------------------------------------------------------- alternatives, fingerprint, verify

ALT_YML = (
    "- id: ambiguous-001\n  question: q\n  category: ambiguous\n  difficulty: 1\n"
    "  expected_sql: select 1 as n from marts.fct_orders\n"
    "  alternatives:\n"
    "    - sql: select 2 as n from marts.fct_orders\n"
    "      notes: other reading\n"
)


def fake_execute(conn: object, sql: str) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]:
    return ("n",), ((int(sql.split()[1]),),)


def test_build_records_fills_alternative_results_with_their_own_hash(monkeypatch, tmp_path) -> None:
    yml = tmp_path / "ambiguous.yml"
    yml.write_text(ALT_YML, encoding="utf-8")
    monkeypatch.setattr(fixtures, "execute_question", fake_execute)
    recs, errors, _empty, changed = fixtures.build_records(
        object(), yml, only=None, regenerate_all=False, now=datetime.now(UTC)
    )  # type: ignore[arg-type]
    assert not errors
    assert changed == ["ambiguous-001"]
    rec = recs["ambiguous-001"]
    assert rec.rows == ((1,),)
    (alt,) = rec.alternatives
    assert alt.rows == ((2,),)
    assert alt.sql_sha256 == sql_fingerprint("select 2 as n from marts.fct_orders")
    # round trip through the file
    path = fixture_path_for(yml)
    path.write_text(render_fixture_file({}, recs), encoding="utf-8")
    assert read_fixture_file(path)[1] == recs


def test_changing_an_alternative_makes_the_fixture_stale(monkeypatch, tmp_path) -> None:
    from evals.dataset import load_yaml_questions

    yml = tmp_path / "ambiguous.yml"
    yml.write_text(ALT_YML, encoding="utf-8")
    monkeypatch.setattr(fixtures, "execute_question", fake_execute)
    recs, *_ = fixtures.build_records(
        object(), yml, only=None, regenerate_all=False, now=datetime.now(UTC)
    )  # type: ignore[arg-type]
    (q,) = load_yaml_questions(yml)
    assert recs["ambiguous-001"].is_fresh_for(q)
    yml.write_text(ALT_YML.replace("select 2 as n", "select 3 as n"), encoding="utf-8")
    (q2,) = load_yaml_questions(yml)
    assert not recs["ambiguous-001"].is_fresh_for(q2)
    yml.write_text(ALT_YML.split("  alternatives:")[0], encoding="utf-8")
    (q3,) = load_yaml_questions(yml)
    assert not recs["ambiguous-001"].is_fresh_for(q3)  # alternative removed: regenerate
    again, _e, _m, changed = fixtures.build_records(
        object(), yml, only=None, regenerate_all=False, now=datetime.now(UTC)
    )  # type: ignore[arg-type]
    assert changed == ["ambiguous-001"]
    assert again["ambiguous-001"].alternatives == ()


def test_committed_alternatives_have_ready_results() -> None:
    from evals.dataset import load_golden

    with_alts = [q for q in load_golden("all").questions if q.alternatives]
    assert {q.id for q in with_alts} >= {"ambiguous-004", "ambiguous-010", "ambiguous-015"}
    for q in with_alts:
        for alt in q.alternatives:
            assert alt.expected_result is not None
            assert alt.expected_result.status == "ready"
            assert alt.expected_result.rows


def test_verify_reports_drift_and_clean_runs(monkeypatch) -> None:
    from evals.dataset import load_golden

    by_id = load_golden("all").by_id()
    served = {sql_fingerprint(q.expected_sql or ""): q for q in by_id.values() if q.expected_sql}
    for q in by_id.values():
        for a in q.alternatives:
            served[sql_fingerprint(a.sql)] = q  # alternatives are served from the same fixtures
    results: dict[str, tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]] = {}
    for q in by_id.values():
        if q.expected_sql and q.expected_result:
            results[sql_fingerprint(q.expected_sql)] = (
                q.expected_result.columns,
                q.expected_result.rows,
            )
        for a in q.alternatives:
            assert a.expected_result
            results[sql_fingerprint(a.sql)] = (a.expected_result.columns, a.expected_result.rows)
    monkeypatch.setattr(
        fixtures, "execute_question", lambda conn, sql: results[sql_fingerprint(sql)]
    )
    assert fixtures.verify_fixtures(object()) == []  # type: ignore[arg-type]
    drifted = dict(results)
    key = sql_fingerprint(by_id["aggregation-001"].expected_sql or "")
    drifted[key] = (("order_count",), ((1,),))
    alt_key = sql_fingerprint(by_id["ambiguous-004"].alternatives[0].sql)
    drifted[alt_key] = (("seller_id", "gmv"), (("x", 1.0),))
    monkeypatch.setattr(
        fixtures, "execute_question", lambda conn, sql: drifted[sql_fingerprint(sql)]
    )
    problems = fixtures.verify_fixtures(object())  # type: ignore[arg-type]
    assert any(p.startswith("aggregation-001 [primary]: drift") for p in problems)
    assert any(p.startswith("ambiguous-004 [alternative-1]: drift") for p in problems)


def test_verify_main_exits_nonzero_on_drift_and_on_a_changed_warehouse(monkeypatch) -> None:
    stored = fixtures_meta_fingerprint()
    monkeypatch.setattr(fixtures, "verify_fixtures", lambda ro: [])
    assert fixtures._verify_main(object(), stored) == 0  # type: ignore[arg-type]
    assert fixtures._verify_main(object(), dict(stored, orders_count=1)) == 1  # type: ignore[arg-type]
    monkeypatch.setattr(fixtures, "verify_fixtures", lambda ro: ["a-001: drift"])
    assert fixtures._verify_main(object(), stored) == 1  # type: ignore[arg-type]


def fixtures_meta_fingerprint() -> dict[str, Any]:
    meta, _ = read_fixture_file(GOLDEN_DIR / "aggregation.fixtures.json")
    return dict(meta["fingerprint"])


def test_every_fixture_file_carries_the_same_warehouse_fingerprint() -> None:
    from evals.dataset import yaml_files

    prints = set()
    for path in yaml_files("all"):
        fx = fixture_path_for(path)
        if fx.exists():
            meta, _ = read_fixture_file(fx)
            assert meta["fingerprint"], fx
            prints.add(str(sorted(meta["fingerprint"].items())))
    assert len(prints) == 1


def test_fingerprint_diff_and_fixed_keys() -> None:
    from evals.db import FINGERPRINT_SQL, fingerprint_diff

    stored = fixtures_meta_fingerprint()
    assert set(stored) == {"orders_count", "gmv_valid", "min_order_date", "max_order_date"}
    assert fingerprint_diff(stored, dict(stored)) == []
    (line,) = fingerprint_diff(stored, dict(stored, gmv_valid=1.0))
    assert "gmv_valid" in line
    assert "fct_orders" in FINGERPRINT_SQL
    assert "is_valid_order" in FINGERPRINT_SQL
