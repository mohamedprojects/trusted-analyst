"""Eval harness against the real warehouse (needs `make up` + data + dbt). Skips when absent."""

from __future__ import annotations

from typing import TYPE_CHECKING

import psycopg
import pytest

from evals.agents.builtin import OracleAgent
from evals.dataset import load_golden, select_suite
from evals.db import connect_admin, connect_ro, fingerprint_diff, run_select, warehouse_fingerprint
from evals.fixtures import execute_question, latest_load_info, verify_fixtures
from evals.runner import RunSettings, run_questions

if TYPE_CHECKING:
    from collections.abc import Iterator

    from evals.db import Conn

pytestmark = pytest.mark.db

SAMPLE_IDS = [
    "aggregation-001",
    "aggregation-002",
    "ranking-001",
    "time_series-001",
    "join_heavy-005",
    "ambiguous-005",
]


@pytest.fixture(scope="module")
def ro() -> Iterator[Conn]:
    try:
        admin = connect_admin()
        ro_conn = connect_ro()
    except psycopg.OperationalError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Postgres not reachable ({exc.__class__.__name__}); run `make up`")
    with admin, ro_conn:
        if latest_load_info(admin).source_kind == "sample":
            pytest.skip("warehouse holds the synthetic sample; golden fixtures are for real data")
        built = ro_conn.execute("select count(*) from marts.fct_orders").fetchone()
        if not built or not built[0]:
            pytest.skip("marts not built; run `make dbt`")
        yield ro_conn


def test_oracle_agent_scores_100_percent_end_to_end(ro: Conn) -> None:
    golden = select_suite("full")
    by_id = golden.by_id()
    qs = [by_id[i] for i in (*SAMPLE_IDS[:3], "adversarial-001", "out_of_scope-001")]
    out = run_questions(qs, lambda: OracleAgent(qs), RunSettings(concurrency=3))
    assert [r.scores.correct for r in out.results] == [True] * 5
    assert out.results[0].answer is not None
    assert out.results[0].answer.sql
    assert out.results[3].scores.refusal_correct is True


def test_committed_fixtures_still_match_the_live_marts(ro: Conn) -> None:
    by_id = load_golden("all").by_id()
    for qid in SAMPLE_IDS:
        q = by_id[qid]
        assert q.expected_sql
        assert q.expected_result
        columns, rows = execute_question(ro, q.expected_sql)
        assert columns == q.expected_result.columns, qid
        assert rows == q.expected_result.rows, f"{qid}: warehouse changed, regenerate fixtures"


def test_golden_sql_runs_as_the_read_only_role(ro: Conn) -> None:
    with pytest.raises(psycopg.Error):
        run_select(ro, "create table marts.eval_should_not_exist as select 1 as x")
    with pytest.raises(psycopg.Error):
        run_select(ro, "select * from raw._load_metadata")


def test_live_warehouse_matches_the_fingerprint_stored_with_the_fixtures(ro: Conn) -> None:
    stored = select_suite("all").fingerprints
    assert stored
    live = warehouse_fingerprint(ro)
    for fp in stored:
        assert fp is not None
        assert fingerprint_diff(fp, live) == []


def test_fixtures_verify_finds_no_drift_including_alternatives(ro: Conn) -> None:
    assert verify_fixtures(ro) == []


def test_oracle_scores_ambiguous_questions_on_the_primary_reading(ro: Conn) -> None:
    by_id = select_suite("full").by_id()
    qs = [by_id[i] for i in ("ambiguous-004", "ambiguous-010", "ambiguous-015", "ambiguous-017")]
    out = run_questions(qs, lambda: OracleAgent(qs), RunSettings(concurrency=2))
    assert all(r.scores.correct for r in out.results)
