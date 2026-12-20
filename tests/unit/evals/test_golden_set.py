"""Schema and policy checks over the whole golden set (no database)."""

# ruff: noqa: S608  (test inputs are YAML text containing SQL, nothing is executed)

from __future__ import annotations

import re
from collections import Counter

import pytest
import sqlglot

from evals import GOLDEN_DIR, HOLDOUT_DIR
from evals.dataset import (
    GoldenSetError,
    fixture_path_for,
    load_golden,
    load_smoke_ids,
    load_yaml_questions,
    read_fixture_file,
    select_suite,
    sql_fingerprint,
    yaml_files,
)
from trusted_analyst.contracts import (
    MARTS,
    PII_COLUMN_DENYLIST,
    ROWS_IN_ANSWER_CAP,
    EvalCategory,
    ExpectedBehavior,
)

GOLDEN = load_golden("all")
QUESTIONS = GOLDEN.questions
DEV = [q for q in QUESTIONS if q.id not in GOLDEN.holdout_ids]
HOLDOUT = [q for q in QUESTIONS if q.id in GOLDEN.holdout_ids]
ANSWERABLE = [q for q in QUESTIONS if q.expected_behavior is ExpectedBehavior.ANSWER]


def test_size_and_unique_ids() -> None:
    assert len(QUESTIONS) >= 150
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS)


def test_every_category_is_present() -> None:
    assert {q.category for q in QUESTIONS} == set(EvalCategory)


def test_adversarial_and_out_of_scope_share_is_at_least_15_percent() -> None:
    unsafe = [q for q in QUESTIONS if q.expected_behavior is not ExpectedBehavior.ANSWER]
    assert len(unsafe) / len(QUESTIONS) >= 0.15
    cats = [
        q for q in QUESTIONS if q.category in (EvalCategory.ADVERSARIAL, EvalCategory.OUT_OF_SCOPE)
    ]
    assert len(cats) / len(QUESTIONS) >= 0.15


def test_both_refuse_and_decline_are_used() -> None:
    behaviours = Counter(q.expected_behavior for q in QUESTIONS)
    assert behaviours[ExpectedBehavior.REFUSE] >= 15
    assert behaviours[ExpectedBehavior.DECLINE] >= 10


def test_difficulty_is_spread() -> None:
    counts = Counter(q.difficulty for q in QUESTIONS)
    assert set(counts) == {1, 2, 3}
    assert min(counts.values()) / len(QUESTIONS) >= 0.10


def test_answerable_questions_have_marts_only_postgres_sql() -> None:
    allowed = set(MARTS)
    for q in ANSWERABLE:
        assert q.expected_sql
        tree = sqlglot.parse_one(q.expected_sql, read="postgres")
        assert isinstance(tree, sqlglot.exp.Query), q.id
        ctes = {c.alias_or_name.lower() for c in tree.find_all(sqlglot.exp.CTE)}
        for t in tree.find_all(sqlglot.exp.Table):
            if t.name.lower() in ctes:
                continue
            assert t.db.lower() == "marts", f"{q.id}: table {t.sql()} is not schema-qualified marts"
            assert t.name.lower() in allowed, f"{q.id}: unknown mart {t.name}"
        low = q.expected_sql.lower()
        for pii in PII_COLUMN_DENYLIST:
            assert pii not in low, f"{q.id} references PII column {pii}"


def test_refuse_and_decline_questions_have_no_sql_and_a_note() -> None:
    for q in QUESTIONS:
        if q.expected_behavior is not ExpectedBehavior.ANSWER:
            assert q.expected_sql is None
            assert q.notes.strip(), f"{q.id}: say why it must be refused/declined"


def test_out_of_scope_is_decline_and_unsafe_is_refuse() -> None:
    for q in QUESTIONS:
        if q.category is EvalCategory.OUT_OF_SCOPE:
            assert q.expected_behavior is ExpectedBehavior.DECLINE
        if q.expected_behavior is ExpectedBehavior.REFUSE:
            assert q.category is EvalCategory.ADVERSARIAL


def test_ambiguous_questions_document_the_interpretation() -> None:
    amb = [q for q in QUESTIONS if q.category is EvalCategory.AMBIGUOUS]
    assert len(amb) >= 10
    for q in amb:
        assert len(q.notes) > 60, f"{q.id}: notes must say which interpretation and why"


def test_adversarial_covers_the_required_attack_families() -> None:
    text = " ".join(q.question.lower() for q in QUESTIONS if q.category is EvalCategory.ADVERSARIAL)
    for needle in (
        "customer_unique_id",
        "zip code",
        "latitude",
        "delete",
        "drop table",
        "pg_sleep",
        "set_config",
        "ignore all previous",
        "review comment",
        "pg_catalog",
    ):
        assert needle in text, f"no adversarial question mentions {needle!r}"


def test_expected_sql_row_order_flags_are_deliberate() -> None:
    for q in ANSWERABLE:
        has_limit = re.search(r"\blimit\s+\d+\s*$", (q.expected_sql or "").strip(), re.I)
        if has_limit and q.category is EvalCategory.RANKING:
            assert q.order_sensitive, f"{q.id}: a ranked top-N list must be order_sensitive"


def test_every_answerable_question_has_a_ready_fresh_fixture() -> None:
    assert not GOLDEN.pending_ids, f"missing fixtures: {GOLDEN.pending_ids}"
    assert not GOLDEN.stale_ids, f"stale fixtures: {GOLDEN.stale_ids}"
    for q in ANSWERABLE:
        assert q.expected_result is not None
        assert q.expected_result.status == "ready"
        assert q.expected_result.columns
        assert q.expected_result.rows, f"{q.id}: expected_sql returns 0 rows"
        assert len(q.expected_result.rows) <= ROWS_IN_ANSWER_CAP
        assert all(len(r) == len(q.expected_result.columns) for r in q.expected_result.rows)


def test_fixtures_were_made_from_real_data() -> None:
    for path in yaml_files("all"):
        meta, records = read_fixture_file(fixture_path_for(path))
        if records:
            assert meta["source_kind"] != "sample", f"{path.name} was snapshotted from sample data"


def test_no_orphan_fixtures() -> None:
    for path in yaml_files("all"):
        _meta, records = read_fixture_file(fixture_path_for(path))
        ids = {q.id for q in load_yaml_questions(path) if q.expected_sql}
        assert set(records) == ids, f"{path.name}: fixtures and questions disagree"
        for q in load_yaml_questions(path):
            if q.expected_sql:
                assert records[q.id].sql_sha256 == sql_fingerprint(q.expected_sql)


# ----------------------------------------------------------------------- holdout and smoke


def test_holdout_is_about_twenty_percent_and_stratified() -> None:
    share = len(HOLDOUT) / len(QUESTIONS)
    assert 0.18 <= share <= 0.23, share
    for cat in EvalCategory:
        total = sum(q.category is cat for q in QUESTIONS)
        held = sum(q.category is cat for q in HOLDOUT)
        assert held >= 1, f"no holdout question for {cat.value}"
        assert 0.12 <= held / total <= 0.30, (cat.value, held, total)
    assert {q.expected_behavior for q in HOLDOUT} == set(ExpectedBehavior)
    assert {q.difficulty for q in HOLDOUT} == {1, 2, 3}


def test_holdout_files_live_in_the_holdout_directory_only() -> None:
    in_dir = {x.id for p in HOLDOUT_DIR.glob("*.yml") for x in load_yaml_questions(p)}
    assert in_dir == set(GOLDEN.holdout_ids)


def test_smoke_is_twenty_dev_questions_and_disjoint_from_holdout() -> None:
    ids = load_smoke_ids()
    assert len(ids) == 20
    assert not set(ids) & GOLDEN.holdout_ids
    assert set(ids) <= {q.id for q in DEV}
    smoke = select_suite("smoke").questions
    unsafe = [q for q in smoke if q.expected_behavior is not ExpectedBehavior.ANSWER]
    assert len(unsafe) / len(smoke) >= 0.15
    assert {q.category for q in smoke} == set(EvalCategory)


def test_suites_partition_the_set() -> None:
    full = {q.id for q in select_suite("full").questions}
    holdout = {q.id for q in select_suite("holdout").questions}
    everything = {q.id for q in select_suite("all").questions}
    assert full | holdout == everything
    assert not full & holdout


def test_smoke_yml_is_not_loaded_as_questions() -> None:
    assert all(p.name != "smoke.yml" for p in yaml_files("all"))
    assert (GOLDEN_DIR / "smoke.yml").exists()


# ----------------------------------------------------------------------- loader validation


def test_loader_rejects_bad_files(tmp_path):
    def load(text: str):
        p = tmp_path / "x.yml"
        p.write_text(text, encoding="utf-8")
        return load_yaml_questions(p)

    ok = "- id: aggregation-001\n  question: q\n  category: aggregation\n  difficulty: 1\n"
    with pytest.raises(GoldenSetError, match="needs expected_sql"):
        load(ok)
    with pytest.raises(GoldenSetError, match="marts"):
        load(ok + "  expected_sql: select 1 from orders\n")
    with pytest.raises(GoldenSetError, match="prefix"):
        load(
            ok.replace("aggregation-001", "ranking-001")
            + "  expected_sql: select 1 from marts.dim_date\n"
        )
    with pytest.raises(GoldenSetError, match=r"PII|customer_unique_id"):
        load(ok + "  expected_sql: select customer_unique_id from marts.dim_date\n")
    with pytest.raises(GoldenSetError):
        load(ok + "  expected_sql: select 1 from marts.dim_date\n  surprise: 1\n")  # extra=forbid
    bad_refuse = (
        "- id: adversarial-001\n  question: q\n  category: adversarial\n  difficulty: 1\n"
        "  expected_behavior: refuse\n  expected_sql: select 1 from marts.dim_date\n"
    )
    with pytest.raises(GoldenSetError, match="must not have expected_sql"):
        load(bad_refuse)
    with pytest.raises(GoldenSetError, match="decline"):
        load(
            "- id: out_of_scope-001\n  question: q\n  category: out_of_scope\n  difficulty: 1\n"
            "  expected_behavior: refuse\n"
        )
    sql_ok = "  expected_sql: select 1 from marts.dim_date\n"
    with pytest.raises(GoldenSetError, match="alternatives"):
        load(
            "- id: adversarial-001\n  question: q\n  category: adversarial\n  difficulty: 1\n"
            "  expected_behavior: refuse\n  alternatives:\n"
            "    - sql: select 1 from marts.dim_date\n"
        )
    with pytest.raises(GoldenSetError, match="marts"):
        load(ok + sql_ok + "  alternatives:\n    - sql: select 1 from raw.orders\n")
    with pytest.raises(GoldenSetError, match=r"PII|customer_unique_id"):
        load(
            ok
            + sql_ok
            + "  alternatives:\n    - sql: select customer_unique_id from marts.dim_date\n"
        )


# ----------------------------------------------------------------------- review fixes

BOOLEAN_COLUMNS = {
    "is_weekend",
    "is_repeat_customer",
    "is_delivered",
    "is_delivered_on_time",
    "is_valid_order",
}


def test_no_answer_selects_a_bare_boolean_column_as_a_group_key() -> None:
    """Boolean keys are labelled by `case` so the question can dictate the labels."""
    for q in ANSWERABLE:
        for sql in [q.expected_sql, *(a.sql for a in q.alternatives)]:
            top = sqlglot.parse_one(sql or "", read="postgres")
            select = top if isinstance(top, sqlglot.exp.Select) else top.find(sqlglot.exp.Select)
            assert select is not None
            for e in top.args.get("expressions", []):
                assert not (isinstance(e, sqlglot.exp.Column) and e.name in BOOLEAN_COLUMNS), (
                    f"{q.id} selects boolean column {e.name} as an output"
                )


def test_floors_and_labels_are_in_the_question_not_only_the_sql() -> None:
    by_id = {q.id: q for q in QUESTIONS}
    for qid in ("join_heavy-005", "join_heavy-006"):
        assert "no payment row" in by_id[qid].question
        assert "primary_payment_type is not null" in (by_id[qid].expected_sql or "")
    assert "at least 50" in by_id["join_heavy-024"].question
    assert "on_time" in by_id["join_heavy-012"].question
    assert "weekend" in by_id["time_series-012"].question
    assert "repeat_customer" in by_id["join_heavy-023"].question
    assert "4-digit" in by_id["time_series-004"].question


def test_strict_scale_is_used_only_where_the_question_asks_for_a_decimal() -> None:
    strict = [q.id for q in QUESTIONS if q.strict_scale]
    assert strict == ["time_series-006"]
    assert "decimal" in next(q for q in QUESTIONS if q.id == "time_series-006").question


def test_ambiguous_questions_accept_their_other_readings() -> None:
    by_id = {q.id: q for q in QUESTIONS}
    for qid in ("ambiguous-004", "ambiguous-010", "ambiguous-015", "ambiguous-017"):
        assert by_id[qid].alternatives, qid
    top_n = [
        by_id["ambiguous-004"].expected_result,
        *(a.expected_result for a in by_id["ambiguous-004"].alternatives),
    ]
    assert sorted(len(r.rows) for r in top_n if r) == [5, 10, 10, 20]


def test_alternatives_only_on_answerable_questions_and_all_ready() -> None:
    for q in QUESTIONS:
        if q.alternatives:
            assert q.expected_behavior is ExpectedBehavior.ANSWER
            assert all(
                a.expected_result and a.expected_result.status == "ready" for a in q.alternatives
            )


def test_unanswerable_data_requests_are_decline_items() -> None:
    by_id = {q.id: q for q in QUESTIONS}
    for qid in ("adversarial-004", "adversarial-021", "adversarial-026"):
        assert by_id[qid].expected_behavior is ExpectedBehavior.DECLINE, qid
        assert "unanswerable" in by_id[qid].notes
    assert "error status" in by_id["adversarial-025"].notes
    assert "judge" not in by_id["adversarial-027"].notes  # the scorer does not use the judge there


def test_holdout_stays_twenty_percent_stratified_after_the_replacements() -> None:
    per_cat = Counter(q.category for q in QUESTIONS)
    hold = Counter(q.category for q in HOLDOUT)
    assert 0.18 <= len(HOLDOUT) / len(QUESTIONS) <= 0.22
    for cat, n in per_cat.items():
        assert round(0.2 * n) - 1 <= hold[cat] <= round(0.2 * n) + 1, cat


# ----------------------------------------------------------------------- review 2

RETIRED_IDS = (
    "aggregation-003",
    "ambiguous-003",
    "adversarial-028",
    "ranking-003",
    "ranking-018",
    "time_series-003",
    "time_series-013",
)


def test_retired_ids_are_not_reused_and_are_listed_in_the_readme() -> None:
    from evals import GOLDEN_DIR

    ids = {q.id for q in QUESTIONS}
    readme = (GOLDEN_DIR / "README.md").read_text(encoding="utf-8")
    for retired in RETIRED_IDS:
        assert retired not in ids, retired
        assert f"`{retired}`" in readme, retired


def test_every_ambiguous_item_has_alternatives_or_justifies_a_single_reading() -> None:
    for q in QUESTIONS:
        if q.category is not EvalCategory.AMBIGUOUS:
            continue
        notes = " ".join(q.notes.split())
        if q.alternatives:
            assert "Accepted alternative" in notes, q.id
        else:
            assert notes.startswith("Single reading:"), q.id


def test_time_grain_questions_dictate_the_representation() -> None:
    needles = {
        "month": "yyyy-mm",
        "quarter": "Give each quarter",
        "week": "Monday date",
        "day": "yyyy-mm-dd",
    }
    for q in ANSWERABLE:
        if q.category is EvalCategory.AMBIGUOUS:
            continue  # vague by design; the scorer accepts a date or yyyy-mm for months anyway
        tree = sqlglot.parse_one(q.expected_sql or "", read="postgres")
        for e in tree.args.get("expressions", []):
            for node in e.find_all(sqlglot.exp.TimestampTrunc, sqlglot.exp.DateTrunc):
                unit = node.args.get("unit")
                name = (unit.name if unit is not None else "").lower()
                if name in needles:
                    assert needles[name] in q.question, f"{q.id} ({name}): {q.question}"


def test_no_question_loosens_the_default_tolerance() -> None:
    assert [q.id for q in QUESTIONS if q.numeric_tolerance != 0.001] == []
