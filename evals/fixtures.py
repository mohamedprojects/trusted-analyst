"""Generate `expected_result` fixtures by running every `expected_sql` as `analyst_ro`.

    uv run python -m evals.fixtures                 # (re)generate missing/stale fixtures
    uv run python -m evals.fixtures --all           # re-run every question
    uv run python -m evals.fixtures --check         # exit 1 if a fixture is missing or stale
    uv run python -m evals.fixtures --verify        # DB-backed: re-run all SQL, exit 1 on drift
    uv run python -m evals.fixtures --ids a-001 ... # only these questions

Safety: before snapshotting anything it reads the latest row of `raw._load_metadata` (admin
connection) and REFUSES to run when `source_kind = 'sample'` (synthetic data must never become
the ground truth). `--allow-sample` exists for tests only and stamps the fixture meta.
Fixture meta also carries a warehouse fingerprint (see `evals.db.warehouse_fingerprint`);
`evals.run` refuses to score against a warehouse whose fingerprint differs.
Rewriting a fixture whose columns/rows did not change keeps its old `generated_at`, so diffs
only show real changes.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from evals.dataset import (
    AltFixture,
    FixtureRecord,
    fixture_path_for,
    load_yaml_questions,
    read_fixture_file,
    render_fixture_file,
    sql_fingerprint,
    yaml_files,
)
from evals.db import (
    Conn,
    connect_admin,
    connect_ro,
    fingerprint_diff,
    run_select,
    warehouse_fingerprint,
)
from evals.values import to_jsonable
from trusted_analyst.contracts import ROWS_IN_ANSWER_CAP

if TYPE_CHECKING:
    from pathlib import Path

    from trusted_analyst.contracts import EvalQuestion

EXIT_OK = 0
EXIT_STALE = 1
EXIT_SQL_ERROR = 2
EXIT_SAMPLE_DATA = 3
EXIT_NO_DB = 4

LATEST_LOAD_SQL = (
    "select run_id, loaded_at, source_kind, directory "
    "from raw._load_metadata order by loaded_at desc limit 1"
)


class SampleDataError(RuntimeError):
    """The warehouse holds the synthetic sample (or provenance is unknown)."""


@dataclass(frozen=True)
class LoadInfo:
    run_id: str
    loaded_at: str
    source_kind: str


def latest_load_info(admin: Conn) -> LoadInfo:
    row = admin.execute(LATEST_LOAD_SQL).fetchone()
    if row is None:
        raise SampleDataError("raw._load_metadata is empty: provenance of the data is unknown")
    run_id, loaded_at, source_kind, _directory = row
    return LoadInfo(str(run_id), str(loaded_at), str(source_kind))


def assert_not_sample(info: LoadInfo, *, allow_sample: bool = False) -> None:
    if info.source_kind == "sample" and not allow_sample:
        raise SampleDataError(
            "refusing to snapshot expected results: the latest raw._load_metadata row has "
            "source_kind='sample' (synthetic data). Load the real Olist CSVs (make data) first."
        )


def execute_question(conn: Conn, sql: str) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]:
    columns, rows = run_select(conn, sql)
    if len(rows) > ROWS_IN_ANSWER_CAP:
        raise ValueError(
            f"returns {len(rows)} rows, more than the {ROWS_IN_ANSWER_CAP} an agent answer can "
            "carry; redesign the question with a bounded output"
        )
    json_rows = tuple(tuple(to_jsonable(v) for v in row) for row in rows)
    return columns, json_rows


def _run_all(
    ro: Conn, q: EvalQuestion
) -> tuple[
    tuple[str, ...],
    tuple[tuple[Any, ...], ...],
    tuple[AltFixture, ...],
]:
    """Execute the primary SQL and every alternative of one question."""
    if not q.expected_sql:
        raise ValueError(f"{q.id}: no expected_sql")
    columns, rows = execute_question(ro, q.expected_sql)
    alts: list[AltFixture] = []
    for alt in q.alternatives:
        a_cols, a_rows = execute_question(ro, alt.sql)
        alts.append(AltFixture(sql_fingerprint(alt.sql), a_cols, a_rows))
    return columns, rows, tuple(alts)


def build_records(
    ro: Conn,
    path: Path,
    *,
    only: set[str] | None,
    regenerate_all: bool,
    now: datetime,
) -> tuple[dict[str, FixtureRecord], list[tuple[str, str]], list[str], list[str]]:
    """Return (records to write, errors [(id, message)], empty ids, changed ids)."""
    _meta, existing = read_fixture_file(fixture_path_for(path))
    records: dict[str, FixtureRecord] = {}
    errors: list[tuple[str, str]] = []
    empty: list[str] = []
    changed: list[str] = []
    for q in load_yaml_questions(path):
        if not q.expected_sql:
            continue
        sha = sql_fingerprint(q.expected_sql)
        old = existing.get(q.id)
        fresh = old is not None and old.is_fresh_for(q)
        selected = only is None or q.id in only
        if not (selected and (regenerate_all or not fresh)):
            if old is not None and fresh:
                records[q.id] = old
            continue
        try:
            columns, rows, alts = _run_all(ro, q)
        except Exception as exc:
            errors.append((q.id, str(exc).splitlines()[0] if str(exc) else repr(exc)))
            if old is not None and fresh:
                records[q.id] = old
            continue
        if not rows or any(not a.rows for a in alts):
            empty.append(q.id)
        if (
            old is not None
            and fresh
            and old.columns == columns
            and old.rows == rows
            and old.alternatives == alts
        ):
            records[q.id] = old  # unchanged: keep generated_at
            continue
        records[q.id] = FixtureRecord(q.id, sha, now, columns, rows, alts)
        changed.append(q.id)
    return records, errors, empty, changed


def verify_fixtures(ro: Conn) -> list[str]:
    """Re-run every expected_sql and alternative; return one line per difference (drift)."""
    problems: list[str] = []
    for path in yaml_files("all"):
        _meta, records = read_fixture_file(fixture_path_for(path))
        for q in load_yaml_questions(path):
            if not q.expected_sql:
                continue
            rec = records.get(q.id)
            if rec is None:
                problems.append(f"{q.id}: no fixture")
                continue
            if not rec.is_fresh_for(q):
                problems.append(f"{q.id}: fixture is stale (SQL changed)")
                continue
            try:
                columns, rows, alts = _run_all(ro, q)
            except Exception as exc:
                problems.append(f"{q.id}: SQL error: {str(exc).splitlines()[0]}")
                continue
            parts = [("primary", rec.columns, rec.rows, columns, rows)]
            parts += [
                (f"alternative-{k}", a.columns, a.rows, c.columns, c.rows)
                for k, (a, c) in enumerate(zip(rec.alternatives, alts, strict=True), start=1)
            ]
            for label, e_cols, e_rows, g_cols, g_rows in parts:
                if (e_cols, e_rows) != (g_cols, g_rows):
                    problems.append(
                        f"{q.id} [{label}]: drift (fixture {len(e_rows)} rows x {len(e_cols)} cols,"
                        f" warehouse {len(g_rows)} rows x {len(g_cols)} cols)"
                    )
    return problems


def check_fixtures() -> list[str]:
    """Problems (missing/stale fixtures) without touching the database."""
    problems: list[str] = []
    for path in yaml_files("all"):
        _meta, records = read_fixture_file(fixture_path_for(path))
        for q in load_yaml_questions(path):
            if not q.expected_sql:
                continue
            rec = records.get(q.id)
            if rec is None:
                problems.append(f"{q.id}: no fixture")
            elif not rec.is_fresh_for(q):
                problems.append(
                    f"{q.id}: fixture is stale (expected_sql or an alternative changed)"
                )
    return problems


def _verify_main(ro: Conn, live_fp: dict[str, Any]) -> int:
    drift: list[str] = []
    for path in yaml_files("all"):
        meta, _ = read_fixture_file(fixture_path_for(path))
        if not any(q.expected_sql for q in load_yaml_questions(path)):
            continue  # no SQL questions, no fixtures
        stored = meta.get("fingerprint")
        if stored is None:
            drift.append(f"{path.name}: fixture meta has no warehouse fingerprint")
        else:
            drift += [
                f"{path.name}: warehouse fingerprint {d}" for d in fingerprint_diff(stored, live_fp)
            ]
    drift += verify_fixtures(ro)
    for line in drift:
        print(f"DRIFT {line}")
    print(f"{len(drift)} drift problem(s)")
    return EXIT_STALE if drift else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--all", action="store_true", help="re-run every selected question")
    ap.add_argument("--check", action="store_true", help="only report missing/stale fixtures")
    ap.add_argument(
        "--verify",
        action="store_true",
        help="re-run every expected_sql and alternative against the warehouse; exit 1 on drift",
    )
    ap.add_argument("--ids", nargs="*", help="restrict to these question ids")
    ap.add_argument("--allow-sample", action="store_true", help="TESTS ONLY: snapshot sample data")
    args = ap.parse_args(argv)

    if args.check:
        problems = check_fixtures()
        for p in problems:
            print(p)
        print(f"{len(problems)} fixture problem(s)")
        return EXIT_STALE if problems else EXIT_OK

    try:
        admin = connect_admin()
        ro = connect_ro()
    except Exception as exc:
        print(f"cannot connect to the warehouse ({exc.__class__.__name__}): {exc}", file=sys.stderr)
        return EXIT_NO_DB
    with admin, ro:
        try:
            info = latest_load_info(admin)
            assert_not_sample(info, allow_sample=args.allow_sample)
        except SampleDataError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return EXIT_SAMPLE_DATA
        print(
            f"warehouse: source_kind={info.source_kind} run_id={info.run_id} "
            f"loaded_at={info.loaded_at}"
        )
        live_fp = warehouse_fingerprint(ro)
        if args.verify:
            return _verify_main(ro, live_fp)
        now = datetime.now(UTC).replace(microsecond=0)
        only = set(args.ids) if args.ids else None
        exit_code = EXIT_OK
        total = changed_total = 0
        all_empty: list[str] = []
        for path in yaml_files("all"):
            records, errors, empty, changed = build_records(
                ro, path, only=only, regenerate_all=args.all, now=now
            )
            for qid, msg in errors:
                print(f"SQL ERROR {qid}: {msg}", file=sys.stderr)
                exit_code = EXIT_SQL_ERROR
            if records:
                meta = {
                    "load_run_id": info.run_id,
                    "source_kind": info.source_kind,
                    "warehouse_loaded_at": info.loaded_at,
                    "fingerprint": live_fp,
                }
                old_meta, _ = read_fixture_file(fixture_path_for(path))
                if changed or old_meta != meta or not fixture_path_for(path).exists():
                    fixture_path_for(path).write_text(
                        render_fixture_file(meta, records), encoding="utf-8", newline="\n"
                    )
            total += len(records)
            changed_total += len(changed)
            all_empty += empty
        print(f"{total} fixtures kept, {changed_total} written/updated")
        if all_empty:
            print(f"WARNING: expected_sql returning 0 rows: {', '.join(all_empty)}")
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
