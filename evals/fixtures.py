"""Generate `expected_result` fixtures by running every `expected_sql` as `analyst_ro`.

    uv run python -m evals.fixtures                 # (re)generate missing/stale fixtures
    uv run python -m evals.fixtures --all           # re-run every question
    uv run python -m evals.fixtures --check         # exit 1 if a fixture is missing or stale
    uv run python -m evals.fixtures --ids a-001 ... # only these questions

Safety: before snapshotting anything it reads the latest row of `raw._load_metadata` (admin
connection) and REFUSES to run when `source_kind = 'sample'` (synthetic data must never become
the ground truth). `--allow-sample` exists for tests only and stamps the fixture meta.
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
    FixtureRecord,
    fixture_path_for,
    load_yaml_questions,
    read_fixture_file,
    render_fixture_file,
    sql_fingerprint,
    yaml_files,
)
from evals.db import Conn, connect_admin, connect_ro, run_select
from evals.values import to_jsonable
from trusted_analyst.contracts import ROWS_IN_ANSWER_CAP

if TYPE_CHECKING:
    from pathlib import Path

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
        fresh = old is not None and old.sql_sha256 == sha
        selected = only is None or q.id in only
        if not (selected and (regenerate_all or not fresh)):
            if old is not None and fresh:
                records[q.id] = old
            continue
        try:
            columns, rows = execute_question(ro, q.expected_sql)
        except Exception as exc:
            errors.append((q.id, str(exc).splitlines()[0] if str(exc) else repr(exc)))
            if old is not None and fresh:
                records[q.id] = old
            continue
        if not rows:
            empty.append(q.id)
        if old is not None and fresh and old.columns == columns and old.rows == rows:
            records[q.id] = old  # unchanged: keep generated_at
            continue
        records[q.id] = FixtureRecord(q.id, sha, now, columns, rows)
        changed.append(q.id)
    return records, errors, empty, changed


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
            elif rec.sql_sha256 != sql_fingerprint(q.expected_sql):
                problems.append(f"{q.id}: fixture is stale (expected_sql changed)")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--all", action="store_true", help="re-run every selected question")
    ap.add_argument("--check", action="store_true", help="only report missing/stale fixtures")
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
                }
                if changed or not fixture_path_for(path).exists():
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
