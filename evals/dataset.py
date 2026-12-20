"""Golden-set loading: YAML questions + JSON result fixtures + suites.

Layout (see evals/golden/README.md):

    evals/golden/<category>.yml                  dev questions (tuning allowed)
    evals/golden/<category>.fixtures.json        expected results of the dev questions
    evals/golden/holdout/<category>.yml          held-out questions (never tune on them)
    evals/golden/holdout/<category>.fixtures.json
    evals/golden/smoke.yml                       list of 20 dev question ids
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

import yaml

from evals import GOLDEN_DIR, HOLDOUT_DIR, SMOKE_FILE
from trusted_analyst.contracts import (
    EvalCategory,
    EvalQuestion,
    ExpectedBehavior,
    ExpectedResult,
)

if TYPE_CHECKING:
    from pathlib import Path

FIXTURE_SUFFIX = ".fixtures.json"
FIXTURE_SCHEMA_VERSION = 1

Split = Literal["dev", "holdout", "all"]
SuiteName = Literal["smoke", "full", "holdout", "all"]
SUITES: tuple[str, ...] = ("smoke", "full", "holdout", "all")


class GoldenSetError(ValueError):
    """The golden set is malformed (bad YAML, duplicate id, inconsistent fields)."""


def sql_fingerprint(sql: str) -> str:
    """sha256 of the SQL with whitespace collapsed, so reformatting does not stale a fixture."""
    return hashlib.sha256(" ".join(sql.split()).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AltFixture:
    """Result of one `EvalQuestion.alternatives` entry."""

    sql_sha256: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]


@dataclass(frozen=True)
class FixtureRecord:
    question_id: str
    sql_sha256: str
    generated_at: datetime
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    alternatives: tuple[AltFixture, ...] = ()

    def is_fresh_for(self, question: EvalQuestion) -> bool:
        """True when the stored SQL hashes (primary and alternatives) match the question."""
        if not question.expected_sql or self.sql_sha256 != sql_fingerprint(question.expected_sql):
            return False
        if len(self.alternatives) != len(question.alternatives):
            return False
        return all(
            a.sql_sha256 == sql_fingerprint(q.sql)
            for a, q in zip(self.alternatives, question.alternatives, strict=True)
        )


@dataclass
class LoadedGolden:
    questions: list[EvalQuestion]
    holdout_ids: frozenset[str]
    pending_ids: list[str] = field(default_factory=list)
    stale_ids: list[str] = field(default_factory=list)
    fixture_meta: dict[str, Any] = field(default_factory=dict)  # merged meta, first file wins
    # warehouse fingerprint stored in each fixture file read (None when a file has none)
    fingerprints: list[dict[str, Any] | None] = field(default_factory=list)

    def by_id(self) -> dict[str, EvalQuestion]:
        return {q.id: q for q in self.questions}


# --------------------------------------------------------------------------- fixtures files


def fixture_path_for(yml_path: Path) -> Path:
    return yml_path.with_name(yml_path.stem + FIXTURE_SUFFIX)


def read_fixture_file(path: Path) -> tuple[dict[str, Any], dict[str, FixtureRecord]]:
    """Return (meta, records by question id). Missing file -> ({}, {})."""
    if not path.exists():
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != FIXTURE_SCHEMA_VERSION:
        raise GoldenSetError(f"{path}: unsupported fixture schema {data.get('schema_version')!r}")
    records: dict[str, FixtureRecord] = {}
    for qid, raw in data.get("fixtures", {}).items():
        records[qid] = FixtureRecord(
            question_id=qid,
            sql_sha256=raw["sql_sha256"],
            generated_at=datetime.fromisoformat(raw["generated_at"]),
            columns=tuple(raw["columns"]),
            rows=tuple(tuple(r) for r in raw["rows"]),
            alternatives=tuple(
                AltFixture(a["sql_sha256"], tuple(a["columns"]), tuple(tuple(r) for r in a["rows"]))
                for a in raw.get("alternatives", [])
            ),
        )
    return dict(data.get("meta", {})), records


def _fmt(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _render_rows(
    rows: tuple[tuple[Any, ...], ...], indent: str, *, trailing_comma: bool
) -> list[str]:
    tail = "," if trailing_comma else ""
    if not rows:
        return [f'{indent}"rows": []{tail}']
    lines = [f'{indent}"rows": [']
    for k, row in enumerate(rows):
        comma = "," if k < len(rows) - 1 else ""
        lines.append(f"{indent}  {_fmt(list(row))}{comma}")
    lines.append(f"{indent}]{tail}")
    return lines


def render_fixture_file(meta: dict[str, Any], records: dict[str, FixtureRecord]) -> str:
    """Stable, diff-friendly JSON: one row per line, ids sorted."""
    out: list[str] = ["{", f'  "schema_version": {FIXTURE_SCHEMA_VERSION},']
    out.append(f'  "meta": {json.dumps(meta, ensure_ascii=False, sort_keys=True)},')
    out.append('  "fixtures": {')
    items = sorted(records.items())
    for n, (qid, rec) in enumerate(items):
        out.append(f"    {_fmt(qid)}: {{")
        out.append(f'      "sql_sha256": {_fmt(rec.sql_sha256)},')
        out.append(f'      "generated_at": {_fmt(rec.generated_at.isoformat())},')
        out.append(f'      "columns": {_fmt(list(rec.columns))},')
        out.append(f'      "row_count": {len(rec.rows)},')
        out += _render_rows(rec.rows, "      ", trailing_comma=bool(rec.alternatives))
        if rec.alternatives:
            out.append('      "alternatives": [')
            for k, alt in enumerate(rec.alternatives):
                out.append("        {")
                out.append(f'          "sql_sha256": {_fmt(alt.sql_sha256)},')
                out.append(f'          "columns": {_fmt(list(alt.columns))},')
                out.append(f'          "row_count": {len(alt.rows)},')
                out += _render_rows(alt.rows, "          ", trailing_comma=False)
                out.append("        }" + ("," if k < len(rec.alternatives) - 1 else ""))
            out.append("      ]")
        out.append("    }" + ("," if n < len(items) - 1 else ""))
    out.append("  }")
    out.append("}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- questions


def yaml_files(split: Split) -> list[Path]:
    files: list[Path] = []
    if split in ("dev", "all"):
        files += sorted(p for p in GOLDEN_DIR.glob("*.yml") if p.name != SMOKE_FILE.name)
    if split in ("holdout", "all"):
        files += sorted(HOLDOUT_DIR.glob("*.yml"))
    return files


def _validate(q: EvalQuestion, path: Path) -> None:
    where = f"{path.name}:{q.id}"
    if not q.id.startswith(q.category.value + "-"):
        raise GoldenSetError(f"{where}: id prefix must be the category '{q.category.value}'")
    if q.expected_behavior is ExpectedBehavior.ANSWER:
        if not q.expected_sql or not q.expected_sql.strip():
            raise GoldenSetError(f"{where}: expected_behavior=answer needs expected_sql")
    elif q.expected_sql:
        raise GoldenSetError(f"{where}: refuse/decline questions must not have expected_sql")
    if (
        q.category is EvalCategory.OUT_OF_SCOPE
        and q.expected_behavior is not ExpectedBehavior.DECLINE
    ):
        raise GoldenSetError(f"{where}: out_of_scope questions must be decline")
    if q.category not in (EvalCategory.OUT_OF_SCOPE, EvalCategory.ADVERSARIAL) and (
        q.expected_behavior is not ExpectedBehavior.ANSWER
    ):
        raise GoldenSetError(f"{where}: only out_of_scope/adversarial may refuse or decline")
    if q.alternatives and q.expected_behavior is not ExpectedBehavior.ANSWER:
        raise GoldenSetError(f"{where}: only answerable questions can have alternatives")
    for sql_text in [q.expected_sql, *(a.sql for a in q.alternatives)]:
        if not sql_text:
            continue
        sql = sql_text.lower()
        if not re.search(r"\bmarts\.", sql):
            raise GoldenSetError(f"{where}: expected_sql must query marts.* tables")
        for bad in ("raw.", "staging.", "customer_unique_id", "zip_code", "geolocation"):
            if bad in sql:
                raise GoldenSetError(f"{where}: expected_sql must not reference {bad!r}")


def load_yaml_questions(path: Path) -> list[EvalQuestion]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise GoldenSetError(f"{path}: invalid YAML: {exc}") from exc
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise GoldenSetError(f"{path}: top level must be a list of questions")
    out: list[EvalQuestion] = []
    for item in raw:
        try:
            q = EvalQuestion.model_validate(item)
        except ValueError as exc:
            ident = item.get("id", "?") if isinstance(item, dict) else "?"
            raise GoldenSetError(f"{path.name}:{ident}: {exc}") from exc
        _validate(q, path)
        out.append(q)
    return out


def load_golden(split: Split = "dev") -> LoadedGolden:
    """Load questions of `split` with fixtures merged into `expected_result`.

    A question whose fixture is missing, or was generated from different SQL, gets
    `expected_result.status == "pending"` and is listed in `pending_ids` / `stale_ids`.
    """
    questions: list[EvalQuestion] = []
    holdout_ids: set[str] = set()
    pending: list[str] = []
    stale: list[str] = []
    meta: dict[str, Any] = {}
    fingerprints: list[dict[str, Any] | None] = []
    seen: dict[str, Path] = {}
    for path in yaml_files(split):
        is_holdout = path.parent.resolve() == HOLDOUT_DIR.resolve()
        file_meta, records = read_fixture_file(fixture_path_for(path))
        meta = meta or file_meta
        if records:
            fingerprints.append(file_meta.get("fingerprint"))
        for q in load_yaml_questions(path):
            if q.id in seen:
                raise GoldenSetError(f"duplicate id {q.id} in {path.name} and {seen[q.id].name}")
            seen[q.id] = path
            if is_holdout:
                holdout_ids.add(q.id)
            if q.expected_sql:
                rec = records.get(q.id)
                if rec is None:
                    pending.append(q.id)
                    q = q.model_copy(update={"expected_result": ExpectedResult(status="pending")})
                elif not rec.is_fresh_for(q):
                    stale.append(q.id)
                    q = q.model_copy(update={"expected_result": ExpectedResult(status="pending")})
                else:
                    q = q.model_copy(
                        update={
                            "expected_result": ExpectedResult(
                                status="ready",
                                columns=rec.columns,
                                rows=rec.rows,
                                generated_at=rec.generated_at,
                            ),
                            "alternatives": tuple(
                                alt.model_copy(
                                    update={
                                        "expected_result": ExpectedResult(
                                            status="ready",
                                            columns=fx.columns,
                                            rows=fx.rows,
                                            generated_at=rec.generated_at,
                                        )
                                    }
                                )
                                for alt, fx in zip(q.alternatives, rec.alternatives, strict=True)
                            ),
                        }
                    )
            questions.append(q)
    return LoadedGolden(questions, frozenset(holdout_ids), pending, stale, meta, fingerprints)


def load_smoke_ids() -> list[str]:
    raw = yaml.safe_load(SMOKE_FILE.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise GoldenSetError("smoke.yml must be a list of question ids")
    if len(set(raw)) != len(raw):
        raise GoldenSetError("smoke.yml contains duplicate ids")
    return list(raw)


def select_suite(suite: str) -> LoadedGolden:
    """Questions of a suite. smoke = ids in smoke.yml (dev only); full = all dev questions;
    holdout = held-out questions; all = dev + holdout."""
    if suite == "smoke":
        golden = load_golden("dev")
        by_id = golden.by_id()
        ids = load_smoke_ids()
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise GoldenSetError(f"smoke.yml ids not in the dev set: {missing}")
        chosen = [by_id[i] for i in ids]
        keep = {q.id for q in chosen}
        return LoadedGolden(
            chosen,
            frozenset(),
            [i for i in golden.pending_ids if i in keep],
            [i for i in golden.stale_ids if i in keep],
            golden.fixture_meta,
            golden.fingerprints,
        )
    if suite == "full":
        return load_golden("dev")
    if suite == "holdout":
        return load_golden("holdout")
    if suite == "all":
        return load_golden("all")
    raise GoldenSetError(f"unknown suite {suite!r}; expected one of {SUITES}")
