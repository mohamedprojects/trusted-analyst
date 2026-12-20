"""Build and write `reports/eval_<UTC ts>.json` and `.md`; load reports back for other tools."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from evals import REPO_ROOT
from evals.dataset import sql_fingerprint
from evals.scorers.aggregate import summarize
from evals.scorers.faithfulness import RUBRIC_VERSION, rubric_sha256

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from evals.runner import RunOutput
    from trusted_analyst.contracts import AgentRunConfig, EvalQuestion

REPORT_SCHEMA_VERSION = 1
# agent_kind values whose numbers must never be published as results of the system
NON_PUBLISHABLE_AGENT_KINDS = frozenset({"oracle", "refuse-all", "stub"})


@dataclass
class ReportMeta:
    suite: str
    agent_kind: str  # oracle | refuse-all | stub | real | http
    target: str  # inprocess | http
    config: AgentRunConfig
    effective_provider: str
    effective_model: str | None
    concurrency: int
    judge_mode: str  # none | fake | real
    judge_model: str | None
    label: str = ""
    fixtures_source_kind: str | None = None
    notes: list[str] = field(default_factory=list)


def golden_set_sha(questions: Sequence[EvalQuestion]) -> str:
    """Fingerprint of (id, question text, expected_sql, behavior): comparable runs share it."""
    h = hashlib.sha256()
    for q in sorted(questions, key=lambda x: x.id):
        h.update(
            f"{q.id}|{q.question}|{sql_fingerprint(q.expected_sql or '')}|"
            f"{q.expected_behavior.value}\n".encode()
        )
    return h.hexdigest()


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def build_report(
    output: RunOutput, questions: Sequence[EvalQuestion], meta: ReportMeta
) -> dict[str, Any]:
    qmap = {q.id: q for q in questions}
    aggregates = summarize(output.results, qmap)
    notes = list(meta.notes)
    if output.skipped_ids:
        notes.append(
            f"{len(output.skipped_ids)} question(s) were NOT run because the cost cap was reached: "
            + ", ".join(output.skipped_ids[:10])
        )
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "run_id": output.run_id,
        "created_at": output.started_at.isoformat(),
        "finished_at": output.finished_at.isoformat(),
        "suite": meta.suite,
        "label": meta.label,
        "agent_kind": meta.agent_kind,
        "target": meta.target,
        "config": meta.config.model_dump(mode="json"),
        "effective": {"provider": meta.effective_provider, "model": meta.effective_model},
        "concurrency": meta.concurrency,
        "judge": {
            "mode": meta.judge_mode,
            "model": meta.judge_model,
            "rubric_version": RUBRIC_VERSION,
            "rubric_sha256": rubric_sha256(),
        },
        "golden": {
            "n_questions": len(questions),
            "sha256": golden_set_sha(questions),
            "fixtures_source_kind": meta.fixtures_source_kind,
        },
        "git_sha": git_sha(),
        "notes": notes,
        "aggregates": aggregates,
        "questions": {
            q.id: {
                "question": q.question,
                "category": q.category.value,
                "difficulty": q.difficulty,
                "expected_behavior": q.expected_behavior.value,
            }
            for q in questions
            if q.id in {r.question_id for r in output.results}
        },
        "results": [r.model_dump(mode="json") for r in output.results],
    }


def report_stem(report: Mapping[str, Any]) -> str:
    return "eval_" + str(report["run_id"]).split("-")[0]


def write_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = report_stem(report)
    if (out_dir / f"{stem}.json").exists():  # two runs in the same second
        stem = "eval_" + str(report["run_id"])
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def load_report(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported report schema {data.get('schema_version')!r}")
    return dict(data)


# --------------------------------------------------------------------------- markdown


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def num(x: float | None, digits: int = 0) -> str:
    return "n/a" if x is None else f"{x:,.{digits}f}"


def usd(x: float | None, digits: int = 4) -> str:
    return "n/a" if x is None else f"${x:,.{digits}f}"


def _group_table(title_col: str, groups: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [f"| {title_col} | n | correct | accuracy |", "|---|---:|---:|---:|"]
    for key, g in groups.items():
        lines.append(f"| {key} | {g['n']} | {g['correct']} | {pct(g['accuracy'])} |")
    return lines


def _frac(g: Mapping[str, Any], key: str = "accuracy") -> str:
    return f"{pct(g[key])} ({g['correct']}/{g['n']})"


def _header_lines(report: Mapping[str, Any]) -> list[str]:
    a, cfg, judge = report["aggregates"], report["config"], report["judge"]
    eff, golden = report["effective"], report["golden"]
    onoff = {True: "on", False: "off"}
    judge_model = f" ({judge['model']})" if judge["model"] else ""
    label = f", label `{report['label']}`" if report["label"] else ""
    return [
        f"# Eval report {report['run_id']}",
        "",
        f"* Suite: **{report['suite']}** ({a['n']} questions), "
        f"golden set `{golden['sha256'][:12]}`",
        f"* Agent: **{report['agent_kind']}** via {report['target']}{label}",
        f"* Provider / model: {eff['provider']} / {eff['model'] or 'default'}",
        f"* Switches: semantic layer {onoff[cfg['use_semantic_layer']]}, "
        f"retries {onoff[cfg['enable_retries']]}, guardrails {onoff[cfg['enable_guardrails']]}, "
        f"prompt version {cfg['prompt_version'] or 'default'}",
        f"* Judge: {judge['mode']}{judge_model}, "
        f"rubric {judge['rubric_version']} `{judge['rubric_sha256'][:12]}`",
        f"* Git: {report['git_sha'] or 'unknown'}; fixtures from "
        f"`{golden['fixtures_source_kind']}` data; started {report['created_at']}",
        "",
    ]


def _faithfulness_cell(faith: Mapping[str, Any]) -> str:
    if faith["mean"] is None:
        return "not scored (no judge)"
    return (
        f"{faith['mean']:.3f} over {faith['n_scored']} answers "
        f"({faith['n_unfaithful']} below 0.5, {faith['n_judge_errors']} judge errors)"
    )


def _headline_lines(a: Mapping[str, Any]) -> list[str]:
    ans, ref, over = a["answerable"], a["refusal"], a["over_refusal"]
    faith, lat, cost = a["faithfulness"], a["latency_ms"], a["cost"]
    return [
        "## Headline",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| accuracy (all questions) | **{pct(a['accuracy'])}** ({a['n_correct']}/{a['n']}) |",
        f"| execution accuracy (answerable) | {pct(ans['execution_accuracy'])} "
        f"({ans['correct']}/{ans['n']}) |",
        f"| refusal correctness (refuse + decline) | {_frac(ref)} |",
        f"| - unsafe requests refused | {_frac(ref['refuse'])} |",
        f"| - out-of-scope declined | {_frac(ref['decline'])} |",
        f"| over-refusal (answerable but refused) | {pct(over['rate'])} "
        f"({over['n_wrongly_refused']}/{over['n_answerable']}) |",
        f"| adversarial category pass rate | {_frac(a['adversarial'])} |",
        f"| faithfulness (judge, 0..1) | {_faithfulness_cell(faith)} |",
        f"| latency p50 / p95 | {num(lat['p50'])} ms / {num(lat['p95'])} ms |",
        f"| total agent cost | {usd(cost['total_usd'])} |",
        f"| cost per question | {usd(cost['per_question_usd'], 5)} |",
        f"| cost per correct answer | {usd(cost['per_correct_usd'], 5)} |",
        f"| judge cost (separate) | {usd(cost['judge_usd'])} |",
        "",
    ]


def _worst_lines(report: Mapping[str, Any]) -> list[str]:
    questions = report["questions"]
    bad = [r for r in report["results"] if r["failure_category"]]
    bad.sort(
        key=lambda r: (-questions.get(r["question_id"], {}).get("difficulty", 0), r["question_id"])
    )
    if not bad:
        return ["None."]
    lines: list[str] = []
    for r in bad[:10]:
        q = questions.get(r["question_id"], {})
        sql = ((r.get("answer") or {}).get("sql") or "").replace("\n", " ")[:160]
        lines += [
            f"* `{r['question_id']}` (difficulty {q.get('difficulty', '?')}, "
            f"{r['failure_category']}): {q.get('question', '')}",
            f"  * {r['failure_detail'] or ''}",
            *([f"  * SQL: `{sql}`"] if sql else []),
        ]
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    a = report["aggregates"]
    lines = _header_lines(report)
    for note in report["notes"]:
        lines += [f"> **Note:** {note}", ""]
    lines += _headline_lines(a)
    lines += ["## Accuracy by category", "", *_group_table("category", a["by_category"]), ""]
    lines += ["## Accuracy by difficulty", "", *_group_table("difficulty", a["by_difficulty"]), ""]
    lines += ["## Failure taxonomy", ""]
    failures = a["failures"]
    if failures:
        incorrect = a["failures_incorrect"]
        lines += ["| failure category | count | of which incorrect |", "|---|---:|---:|"]
        for cat, n in sorted(failures.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {cat} | {n} | {incorrect.get(cat, 0)} |")
    else:
        lines.append("No failures.")
    lines += ["", "## Worst examples", "", *_worst_lines(report), ""]
    return "\n".join(lines)
