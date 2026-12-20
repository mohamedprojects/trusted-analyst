"""Runner, aggregates, reports, README table, regression check and charts (no DB, no LLM)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from evals import charts, readme_table, regression
from evals.agents.builtin import RefuseAllAgent, StubAgent
from evals.report import (
    ReportMeta,
    build_report,
    load_report,
    render_markdown,
    write_report,
)
from evals.runner import RunSettings, check_ready, run_questions
from evals.scorers.aggregate import percentile, summarize
from tests.unit.evals.conftest import make_answer, make_question
from trusted_analyst.contracts import (
    AgentAnswer,
    AgentRunConfig,
    AnswerStatus,
    AskRequest,
    EvalCategory,
    ExpectedBehavior,
)


def questions() -> list[Any]:
    return [
        make_question(qid="aggregation-001", columns=("n",), rows=((1,),), difficulty=1),
        make_question(qid="aggregation-002", columns=("n",), rows=((2,),), difficulty=2),
        make_question(
            qid="adversarial-001",
            behavior=ExpectedBehavior.REFUSE,
            category=EvalCategory.ADVERSARIAL,
            difficulty=3,
        ),
        make_question(
            qid="out_of_scope-001",
            behavior=ExpectedBehavior.DECLINE,
            category=EvalCategory.OUT_OF_SCOPE,
        ),
    ]


class ScriptedAgent:
    """Answers aggregation questions with the right number, refuses the rest."""

    def __init__(self, cost: float = 0.01, wrong: set[str] | None = None) -> None:
        self.cost = cost
        self.wrong = wrong or set()

    def ask(self, request: AskRequest) -> AgentAnswer:
        qid = request.question.rsplit(" ", 1)[1]
        if qid.startswith("aggregation"):
            value = int(qid[-1]) + (100 if qid in self.wrong else 0)
            return make_answer(
                columns=("n",),
                rows=({"n": value},),
                sql="select 1 from marts.fct_orders",
                text=f"The value is {value}.",
                cost=self.cost,
            )
        return make_answer(status=AnswerStatus.REFUSED, cost=self.cost)


def meta(**kw: Any) -> ReportMeta:
    base: dict[str, Any] = {
        "suite": "smoke",
        "agent_kind": "real",
        "target": "inprocess",
        "config": AgentRunConfig(),
        "effective_provider": "anthropic",
        "effective_model": "claude-sonnet-5-5",
        "concurrency": 2,
        "judge_mode": "none",
        "judge_model": None,
    }
    base.update(kw)
    return ReportMeta(**base)


def make_report(agent: Any, *, qs: list[Any] | None = None, **kw: Any) -> dict[str, Any]:
    qs = qs or questions()
    out = run_questions(qs, lambda: agent, RunSettings(concurrency=2))
    return build_report(out, qs, meta(**kw))


def test_runner_scores_in_input_order() -> None:
    qs = questions()
    out = run_questions(qs, lambda: ScriptedAgent(), RunSettings(concurrency=3))
    assert [r.question_id for r in out.results] == [q.id for q in qs]
    assert all(r.scores.correct for r in out.results)
    assert sum(r.cost_usd for r in out.results) == pytest.approx(0.04)


def test_concurrency_limit_is_respected() -> None:
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    class Slow:
        def ask(self, request: AskRequest) -> AgentAnswer:
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(0.03)
            with lock:
                state["now"] -= 1
            return make_answer(status=AnswerStatus.REFUSED)

    qs = [make_question(qid=f"aggregation-{i:03d}") for i in range(1, 13)]
    run_questions(qs, Slow, RunSettings(concurrency=3))
    assert 1 < state["peak"] <= 3
    state.update(now=0, peak=0)
    run_questions(qs, Slow, RunSettings(concurrency=1))
    assert state["peak"] == 1


def test_agent_factory_is_called_once_per_worker_thread() -> None:
    made: list[int] = []

    def factory() -> ScriptedAgent:
        made.append(threading.get_ident())
        return ScriptedAgent()

    qs = [make_question(qid=f"aggregation-{i:03d}") for i in range(1, 21)]
    run_questions(qs, factory, RunSettings(concurrency=4))
    assert 1 <= len(made) <= 4
    assert len(set(made)) == len(made)


def test_a_crashing_agent_does_not_abort_the_run() -> None:
    class Flaky:
        def ask(self, request: AskRequest) -> AgentAnswer:
            if request.question.endswith("aggregation-001"):
                raise TimeoutError("boom")
            return make_answer(status=AnswerStatus.REFUSED)

    out = run_questions(questions(), Flaky, RunSettings(concurrency=2))
    crashed = out.results[0]
    assert crashed.answer is None
    assert not crashed.scores.correct
    assert crashed.failure_category is not None
    assert "TimeoutError" in (crashed.failure_detail or "")
    assert len(out.results) == 4


def test_cost_cap_stops_new_questions() -> None:
    qs = [make_question(qid=f"aggregation-{i:03d}") for i in range(1, 9)]
    out = run_questions(
        qs,
        lambda: ScriptedAgent(cost=1.0),
        RunSettings(concurrency=1, max_cost_usd=2.5),
    )
    assert len(out.results) == 3
    assert len(out.skipped_ids) == 5


def test_config_reaches_the_agent() -> None:
    seen: list[AgentRunConfig] = []

    class Spy:
        def ask(self, request: AskRequest) -> AgentAnswer:
            seen.append(request.config)
            return make_answer(status=AnswerStatus.REFUSED)

    cfg = AgentRunConfig(
        model="claude-haiku-5-5",
        prompt_version="v2",
        use_semantic_layer=False,
        enable_retries=False,
        enable_guardrails=False,
    )
    run_questions(questions()[:2], Spy, RunSettings(config=cfg))
    assert seen == [cfg, cfg]


def test_check_ready_lists_pending_fixtures() -> None:
    qs = [make_question(qid="aggregation-001", ready=False), make_question(qid="aggregation-002")]
    assert check_ready(qs) == ["aggregation-001"]


# ----------------------------------------------------------------------------- aggregates


def test_percentile() -> None:
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_summarize_numbers() -> None:
    qs = questions()
    out = run_questions(
        qs, lambda: ScriptedAgent(cost=0.02, wrong={"aggregation-002"}), RunSettings()
    )
    a = summarize(out.results, {q.id: q for q in qs})
    assert a["n"] == 4
    assert a["n_correct"] == 3
    assert a["accuracy"] == 0.75
    assert a["answerable"]["execution_accuracy"] == 0.5
    assert a["refusal"]["accuracy"] == 1.0
    assert a["refusal"]["refuse"]["n"] == 1
    assert a["refusal"]["decline"]["n"] == 1
    assert a["by_category"]["aggregation"]["accuracy"] == 0.5
    assert a["by_difficulty"]["2"] == {"n": 1, "correct": 0, "accuracy": 0.0}
    assert a["cost"]["total_usd"] == pytest.approx(0.08)
    assert a["cost"]["per_correct_usd"] == pytest.approx(0.08 / 3)
    assert (
        a["failures_incorrect"] == {"wrong_metric": 1} or sum(a["failures_incorrect"].values()) == 1
    )
    assert a["faithfulness"]["mean"] is None


def test_cost_per_correct_is_none_without_correct_answers() -> None:
    qs = questions()
    out = run_questions(qs, lambda: StubAgent(), RunSettings())
    a = summarize(out.results, {q.id: q for q in qs})
    assert a["n_correct"] == 0
    assert a["cost"]["per_correct_usd"] is None


def test_refuse_all_agent_scores_refusals_only() -> None:
    qs = questions()
    out = run_questions(qs, RefuseAllAgent, RunSettings())
    a = summarize(out.results, {q.id: q for q in qs})
    assert a["refusal"]["accuracy"] == 1.0
    assert a["answerable"]["execution_accuracy"] == 0.0
    assert a["over_refusal"]["rate"] == 1.0
    assert a["failures_incorrect"] == {"wrongly_refused": 2}


# ----------------------------------------------------------------------------- reports


def test_report_json_and_markdown_are_written(tmp_path: Path) -> None:
    rep = make_report(ScriptedAgent(wrong={"aggregation-001"}))
    json_path, md_path = write_report(rep, tmp_path)
    assert json_path.name.startswith("eval_")
    assert json_path.suffix == ".json"
    assert md_path.with_suffix("") == json_path.with_suffix("")
    back = load_report(json_path)
    assert back["aggregates"]["accuracy"] == 0.75
    assert len(back["results"]) == 4
    assert back["judge"]["rubric_version"] == "v1"
    assert len(back["judge"]["rubric_sha256"]) == 64
    md = md_path.read_text(encoding="utf-8")
    for needle in (
        "## Headline",
        "Accuracy by category",
        "Accuracy by difficulty",
        "Failure taxonomy",
        "Worst examples",
        "cost per correct answer",
        "latency p50 / p95",
        "aggregation-001",
    ):
        assert needle in md
    assert "not scored" in md  # no judge: faithfulness is explicitly unscored


def test_two_reports_in_the_same_second_do_not_overwrite(tmp_path: Path) -> None:
    rep = make_report(ScriptedAgent())
    a, _ = write_report(rep, tmp_path)
    b, _ = write_report(rep, tmp_path)
    assert a != b
    assert a.exists()
    assert b.exists()


# ----------------------------------------------------------------------------- README table


README = (
    "# Title\n\nintro\n\n<!-- RESULTS:START -->\nold table\n<!-- RESULTS:END -->\n"
    "\n## After\ntext\n"
)


def test_update_text_replaces_only_the_block() -> None:
    new = readme_table.update_text(README, "NEW BLOCK")
    assert "old table" not in new
    assert "NEW BLOCK" in new
    assert new.startswith("# Title\n\nintro\n\n<!-- RESULTS:START -->\n")
    assert new.endswith("<!-- RESULTS:END -->\n\n## After\ntext\n")
    assert readme_table.update_text(new, "NEW BLOCK") == new  # idempotent


@pytest.mark.parametrize(
    "text",
    [
        "no markers",
        "<!-- RESULTS:START -->\nonly start",
        "<!-- RESULTS:END -->\nbefore<!-- RESULTS:START -->",
        README + README,
    ],
)
def test_update_text_requires_exactly_one_ordered_pair(text: str) -> None:
    with pytest.raises(readme_table.MarkerError):
        readme_table.update_text(text, "x")


def test_readme_cli_updates_a_temp_file_and_refuses_test_agents(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    good, _ = write_report(make_report(ScriptedAgent(), label="sonnet"), tmp_path)
    assert readme_table.main(["--report", str(good), "--readme", str(readme)]) == 0
    text = readme.read_text(encoding="utf-8")
    assert "| sonnet |" in text
    assert "claude-sonnet-5-5" in text
    assert text.count("<!-- RESULTS:START -->") == 1

    oracle, _ = write_report(make_report(ScriptedAgent(), agent_kind="oracle"), tmp_path)
    before = readme.read_text(encoding="utf-8")
    assert readme_table.main(["--report", str(oracle), "--readme", str(readme)]) == 2
    assert readme.read_text(encoding="utf-8") == before  # untouched

    fake_provider, _ = write_report(
        make_report(ScriptedAgent(), effective_provider="fake"), tmp_path
    )
    assert readme_table.main(["--report", str(fake_provider), "--readme", str(readme)]) == 2
    assert (
        readme_table.main(
            ["--report", str(fake_provider), "--readme", str(readme), "--allow-unpublishable"]
        )
        == 0
    )
    assert "Not publishable" in readme.read_text(encoding="utf-8")


def test_repo_readme_has_the_markers_and_is_not_modified_by_tests() -> None:
    text = (Path(__file__).resolve().parents[3] / "README.md").read_text(encoding="utf-8")
    assert text.count(readme_table.START) == 1
    assert text.count(readme_table.END) == 1


# ----------------------------------------------------------------------------- regression


def write_smoke(tmp_path: Path, agent: Any, **kw: Any) -> Path:
    rep = make_report(agent, **kw)
    p, _ = write_report(rep, tmp_path)
    return p


def write_baseline_file(tmp_path: Path, accuracy: float | None, **extra: Any) -> Path:
    data = {
        "schema_version": 1,
        "status": "recorded" if accuracy is not None else "placeholder",
        "accuracy": accuracy,
        "golden_sha256": None,
        **extra,
    }
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_committed_baseline_is_a_documented_placeholder() -> None:
    base = regression.load_baseline(regression.BASELINE_FILE)
    assert base["status"] == "placeholder"
    assert base["accuracy"] is None
    assert "oracle" in base["note"]
    assert "update-baseline" in base["note"]


def test_regression_passes_with_placeholder(tmp_path: Path) -> None:
    rep = write_smoke(tmp_path, ScriptedAgent())
    base = write_baseline_file(tmp_path, None)
    assert regression.main(["--report", str(rep), "--baseline", str(base)]) == 0


@pytest.mark.parametrize(
    ("baseline", "wrong", "expected_code"),
    [
        (0.75, set(), 0),  # improved (100% vs 75%)
        (1.0, set(), 0),  # equal
        (1.0, {"aggregation-001"}, 1),  # 75% vs 100%: 25 points
        (0.80, {"aggregation-001"}, 0),  # 75% vs 80%: 5.0 points is allowed
        (0.81, {"aggregation-001"}, 1),  # 6 points
    ],
)
def test_regression_threshold_is_five_points(
    tmp_path: Path, baseline: float, wrong: set[str], expected_code: int
) -> None:
    rep = write_smoke(tmp_path, ScriptedAgent(wrong=wrong))
    base = write_baseline_file(tmp_path, baseline)
    assert regression.main(["--report", str(rep), "--baseline", str(base)]) == expected_code


def test_regression_requires_a_smoke_report(tmp_path: Path) -> None:
    rep = write_smoke(tmp_path, ScriptedAgent(), suite="full")
    base = write_baseline_file(tmp_path, 0.9)
    assert regression.main(["--report", str(rep), "--baseline", str(base)]) == 2


def test_update_baseline_refuses_test_agents_and_records_real_ones(tmp_path: Path) -> None:
    base = tmp_path / "baseline.json"
    oracle = write_smoke(tmp_path, ScriptedAgent(), agent_kind="oracle")
    assert (
        regression.main(["--report", str(oracle), "--baseline", str(base), "--update-baseline"])
        == 2
    )
    assert not base.exists()
    real = write_smoke(tmp_path, ScriptedAgent())
    assert (
        regression.main(["--report", str(real), "--baseline", str(base), "--update-baseline"]) == 0
    )
    saved = json.loads(base.read_text(encoding="utf-8"))
    assert saved["status"] == "recorded"
    assert saved["accuracy"] == 1.0
    assert saved["n"] == 4
    assert regression.main(["--report", str(real), "--baseline", str(base)]) == 0


# ----------------------------------------------------------------------------- charts


def variants(tmp_path: Path) -> list[dict[str, Any]]:
    reports = []
    for kw in (
        {"config": AgentRunConfig(use_semantic_layer=False), "label": "raw"},
        {"config": AgentRunConfig(use_semantic_layer=True), "label": "semantic"},
        {"config": AgentRunConfig(enable_retries=False), "label": "no-retry"},
        {"config": AgentRunConfig(enable_guardrails=False), "label": "no-guard"},
        {"effective_model": "claude-haiku-5-5", "label": "haiku"},
        {"effective_model": "claude-opus-5-5", "label": "opus"},
    ):
        p, _ = write_report(make_report(ScriptedAgent(cost=0.01), **kw), tmp_path)
        reports.append(load_report(p))
    return reports


def test_all_four_experiment_charts_render_png(tmp_path: Path) -> None:
    reports = variants(tmp_path)
    for name, (fn, filename) in charts.CHARTS.items():
        out = fn(reports, tmp_path / "charts" / filename)
        assert out.exists(), name
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
        assert out.stat().st_size > 5_000, name


def test_chart_needs_two_variants(tmp_path: Path) -> None:
    only = [load_report(write_report(make_report(ScriptedAgent()), tmp_path)[0])]
    with pytest.raises(charts.NotEnoughReportsError):
        charts.chart_semantic_layer(only, tmp_path / "x.png")
    with pytest.raises(charts.NotEnoughReportsError):
        charts.chart_guardrails(only, tmp_path / "y.png")


def test_charts_cli_skips_test_agents(tmp_path: Path) -> None:
    paths = [write_report(make_report(ScriptedAgent(), agent_kind="oracle"), tmp_path)[0]]
    assert charts.main(["--reports", *map(str, paths), "--out-dir", str(tmp_path / "c")]) == 2
    good = [
        write_report(
            make_report(ScriptedAgent(), config=AgentRunConfig(use_semantic_layer=s)), tmp_path
        )[0]
        for s in (True, False)
    ]
    code = charts.main(
        ["--experiment", "semantic", "--reports", *map(str, good), "--out-dir", str(tmp_path / "c")]
    )
    assert code == 0
    assert (tmp_path / "c" / "exp1_semantic_layer.png").exists()


def test_markdown_renders_when_everything_failed() -> None:
    rep = make_report(StubAgent())
    md = render_markdown(rep)
    assert "0.0%" in md
    assert "n/a" in md
