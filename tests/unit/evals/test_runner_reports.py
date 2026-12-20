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
    publish_blockers,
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
    LLMProvider,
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

    def __init__(
        self,
        cost: float = 0.01,
        wrong: set[str] | None = None,
        *,
        provider: LLMProvider = LLMProvider.ANTHROPIC,
        model: str = "claude-sonnet-5-5",
    ) -> None:
        self.cost = cost
        self.wrong = wrong or set()
        self.provider = provider
        self.model = model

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
                provider=self.provider,
                model=self.model,
            )
        return make_answer(
            status=AnswerStatus.REFUSED, cost=self.cost, provider=self.provider, model=self.model
        )


def meta(**kw: Any) -> ReportMeta:
    base: dict[str, Any] = {
        "suite": "smoke",
        "agent_kind": "real",
        "target": "inprocess",
        "config": AgentRunConfig(),
        "requested_provider": "anthropic",
        "requested_model": "claude-sonnet-5-5",
        "concurrency": 2,
        "judge_mode": "none",
        "judge_model": None,
        "suite_size": 4,
        "fingerprint": {"status": "match"},
    }
    base.update(kw)
    return ReportMeta(**base)


def make_report(
    agent: Any, *, qs: list[Any] | None = None, settings: RunSettings | None = None, **kw: Any
) -> dict[str, Any]:
    qs = qs or questions()
    kw.setdefault("suite_size", len(qs))
    out = run_questions(qs, lambda: agent, settings or RunSettings(concurrency=2))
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


def test_cost_cap_counts_judge_cost_too() -> None:
    from evals.scorers.faithfulness import DeterministicJudge

    class CostlyJudge(DeterministicJudge):
        def complete(self, **kwargs: Any) -> Any:
            resp = super().complete(**kwargs)
            usage = resp.usage.model_copy(update={"cost_usd": 1.0})
            return resp.model_copy(update={"usage": usage})

    qs = [make_question(qid=f"aggregation-{i:03d}") for i in range(1, 9)]
    out = run_questions(
        qs,
        lambda: ScriptedAgent(cost=0.0),
        RunSettings(concurrency=1, max_cost_usd=2.5, judge=CostlyJudge()),
    )
    # the agent is free, the judge costs 1.0 per answer: the cap stops the run after three
    assert len(out.results) == 3
    assert len(out.skipped_ids) == 5


def test_agents_are_closed_after_the_run() -> None:
    closed: list[int] = []

    class Closable(ScriptedAgent):
        def close(self) -> None:
            closed.append(1)
            raise RuntimeError("closing twice must not mask the results")

    qs = [make_question(qid=f"aggregation-{i:03d}") for i in range(1, 9)]
    out = run_questions(qs, Closable, RunSettings(concurrency=2))
    assert len(out.results) == 8
    assert 1 <= len(closed) <= 2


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


def test_readme_cli_updates_a_temp_file(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    good, _ = write_report(make_report(ScriptedAgent(), label="sonnet"), tmp_path)
    assert readme_table.main(["--report", str(good), "--readme", str(readme)]) == 0
    text = readme.read_text(encoding="utf-8")
    assert "| sonnet |" in text
    assert "claude-sonnet-5-5" in text
    assert "Ambiguous" in text
    assert text.count("<!-- RESULTS:START -->") == 1


def refused_by_readme(tmp_path: Path, report: dict[str, Any]) -> str:
    """Run the README CLI on `report`; it must exit 2, leave the README alone, say why."""
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    path, _ = write_report(report, tmp_path)
    assert readme_table.main(["--report", str(path), "--readme", str(readme)]) == 2
    assert readme.read_text(encoding="utf-8") == README
    return "; ".join(publish_blockers(load_report(path)))


@pytest.mark.parametrize(
    ("kw", "why"),
    [
        ({"agent_kind": "oracle"}, "test agent"),
        ({"filters": {"limit": 2}}, "partial run"),
        ({"suite_size": 40}, "partial run"),
        ({"judge_mode": "fake", "judge_model": "fake-judge"}, "fake judge"),
        ({"fingerprint": {"status": "mismatch"}}, "fingerprint"),
        ({"fingerprint": {"status": "unverified"}}, "fingerprint"),
        ({"fingerprint": {"status": "missing-in-fixtures"}}, "fingerprint"),
        ({"fixtures_source_kind": "sample"}, "sample"),
    ],
)
def test_readme_table_refuses_unpublishable_reports(
    tmp_path: Path, kw: dict[str, Any], why: str
) -> None:
    assert why in refused_by_readme(tmp_path, make_report(ScriptedAgent(), **kw))


def test_provider_and_model_come_from_the_answers_not_from_the_request(tmp_path: Path) -> None:
    # the run was REQUESTED as anthropic, but the answers say they came from the fake provider
    fake = ScriptedAgent(provider=LLMProvider.FAKE, model="fake-model")
    rep = make_report(fake, requested_provider="anthropic", requested_model="claude-sonnet-5-5")
    assert rep["requested"]["provider"] == "anthropic"
    assert rep["effective"]["providers"] == ["fake"]
    assert rep["effective"]["model"] == "fake-model"
    assert "only anthropic" in refused_by_readme(tmp_path, rep)
    # a mixed run is refused too
    mixed = ScriptedAgent()
    rep2 = make_report(mixed)
    rep2["effective"]["providers"] = ["anthropic", "openai_compat"]
    assert "only anthropic" in "; ".join(publish_blockers(rep2))
    # a report without a single answer has no provider either
    rep3 = make_report(ScriptedAgent())
    rep3["effective"]["providers"] = []
    assert "no answers" in "; ".join(publish_blockers(rep3))


def test_skipped_questions_block_publishing(tmp_path: Path) -> None:
    qs = [make_question(qid=f"aggregation-{i:03d}") for i in range(1, 9)]
    rep = make_report(
        ScriptedAgent(cost=1.0),
        qs=qs,
        settings=RunSettings(concurrency=1, max_cost_usd=2.5),
    )
    assert len(rep["scope"]["skipped_ids"]) == 5
    assert any("NOT run" in n for n in rep["notes"])
    assert "skipped" in refused_by_readme(tmp_path, rep)


def test_complete_anthropic_run_is_publishable_and_allow_flag_labels_the_rest(
    tmp_path: Path,
) -> None:
    assert publish_blockers(make_report(ScriptedAgent())) == []
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    fake, _ = write_report(
        make_report(ScriptedAgent(provider=LLMProvider.FAKE, model="m")), tmp_path
    )
    args = ["--report", str(fake), "--readme", str(readme), "--allow-unpublishable"]
    assert readme_table.main(args) == 0
    assert "Not publishable" in readme.read_text(encoding="utf-8")


def test_markdown_flags_unpublishable_runs_and_scope() -> None:
    md = render_markdown(make_report(ScriptedAgent(), filters={"ids": ["aggregation-001"]}))
    assert "Not publishable" in md
    assert "PARTIAL" in md
    assert "ambiguous" in md.lower()


def test_repo_readme_has_the_markers_and_is_not_modified_by_tests() -> None:
    text = (Path(__file__).resolve().parents[3] / "README.md").read_text(encoding="utf-8")
    assert text.count(readme_table.START) == 1
    assert text.count(readme_table.END) == 1


# ----------------------------------------------------------------------------- regression


def smoke_questions(n: int = 20) -> list[Any]:
    """n answerable questions the ScriptedAgent answers right unless told otherwise."""
    return [
        make_question(
            qid=f"aggregation-{i:03d}", columns=("n",), rows=((i % 10,),), difficulty=1 + i % 3
        )
        for i in range(1, n + 1)
    ]


class DigitAgent(ScriptedAgent):
    def ask(self, request: AskRequest) -> AgentAnswer:
        qid = request.question.rsplit(" ", 1)[1]
        value = int(qid[-3:]) % 10 + (100 if qid in self.wrong else 0)
        return make_answer(
            columns=("n",),
            rows=({"n": value},),
            sql="select 1 from marts.fct_orders",
            cost=self.cost,
            provider=self.provider,
            model=self.model,
        )


def smoke_report(tmp_path: Path, wrong: set[str] | None = None, **kw: Any) -> Path:
    rep = make_report(DigitAgent(wrong=wrong), qs=smoke_questions(), **kw)
    p, _ = write_report(rep, tmp_path)
    return p


def record_baseline(tmp_path: Path, wrong: set[str] | None = None) -> Path:
    base = tmp_path / "baseline.json"
    rep = smoke_report(tmp_path, wrong)
    assert (
        regression.main(["--report", str(rep), "--baseline", str(base), "--update-baseline"]) == 0
    )
    return base


def check(report: Path, baseline: Path) -> int:
    return regression.main(["--report", str(report), "--baseline", str(baseline)])


def test_committed_baseline_is_a_documented_placeholder() -> None:
    base = regression.load_baseline(regression.BASELINE_FILE)
    assert base["status"] == "placeholder"
    assert base["accuracy"] is None
    assert "oracle" in base["note"]
    assert "update-baseline" in base["note"]


def test_regression_passes_with_placeholder(tmp_path: Path) -> None:
    placeholder = tmp_path / "baseline.json"
    placeholder.write_text(
        json.dumps({"schema_version": 2, "status": "placeholder", "accuracy": None}),
        encoding="utf-8",
    )
    assert check(smoke_report(tmp_path), placeholder) == 0


def test_regression_allows_one_lost_question_of_twenty_but_not_two(tmp_path: Path) -> None:
    base = record_baseline(tmp_path)
    assert check(smoke_report(tmp_path), base) == 0
    assert check(smoke_report(tmp_path, {"aggregation-001"}), base) == 0  # exactly 5.0 points
    assert check(smoke_report(tmp_path, {"aggregation-001", "aggregation-002"}), base) == 1


def test_regression_reports_flips_and_survives_swapped_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = record_baseline(tmp_path, {"aggregation-001", "aggregation-002"})  # 90%
    capsys.readouterr()
    # same accuracy, a different pair fails: allowed, but the flips are visible
    assert check(smoke_report(tmp_path, {"aggregation-003", "aggregation-004"}), base) == 0
    out = capsys.readouterr().out
    assert "aggregation-003" in out
    assert "aggregation-001" in out  # newly passing
    assert "net loss 0.0" in out
    # one gain, three losses: accuracy 85% vs 90% = exactly 5 points, net loss 5 points
    assert (
        check(
            smoke_report(tmp_path, {"aggregation-002", "aggregation-003", "aggregation-004"}), base
        )
        == 0
    )
    assert (
        check(smoke_report(tmp_path, set(map(lambda i: f"aggregation-{i:03d}", range(1, 6)))), base)
        == 1
    )


def test_regression_fails_when_the_golden_set_or_n_differ(tmp_path: Path) -> None:
    base = record_baseline(tmp_path)
    data = json.loads(base.read_text(encoding="utf-8"))
    data["golden_sha256"] = "0" * 64
    base.write_text(json.dumps(data), encoding="utf-8")
    assert check(smoke_report(tmp_path), base) == 2
    data = json.loads(record_baseline(tmp_path).read_text(encoding="utf-8"))
    data["n"] = 21
    base.write_text(json.dumps(data), encoding="utf-8")
    assert check(smoke_report(tmp_path), base) == 2
    # a different question list means a different golden hash
    other = tmp_path / "other"
    other.mkdir()
    fewer = make_report(DigitAgent(), qs=smoke_questions(19))
    p, _ = write_report(fewer, other)
    assert check(p, record_baseline(tmp_path)) == 2


def test_regression_requires_a_smoke_report(tmp_path: Path) -> None:
    rep = smoke_report(tmp_path, suite="full")
    assert check(rep, record_baseline(tmp_path)) == 2


@pytest.mark.parametrize(
    "kw",
    [
        {"agent_kind": "oracle"},
        {"agent_kind": "refuse-all"},
        {"filters": {"limit": 5}},
        {"judge_mode": "fake", "judge_model": "fake-judge"},
        {"fingerprint": {"status": "mismatch"}},
        {"fingerprint": {"status": "unverified"}},
    ],
)
def test_update_baseline_refuses_unpublishable_runs(tmp_path: Path, kw: dict[str, Any]) -> None:
    base = tmp_path / "baseline.json"
    rep = smoke_report(tmp_path, **kw)
    assert (
        regression.main(["--report", str(rep), "--baseline", str(base), "--update-baseline"]) == 2
    )
    assert not base.exists()


def test_update_baseline_takes_the_provider_from_the_answers(tmp_path: Path) -> None:
    base = tmp_path / "baseline.json"
    rep = make_report(
        DigitAgent(provider=LLMProvider.FAKE, model="m"),
        qs=smoke_questions(),
        requested_provider="anthropic",  # what the operator asked for does not count
    )
    p, _ = write_report(rep, tmp_path)
    assert regression.main(["--report", str(p), "--baseline", str(base), "--update-baseline"]) == 2
    assert not base.exists()
    # --force exists for tests only and still records what the answers say
    args = ["--report", str(p), "--baseline", str(base), "--update-baseline", "--force"]
    assert regression.main(args) == 0
    assert json.loads(base.read_text(encoding="utf-8"))["provider"] == "fake"


def test_update_baseline_records_per_question_results(tmp_path: Path) -> None:
    base = record_baseline(tmp_path, {"aggregation-003"})
    saved = json.loads(base.read_text(encoding="utf-8"))
    assert saved["status"] == "recorded"
    assert saved["accuracy"] == 0.95
    assert saved["n"] == 20
    assert saved["provider"] == "anthropic"
    assert saved["per_question"]["aggregation-003"] is False
    assert saved["per_question"]["aggregation-004"] is True
    assert len(saved["golden_sha256"]) == 64


def test_headline_accuracy_excludes_ambiguous_and_reports_it_separately() -> None:
    qs = [
        make_question(qid="aggregation-001", columns=("n",), rows=((1,),)),
        make_question(
            qid="ambiguous-001", columns=("n",), rows=((1,),), category=EvalCategory.AMBIGUOUS
        ),
    ]
    out = run_questions(qs, lambda: ScriptedAgent(wrong={"aggregation-001"}), RunSettings())
    a = summarize(out.results, {q.id: q for q in qs})
    assert a["n_headline"] == 1
    assert a["accuracy"] == 0.0  # the one headline question is wrong
    assert a["ambiguous"]["n"] == 1
    assert a["accuracy_all"] == 0.0


# ----------------------------------------------------------------------------- charts


def variants(tmp_path: Path) -> list[dict[str, Any]]:
    reports = []
    for cfg, agent_kw, label in (
        (AgentRunConfig(use_semantic_layer=False), {}, "raw"),
        (AgentRunConfig(use_semantic_layer=True), {}, "semantic"),
        (AgentRunConfig(enable_retries=False), {}, "no-retry"),
        (AgentRunConfig(enable_guardrails=False), {}, "no-guard"),
        (AgentRunConfig(), {"model": "claude-haiku-5-5"}, "haiku"),
        (AgentRunConfig(), {"model": "claude-opus-5-5"}, "opus"),
    ):
        rep = make_report(ScriptedAgent(cost=0.01, **agent_kw), config=cfg, label=label)
        reports.append(load_report(write_report(rep, tmp_path)[0]))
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


def pair(tmp_path: Path, a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Two reports that should be the semantic-layer pair; a/b override make_report kwargs."""
    base_a = {"config": AgentRunConfig(use_semantic_layer=True), "label": "sem"}
    base_b = {"config": AgentRunConfig(use_semantic_layer=False), "label": "raw"}
    out = []
    for kw in (base_a | a, base_b | b):
        agent = ScriptedAgent(**kw.pop("agent", {}))
        out.append(load_report(write_report(make_report(agent, **kw), tmp_path)[0]))
    return out


def test_chart_pairs_must_differ_only_in_the_switch_under_test(tmp_path: Path) -> None:
    charts.chart_semantic_layer(pair(tmp_path, {}, {}), tmp_path / "ok.png")
    mismatches: list[tuple[dict[str, Any], dict[str, Any]]] = [
        ({}, {"agent": {"model": "claude-haiku-5-5"}}),  # different model
        ({}, {"suite": "full"}),  # different suite
        ({}, {"qs": smoke_questions(6)}),  # different golden set
        ({}, {"config": AgentRunConfig(use_semantic_layer=False, enable_retries=False)}),
        ({}, {"config": AgentRunConfig(use_semantic_layer=False, prompt_version="v9")}),
        ({}, {"agent": {"provider": LLMProvider.OPENAI_COMPAT}}),  # not anthropic
        ({}, {"filters": {"limit": 2}}),  # partial
        ({}, {"agent_kind": "oracle"}),  # test agent
    ]
    for i, (a, b) in enumerate(mismatches):
        d = tmp_path / f"m{i}"
        d.mkdir()
        with pytest.raises(charts.NotEnoughReportsError):
            charts.chart_semantic_layer(pair(d, a, b), d / "x.png")


def test_unpublishable_pairs_need_the_explicit_test_flag(tmp_path: Path) -> None:
    reports = pair(tmp_path, {"agent_kind": "oracle"}, {"agent_kind": "oracle"})
    with pytest.raises(charts.NotEnoughReportsError):
        charts.chart_semantic_layer(reports, tmp_path / "a.png")
    out = charts.chart_semantic_layer(reports, tmp_path / "b.png", allow_test_agents=True)
    assert out.exists()


def test_model_chart_compares_models_only_within_one_context(tmp_path: Path) -> None:
    sonnet = make_report(ScriptedAgent(), label="sonnet")
    haiku = make_report(ScriptedAgent(model="claude-haiku-5-5"), label="haiku")
    odd = make_report(
        ScriptedAgent(model="claude-opus-5-5"), config=AgentRunConfig(enable_retries=False)
    )
    reports = [load_report(write_report(r, tmp_path)[0]) for r in (sonnet, haiku, odd)]
    out = charts.chart_models(reports, tmp_path / "m.png")
    assert out.exists()
    with pytest.raises(charts.NotEnoughReportsError):  # opus ran with retries off: not comparable
        charts.chart_models([reports[0], reports[2]], tmp_path / "n.png")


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


# ----------------------------------------------------------------------------- review 2: gates


def test_judge_providers_are_recorded_and_must_be_anthropic(tmp_path: Path) -> None:
    from evals.scorers.faithfulness import DeterministicJudge

    class NamedJudge(DeterministicJudge):
        provider = LLMProvider.OPENAI_COMPAT

        def complete(self, **kwargs: Any) -> Any:
            resp = super().complete(**kwargs)
            usage = resp.usage.model_copy(update={"provider": self.provider, "model": "judge-x"})
            return resp.model_copy(update={"usage": usage})

    qs = smoke_questions(4)
    settings = RunSettings(concurrency=1, judge=NamedJudge())
    rep = make_report(
        DigitAgent(), qs=qs, settings=settings, judge_mode="real", judge_model="judge-x"
    )
    assert rep["judge"]["providers_seen"] == ["openai_compat"]
    assert rep["judge"]["models_seen"] == ["judge-x"]
    assert any("judge calls came from" in b for b in publish_blockers(rep))
    NamedJudge.provider = LLMProvider.ANTHROPIC
    ok = make_report(DigitAgent(), qs=qs, settings=settings, judge_mode="real")
    assert ok["judge"]["providers_seen"] == ["anthropic"]
    assert publish_blockers(ok) == []


def test_an_unverified_http_run_is_not_publishable_until_the_operator_vouches(
    tmp_path: Path,
) -> None:
    http = make_report(ScriptedAgent(), target="http", fingerprint={"status": "unverified"})
    assert any("--warehouse-verified" in b for b in publish_blockers(http))
    vouched = make_report(
        ScriptedAgent(), target="http", fingerprint={"status": "operator-verified"}
    )
    assert publish_blockers(vouched) == []


def test_http_cli_flag_records_the_operators_statement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from evals import run as eval_run
    from evals.agents.http import HttpAgent

    monkeypatch.setattr(
        eval_run,
        "HttpAgent",
        lambda url: HttpAgent(url, transport=httpx.MockTransport(lambda r: httpx.Response(500))),
    )
    argv = ["--suite", "smoke", "--target", "http", "--judge", "off", "--limit", "1"]
    argv += ["--out-dir", str(tmp_path), "--quiet", "--warehouse-verified"]
    assert eval_run.main(argv) == 0
    (path,) = tmp_path.glob("eval_*.json")
    assert load_report(path)["fingerprint"]["status"] == "operator-verified"


def test_regression_requires_the_same_system_as_the_baseline(tmp_path: Path) -> None:
    base = record_baseline(tmp_path)
    assert check(smoke_report(tmp_path), base) == 0
    # a test agent (oracle) is not even publishable
    assert check(smoke_report(tmp_path, agent_kind="oracle"), base) == 2
    # a different model is a different experiment
    other = make_report(DigitAgent(model="claude-haiku-5-5"), qs=smoke_questions(), label="haiku")
    p, _ = write_report(other, tmp_path)
    assert check(p, base) == 2
    # a different switch
    cfg = make_report(
        DigitAgent(), qs=smoke_questions(), config=AgentRunConfig(use_semantic_layer=False)
    )
    p2, _ = write_report(cfg, tmp_path)
    assert check(p2, base) == 2
    # a different judge mode
    j = make_report(DigitAgent(), qs=smoke_questions(), judge_mode="real", judge_model="m")
    p3, _ = write_report(j, tmp_path)
    assert check(p3, base) == 2
    # partial or unverified reports cannot be compared
    assert check(smoke_report(tmp_path, filters={"limit": 5}), base) == 2
    assert check(smoke_report(tmp_path, fingerprint={"status": "unverified"}), base) == 2


def test_placeholder_baseline_still_lets_ci_pass_with_a_fake_agent(tmp_path: Path) -> None:
    placeholder = tmp_path / "baseline.json"
    placeholder.write_text(
        json.dumps({"schema_version": 2, "status": "placeholder", "accuracy": None}),
        encoding="utf-8",
    )
    assert check(smoke_report(tmp_path, agent_kind="oracle"), placeholder) == 0
