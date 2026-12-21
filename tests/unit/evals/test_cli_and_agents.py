"""CLI behaviour that needs neither a database nor an LLM, and the HTTP target."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

import evals.agents.real as real_mod
import evals.llm as llm_mod
from evals import run as eval_run
from evals.agents.builtin import StubAgent
from evals.agents.http import HttpAgent
from evals.agents.real import AgentUnavailableError, load_real_agent_factory
from evals.dataset import select_suite
from evals.llm import get_real_llm_client
from evals.report import load_report
from evals.scorers.faithfulness import DeterministicJudge
from tests.unit.evals.conftest import make_answer
from trusted_analyst.config import Settings
from trusted_analyst.contracts import AGENT_FACTORY, AgentRunConfig, AskRequest, LLMProvider

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _warehouse_matches_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests need no database: pretend the live warehouse equals the fixtures' one."""
    stored = select_suite("full").fingerprints[0]
    monkeypatch.setattr(eval_run, "live_fingerprint", lambda: stored)


def run_cli(tmp_path: Path, *argv: str) -> int:
    return eval_run.main([*argv, "--out-dir", str(tmp_path), "--quiet"])


def only_report(tmp_path: Path) -> dict:
    (path,) = tmp_path.glob("eval_*.json")
    return load_report(path)


def test_refuse_all_on_smoke_scores_only_the_refusals(tmp_path: Path) -> None:
    assert run_cli(tmp_path, "--suite", "smoke", "--agent", "refuse-all", "--judge", "off") == 0
    rep = only_report(tmp_path)
    assert rep["suite"] == "smoke"
    assert rep["aggregates"]["n"] == 20
    assert rep["aggregates"]["refusal"]["accuracy"] == 1.0
    # 5 refusals/declines of the 20 smoke questions; the headline excludes the 2 ambiguous ones
    assert rep["aggregates"]["accuracy_all"] == 0.25
    assert rep["aggregates"]["accuracy"] == 5 / 18
    assert rep["aggregates"]["n_headline"] == 18
    assert rep["agent_kind"] == "refuse-all"
    assert any("prove the harness" in n for n in rep["notes"])
    assert (tmp_path / (next(tmp_path.glob("eval_*.json")).stem + ".md")).exists()


def test_min_accuracy_gate(tmp_path: Path) -> None:
    code = run_cli(
        tmp_path, "--suite", "smoke", "--agent", "stub", "--judge", "off", "--min-accuracy", "0.5"
    )
    assert code == 1


def test_switches_are_mapped_onto_agent_run_config(tmp_path: Path) -> None:
    run_cli(
        tmp_path,
        "--suite",
        "smoke",
        "--agent",
        "stub",
        "--judge",
        "off",
        "--limit",
        "2",
        "--provider",
        "openai_compat",
        "--model",
        "m-x",
        "--prompt-version",
        "v7",
        "--no-semantic-layer",
        "--no-retries",
        "--no-guardrails",
        "--concurrency",
        "2",
    )
    cfg = only_report(tmp_path)["config"]
    assert cfg == AgentRunConfig(
        provider=LLMProvider.OPENAI_COMPAT,
        model="m-x",
        prompt_version="v7",
        use_semantic_layer=False,
        enable_retries=False,
        enable_guardrails=False,
    ).model_dump(mode="json")


def test_defaults_keep_every_safety_switch_on(tmp_path: Path) -> None:
    run_cli(tmp_path, "--suite", "smoke", "--agent", "stub", "--judge", "off", "--limit", "1")
    cfg = only_report(tmp_path)["config"]
    assert cfg["use_semantic_layer"]
    assert cfg["enable_retries"]
    assert cfg["enable_guardrails"]


def test_id_and_category_filters(tmp_path: Path) -> None:
    run_cli(
        tmp_path, "--suite", "full", "--agent", "stub", "--judge", "off", "--category", "ranking"
    )
    assert {r["category"] for r in only_report(tmp_path)["results"]} == {"ranking"}
    other = tmp_path / "b"
    run_cli(
        other, "--suite", "full", "--agent", "stub", "--judge", "off", "--ids", "aggregation-001"
    )
    assert [r["question_id"] for r in only_report(other)["results"]] == ["aggregation-001"]
    assert run_cli(tmp_path / "c", "--suite", "smoke", "--agent", "stub", "--ids", "nope-001") == 2


def test_holdout_requires_explicit_suite_and_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli(tmp_path, "--suite", "holdout", "--agent", "refuse-all", "--judge", "off") == 0
    err = capsys.readouterr().err
    assert "HOLDOUT" in err
    assert "Do not tune" in err
    rep = only_report(tmp_path)
    assert rep["suite"] == "holdout"
    assert any("HOLDOUT" in n for n in rep["notes"])
    out_smoke = tmp_path / "s"
    run_cli(out_smoke, "--suite", "smoke", "--agent", "refuse-all", "--judge", "off")
    assert "HOLDOUT" not in capsys.readouterr().err
    with pytest.raises(SystemExit):  # no implicit default suite
        eval_run.main([])


def test_default_agent_resolves_to_the_pinned_factory() -> None:
    from trusted_analyst.agent import create_agent

    assert real_mod.resolve_factory(AGENT_FACTORY) is create_agent
    assert callable(load_real_agent_factory())
    with pytest.raises(AgentUnavailableError):
        real_mod.resolve_factory("trusted_analyst.agent:does_not_exist")


def test_default_agent_fails_clearly_when_the_factory_is_unavailable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(settings: Settings | None = None) -> object:
        raise AgentUnavailableError(f"{AGENT_FACTORY} does not exist yet")

    monkeypatch.setattr(eval_run, "load_real_agent_factory", unavailable)
    assert run_cli(tmp_path, "--suite", "smoke") == 2  # --agent real is the default
    assert AGENT_FACTORY in capsys.readouterr().err


def test_faithfulness_is_unscored_and_says_so_without_a_real_llm(tmp_path: Path) -> None:
    run_cli(tmp_path, "--suite", "smoke", "--agent", "stub", "--limit", "3")  # --judge auto
    rep = only_report(tmp_path)
    assert rep["judge"]["mode"] == "none"
    assert rep["aggregates"]["faithfulness"]["mean"] is None
    assert any("NOT scored" in n for n in rep["notes"])
    fake = tmp_path / "f"
    run_cli(fake, "--suite", "smoke", "--agent", "stub", "--limit", "3", "--judge", "fake")
    rep2 = only_report(fake)
    assert rep2["judge"]["mode"] == "fake"
    assert any("FAKE judge" in n for n in rep2["notes"])


def test_no_real_llm_client_with_the_fake_provider() -> None:
    assert get_real_llm_client(Settings(llm_provider=LLMProvider.FAKE)) is None


def test_report_records_filters_scope_and_fingerprint(tmp_path: Path) -> None:
    run_cli(tmp_path, "--suite", "smoke", "--agent", "stub", "--judge", "off", "--limit", "3")
    rep = only_report(tmp_path)
    assert rep["scope"]["filters"] == {"limit": 3}
    assert rep["scope"]["n_run"] == 3
    assert rep["scope"]["suite_size"] == 20
    assert rep["fingerprint"]["status"] == "match"
    assert rep["requested"]["provider"] is not None


def test_a_different_warehouse_stops_the_run_with_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    other = dict(select_suite("full").fingerprints[0] or {}, orders_count=1)
    monkeypatch.setattr(eval_run, "live_fingerprint", lambda: other)
    assert run_cli(tmp_path, "--suite", "smoke", "--agent", "stub", "--judge", "off") == 2
    err = capsys.readouterr().err
    assert "orders_count" in err
    assert "differs" in err
    assert not list(tmp_path.glob("eval_*.json"))


def test_unreachable_warehouse_is_recorded_as_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eval_run, "live_fingerprint", lambda: None)
    assert run_cli(tmp_path, "--suite", "smoke", "--agent", "stub", "--judge", "off") == 0
    rep = only_report(tmp_path)
    assert rep["fingerprint"]["status"] == "unverified"
    assert any("NOT verified" in n for n in rep["notes"])


def test_http_runs_warn_that_the_warehouse_cannot_be_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom() -> None:
        raise AssertionError("an http run must not touch the warehouse")

    monkeypatch.setattr(eval_run, "live_fingerprint", boom)
    monkeypatch.setattr(
        eval_run,
        "HttpAgent",
        lambda url: HttpAgent(url, transport=httpx.MockTransport(lambda r: httpx.Response(500))),
    )
    run_cli(tmp_path, "--suite", "smoke", "--target", "http", "--judge", "off", "--limit", "1")
    assert "not verified" in capsys.readouterr().err.lower()
    assert only_report(tmp_path)["fingerprint"]["status"] == "unverified"


def test_fixtures_without_a_fingerprint_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = select_suite("smoke")
    real.fingerprints[:] = [None]
    monkeypatch.setattr(eval_run, "select_suite", lambda suite: real)
    assert run_cli(tmp_path, "--suite", "smoke", "--agent", "stub", "--judge", "off") == 2


def test_missing_fixtures_stop_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from evals import dataset

    real = dataset.select_suite("smoke")
    real.pending_ids.append("x")
    first = real.questions[0]
    stripped = first.model_copy(update={"expected_result": None})
    real.questions[0] = stripped
    monkeypatch.setattr(eval_run, "select_suite", lambda suite: real)
    assert run_cli(tmp_path, "--suite", "smoke", "--agent", "stub") == 2


# ------------------------------------------------------------------------------ HTTP target


def test_http_agent_posts_an_ask_request_and_parses_the_answer() -> None:
    seen: dict[str, object] = {}
    canned = make_answer(columns=("n",), rows=({"n": 1},), sql="select 1")

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=json.loads(canned.model_dump_json()))

    agent = HttpAgent("http://api.test/", transport=httpx.MockTransport(handler))
    cfg = AgentRunConfig(use_semantic_layer=False, enable_guardrails=False)
    ans = agent.ask(AskRequest(question="How many orders?", config=cfg))
    assert seen["url"] == "http://api.test/ask"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["question"] == "How many orders?"
    assert body["config"]["use_semantic_layer"] is False
    assert body["config"]["enable_guardrails"] is False
    assert ans.rows == ({"n": 1},)


def test_http_errors_become_failed_questions_not_a_crashed_run() -> None:
    from evals.runner import RunSettings, run_questions
    from tests.unit.evals.conftest import make_question

    agent = HttpAgent(
        "http://api.test", transport=httpx.MockTransport(lambda r: httpx.Response(500, text="boom"))
    )
    out = run_questions([make_question()], lambda: agent, RunSettings())
    (r,) = out.results
    assert r.answer is None
    assert not r.scores.correct
    assert r.failure_detail
    assert "500" in r.failure_detail


# ------------------------------------------------------------------ pinned factories


def test_only_the_pinned_factory_names_are_used() -> None:
    import evals.agents.real as real_mod
    import evals.llm as llm_mod
    from trusted_analyst import contracts

    assert not hasattr(real_mod, "FACTORY_NAMES")
    assert not hasattr(llm_mod, "FACTORY_NAMES")
    assert contracts.AGENT_FACTORY == "trusted_analyst.agent:create_agent"
    assert contracts.LLM_CLIENT_FACTORY == "trusted_analyst.agent.llm:create_llm_client"
    assert real_mod.AGENT_FACTORY is contracts.AGENT_FACTORY
    assert llm_mod.LLM_CLIENT_FACTORY is contracts.LLM_CLIENT_FACTORY


def test_resolve_factory_imports_module_colon_attr() -> None:
    from evals.agents.real import resolve_factory

    assert resolve_factory("evals.agents.builtin:StubAgent").__name__ == "StubAgent"
    for bad in ("evals.agents.builtin:Nope", "no_such_module_xyz:thing"):
        with pytest.raises(AgentUnavailableError):
            resolve_factory(bad)


def test_the_real_agent_and_judge_client_are_built_by_calling_factory_with_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import evals.agents.real as real_mod
    import evals.llm as llm_mod
    from trusted_analyst.contracts import AGENT_FACTORY, LLM_CLIENT_FACTORY

    seen: list[tuple[str, object]] = []
    settings = Settings(llm_provider=LLMProvider.ANTHROPIC)
    judge = DeterministicJudge()

    def fake_resolve(spec: str):  # type: ignore[no-untyped-def]
        def factory(s: object) -> object:
            seen.append((spec, s))
            return judge if spec == LLM_CLIENT_FACTORY else StubAgent()

        return factory

    monkeypatch.setattr(real_mod, "resolve_factory", fake_resolve)
    monkeypatch.setattr(llm_mod, "resolve_factory", fake_resolve)
    assert isinstance(real_mod.load_real_agent_factory(settings)(), StubAgent)
    assert llm_mod.get_real_llm_client(settings) is judge
    assert seen == [(AGENT_FACTORY, settings), (LLM_CLIENT_FACTORY, settings)]


def test_no_judge_client_on_fake_or_when_the_pinned_factory_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert get_real_llm_client(Settings(llm_provider=LLMProvider.FAKE)) is None

    def missing(spec: str) -> object:
        raise AgentUnavailableError(f"{spec} does not exist yet")

    monkeypatch.setattr(llm_mod, "resolve_factory", missing)
    assert get_real_llm_client(Settings(llm_provider=LLMProvider.ANTHROPIC)) is None


def test_judge_client_comes_from_the_pinned_llm_factory() -> None:
    from trusted_analyst.contracts import LLMClient

    # Builds the Anthropic client object only; no request is sent.
    client = get_real_llm_client(
        Settings(llm_provider=LLMProvider.ANTHROPIC, anthropic_api_key="sk-test-not-real")
    )
    assert isinstance(client, LLMClient)
