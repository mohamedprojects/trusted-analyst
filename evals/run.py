"""Run an eval suite.

    uv run python -m evals.run --suite smoke                      # what `make eval-smoke` calls
    uv run python -m evals.run --suite full                       # what `make eval` calls
    uv run python -m evals.run --suite smoke --agent oracle       # no LLM: proves the scorers
    uv run python -m evals.run --suite full --no-semantic-layer   # experiment 1
    uv run python -m evals.run --suite full --target http         # POST {API_URL}/ask

Suites: smoke (ids in golden/smoke.yml), full (all dev questions), holdout (held-out split, prints
a warning: do not tune on it), all (dev + holdout).

Before every non-http run the marts fingerprint stored in the fixtures is compared with the live
warehouse; a mismatch exits 2 (the fixtures describe different data). Http runs cannot be verified
and print a warning.

Exit codes: 0 ok, 1 below --min-accuracy, 2 setup problem (no agent, fixtures pending or from a
different warehouse, no DB).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evals import REPORTS_DIR
from evals.agents.builtin import OracleAgent, RefuseAllAgent, StubAgent
from evals.agents.http import HttpAgent, default_api_url
from evals.agents.real import AgentUnavailableError, load_real_agent_factory
from evals.dataset import SUITES, GoldenSetError, LoadedGolden, select_suite
from evals.db import connect_ro, fingerprint_diff, warehouse_fingerprint
from evals.llm import get_real_llm_client
from evals.report import ReportMeta, build_report, pct, write_report
from evals.runner import RunSettings, check_ready, run_questions
from evals.scorers.faithfulness import DeterministicJudge
from trusted_analyst.config import get_settings
from trusted_analyst.contracts import (
    Agent,
    AgentRunConfig,
    EvalQuestion,
    EvalResult,
    LLMClient,
    LLMProvider,
)

if TYPE_CHECKING:
    from collections.abc import Callable

BUILTIN_AGENTS = ("oracle", "refuse-all", "stub")
EXIT_OK, EXIT_BELOW_MIN, EXIT_SETUP = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m evals.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--suite", choices=SUITES, required=True)
    ap.add_argument("--target", choices=("inprocess", "http"), default="inprocess")
    ap.add_argument(
        "--agent",
        choices=(*BUILTIN_AGENTS, "real"),
        default="real",
        help="inprocess agent: a built-in test agent or the real one (default)",
    )
    ap.add_argument(
        "--api-url", default=None, help="http target base URL (default $API_URL or localhost:8000)"
    )
    ap.add_argument(
        "--provider",
        choices=[p.value for p in LLMProvider],
        default=None,
        help="LLM provider override (default: LLM_PROVIDER from the environment)",
    )
    ap.add_argument(
        "--model", default=None, help="agent model override (default: LLM_MODEL_DEFAULT)"
    )
    ap.add_argument("--prompt-version", default=None)
    ap.add_argument(
        "--semantic-layer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="experiment 1: --no-semantic-layer = raw schema text-to-SQL",
    )
    ap.add_argument(
        "--retries",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="experiment 3: --no-retries disables SQL self-repair",
    )
    ap.add_argument(
        "--guardrails",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="experiment 4: --no-guardrails (evals only)",
    )
    ap.add_argument(
        "--warehouse-verified",
        action="store_true",
        help="http target only: you checked that the API's warehouse is the one the fixtures "
        "came from (`python -m evals.fixtures --verify` against it); recorded in the report",
    )
    ap.add_argument("--concurrency", type=int, default=4, help="max questions in flight")
    ap.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="stop starting questions past this spend (agent AND judge cost)",
    )
    ap.add_argument(
        "--judge",
        choices=("auto", "off", "fake"),
        default="auto",
        help="faithfulness judge: auto = real LLMClient if configured, else not scored",
    )
    ap.add_argument(
        "--judge-model", default=None, help="pin the judge model (default: LLM_MODEL_JUDGE)"
    )
    ap.add_argument("--ids", nargs="*", default=None, help="only these question ids")
    ap.add_argument("--category", nargs="*", default=None, help="only these categories")
    ap.add_argument("--limit", type=int, default=None, help="first N questions after filtering")
    ap.add_argument("--label", default="", help="free-text run label (chart legends)")
    ap.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    ap.add_argument("--no-report", action="store_true", help="print the summary only")
    ap.add_argument(
        "--min-accuracy", type=float, default=None, help="exit 1 if accuracy is below (0..1)"
    )
    ap.add_argument("--quiet", action="store_true")
    return ap


def select_questions(golden: LoadedGolden, args: argparse.Namespace) -> list[EvalQuestion]:
    qs = list(golden.questions)
    if args.ids:
        wanted = set(args.ids)
        unknown = wanted - {q.id for q in qs}
        if unknown:
            raise GoldenSetError(f"unknown ids for suite {args.suite}: {sorted(unknown)}")
        qs = [q for q in qs if q.id in wanted]
    if args.category:
        qs = [q for q in qs if q.category.value in set(args.category)]
    if args.limit is not None:
        qs = qs[: args.limit]
    return qs


def make_agent_factory(
    args: argparse.Namespace, questions: list[EvalQuestion]
) -> tuple[Callable[[], Agent], str]:
    """(factory, agent_kind)."""
    if args.target == "http":
        url = args.api_url or default_api_url()
        return (lambda: HttpAgent(url)), "http"
    if args.agent == "oracle":
        return (lambda: OracleAgent(questions)), "oracle"
    if args.agent == "refuse-all":
        return RefuseAllAgent, "refuse-all"
    if args.agent == "stub":
        return StubAgent, "stub"
    return load_real_agent_factory(), "real"


def make_judge(
    args: argparse.Namespace, notes: list[str]
) -> tuple[LLMClient | None, str, str | None]:
    """(client, mode, model)."""
    if args.judge == "off":
        notes.append("Faithfulness was not scored (--judge off).")
        return None, "none", None
    if args.judge == "fake":
        notes.append(
            "Faithfulness comes from the deterministic FAKE judge: it only checks that numbers "
            "occur in the rows and says nothing about real faithfulness."
        )
        return DeterministicJudge(), "fake", "fake-judge"
    settings = get_settings()
    if args.provider:
        settings = settings.model_copy(update={"llm_provider": LLMProvider(args.provider)})
    client = get_real_llm_client(settings)
    if client is None:
        notes.append(
            "Faithfulness was NOT scored: no real LLMClient is configured "
            f"(LLM_PROVIDER={settings.llm_provider.value}, "
            "or trusted_analyst.agent.llm is missing)."
        )
        return None, "none", None
    return client, "real", args.judge_model or settings.llm_model_judge


def live_fingerprint() -> dict[str, Any] | None:
    """The warehouse fingerprint, or None when the database cannot be reached."""
    try:
        with connect_ro() as conn:
            return warehouse_fingerprint(conn)
    except Exception:
        return None


def check_fingerprint(
    golden: LoadedGolden, target: str, notes: list[str], *, operator_verified: bool = False
) -> tuple[dict[str, Any], str | None]:
    """(fingerprint block for the report, fatal error message or None)."""
    if target == "http" and operator_verified:
        notes.append(
            "Warehouse fingerprint not checked by the harness: the operator stated "
            "(--warehouse-verified) that the API's warehouse matches the fixtures."
        )
        return {"status": "operator-verified", "reason": "--warehouse-verified"}, None
    if target == "http":
        msg = (
            "Warehouse fingerprint NOT verified: an http run cannot see the warehouse behind the "
            "API. Scores are only valid if it holds the data the fixtures were generated from."
        )
        print(f"WARNING: {msg}", file=sys.stderr)
        notes.append(msg)
        return {"status": "unverified", "reason": "http target"}, None
    stored = [fp for fp in golden.fingerprints]
    if not stored or any(fp is None for fp in stored):
        return {"status": "missing-in-fixtures"}, (
            "the fixtures carry no warehouse fingerprint; regenerate them with "
            "`python -m evals.fixtures --all` against the real data"
        )
    distinct = {json.dumps(fp, sort_keys=True) for fp in stored}
    if len(distinct) > 1:
        return {"status": "mismatch", "stored": stored}, (
            "fixture files were generated against different warehouses (fingerprints differ); "
            "regenerate them with `python -m evals.fixtures --all`"
        )
    stored_fp = stored[0] or {}
    live = live_fingerprint()
    if live is None:
        msg = "Warehouse fingerprint NOT verified: the warehouse is not reachable."
        print(f"WARNING: {msg}", file=sys.stderr)
        notes.append(msg)
        return {
            "status": "unverified",
            "stored": stored_fp,
            "reason": "warehouse unreachable",
        }, None
    diffs = fingerprint_diff(stored_fp, live)
    if diffs:
        return {"status": "mismatch", "stored": stored_fp, "live": live, "differences": diffs}, (
            "the warehouse differs from the one the fixtures were generated from:\n  "
            + "\n  ".join(diffs)
            + "\nre-run `python -m evals.fixtures --all` (after checking the data is right)"
        )
    return {"status": "match", "stored": stored_fp, "live": live}, None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    notes: list[str] = []
    try:
        golden = select_suite(args.suite)
        questions = select_questions(golden, args)
    except GoldenSetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_SETUP
    if not questions:
        print("ERROR: no questions selected", file=sys.stderr)
        return EXIT_SETUP
    pending = check_ready(questions)
    if pending:
        print(
            f"ERROR: {len(pending)} question(s) have no ready fixture "
            f"(run `python -m evals.fixtures`): {', '.join(pending[:5])}",
            file=sys.stderr,
        )
        return EXIT_SETUP
    fingerprint, fatal = check_fingerprint(
        golden, args.target, notes, operator_verified=args.warehouse_verified
    )
    if fatal:
        print(f"ERROR: {fatal}", file=sys.stderr)
        return EXIT_SETUP
    if args.suite in ("holdout", "all"):
        msg = (
            "HOLDOUT SPLIT IN USE. Do not tune prompts, tools, retrieval or code on these results; "
            "use them to report, not to iterate."
        )
        print(f"WARNING: {msg}", file=sys.stderr)
        notes.append(msg)

    try:
        factory, agent_kind = make_agent_factory(args, questions)
    except AgentUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_SETUP
    judge, judge_mode, judge_model = make_judge(args, notes)
    if agent_kind in ("oracle", "refuse-all", "stub"):
        notes.append(
            f"Built-in test agent '{agent_kind}': these numbers prove the harness, not the system."
        )

    settings = get_settings()
    config = AgentRunConfig(
        provider=LLMProvider(args.provider) if args.provider else None,
        model=args.model,
        prompt_version=args.prompt_version,
        use_semantic_layer=args.semantic_layer,
        enable_retries=args.retries,
        enable_guardrails=args.guardrails,
    )

    def progress(done: int, total: int, r: EvalResult) -> None:
        if not args.quiet:
            mark = "ok  " if r.scores.correct else "FAIL"
            extra = f" [{r.failure_category.value}]" if r.failure_category else ""
            print(
                f"[{done:>3}/{total}] {mark} {r.question_id}{extra} {r.latency_ms:,.0f} ms",
                flush=True,
            )

    output = run_questions(
        questions,
        factory,
        RunSettings(
            config=config,
            concurrency=args.concurrency,
            max_cost_usd=args.max_cost_usd,
            judge=judge,
            judge_model=judge_model,
            progress=progress,
        ),
    )
    meta = ReportMeta(
        suite=args.suite,
        agent_kind=agent_kind,
        target=args.target,
        config=config,
        requested_provider=(args.provider or settings.llm_provider.value),
        requested_model=args.model
        or (settings.llm_model_default if agent_kind in ("real", "http") else None),
        concurrency=args.concurrency,
        judge_mode=judge_mode,
        judge_model=judge_model,
        suite_size=len(golden.questions),
        label=args.label,
        fixtures_source_kind=golden.fixture_meta.get("source_kind"),
        filters={"ids": args.ids, "category": args.category, "limit": args.limit},
        fingerprint=fingerprint,
        notes=notes,
    )
    report = build_report(output, questions, meta)
    a = report["aggregates"]
    print(
        f"\nsuite={args.suite} agent={agent_kind} n={a['n']} accuracy={pct(a['accuracy'])} "
        f"refusal={pct(a['refusal']['accuracy'])} cost=${a['cost']['total_usd']:.4f} "
        f"p50={a['latency_ms']['p50'] or 0:.0f}ms"
    )
    if not args.no_report:
        json_path, md_path = write_report(report, args.out_dir)
        print(f"report: {json_path}\n        {md_path}")
    if args.min_accuracy is not None and (a["accuracy"] or 0.0) < args.min_accuracy:
        print(
            f"accuracy {pct(a['accuracy'])} is below --min-accuracy {pct(args.min_accuracy)}",
            file=sys.stderr,
        )
        return EXIT_BELOW_MIN
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
