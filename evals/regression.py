"""CI regression check: smoke results must not get worse than the recorded baseline.

    uv run python -m evals.regression --report reports/eval_<ts>.json
    uv run python -m evals.regression --report reports/eval_<ts>.json --update-baseline

`evals/baseline.json` is either a documented placeholder (`status: "placeholder"`, accuracy null):
the check then passes with a notice, because there is no real number to protect yet; or a recorded
baseline written by `--update-baseline`, which stores the headline accuracy AND the per-question
pass/fail of the real agent's smoke run.

Checks against a recorded baseline (all must hold):

0. Same system under test: the report must be publishable (`evals.report.publish_blockers` empty:
   complete suite, anthropic answers, no test agent, real or no judge, verified warehouse) and
   must match the baseline in agent kind, effective provider and model, the semantic-layer /
   retries / guardrails switches and the judge mode. A different model or switch is a different
   experiment, not a regression. (There is deliberately no flag for partial CI subsets.)
1. Same golden set: `golden.sha256` and the number of questions must equal the baseline's.
   Otherwise the numbers are not comparable and the check FAILS (exit 2): re-record the baseline
   in the same PR that changes the golden set.
2. Headline accuracy (ambiguous category excluded) may not drop more than `--max-drop-points`
   (default 5.0) below the baseline.
3. Per-question flips: the net loss (questions that passed in the baseline and fail now, minus
   questions that failed and pass now), as points of the headline questions, may not exceed
   `--max-drop-points` either. The flips are listed in the output, so a PR that swaps one failure
   for another is visible even when the total is unchanged.

Noise: a real LLM run is not deterministic. With the 20-question smoke set one question is 5
points, so the default tolerates exactly one net lost question; two or more fail. Re-run once
before concluding a PR caused a regression; do not raise the threshold to hide noise.

`--update-baseline` refuses (exit 2, unless `--force`, which is for tests) any report that
`evals.report.publish_blockers` flags: test agents, answers not from anthropic (taken from the
answers, not the local environment), partial runs or skipped questions, fake judge, fingerprint
mismatch.

Exit codes: 0 ok / placeholder, 1 regression, 2 usage, data or comparability error.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals import BASELINE_FILE, REPO_ROOT
from evals.report import correct_by_id, load_report, pct, publish_blockers

BASELINE_SCHEMA_VERSION = 2
DEFAULT_MAX_DROP_POINTS = 5.0
EXIT_OK, EXIT_REGRESSION, EXIT_ERROR = 0, 1, 2


def load_baseline(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported baseline schema {data.get('schema_version')!r}")
    return dict(data)


def _headline_ids(report: dict[str, Any]) -> set[str]:
    return {qid for qid, q in report["questions"].items() if q["category"] != "ambiguous"}


_SWITCHES = ("use_semantic_layer", "enable_retries", "enable_guardrails")


def _context_mismatches(report: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Differences in who/what produced the report vs the baseline (empty: comparable)."""
    out: list[str] = []
    eff = report["effective"]
    pairs = [
        ("agent kind", report["agent_kind"], baseline.get("agent_kind")),
        ("provider", eff["provider"], baseline.get("provider")),
        ("model", eff["model"], baseline.get("model")),
        ("judge mode", report["judge"]["mode"], baseline.get("judge_mode")),
    ]
    base_cfg = baseline.get("config") or {}
    pairs += [(sw, report["config"][sw], base_cfg.get(sw)) for sw in _SWITCHES]
    out += [
        f"{name}: report {got!r} vs baseline {want!r}" for name, got, want in pairs if got != want
    ]
    return out


def compare(
    report: dict[str, Any], baseline: dict[str, Any], max_drop_points: float
) -> tuple[int, str]:
    """(exit code, human message)."""
    if report["suite"] != "smoke":
        return (
            EXIT_ERROR,
            f"report suite is '{report['suite']}', the regression check needs 'smoke'",
        )
    acc = report["aggregates"]["accuracy"]
    if acc is None:
        return EXIT_ERROR, "report has no accuracy (no questions?)"
    if baseline.get("status") == "placeholder" or baseline.get("accuracy") is None:
        return EXIT_OK, (
            f"NOTICE: baseline is a placeholder, nothing to compare. Smoke accuracy is {pct(acc)}. "
            "Record one with --update-baseline once the real agent produces a smoke report."
        )
    blockers = publish_blockers(report)
    if blockers:
        return EXIT_ERROR, (
            "NOT COMPARABLE: the report cannot be used for a regression check: "
            + "; ".join(blockers)
        )
    mismatches = _context_mismatches(report, baseline)
    if mismatches:
        return EXIT_ERROR, (
            "NOT COMPARABLE: the report was produced differently from the baseline ("
            + "; ".join(mismatches)
            + "). Re-record the baseline if the change is intended."
        )
    n = report["aggregates"]["n"]
    if baseline.get("golden_sha256") != report["golden"]["sha256"] or baseline.get("n") != n:
        return EXIT_ERROR, (
            "NOT COMPARABLE: the golden set differs from the one the baseline was recorded on "
            f"(golden sha {str(baseline.get('golden_sha256'))[:12]} vs "
            f"{report['golden']['sha256'][:12]}, n {baseline.get('n')} vs {n}). "
            "Re-record the baseline with --update-baseline in the PR that changes the golden set."
        )
    base = float(baseline["accuracy"])
    drop = (base - acc) * 100
    now = correct_by_id(report)
    then: dict[str, bool] = dict(baseline.get("per_question") or {})
    if set(then) != set(now):
        return EXIT_ERROR, (
            "NOT COMPARABLE: the question ids of the report and of the baseline differ "
            f"(only in baseline: {sorted(set(then) - set(now))[:5]}, "
            f"only in report: {sorted(set(now) - set(then))[:5]})"
        )
    headline = _headline_ids(report)
    lost = sorted(q for q in headline if then[q] and not now[q])
    gained = sorted(q for q in headline if not then[q] and now[q])
    net_loss_points = (len(lost) - len(gained)) / max(len(headline), 1) * 100
    msg = (
        f"smoke accuracy {pct(acc)} vs baseline {pct(base)} "
        f"({-drop:+.1f} points, allowed drop {max_drop_points:.1f}); "
        f"flips: {len(lost)} newly failing {lost or ''}, {len(gained)} newly passing "
        f"{gained or ''}, net loss {net_loss_points:.1f} points."
    )
    if drop > max_drop_points + 1e-9 or net_loss_points > max_drop_points + 1e-9:
        return EXIT_REGRESSION, "REGRESSION: " + msg
    return EXIT_OK, "OK: " + msg


def write_baseline(report: dict[str, Any], report_path: Path, path: Path) -> dict[str, Any]:
    try:
        shown = str(report_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        shown = report_path.name
    data = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "status": "recorded",
        "suite": "smoke",
        "metric": "accuracy (headline, ambiguous category excluded)",
        "accuracy": report["aggregates"]["accuracy"],
        "n": report["aggregates"]["n"],
        "golden_sha256": report["golden"]["sha256"],
        "agent_kind": report["agent_kind"],
        "provider": report["effective"]["provider"],
        "model": report["effective"]["model"],
        "judge_mode": report["judge"]["mode"],
        "config": {sw: report["config"][sw] for sw in _SWITCHES},
        "fingerprint": report["fingerprint"].get("stored"),
        "recorded_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "report": shown,
        "per_question": dict(sorted(correct_by_id(report).items())),
        "note": (
            "Smoke result of the real agent. CI fails when a PR drops more than 5 points below "
            "it, in headline accuracy or in net per-question flips."
        ),
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--report", type=Path, required=True, help="eval JSON report of a smoke run")
    ap.add_argument("--baseline", type=Path, default=BASELINE_FILE)
    ap.add_argument("--max-drop-points", type=float, default=DEFAULT_MAX_DROP_POINTS)
    ap.add_argument(
        "--update-baseline", action="store_true", help="record this report as the baseline"
    )
    ap.add_argument(
        "--force", action="store_true", help="TESTS ONLY: record despite publish blockers"
    )
    args = ap.parse_args(argv)
    try:
        report = load_report(args.report)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read report: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.update_baseline:
        if report["suite"] != "smoke":
            print("ERROR: baselines are recorded from the smoke suite only", file=sys.stderr)
            return EXIT_ERROR
        blockers = publish_blockers(report)
        if blockers and not args.force:
            print(
                "ERROR: refusing to record this report as the baseline: "
                + "; ".join(blockers)
                + ". Use a complete real-agent smoke run on anthropic (--force is for tests).",
                file=sys.stderr,
            )
            return EXIT_ERROR
        data = write_baseline(report, args.report, args.baseline)
        print(
            f"baseline written to {args.baseline}: accuracy {pct(data['accuracy'])} (n={data['n']})"
        )
        return EXIT_OK

    try:
        baseline = load_baseline(args.baseline)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read baseline: {exc}", file=sys.stderr)
        return EXIT_ERROR
    code, message = compare(report, baseline, args.max_drop_points)
    print(message, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
