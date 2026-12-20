"""CI regression check: smoke accuracy must not drop more than 5 points below the baseline.

    uv run python -m evals.regression --report reports/eval_<ts>.json
    uv run python -m evals.regression --report reports/eval_<ts>.json --update-baseline

`evals/baseline.json` is either a documented placeholder (`status: "placeholder"`, accuracy null):
the check then passes with a notice, because there is no real number to protect yet; or a recorded
baseline written by `--update-baseline` from a smoke report of the REAL agent. Test agents
(oracle, refuse-all, stub) are refused as baselines: 100% from the oracle says nothing about the
system. A changed golden set (different `golden.sha256`) is reported as a warning.

Exit codes: 0 ok / placeholder, 1 regression, 2 usage or data error.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals import BASELINE_FILE, REPO_ROOT
from evals.report import NON_PUBLISHABLE_AGENT_KINDS, load_report, pct

BASELINE_SCHEMA_VERSION = 1
DEFAULT_MAX_DROP_POINTS = 5.0
EXIT_OK, EXIT_REGRESSION, EXIT_ERROR = 0, 1, 2


def load_baseline(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported baseline schema {data.get('schema_version')!r}")
    return dict(data)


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
    base = float(baseline["accuracy"])
    drop = (base - acc) * 100
    warn = ""
    if baseline.get("golden_sha256") and baseline["golden_sha256"] != report["golden"]["sha256"]:
        warn = " WARNING: the golden set changed since the baseline was recorded; re-record it."
    msg = (
        f"smoke accuracy {pct(acc)} vs baseline {pct(base)} "
        f"({-drop:+.1f} points, allowed drop {max_drop_points:.1f}).{warn}"
    )
    if drop > max_drop_points + 1e-9:  # tolerate float noise at the boundary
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
        "metric": "accuracy",
        "accuracy": report["aggregates"]["accuracy"],
        "n": report["aggregates"]["n"],
        "golden_sha256": report["golden"]["sha256"],
        "agent_kind": report["agent_kind"],
        "provider": report["effective"]["provider"],
        "model": report["effective"]["model"],
        "recorded_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "report": shown,
        "note": (
            "Smoke accuracy of the real agent. "
            "CI fails when a PR drops more than 5 points below it."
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
        "--force", action="store_true", help="allow recording a non-real agent / non-anthropic run"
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
        if not args.force and (
            report["agent_kind"] in NON_PUBLISHABLE_AGENT_KINDS
            or report["effective"]["provider"] != "anthropic"
        ):
            print(
                f"ERROR: refusing to record a baseline from agent '{report['agent_kind']}' on "
                f"provider '{report['effective']['provider']}'. "
                "Use a real-agent run on anthropic (or --force).",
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
