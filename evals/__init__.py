"""TrustedAnalyst evaluation harness: golden set, scorers, runner, reports.

Entry points (all `uv run python -m ...`):

* `evals.fixtures`      generate expected results from the warehouse
* `evals.run`           run a suite (smoke | full | holdout | all) against an agent
* `evals.regression`    compare a smoke report with `evals/baseline.json`
* `evals.readme_table`  rewrite the results block in README.md from a report
* `evals.charts`        draw the four experiment charts from several reports
"""

from __future__ import annotations

from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALS_DIR.parent
GOLDEN_DIR = EVALS_DIR / "golden"
HOLDOUT_DIR = GOLDEN_DIR / "holdout"
SMOKE_FILE = GOLDEN_DIR / "smoke.yml"
JUDGE_DIR = EVALS_DIR / "judge"
BASELINE_FILE = EVALS_DIR / "baseline.json"
REPORTS_DIR = REPO_ROOT / "reports"
