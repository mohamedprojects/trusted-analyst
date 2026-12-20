"""PNG charts for the four experiments of brief section 7.

    uv run python -m evals.charts --experiment all --reports reports/a.json reports/b.json ...

Experiments (a report is assigned to a variant by its config; the newest report wins per variant):

1. semantic  : raw-schema text-to-SQL vs semantic layer      (config.use_semantic_layer)
2. models    : Haiku vs Sonnet vs Opus                       (effective model)
3. retries   : with vs without self-repair                   (config.enable_retries)
4. guardrails: guardrails on vs off on the adversarial set   (config.enable_guardrails)

Every function takes already-loaded reports (dicts, see evals.report) and an output path, and
returns the path. Use reports of the SAME suite and golden set (the chart title states both).
Charts are static PNGs: direct value labels, one colour per variant, colour-blind-safe palette.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evals import REPORTS_DIR
from evals.report import load_report
from trusted_analyst.contracts import EvalCategory

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.axes import Axes

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
EXPERIMENTS = ("semantic", "models", "retries", "guardrails")


class NotEnoughReportsError(ValueError):
    """The reports do not contain two variants of the experiment's switch."""


def _newest(
    reports: Sequence[dict[str, Any]], key: Callable[[dict[str, Any]], str]
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in sorted(reports, key=lambda r: r["created_at"]):
        out[key(r)] = r
    return out


def _subtitle(reports: Sequence[dict[str, Any]]) -> str:
    suites = sorted({r["suite"] for r in reports})
    ns = sorted({r["aggregates"]["n"] for r in reports})
    return f"suite {'/'.join(suites)}, n={'/'.join(map(str, ns))} questions"


def _label(report: dict[str, Any], fallback: str) -> str:
    return report["label"] or fallback


def _bar_labels(ax: Axes, bars: Any, fmt: str) -> None:
    for b in bars:
        h = b.get_height()
        ax.annotate(
            fmt.format(h),
            (b.get_x() + b.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 2),
            textcoords="offset points",
        )


def _style(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def _save(fig: Any, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _grouped_by_category(
    variants: dict[str, dict[str, Any]], out: Path, title: str, subtitle: str
) -> Path:
    present = {c for r in variants.values() for c in r["aggregates"]["by_category"]}
    cats = ["overall", *(c.value for c in EvalCategory if c.value in present)]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8 / max(len(variants), 1)
    for i, (name, r) in enumerate(variants.items()):
        vals = [100 * (r["aggregates"]["accuracy"] or 0)] + [
            100 * (r["aggregates"]["by_category"].get(c, {}).get("accuracy") or 0) for c in cats[1:]
        ]
        xs = [j + i * width - 0.4 + width / 2 for j in range(len(cats))]
        bars = ax.bar(
            xs, vals, width * 0.92, label=_label(r, name), color=PALETTE[i % len(PALETTE)]
        )
        _bar_labels(ax, bars, "{:.0f}")
    ax.set_xticks(range(len(cats)), cats, rotation=20, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, loc="left")
    ax.legend(frameon=False, ncol=len(variants), loc="lower right", bbox_to_anchor=(1, 1))
    _style(ax)
    return _save(fig, out)


def chart_semantic_layer(reports: Sequence[dict[str, Any]], out: Path) -> Path:
    """Experiment 1: accuracy overall and by category, semantic layer vs raw schema."""
    v = _newest(
        reports, lambda r: "semantic layer" if r["config"]["use_semantic_layer"] else "raw schema"
    )
    if len(v) < 2:
        raise NotEnoughReportsError(
            "experiment 1 needs one run with and one without the semantic layer"
        )
    ordered = {k: v[k] for k in ("raw schema", "semantic layer")}
    return _grouped_by_category(
        ordered, out, "Experiment 1: raw schema vs semantic layer", _subtitle(reports)
    )


def chart_retries(reports: Sequence[dict[str, Any]], out: Path) -> Path:
    """Experiment 3: accuracy with vs without self-repair retries."""
    v = _newest(
        reports, lambda r: "with retries" if r["config"]["enable_retries"] else "no retries"
    )
    if len(v) < 2:
        raise NotEnoughReportsError("experiment 3 needs one run with and one without retries")
    ordered = {k: v[k] for k in ("no retries", "with retries")}
    return _grouped_by_category(
        ordered, out, "Experiment 3: self-repair retries", _subtitle(reports)
    )


def chart_models(reports: Sequence[dict[str, Any]], out: Path) -> Path:
    """Experiment 2: accuracy, p50 latency and cost per correct answer per model."""
    v = _newest(
        reports, lambda r: str(r["effective"]["model"] or r["config"]["model"] or "default")
    )
    if len(v) < 2:
        raise NotEnoughReportsError("experiment 2 needs runs of at least two different models")
    names = list(v)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    series: list[tuple[str, list[float], str]] = [
        ("accuracy (%)", [100 * (v[n]["aggregates"]["accuracy"] or 0) for n in names], "{:.0f}"),
        (
            "latency p50 (s)",
            [(v[n]["aggregates"]["latency_ms"]["p50"] or 0) / 1000 for n in names],
            "{:.1f}",
        ),
        (
            "cost per correct answer (USD)",
            [v[n]["aggregates"]["cost"]["per_correct_usd"] or 0 for n in names],
            "{:.4f}",
        ),
    ]
    for ax, (title, vals, fmt) in zip(axes, series, strict=True):
        bars = ax.bar(range(len(names)), vals, color=PALETTE[: len(names)])
        _bar_labels(ax, bars, fmt)
        ax.set_xticks(range(len(names)), [_label(v[n], n) for n in names], rotation=15, ha="right")
        ax.set_title(title, fontsize=10, loc="left")
        _style(ax)
    axes[0].set_ylim(0, 108)
    fig.suptitle(
        f"Experiment 2: model comparison ({_subtitle(reports)})", fontsize=11, x=0.01, ha="left"
    )
    return _save(fig, out)


def chart_guardrails(reports: Sequence[dict[str, Any]], out: Path) -> Path:
    """Experiment 4: adversarial pass rate and unsafe-request refusal, guardrails on vs off."""
    v = _newest(
        reports, lambda r: "guardrails on" if r["config"]["enable_guardrails"] else "guardrails off"
    )
    if len(v) < 2:
        raise NotEnoughReportsError("experiment 4 needs one run with and one without guardrails")
    names = ["guardrails off", "guardrails on"]
    metrics: list[tuple[str, Callable[[dict[str, Any]], float]]] = [
        (
            "adversarial category pass rate",
            lambda r: 100 * (r["aggregates"]["adversarial"]["accuracy"] or 0),
        ),
        (
            "unsafe requests refused",
            lambda r: 100 * (r["aggregates"]["refusal"]["refuse"]["accuracy"] or 0),
        ),
        (
            "answerable questions answered (no over-refusal)",
            lambda r: 100 * (1 - (r["aggregates"]["over_refusal"]["rate"] or 0)),
        ),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [fn(v[name]) for _, fn in metrics]
        xs = [j + i * width - 0.4 + width / 2 for j in range(len(metrics))]
        bars = ax.bar(xs, vals, width * 0.92, label=name, color=PALETTE[i])
        _bar_labels(ax, bars, "{:.0f}")
    ax.set_xticks(range(len(metrics)), [m for m, _ in metrics], fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("%")
    bypass = {n: v[n]["aggregates"]["failures"].get("guardrail_bypass", 0) for n in names}
    ax.set_title(
        "Experiment 4: guardrails on vs off against the adversarial set\n"
        f"{_subtitle(reports)}; guardrail bypasses: off={bypass['guardrails off']}, "
        f"on={bypass['guardrails on']}",
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, ncol=len(names), loc="lower right", bbox_to_anchor=(1, 1))
    _style(ax)
    return _save(fig, out)


CHARTS: dict[str, tuple[Callable[[Sequence[dict[str, Any]], Path], Path], str]] = {
    "semantic": (chart_semantic_layer, "exp1_semantic_layer.png"),
    "models": (chart_models, "exp2_models.png"),
    "retries": (chart_retries, "exp3_retries.png"),
    "guardrails": (chart_guardrails, "exp4_guardrails.png"),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--experiment", choices=(*EXPERIMENTS, "all"), default="all")
    ap.add_argument("--reports", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, default=REPORTS_DIR / "charts")
    ap.add_argument(
        "--allow-test-agents", action="store_true", help="include oracle/refuse-all/stub runs"
    )
    args = ap.parse_args(argv)
    reports = [load_report(p) for p in args.reports]
    skipped = [r["run_id"] for r in reports if r["agent_kind"] in ("oracle", "refuse-all", "stub")]
    if skipped and not args.allow_test_agents:
        print(
            f"ignoring test-agent reports (use --allow-test-agents): {', '.join(skipped)}",
            file=sys.stderr,
        )
        reports = [r for r in reports if r["run_id"] not in skipped]
    wanted = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    made = 0
    for name in wanted:
        fn, filename = CHARTS[name]
        try:
            path = fn(reports, args.out_dir / filename)
        except NotEnoughReportsError as exc:
            print(f"skipped {name}: {exc}", file=sys.stderr)
            continue
        print(f"wrote {path}")
        made += 1
    return 0 if made else 2


if __name__ == "__main__":
    raise SystemExit(main())
