"""Vega-Lite v5 chart specs (no inline data: the UI binds the answer rows as `data.values`)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Final

VEGA_LITE_SCHEMA: Final = "https://vega.github.io/schema/vega-lite/v5.json"
_TIME_NAMES: Final = frozenset({"day", "week", "month", "quarter", "year", "date", "order_date"})
_MAX_BAR_CATEGORIES: Final = 50


def _is_number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _kind(name: str, values: list[Any]) -> str:
    present = [v for v in values if v is not None]
    if not present:
        return "empty"
    if all(isinstance(v, date | datetime) for v in present):
        return "temporal"
    if name.lower() == "year" and all(_is_number(v) for v in present):
        return "ordinal"
    if all(_is_number(v) for v in present):
        return "quantitative"
    return "nominal"


def chart_spec(
    columns: tuple[str, ...], rows: tuple[dict[str, Any], ...], *, hint: str | None = None
) -> dict[str, Any] | None:
    """A line chart for one time column + measures, a bar chart for one category + a measure.

    `hint` is the model's suggestion ("line", "bar", "none"); it can veto a chart but cannot
    force an impossible one. Returns None for single values and shapes with no obvious chart.
    """
    if hint == "none" or len(rows) < 2 or len(columns) < 2:
        return None
    kinds = {c: _kind(c, [r.get(c) for r in rows]) for c in columns}
    measures = [c for c in columns if kinds[c] == "quantitative" and c.lower() not in _TIME_NAMES]
    keys = [c for c in columns if c not in measures]
    if not measures or len(keys) == 0:
        return None
    x = keys[0]
    y = measures[0]
    color = keys[1] if len(keys) > 1 and kinds[keys[1]] == "nominal" else None
    temporal = kinds[x] in ("temporal", "ordinal") or x.lower() in _TIME_NAMES
    mark = "line" if temporal and hint != "bar" else "bar"
    if mark == "bar" and len(rows) > _MAX_BAR_CATEGORIES:
        return None
    x_type = kinds[x] if kinds[x] != "quantitative" else "ordinal"
    encoding: dict[str, Any] = {
        "x": {"field": x, "type": x_type, "title": x},
        "y": {"field": y, "type": "quantitative", "title": y},
        "tooltip": [
            {"field": c, "type": kinds[c] if kinds[c] != "empty" else "nominal"} for c in columns
        ],
    }
    if mark == "bar" and x_type == "nominal":
        encoding["x"]["sort"] = "-y"
    if color:
        encoding["color"] = {"field": color, "type": "nominal"}
    return {
        "$schema": VEGA_LITE_SCHEMA,
        "mark": {"type": mark, "point": True} if mark == "line" else {"type": "bar"},
        "encoding": encoding,
    }


__all__ = ["VEGA_LITE_SCHEMA", "chart_spec"]
