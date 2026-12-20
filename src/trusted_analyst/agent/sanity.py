"""Deterministic sanity checks on a query result (brief §6.5).

They never change the result; warnings go back to the model (tool result) and lower the final
confidence. Checks: empty set, columns that are mostly null, absurd magnitudes, negative values
where they make no sense, rate-like columns outside 0..1, dates outside the data range, and a
requested period that lies outside the data.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from trusted_analyst.contracts import QueryResult

DATA_START: Final = date(2016, 9, 4)
DATA_END: Final = date(2018, 10, 17)
# Truncated dates (year/quarter starts) may precede DATA_START; only flag clearly outside values.
_DATE_FLOOR: Final = date(2016, 1, 1)
_DATE_CEIL: Final = date(2018, 12, 31)
ABSURD_MAGNITUDE: Final = 1e9  # total GMV over the whole dataset is ~1.35e7 BRL
_RATE_HINTS: Final = ("rate", "ratio", "share", "pct", "percent", "fraction")
_SIGNED_HINTS: Final = ("diff", "delta", "change", "growth", "variance", "days", "lag", "gap")


def _is_number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _as_date(v: object) -> date | None:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return None


def sanity_warnings(
    result: QueryResult,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[str]:
    out: list[str] = []
    if (start_date and start_date > DATA_END) or (end_date and end_date < DATA_START):
        out.append(
            f"requested period lies outside the data ({DATA_START} to {DATA_END}): "
            "the question may be unanswerable"
        )
    if result.row_count == 0:
        out.append("empty result: check filters, spelling of values and the date range")
        return out
    if result.truncated:
        out.append(f"result truncated at {result.row_count} rows; aggregate or filter further")
    for idx, col in enumerate(result.columns):
        values = [r[idx] for r in result.rows]
        name = col.lower()
        nulls = sum(v is None for v in values)
        if len(values) >= 2 and nulls / len(values) > 0.5:
            out.append(f"column {col}: {nulls} of {len(values)} values are null")
        elif len(values) == 1 and nulls == 1:
            out.append(f"column {col} is null")
        numbers = [float(v) for v in values if _is_number(v)]
        if numbers:
            if any(math.isnan(x) or math.isinf(x) for x in numbers):
                out.append(f"column {col} contains NaN or infinite values")
            finite = [x for x in numbers if math.isfinite(x)]
            if finite and max(abs(x) for x in finite) > ABSURD_MAGNITUDE:
                out.append(f"column {col}: implausibly large value {max(finite, key=abs):,.0f}")
            if finite and min(finite) < 0 and not any(h in name for h in _SIGNED_HINTS):
                out.append(f"column {col} has negative values")
            if any(h in name for h in _RATE_HINTS) and finite:
                hi = max(finite)
                if 1 < hi <= 100:
                    out.append(f"column {col} looks like a percentage (max {hi:g}); rates are 0..1")
                elif hi > 100:
                    out.append(f"column {col}: rate above 100 ({hi:g}) is implausible")
        dates = [d for d in (_as_date(v) for v in values) if d is not None]
        outside = [d for d in dates if d < _DATE_FLOOR or d > _DATE_CEIL]
        if outside:
            out.append(
                f"column {col} has dates outside the data range ({DATA_START} to {DATA_END}): "
                f"{min(outside)} .. {max(outside)}"
            )
    return out


__all__ = ["DATA_END", "DATA_START", "sanity_warnings"]
