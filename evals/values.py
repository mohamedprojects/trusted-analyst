"""Value normalisation shared by fixtures (JSON) and scorers (comparison)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from decimal import Decimal
from typing import Any

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_MONTH = re.compile(r"^\d{4}-\d{2}$")
_ISO_DATETIME = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$"
)
_NUMERIC = re.compile(r"^[+-]?\d+(\.\d+)?$")
_MAX_NUMERIC_STR_DIGITS = 18  # longer digit strings are ids, not numbers


def to_jsonable(value: Any) -> Any:
    """Convert a database value to a stable JSON value (used for fixtures)."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, Decimal):
        if value == value.to_integral_value() and value.as_tuple().exponent == 0:
            return int(value)
        return float(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, datetime):
        return value.replace(microsecond=0).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, time):
        return value.isoformat()
    return str(value)


@dataclass(frozen=True)
class Norm:
    """A normalised cell. `kind` is one of none, bool, num, date, datetime, str."""

    kind: str
    value: Any

    def sort_key(self) -> tuple[str, str]:
        return (self.kind, "" if self.value is None else str(self.value))


NONE = Norm("none", None)


def _norm_datetime(dt: datetime) -> Norm:
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    dt = dt.replace(microsecond=0)
    if dt.time() == time(0, 0):
        return Norm("date", dt.date())
    return Norm("datetime", dt)


def normalise(value: Any) -> Norm:
    """Normalise one cell for comparison.

    Numbers (int, float, Decimal, short numeric strings) become floats; ISO dates and datetimes
    (including strings like "2017-11", read as the first of the month) become dates, and a
    datetime at midnight equals the date. Strings are stripped, case-folded and
    whitespace-collapsed. NaN is null.
    """
    if value is None:
        return NONE
    if isinstance(value, bool):
        return Norm("bool", value)
    if isinstance(value, int | Decimal):
        return Norm("num", float(value))
    if isinstance(value, float):
        return NONE if math.isnan(value) else Norm("num", value)
    if isinstance(value, datetime):
        return _norm_datetime(value)
    if isinstance(value, date):
        return Norm("date", value)
    if isinstance(value, str):
        s = " ".join(value.split())
        if not s:
            return Norm("str", "")
        try:
            if _ISO_DATE.match(s):
                return Norm("date", date.fromisoformat(s))
            if _ISO_MONTH.match(s):
                return Norm("date", date(int(s[:4]), int(s[5:7]), 1))
            if _ISO_DATETIME.match(s):
                return _norm_datetime(datetime.fromisoformat(s.replace("Z", "+00:00")))
        except ValueError:
            pass
        if _NUMERIC.match(s) and len(s.lstrip("+-").replace(".", "")) <= _MAX_NUMERIC_STR_DIGITS:
            return Norm("num", float(s))
        low = s.casefold()
        if low == "true":
            return Norm("bool", True)
        if low == "false":
            return Norm("bool", False)
        return Norm("str", low)
    return Norm("str", " ".join(str(value).split()).casefold())


def numbers_close(a: float, b: float, rel_tol: float, abs_tol: float = 1e-9) -> bool:
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


def norms_equal(a: Norm, b: Norm, rel_tol: float) -> bool:
    if a.kind != b.kind:
        return False
    if a.kind == "num":
        return numbers_close(float(a.value), float(b.value), rel_tol)
    return bool(a.value == b.value)
