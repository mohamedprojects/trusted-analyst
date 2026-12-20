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
_QUARTER_A = re.compile(r"^(\d{4})[- ]?Q([1-4])$", re.IGNORECASE)
_QUARTER_B = re.compile(r"^Q([1-4])[- ]?(\d{4})$", re.IGNORECASE)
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
    """A normalised cell.

    `kind` is one of none, num, date, datetime, str. Booleans are numbers (true = 1, false = 0,
    `from_bool` remembers the origin). `is_int` marks whole-number values that came from an
    integer type (counts, years, hours, keys); the scorer compares those EXACTLY when they are
    on the expected side.
    """

    kind: str
    value: Any
    is_int: bool = False
    from_bool: bool = False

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

    Numbers (int, float, Decimal, short numeric strings) become floats; booleans and the strings
    "true"/"false" become 1.0/0.0; ISO dates and datetimes (including strings like "2017-11",
    read as the first of the month, and quarter labels like "2017-Q1" or "Q1 2017", read as the
    first day of the quarter) become dates, and a datetime at midnight equals the date. Strings
    are stripped, case-folded and whitespace-collapsed. NaN is null. Years given as dates
    ("2017-01-01") are NOT equal to the integer 2017: questions ask for "a 4-digit year".
    """
    if value is None:
        return NONE
    if isinstance(value, bool):
        return Norm("num", float(value), is_int=True, from_bool=True)
    if isinstance(value, int):
        return Norm("num", float(value), is_int=True)
    if isinstance(value, Decimal):
        return Norm("num", float(value), is_int=value.as_tuple().exponent == 0)
    if isinstance(value, float):
        return NONE if math.isnan(value) else Norm("num", value)
    if isinstance(value, datetime):
        return _norm_datetime(value)
    if isinstance(value, date):
        return Norm("date", value)
    if isinstance(value, str):
        return _normalise_str(value)
    return Norm("str", " ".join(str(value).split()).casefold())


def _normalise_str(value: str) -> Norm:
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
    qa = _QUARTER_A.match(s)
    if qa:
        return Norm("date", date(int(qa.group(1)), 3 * (int(qa.group(2)) - 1) + 1, 1))
    qb = _QUARTER_B.match(s)
    if qb:
        return Norm("date", date(int(qb.group(2)), 3 * (int(qb.group(1)) - 1) + 1, 1))
    if _NUMERIC.match(s) and len(s.lstrip("+-").replace(".", "")) <= _MAX_NUMERIC_STR_DIGITS:
        return Norm("num", float(s), is_int="." not in s)
    low = s.casefold()
    if low in ("true", "false"):
        return Norm("num", 1.0 if low == "true" else 0.0, is_int=True, from_bool=True)
    return Norm("str", low)


def numbers_close(a: float, b: float, rel_tol: float, abs_tol: float = 1e-9) -> bool:
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


def norms_equal(expected: Norm, actual: Norm, rel_tol: float) -> bool:
    """Cell equality. Whole-number (integer-typed) EXPECTED values must match exactly; other
    numbers match within the relative tolerance."""
    if expected.kind != actual.kind:
        return False
    if expected.kind == "num":
        if expected.is_int:
            return bool(expected.value == actual.value)
        return numbers_close(float(expected.value), float(actual.value), rel_tol)
    return bool(expected.value == actual.value)
