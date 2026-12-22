"""CI guard: with REQUIRE_DB_TESTS=1 a database test may not silently skip.

Locally the tests skip when Postgres is down. In CI that would hide a broken setup, so every skip
fails there, except the one for golden numbers that only exist in the real Olist data.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator

ALLOWED_SKIP = "warehouse holds the synthetic sample"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport() -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if os.environ.get("REQUIRE_DB_TESTS") == "1" and report.skipped:
        reason: Any = report.longrepr
        if ALLOWED_SKIP not in str(reason):
            report.outcome = "failed"
            report.longrepr = f"REQUIRE_DB_TESTS=1 but the test skipped: {reason}"
    return report
