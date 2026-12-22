"""Keep the default test run offline whatever the developer's `.env` says.

Settings read `.env`, so a real provider and key configured there would otherwise leak into unit
tests and send requests. Environment variables win over `.env`; they are set here before any test
module is imported. `pytest -m live` keeps the developer's configuration.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("markexpr", "") == "live":
        return
    os.environ["LLM_PROVIDER"] = "fake"
    # Not empty: the SDK clients refuse to be built with an empty key, even when nothing is sent.
    os.environ["ANTHROPIC_API_KEY"] = "offline-tests"
    os.environ["OPENAI_COMPAT_API_KEY"] = "offline-tests"
