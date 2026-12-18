"""Every runtime setting must reach the api container, or be deliberately excluded."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from trusted_analyst.config import Settings

COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"

# Deliberately NOT passed to the api container.
EXCLUDED = {
    "POSTGRES_USER",  # admin credentials stay out of the app; it connects as analyst_ro
    "POSTGRES_PASSWORD",
    "LLM_FAKE_FIXTURES_DIR",  # image default applies; fixtures are not baked in yet
}


def _compose() -> Any:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def test_api_environment_covers_settings() -> None:
    api_env = set(_compose()["services"]["api"]["environment"])
    fields = {name.upper() for name in Settings.model_fields}
    missing = fields - api_env - EXCLUDED
    assert not missing, f"Settings not wired into compose api.environment: {sorted(missing)}"
    assert not ({"POSTGRES_USER", "POSTGRES_PASSWORD"} & api_env), "admin creds must not reach api"


def test_published_ports_are_loopback_only() -> None:
    for name, svc in _compose()["services"].items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} publicly"
