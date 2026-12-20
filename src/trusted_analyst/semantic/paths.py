"""Locate the project files the semantic layer and schema search read at runtime."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_MARKER = Path("dbt") / "dbt_project.yml"


@lru_cache(maxsize=1)
def find_project_root() -> Path | None:
    """The directory holding `dbt/dbt_project.yml`: the cwd or a parent, else the source tree."""
    candidates = [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]
    for candidate in candidates:
        if (candidate / _MARKER).is_file():
            return candidate
    return None


def dbt_dir() -> Path | None:
    root = find_project_root()
    return root / "dbt" if root else None


def default_semantic_yaml_dir() -> Path | None:
    d = dbt_dir()
    return d / "models" / "semantic" if d else None


def default_marts_yaml() -> Path | None:
    d = dbt_dir()
    return d / "models" / "marts" / "_marts.yml" if d else None


def default_manifest_path() -> Path | None:
    """`dbt/target/semantic_manifest.json`, written by `dbt parse` (`make semantic`)."""
    d = dbt_dir()
    return d / "target" / "semantic_manifest.json" if d else None
