"""Versioned prompts: `agent/prompts/<version>/{system,semantic_on,semantic_off,classify}.md`.

A version is a directory, so evals can compare `v1` against `v2` with
`AgentRunConfig(prompt_version="v2")` and the trace / answer record which one ran. Templates use
`{{name}}` placeholders (no format-string braces to escape in SQL examples).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final

PROMPTS_DIR: Final = Path(__file__).parent / "prompts"
_VERSION_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$")
_REQUIRED: Final = ("system", "semantic_on", "semantic_off", "classify")


class PromptVersionError(ValueError):
    """Unknown or malformed prompt version."""


@dataclass(frozen=True)
class PromptSet:
    version: str
    system_template: str
    semantic_on: str
    semantic_off: str
    classify: str

    def system(
        self, *, use_semantic_layer: bool, row_limit: int, max_guardrail_blocks: int = 2
    ) -> str:
        section = self.semantic_on if use_semantic_layer else self.semantic_off
        return render(
            self.system_template,
            semantic_section=section,
            row_limit=str(row_limit),
            max_guardrail_blocks=str(max_guardrail_blocks),
        )


def render(template: str, **values: str) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{{" + key + "}}", value)
    return out.strip() + "\n"


def available_versions() -> list[str]:
    return sorted(
        p.name
        for p in PROMPTS_DIR.iterdir()
        if p.is_dir() and all((p / f"{n}.md").is_file() for n in _REQUIRED)
    )


@lru_cache(maxsize=16)
def load_prompts(version: str) -> PromptSet:
    if not _VERSION_RE.match(version):
        raise PromptVersionError(f"invalid prompt version {version!r}")
    directory = PROMPTS_DIR / version
    missing = [n for n in _REQUIRED if not (directory / f"{n}.md").is_file()]
    if missing:
        raise PromptVersionError(
            f"prompt version {version!r} not found or incomplete (missing {', '.join(missing)}); "
            f"available: {', '.join(available_versions())}"
        )
    text = {n: (directory / f"{n}.md").read_text(encoding="utf-8") for n in _REQUIRED}
    return PromptSet(
        version=version,
        system_template=text["system"],
        semantic_on=text["semantic_on"].strip(),
        semantic_off=text["semantic_off"].strip(),
        classify=text["classify"].strip() + "\n",
    )


__all__ = ["PROMPTS_DIR", "PromptSet", "PromptVersionError", "available_versions", "load_prompts"]
