"""Question classification (in-scope / out-of-scope / unsafe) on the fast model."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from trusted_analyst.contracts import LLMUsage, ModelRole, QuestionClass

if TYPE_CHECKING:
    from trusted_analyst.agent.llm import ToolLLMClient
    from trusted_analyst.contracts import Tracer

_JSON_OBJECT: Final = re.compile(r"\{.*\}", re.DOTALL)
_LABELS: Final = {c.value: c for c in QuestionClass}
# `<question>` is the only wrapper tag the agent uses (tool output goes back as JSON). Any
# spelling of it inside user text (case, whitespace, attributes) is neutralised.
_WRAPPER_TAG: Final = re.compile(r"<\s*(/?)\s*question\b[^>]*>", re.IGNORECASE)


@dataclass(frozen=True)
class Classification:
    label: QuestionClass
    reason: str
    usage: LLMUsage
    parsed: bool  # False when the model output could not be parsed (treated as in_scope)


def wrap_question(question: str) -> str:
    # The question is user data. Neutralise tag look-alikes so it cannot close the wrapper.
    safe = _WRAPPER_TAG.sub(lambda m: "(" + m.group(1) + "question)", question)
    return f"<question>\n{safe}\n</question>"


def parse_classification(text: str) -> tuple[QuestionClass, str] | None:
    match = _JSON_OBJECT.search(text)
    candidates = [match.group(0)] if match else []
    for raw in candidates:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            label = str(data.get("label", "")).strip().lower()
            if label in _LABELS:
                return _LABELS[label], str(data.get("reason", "")).strip()[:300]
    low = text.lower()
    hits = [c for c in ("unsafe", "out_of_scope", "in_scope") if c in low]
    if len(hits) == 1:
        return _LABELS[hits[0]], "label parsed from free text"
    return None


def classify_question(
    client: ToolLLMClient,
    question: str,
    *,
    system: str,
    tracer: Tracer | None = None,
    model: str | None = None,
) -> Classification:
    """Unparseable output falls through as in_scope: the agent loop can still refuse/decline."""
    response = client.chat(
        role=ModelRole.FAST,
        system=system,
        messages=[{"role": "user", "content": wrap_question(question)}],
        max_tokens=1024,
        model=model,
        tracer=tracer,
        name="llm.classify",
    )
    if response.stop_reason == "refusal":
        return Classification(
            QuestionClass.UNSAFE, "the model declined to process the request", response.usage, True
        )
    parsed = parse_classification(response.text)
    if parsed is None:
        return Classification(
            QuestionClass.IN_SCOPE,
            "classifier output unparseable; continuing",
            response.usage,
            False,
        )
    return Classification(parsed[0], parsed[1], response.usage, True)


__all__ = ["Classification", "classify_question", "parse_classification", "wrap_question"]
