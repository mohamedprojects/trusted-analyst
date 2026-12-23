"""Question classification (in-scope / out-of-scope / unsafe) on the fast model."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from trusted_analyst.contracts import LLMUsage, ModelRole, QuestionClass

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trusted_analyst.agent.llm import ToolLLMClient
    from trusted_analyst.contracts import ConversationTurn, Tracer

_JSON_OBJECT: Final = re.compile(r"\{.*\}", re.DOTALL)
_LABELS: Final = {c.value: c for c in QuestionClass}
# `<question>` and `<conversation>` are the only wrapper tags the agent uses (tool output goes back
# as JSON). Any spelling of them inside user text (case, whitespace, attributes) is neutralised.
_WRAPPER_TAG: Final = re.compile(r"<\s*(/?)\s*(question|conversation)\b[^>]*>", re.IGNORECASE)


@dataclass(frozen=True)
class Classification:
    label: QuestionClass
    reason: str
    usage: LLMUsage
    incomplete: bool = False  # a follow-up fragment with nothing to refer to
    parsed: bool = True  # False when the model output could not be parsed (treated as in_scope)


def _neutralise(text: str) -> str:
    """User data must not open or close a wrapper: defuse tag look-alikes."""
    return _WRAPPER_TAG.sub(lambda m: f"({m.group(1)}{m.group(2).lower()})", text)


def wrap_question(question: str, history: Sequence[ConversationTurn] = ()) -> str:
    """The user message. Without history it is just the question (recorded fixtures rely on it)."""
    wrapped = f"<question>\n{_neutralise(question)}\n</question>"
    if not history:
        return wrapped
    turns = "\n".join(
        f"User: {_neutralise(t.question)}\nYou: {_neutralise(t.answer)}" for t in history
    )
    return f"<conversation>\n{turns}\n</conversation>\n{wrapped}"


def parse_classification(text: str) -> tuple[QuestionClass, str, bool] | None:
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
                reason = str(data.get("reason", "")).strip()[:300]
                return _LABELS[label], reason, data.get("incomplete") is True
    low = text.lower()
    hits = [c for c in ("unsafe", "out_of_scope", "in_scope") if c in low]
    if len(hits) == 1:
        return _LABELS[hits[0]], "label parsed from free text", False
    return None


def classify_question(
    client: ToolLLMClient,
    question: str,
    *,
    system: str,
    history: Sequence[ConversationTurn] = (),
    tracer: Tracer | None = None,
    model: str | None = None,
) -> Classification:
    """Unparseable output falls through as in_scope: the agent loop can still refuse/decline."""
    response = client.chat(
        role=ModelRole.FAST,
        system=system,
        messages=[{"role": "user", "content": wrap_question(question, history)}],
        max_tokens=1024,
        model=model,
        tracer=tracer,
        name="llm.classify",
    )
    if response.stop_reason == "refusal":
        return Classification(
            QuestionClass.UNSAFE, "the model declined to process the request", response.usage
        )
    parsed = parse_classification(response.text)
    if parsed is None:
        return Classification(
            QuestionClass.IN_SCOPE,
            "classifier output unparseable; continuing",
            response.usage,
            parsed=False,
        )
    return Classification(parsed[0], parsed[1], response.usage, incomplete=parsed[2])


__all__ = ["Classification", "classify_question", "parse_classification", "wrap_question"]
