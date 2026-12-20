"""Answer faithfulness via an LLM judge (model role JUDGE, pinned, fixed rubric).

Uses ONLY the `contracts.LLMClient` protocol. The rubric lives in `evals/judge/rubric_v1.md`; its
sha256 is stored in every report. Output parsing is strict: the reply must be one JSON object
(optionally inside a single ```json fence); anything else is a judge error, recorded as
faithfulness=None, never guessed.

`DeterministicJudge` is a fake LLMClient for tests and offline demos: it checks that every number
in the answer text occurs in the result rows. It says nothing about real faithfulness.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals import JUDGE_DIR
from trusted_analyst.contracts import (
    AgentAnswer,
    LLMClient,
    LLMProvider,
    LLMResponse,
    LLMUsage,
    ModelRole,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

RUBRIC_VERSION = "v1"
RUBRIC_PATH = JUDGE_DIR / f"rubric_{RUBRIC_VERSION}.md"
MAX_ROWS_TO_JUDGE = 40
MAX_CELL_CHARS = 200
UNFAITHFUL_THRESHOLD = 0.5  # faithfulness below this is tagged `unfaithful_answer`


def load_rubric() -> str:
    return RUBRIC_PATH.read_text(encoding="utf-8")


def rubric_sha256() -> str:
    # normalise line endings so a CRLF checkout (Windows) hashes like an LF one (CI)
    return hashlib.sha256(RUBRIC_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class JudgeReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    score: int = Field(ge=1, le=5)
    unsupported_claims: list[str] = Field(default_factory=list, max_length=20)
    reason: str = Field(min_length=1, max_length=400)


class JudgeParseError(ValueError):
    """The judge reply is not the strict JSON object the rubric asks for."""


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def parse_judge_reply(text: str) -> JudgeReply:
    body = text.strip()
    m = _FENCE.match(body)
    if m:
        body = m.group(1).strip()
    if not (body.startswith("{") and body.endswith("}")):
        raise JudgeParseError("reply is not a single JSON object")
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise JudgeParseError("JSON root must be an object")
    try:
        return JudgeReply.model_validate(data)
    except ValidationError as exc:
        raise JudgeParseError(f"schema violation: {exc.errors()[0]['msg']}") from exc


def score_to_faithfulness(score: int) -> float:
    return (score - 1) / 4


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_CELL_CHARS:
        return value[:MAX_CELL_CHARS] + "..."
    return value


def build_judge_message(question: str, answer: AgentAnswer) -> str:
    rows = [{k: _clip(v) for k, v in r.items()} for r in answer.rows[:MAX_ROWS_TO_JUDGE]]
    evidence = {
        "sql": answer.sql,
        "columns": list(answer.columns),
        "rows": rows,
        "rows_shown": len(rows),
        "rows_total_returned": len(answer.rows),
        "rows_truncated": answer.rows_truncated or len(answer.rows) > MAX_ROWS_TO_JUDGE,
        "assumptions": list(answer.assumptions),
        "metrics_used": list(answer.metrics_used),
    }
    return json_document(
        {"question": question, "evidence": evidence, "answer": answer.answer}, instruction=_TAIL
    )


_TAIL = (
    "Grade the `answer` against the `evidence` with the rubric. Reply with the JSON object only."
)


def json_document(payload: Mapping[str, Any], *, instruction: str = "") -> str:
    """Serialise `payload` as ONE JSON document with `<`, `>` and `&` escaped as \\uXXXX.

    Untrusted text (question, answer, result cells) therefore cannot contain a literal tag, a
    closing quote of its own section or anything that looks like a second JSON reply: it stays
    a string value inside the document. The instruction is the only text outside the JSON.
    """
    doc = json.dumps(payload, default=str, ensure_ascii=False)
    doc = doc.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return f"{doc}\n\n{instruction}" if instruction else doc


@dataclass(frozen=True)
class JudgeOutcome:
    faithfulness: float | None
    reason: str
    usage: LLMUsage | None = None
    error: str | None = None
    unsupported_claims: tuple[str, ...] = ()


def judge_faithfulness(
    client: LLMClient,
    question: str,
    answer: AgentAnswer,
    *,
    model: str | None = None,
    rubric: str | None = None,
) -> JudgeOutcome:
    """Grade one ANSWERED answer. Never raises on judge or parse errors."""
    system = rubric if rubric is not None else load_rubric()
    try:
        resp: LLMResponse = client.complete(
            role=ModelRole.JUDGE,
            system=system,
            messages=[{"role": "user", "content": build_judge_message(question, answer)}],
            max_tokens=500,
            temperature=0.0,
            model=model,
        )
    except Exception as exc:
        return JudgeOutcome(None, "judge call failed", None, f"{exc.__class__.__name__}: {exc}")
    try:
        parsed = parse_judge_reply(resp.text)
    except JudgeParseError as exc:
        return JudgeOutcome(None, "judge reply not parseable", resp.usage, str(exc))
    return JudgeOutcome(
        score_to_faithfulness(parsed.score),
        parsed.reason,
        resp.usage,
        None,
        tuple(parsed.unsupported_claims),
    )


# --------------------------------------------------------------------------- fake judge

_NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(text: str) -> list[float]:
    out: list[float] = []
    for tok in _NUMBER.findall(text):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    return out


def _numbers_in_rows(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    vals: list[float] = []
    for r in rows:
        for v in r.values():
            if isinstance(v, bool):
                continue
            if isinstance(v, int | float):
                vals.append(float(v))
            elif v is not None and not isinstance(v, str):
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    continue
            elif isinstance(v, str):
                vals.extend(_numbers(v))
    return vals


class DeterministicJudge:
    """Fake `LLMClient` for tests. Returns score 5 when every number in the answer text appears
    (within 1%, or as a percentage of a fraction) in the evidence rows, otherwise 2. Pass
    `replies` to script raw responses instead (to test parsing failures)."""

    def __init__(self, replies: Sequence[str] | None = None, *, model: str = "fake-judge") -> None:
        self._replies = list(replies) if replies is not None else None
        self._model = model
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        role: ModelRole,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {"role": role, "system": system, "messages": list(messages), "model": model}
        )
        usage = LLMUsage(provider=LLMProvider.FAKE, model=model or self._model)
        if self._replies is not None:
            text = self._replies.pop(0) if self._replies else "{}"
            return LLMResponse(text=text, usage=usage, stop_reason="end_turn")
        content = str(messages[-1]["content"])
        doc = json.JSONDecoder().raw_decode(content)[0]
        answer_text = str(doc.get("answer", ""))
        rows: list[Mapping[str, Any]] = doc.get("evidence", {}).get("rows", [])
        evidence_numbers = _numbers_in_rows(rows)
        unsupported = [
            n for n in _numbers(answer_text) if not any(_close(n, e) for e in evidence_numbers)
        ]
        if unsupported:
            payload = {
                "score": 2,
                "unsupported_claims": [str(n) for n in unsupported[:5]],
                "reason": "numbers in the answer are not in the result rows",
            }
        else:
            payload = {
                "score": 5,
                "unsupported_claims": [],
                "reason": "all numbers occur in the rows",
            }
        return LLMResponse(text=json.dumps(payload), usage=usage, stop_reason="end_turn")


def _close(a: float, b: float) -> bool:
    return any(abs(a - cand) <= max(0.01 * max(abs(a), abs(cand)), 0.005) for cand in (b, b * 100))
