"""`search_schema`: keyword search over the marts tables and columns.

Documents come from `contracts.MARTS` (always available) enriched with the dbt docs in
`dbt/models/marts/_marts.yml` when present (descriptions and the extra columns dbt adds, such as
`is_valid_order`). PII-shaped column names are never indexed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import yaml

from trusted_analyst.contracts import MARTS, MARTS_SCHEMA, SchemaMatch
from trusted_analyst.guardrails.sql_guard import is_pii_identifier
from trusted_analyst.semantic.paths import default_marts_yaml

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

_WORD: Final = re.compile(r"[a-z0-9]+")
_SYNONYMS: Final[dict[str, tuple[str, ...]]] = {
    "revenue": ("price", "gmv", "value"),
    "sales": ("price", "gmv", "value"),
    "gmv": ("price", "value"),
    "category": ("product", "category"),
    "categories": ("product", "category"),
    "rating": ("review", "score"),
    "stars": ("review", "score"),
    "late": ("delivered", "estimated", "delivery"),
    "shipping": ("freight", "carrier"),
    "customers": ("customer",),
    "sellers": ("seller",),
    "orders": ("order",),
    "payments": ("payment",),
    "reviews": ("review",),
    "products": ("product",),
    "weekday": ("day", "week"),
    "region": ("state", "city"),
}


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower().replace("_", " "))) | {
        w for w in re.findall(r"[a-z0-9_]+", text.lower()) if "_" in w
    }


@dataclass(frozen=True)
class _Doc:
    table: str
    column: str | None
    description: str
    tokens: frozenset[str]
    name_tokens: frozenset[str]


class SchemaIndex:
    def __init__(self, docs: list[_Doc]) -> None:
        self._docs = docs

    @classmethod
    def build(cls, marts_yaml: Path | None = None) -> SchemaIndex:
        yaml_path = marts_yaml if marts_yaml is not None else default_marts_yaml()
        documented: dict[str, dict[str, Any]] = {}
        if yaml_path is not None and yaml_path.is_file():
            try:
                raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
                documented = {str(m["name"]): m for m in raw.get("models") or []}
            except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
                logger.warning("marts docs unreadable (%s); schema search uses contracts only", exc)
        docs: list[_Doc] = []
        for name, table in MARTS.items():
            model = documented.get(name, {})
            col_docs = {
                str(c["name"]): " ".join(str(c.get("description") or "").split())
                for c in model.get("columns") or []
                if "name" in c
            }
            columns = list(table.columns) + [c for c in col_docs if c not in table.columns]
            columns = [c for c in columns if not is_pii_identifier(c)]
            table_desc = " ".join(str(model.get("description") or table.description).split())
            fqn = f"{MARTS_SCHEMA}.{name}"
            docs.append(
                _Doc(
                    table=fqn,
                    column=None,
                    description=f"{table_desc} Primary key: {table.primary_key}. "
                    f"Columns: {', '.join(columns)}.",
                    tokens=frozenset(_tokens(f"{name} {table_desc}")),
                    name_tokens=frozenset(_tokens(name)),
                )
            )
            for col in columns:
                desc = col_docs.get(col, "")
                docs.append(
                    _Doc(
                        table=fqn,
                        column=col,
                        description=desc,
                        tokens=frozenset(_tokens(f"{col} {desc}")),
                        name_tokens=frozenset(_tokens(col)),
                    )
                )
        return cls(docs)

    def tables(self) -> list[SchemaMatch]:
        return [
            SchemaMatch(table=d.table, column=None, description=d.description, score=1.0)
            for d in self._docs
            if d.column is None
        ]

    def search(self, query: str, *, limit: int = 12) -> list[SchemaMatch]:
        words = _tokens(query)
        if not words:
            return self.tables()
        expanded = set(words)
        for w in words:
            expanded.update(_SYNONYMS.get(w, ()))
        scored: list[tuple[float, _Doc]] = []
        for doc in self._docs:
            score = 0.0
            for w in expanded:
                weight = 1.0 if w in words else 0.5
                if w in doc.name_tokens:
                    score += 2.0 * weight
                elif w in doc.tokens:
                    score += 1.0 * weight
            if score > 0:
                scored.append((score, doc))
        if not scored:
            return []
        top = max(s for s, _ in scored)
        scored.sort(key=lambda sd: (-sd[0], sd[1].table, sd[1].column or ""))
        return [
            SchemaMatch(
                table=d.table, column=d.column, description=d.description, score=round(s / top, 3)
            )
            for s, d in scored[:limit]
        ]


__all__ = ["SchemaIndex"]
