"""Tool definitions (Anthropic tool-use JSON schema) for the agent loop.

The six analysis tools map 1:1 to `contracts.ToolName`. `submit_answer` is the structured way the
model ends a run; it is not an analysis tool and is never recorded as a `ToolCall`.
"""

from __future__ import annotations

from typing import Any, Final

from trusted_analyst.contracts import DIMENSION_NAMES, ToolName

SUBMIT_ANSWER: Final = "submit_answer"

_DIMENSIONS: Final = sorted({*DIMENSION_NAMES, "customer_city", "seller_city"})

TOOL_SPECS: Final[dict[str, dict[str, Any]]] = {
    ToolName.LIST_METRICS.value: {
        "name": ToolName.LIST_METRICS.value,
        "description": (
            "List the governed metrics of the semantic layer with their definitions and the "
            "dimensions each can be grouped by. Use before query_metrics."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    ToolName.DESCRIBE_METRIC.value: {
        "name": ToolName.DESCRIBE_METRIC.value,
        "description": "Definition, type, allowed dimensions and time grains of one metric.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Metric name, e.g. gmv."}},
            "required": ["name"],
        },
    },
    ToolName.SEARCH_SCHEMA.value: {
        "name": ToolName.SEARCH_SCHEMA.value,
        "description": (
            "Search the marts tables and columns (names and documentation) by keywords. "
            "An empty query lists every table with its columns."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords, e.g. 'delivery date'."}
            },
            "required": ["query"],
        },
    },
    ToolName.QUERY_METRICS.value: {
        "name": ToolName.QUERY_METRICS.value,
        "description": (
            "Compute governed metrics through the semantic layer (MetricFlow). Returns the "
            "compiled SQL and the result table with a result_id."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "metrics": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "group_by": {
                    "type": "array",
                    "items": {"type": "string", "enum": _DIMENSIONS},
                    "description": "Dimensions to group by (not time; use time_grain).",
                },
                "time_grain": {
                    "type": "string",
                    "enum": ["day", "week", "month", "quarter", "year"],
                },
                "start_date": {"type": "string", "description": "Inclusive, YYYY-MM-DD."},
                "end_date": {"type": "string", "description": "Inclusive, YYYY-MM-DD."},
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "dimension": {"type": "string", "enum": _DIMENSIONS},
                            "operator": {
                                "type": "string",
                                "enum": ["=", "!=", ">", ">=", "<", "<=", "in", "not_in"],
                            },
                            "value": {"description": "A string/number, or a list for in / not_in."},
                        },
                        "required": ["dimension", "operator", "value"],
                    },
                },
                "order_by": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Requested metric or dimension names; prefix - for descending.",
                },
                "limit": {"type": "integer", "minimum": 1},
            },
            "required": ["metrics"],
        },
    },
    ToolName.RUN_SQL.value: {
        "name": ToolName.RUN_SQL.value,
        "description": (
            "Run ONE read-only SELECT on marts.* tables (guarded: no writes, no system catalogs, "
            "no PII columns, LIMIT enforced). Returns the result table with a result_id, or the "
            "database error to fix."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "A single SELECT statement."}},
            "required": ["sql"],
        },
    },
    ToolName.SANITY_CHECK_RESULT.value: {
        "name": ToolName.SANITY_CHECK_RESULT.value,
        "description": (
            "Run automatic checks on a previous result: empty set, null shares, implausible "
            "magnitudes or negative values, rates outside 0..1, dates outside the data range."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"result_id": {"type": "string"}},
            "required": ["result_id"],
        },
    },
    SUBMIT_ANSWER: {
        "name": SUBMIT_ANSWER,
        "description": (
            "Finish the run with the final answer. Call exactly once, at the end. Rows are taken "
            "from the referenced result, never from your text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["answered", "unanswerable", "refused"]},
                "answer": {"type": "string", "description": "1-4 sentences for the user."},
                "result_id": {
                    "type": "string",
                    "description": "Result holding the final table (required when answered and "
                    "always when several results exist).",
                },
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "confidence_reason": {"type": "string"},
                "interpretation": {
                    "type": "string",
                    "description": "If the question can reasonably be read in more than one way "
                    "that changes the numbers (e.g. 'best' without a measure, a place that is both "
                    "a city and a state), say which reading you used. Empty string otherwise.",
                },
                "assumptions": {"type": "array", "items": {"type": "string"}},
                "chart": {"type": "string", "enum": ["line", "bar", "none"]},
            },
            "required": [
                "status",
                "answer",
                "confidence",
                "confidence_reason",
                "interpretation",
            ],
        },
    },
}

SEMANTIC_TOOLS: Final = (
    ToolName.LIST_METRICS.value,
    ToolName.DESCRIBE_METRIC.value,
    ToolName.QUERY_METRICS.value,
)
RAW_TOOLS: Final = (
    ToolName.SEARCH_SCHEMA.value,
    ToolName.RUN_SQL.value,
    ToolName.SANITY_CHECK_RESULT.value,
)


def tool_definitions(*, use_semantic_layer: bool) -> list[dict[str, Any]]:
    """Tools exposed to the model. Without the semantic layer: schema search + run_sql only."""
    names = (*SEMANTIC_TOOLS, *RAW_TOOLS) if use_semantic_layer else RAW_TOOLS
    return [TOOL_SPECS[n] for n in (*names, SUBMIT_ANSWER)]


__all__ = ["RAW_TOOLS", "SEMANTIC_TOOLS", "SUBMIT_ANSWER", "TOOL_SPECS", "tool_definitions"]
