"""Structured JSON logging. Never pass secrets or full question text to these helpers."""

from __future__ import annotations

import json
import logging
import sys
import traceback
from datetime import UTC, datetime
from typing import Any

LOGGER_NAME = "trusted_analyst.api"


def safe_traceback(exc_info: Any) -> str:
    """Exception type and frames only: messages can carry user input or provider payloads."""
    exc_type, _exc, tb = exc_info
    frames = [f"{f.filename}:{f.lineno} in {f.name}" for f in traceback.extract_tb(tb)]
    name = f"{exc_type.__module__}.{exc_type.__qualname__}" if exc_type else "unknown"
    return "\n".join([*frames, name])


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        core: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        if record.exc_info:
            core["traceback"] = safe_traceback(record.exc_info)
        # core keys win: extra fields can never overwrite ts/level/event
        return json.dumps(
            {**getattr(record, "fields", {}), **core}, default=str, ensure_ascii=False
        )


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Idempotent: attaches one JSON stdout handler to the API logger."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if not any(getattr(h, "_ta_json", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        handler._ta_json = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(
    event: str,
    level: int = logging.INFO,
    *,
    exc_info: BaseException | None = None,
    **fields: Any,
) -> None:
    logging.getLogger(LOGGER_NAME).log(level, event, exc_info=exc_info, extra={"fields": fields})
