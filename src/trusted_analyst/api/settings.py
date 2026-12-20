"""API-level knobs (rate limit, CORS, logging), read from the environment.

These are deliberately separate from `trusted_analyst.config.Settings` (orchestrator-owned);
every variable is optional and has a safe default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

RATE_LIMIT_REQUESTS = 30
"""Max `/ask` calls per client per window."""
RATE_LIMIT_WINDOW_S = 60.0


@dataclass(frozen=True)
class ApiSettings:
    rate_limit_requests: int = RATE_LIMIT_REQUESTS
    rate_limit_window_s: float = RATE_LIMIT_WINDOW_S
    cors_origins: tuple[str, ...] = ()  # CORS is off unless origins are listed
    log_question_text: bool = False  # default: log only the question length

    @classmethod
    def from_env(cls) -> ApiSettings:
        env = os.environ
        origins = tuple(o.strip() for o in env.get("API_CORS_ORIGINS", "").split(",") if o.strip())
        return cls(
            rate_limit_requests=int(env.get("API_RATE_LIMIT_REQUESTS", RATE_LIMIT_REQUESTS)),
            rate_limit_window_s=float(env.get("API_RATE_LIMIT_WINDOW_S", RATE_LIMIT_WINDOW_S)),
            cors_origins=origins,
            log_question_text=env.get("API_LOG_QUESTIONS", "").lower() in {"1", "true", "yes"},
        )
