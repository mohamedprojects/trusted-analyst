"""Runtime settings, read from the environment (and `.env` at runtime only).

Owned by the orchestrator. Every variable here is listed in `.env.example`.
Model IDs live here and nowhere else.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from trusted_analyst.contracts import LLMProvider


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ---------------------------------------------------------------- LLM
    llm_provider: LLMProvider = LLMProvider.FAKE
    """Which backend `agent/llm.py` uses. `fake` needs no key and replays recorded fixtures."""

    llm_model_default: str = "claude-sonnet-5-5"
    llm_model_fast: str = "claude-haiku-5-5"
    llm_model_judge: str = "claude-opus-5-5"

    anthropic_api_key: SecretStr | None = None

    # openai_compat backend: OpenRouter / Groq / Ollama. When this provider is active,
    # LLM_MODEL_* hold that provider's model names (e.g. "openai/gpt-oss-120b:free").
    openai_compat_base_url: str = "https://openrouter.ai/api/v1"
    openai_compat_api_key: SecretStr | None = None

    llm_fake_fixtures_dir: Path = Path("tests/fixtures/llm")

    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_timeout_s: float = Field(default=60.0, gt=0)

    # ---------------------------------------------------------------- agent budget
    agent_prompt_version: str = "v1"
    agent_max_tool_calls: int = Field(default=12, ge=1)
    agent_max_tokens_per_question: int = Field(default=60_000, ge=1_000)
    agent_sql_repair_retries: int = Field(default=2, ge=0, le=5)
    agent_time_budget_s: float = Field(default=90.0, gt=0)
    """Wall-clock limit per question, model retries included. See `question_time_budget_s`."""

    # ---------------------------------------------------------------- warehouse
    postgres_host: str = "localhost"
    postgres_port: int = 5433  # host port of the compose Postgres (5432 is often a local install)
    postgres_db: str = "trusted_analyst"
    postgres_user: str = "ta_admin"
    postgres_password: SecretStr = SecretStr("change-me")
    analyst_ro_user: str = "analyst_ro"
    analyst_ro_password: SecretStr = SecretStr("change-me-too")

    sql_row_limit: int = Field(default=1000, ge=1)
    sql_statement_timeout_s: int = Field(default=10, ge=1)

    # ---------------------------------------------------------------- api
    api_allow_run_config_overrides: bool = False
    api_use_stub_agent: bool = False  # True: keyword stub, no DB/LLM (UI work only)
    """When False, /ask ignores client-sent provider/model/prompt_version and never lets a
    client disable guardrails, semantic layer or retries. Evals run in-process or opt in."""
    api_rate_limit_requests: int = Field(default=30, ge=1)
    api_rate_limit_window_s: float = Field(default=60.0, gt=0)
    api_cors_origins: str = ""  # comma-separated origins; empty = CORS off
    api_log_questions: bool = False
    api_request_timeout_s: float = Field(default=120.0, gt=0)
    api_max_body_bytes: int = Field(default=16_384, ge=1_024)

    # ---------------------------------------------------------------- observability
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None

    @property
    def question_time_budget_s(self) -> float:
        """The agent's limit, kept below the API's own timeout so that a slow question ends in a
        readable answer instead of an HTTP 504. The margin covers one last database query."""
        return min(self.agent_time_budget_s, 0.75 * self.api_request_timeout_s)

    @property
    def tracing_enabled(self) -> bool:
        keys = (self.langfuse_public_key, self.langfuse_secret_key)
        return all(k is not None and k.get_secret_value().strip() for k in keys)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
