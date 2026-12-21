# Shared image for the api and ui services (the compose `command` picks which one runs).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.23 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# dependency layer first, for caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra ui --extra observability --extra semantic

COPY src ./src
COPY ui ./ui
RUN uv sync --frozen --no-dev --extra ui --extra observability --extra semantic

# Semantic layer: the agent compiles MetricFlow queries from dbt/target/semantic_manifest.json
# (found from the working directory). `dbt parse` needs no database connection.
COPY dbt ./dbt
RUN dbt parse --project-dir dbt --profiles-dir dbt --quiet \
    && test -f dbt/target/semantic_manifest.json
# Recorded responses for LLM_PROVIDER=fake (the default): the demo works with no API key.
COPY tests/fixtures/llm ./tests/fixtures/llm

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "trusted_analyst.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
