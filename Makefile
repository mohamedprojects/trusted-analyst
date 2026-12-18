# TrustedAnalyst Makefile. Owned by platform-engineer.
# Works with GNU make on Linux (CI) and in Git Bash on Windows (`winget install ezwinports.make`).
# Every target prints what it does and is safe to run twice.

SHELL := /bin/sh
.DEFAULT_GOAL := help

COMPOSE        ?= docker compose
COMPOSE_PROFILES_OBS := --profile observability
LANGFUSE_URL   ?= http://localhost:3000
# Export .env (when present) so dbt/dagster/compose see non-default values.
-include .env
export

# Windows consoles default to cp1252 and crash dbt/mf on unicode output.
UTF8           := PYTHONUTF8=1 PYTHONIOENCODING=utf-8
LINT_DIRS      := $(wildcard src tests ingestion evals ui)

.PHONY: semantic check-app help install up down ps logs data dbt lint fmt test eval-smoke eval api ui demo

help: ## list targets
	@echo "TrustedAnalyst targets:"
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/^([a-z-]+):.*## (.*)/  make \1\t\2/'

install: ## uv sync with every extra
	@echo ">> uv sync --all-extras"
	uv sync --all-extras

up: ## start postgres + Langfuse and wait until healthy
	@echo ">> docker compose up -d --wait (postgres + langfuse)"
	$(COMPOSE) $(COMPOSE_PROFILES_OBS) up -d --wait
	@echo ">> postgres on localhost:$${POSTGRES_PORT:-5433}; Langfuse at $(LANGFUSE_URL)"
	@echo ">> first run: put LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env (see docs/deploy.md)"

down: ## stop the stack (volumes are kept)
	@echo ">> docker compose down (volumes kept; add -v by hand to wipe data)"
	$(COMPOSE) $(COMPOSE_PROFILES_OBS) --profile app down --remove-orphans

ps: ## show service status
	$(COMPOSE) $(COMPOSE_PROFILES_OBS) --profile app ps

logs: ## tail compose logs
	$(COMPOSE) $(COMPOSE_PROFILES_OBS) --profile app logs -f --tail=100

data: ## download + load Olist into raw (Dagster assets)
	@echo ">> ingestion: uv run --extra data python -m ingestion.run"
	@test -f ingestion/run.py || { echo "!! ingestion/run.py does not exist yet (data-engineer)"; exit 1; }
	$(UTF8) uv run --extra data python -m ingestion.run

dbt: ## dbt build (models + tests)
	@echo ">> dbt build"
	@test -f dbt/dbt_project.yml || { echo "!! dbt/dbt_project.yml does not exist yet (data-engineer)"; exit 1; }
	$(UTF8) uv run --extra data dbt build --project-dir dbt --profiles-dir dbt

semantic: ## validate the MetricFlow semantic layer configs
	@echo ">> mf validate-configs"
	@test -f dbt/dbt_project.yml || { echo "!! dbt/dbt_project.yml does not exist yet (data-engineer)"; exit 1; }
	cd dbt && DBT_PROFILES_DIR=. $(UTF8) uv run --extra data mf validate-configs

lint: ## ruff check + ruff format --check + mypy
	@echo ">> ruff check / format --check on: $(LINT_DIRS)"
	uv run --all-extras ruff check $(LINT_DIRS)
	uv run --all-extras ruff format --check $(LINT_DIRS)
	@echo ">> mypy --strict (src)"
	uv run --all-extras mypy

fmt: ## apply ruff formatting and safe fixes
	@echo ">> ruff format + check --fix on: $(LINT_DIRS)"
	uv run --all-extras ruff format $(LINT_DIRS)
	uv run --all-extras ruff check --fix $(LINT_DIRS)

test: ## pytest (live LLM tests excluded)
	@echo ">> pytest (no live LLM)"
	uv run --all-extras pytest

eval-smoke: ## 20-question eval
	@echo ">> eval smoke suite"
	@test -f evals/run.py || { echo "!! evals/run.py does not exist yet (eval-engineer)"; exit 1; }
	uv run --extra eval --extra observability python -m evals.run --suite smoke

eval: ## full eval, writes reports/
	@echo ">> eval full suite (costs real money with LLM_PROVIDER=anthropic)"
	@test -f evals/run.py || { echo "!! evals/run.py does not exist yet (eval-engineer)"; exit 1; }
	uv run --extra eval --extra observability python -m evals.run --suite full

api: ## FastAPI with reload
	@echo ">> uvicorn trusted_analyst.api.main:app --reload"
	@test -f src/trusted_analyst/api/main.py || { echo "!! api/main.py does not exist yet (app-engineer)"; exit 1; }
	uv run --extra observability uvicorn trusted_analyst.api.main:app --reload

ui: ## Streamlit UI
	@echo ">> streamlit run ui/app.py"
	@test -f ui/app.py || { echo "!! ui/app.py does not exist yet (app-engineer)"; exit 1; }
	uv run --extra ui --extra observability streamlit run ui/app.py

check-app: # fail fast, before anything is started, if api or ui are not built yet
	@test -f src/trusted_analyst/api/main.py || { echo "!! api/main.py does not exist yet (app-engineer)"; exit 1; }
	@test -f ui/app.py || { echo "!! ui/app.py does not exist yet (app-engineer)"; exit 1; }

demo: check-app up data dbt ## up + data + dbt, then api in background and ui in foreground
	@echo ">> demo: api on :8000 (background), ui in foreground; Ctrl-C stops both"
	@uv run --extra observability uvicorn trusted_analyst.api.main:app --port 8000 & api_pid=$$!; \
	  trap 'kill $$api_pid 2>/dev/null' EXIT INT TERM; \
	  uv run --extra ui --extra observability streamlit run ui/app.py
