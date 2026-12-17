# Phase 0 placeholders. Owned by platform-engineer from Phase 1 on.
# On Windows, run from Git Bash with GNU make installed (e.g. `winget install ezwinports.make`).

.PHONY: help install up down data dbt lint test eval-smoke eval api ui demo

help:
	@echo "Targets: install up down data dbt lint test eval-smoke eval api ui demo"

install:
	@echo ">> uv sync (all extras)"
	uv sync --all-extras

up:
	@echo ">> docker compose up -d"
	docker compose up -d --wait

down:
	@echo ">> docker compose down"
	docker compose down

data:
	@echo ">> TODO(data-engineer): download + load Olist via Dagster"

dbt:
	@echo ">> TODO(data-engineer): dbt build"

lint:
	@echo ">> ruff + mypy"
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy

test:
	@echo ">> pytest (no live LLM)"
	uv run pytest

eval-smoke:
	@echo ">> TODO(eval-engineer): 20-question smoke eval"

eval:
	@echo ">> TODO(eval-engineer): full eval -> reports/"

api:
	@echo ">> TODO(app-engineer): uvicorn"

ui:
	@echo ">> TODO(app-engineer): streamlit"

demo: up data dbt
	@echo ">> TODO: api + ui"
