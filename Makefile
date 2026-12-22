# Grounded RAG — developer commands
# Source the sandbox env (uv + model locations) when running outside the project venv:
#   . /var/tmp/rag/env.sh   (only needed on the build box)

UV ?= uv
ARGS ?=

.PHONY: help setup up ingest test eval lint format type ci clean

help:
	@echo "Targets: setup up ingest test eval lint format ci clean"

setup:
	$(UV) sync --extra ui

up:
	docker compose up -d qdrant

ingest:
	$(UV) run python scripts/ingest.py $(ARGS)

test:
	$(UV) run pytest -m "not slow"

eval:
	$(UV) run python -m eval.retrieval_eval
	$(UV) run python -m eval.generation_eval

lint: format-check type

format:
	$(UV) run ruff format src tests

format-check:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

type:
	$(UV) run mypy src

ci: lint test

clean:
	rm -rf .ruff_cache .mypy_cache .pytest_cache data/app.db data/app.db-wal data/app.db-shm
