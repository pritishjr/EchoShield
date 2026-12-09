.PHONY: run test lint format check profile

run:
	uv run uvicorn app.main:app --reload

test:
	uv run pytest

lint:
	uv run ruff check app tests scripts
	uv run ruff format --check app tests scripts

format:
	uv run ruff format app tests scripts
	uv run ruff check --fix app tests scripts

check: lint test

profile:
	uv run python scripts/profile_pipeline.py
