# Contributing Guide

## Local Environment

- Windows + PowerShell 7 (`pwsh`) + Python 3.12 via `uv`.
- Local mode (`APP_MODE=local`) requires zero local Docker containers (embedded Qdrant + in-process async queue + Hong Kong `rag_hub_dev`).

## Verification Matrix

| Scope | Command |
| :--- | :--- |
| Dependency sync | `uv sync` |
| Lint | `uv run ruff check .` |
| Format check | `uv run ruff format --check .` |
| Type check | `uv run mypy app` |
| Unit tests | `uv run pytest tests/unit -q` |
| Migrations | `uv run alembic upgrade head` |
| Pre-release gate (PowerShell 7) | `uv run ruff check . && uv run ruff format --check . && uv run mypy app && uv run pytest -q` |
