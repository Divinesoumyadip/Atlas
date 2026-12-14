#!/usr/bin/env bash
# Everything CI runs, in the same order.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest -q
