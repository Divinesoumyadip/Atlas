.PHONY: setup check measure skills

setup:
	uv sync

check:
	./scripts/check.sh

measure:
	uv run python scripts/measure_p0.py

skills:
	uv run python scripts/build_skills.py
