.PHONY: setup check measure skills db

setup:
	uv sync

check:
	./scripts/check.sh

measure:
	uv run python scripts/measure_p0.py
	uv run python scripts/measure_p1.py

db:
	./scripts/local_db.sh

skills:
	uv run python scripts/build_skills.py
