.PHONY: setup check measure train skills db

setup:
	uv sync

check:
	./scripts/check.sh

measure:
	uv run python scripts/measure_p0.py
	uv run python scripts/measure_p1.py
	uv run python scripts/measure_p2.py
	uv run python scripts/measure_p3.py

train:
	uv run python scripts/measure_p4.py
	uv run python scripts/analyse_p4.py

db:
	./scripts/local_db.sh

skills:
	uv run python scripts/build_skills.py
