.PHONY: setup check measure train skills db later app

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

later:
	for p in 5 6 7 8 9 10 11 12; do uv run python scripts/measure_p$$p.py || exit 1; done

app:
	uv run python scripts/build_data.py
	cd frontend && npm ci && npm run build
	ATLAS_CHUNKS=data/current/chunks.jsonl ATLAS_WEB=frontend/dist uv run uvicorn atlas.api.app:from_env --factory
