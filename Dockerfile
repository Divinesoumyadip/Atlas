# Not built or run yet: no Docker daemon was available.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
RUN uv sync --locked --no-default-groups
COPY --from=web /web/dist frontend/dist
# Build data/current with scripts/build_data.py before building the image.
COPY data/current/ data/current/
ENV ATLAS_CHUNKS=data/current/chunks.jsonl ATLAS_DB=/var/lib/atlas/atlas.db
RUN useradd --uid 10001 atlas && mkdir -p /var/lib/atlas && chown atlas /var/lib/atlas
USER 10001
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "atlas.api.app:from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
