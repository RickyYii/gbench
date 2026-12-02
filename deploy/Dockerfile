# syntax=docker/dockerfile:1

FROM node:22-slim AS frontend
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    GBENCH_WEB_REMOTE_ONLY=true

RUN useradd --create-home --shell /bin/bash gbench

WORKDIR /app
COPY pyproject.toml README.md ./
COPY gbench/ ./gbench/
COPY --from=frontend /app/gbench/web/static ./gbench/web/static

RUN pip install --no-cache-dir ".[web]" transformers \
    && mkdir -p /app/results \
    && chown -R gbench:gbench /app

USER gbench
EXPOSE 8080

# Cloud Run HTTP startup/liveness probes should target GET /api/health.
CMD ["sh", "-c", "exec gbench-web --host 0.0.0.0 --port ${PORT:-8080} --results-dir /app/results"]
