#!/usr/bin/env sh
set -eu

if [ "${RUN_DB_MIGRATIONS_ON_STARTUP:-false}" = "true" ]; then
  echo "[omninews-api] Running Alembic database migrations..."
  alembic upgrade head
fi

PORT_TO_BIND="${PORT:-7860}"
echo "[omninews-api] Starting Uvicorn single-worker server on 0.0.0.0:${PORT_TO_BIND} (OMP_NUM_THREADS=${OMP_NUM_THREADS:-2})"
exec uvicorn src.main:app \
  --host 0.0.0.0 \
  --port "${PORT_TO_BIND}" \
  --workers 1 \
  --proxy-headers \
  --forwarded-allow-ips="*"
