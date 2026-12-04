#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
docker compose up -d db
export DATABASE_URL="${DATABASE_URL:-postgresql+psycopg2://medreport:medreport_dev_change_me@localhost:5432/medreport}"
echo "DATABASE_URL=$DATABASE_URL"
pip install -q psycopg2-binary alembic
alembic -c backend/alembic.ini upgrade head || true
echo "Postgres ready. Start API with: DATABASE_URL=$DATABASE_URL uvicorn backend.app.main:app --reload --port 8000"
