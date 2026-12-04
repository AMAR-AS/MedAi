#!/usr/bin/env bash
# Backup PostgreSQL database used by MedReport AI
set -euo pipefail
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR="${BACKUP_DIR:-./infra/backups}"
mkdir -p "$OUT_DIR"
FILE="$OUT_DIR/medreport_${STAMP}.sql.gz"

if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -q '^medreport-db$'; then
  docker exec medreport-db pg_dump -U medreport medreport | gzip > "$FILE"
  echo "Wrote $FILE"
else
  # Local pg_dump fallback
  PGDATABASE="${PGDATABASE:-medreport}"
  PGUSER="${PGUSER:-medreport}"
  pg_dump | gzip > "$FILE"
  echo "Wrote $FILE (local pg_dump)"
fi

# Keep last 14 backups
ls -1t "$OUT_DIR"/medreport_*.sql.gz 2>/dev/null | tail -n +15 | xargs -r rm -f
