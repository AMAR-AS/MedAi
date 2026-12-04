#!/usr/bin/env bash
# MedReport AI — Quick Start
set -e
cd "$(dirname "$0")"

export PYTHONPATH="$(pwd):$(pwd)/.python_packages:${PYTHONPATH:-}"

echo "=============================================="
echo "  MedReport AI"
echo "=============================================="

# Check minimal packages
python3 -c "import fastapi, uvicorn" 2>/dev/null || {
  echo "Missing core packages. Run:"
  echo "  python3 -m pip install --target=.python_packages -r backend/requirements.txt -i https://pypi.org/simple"
  exit 1
}

echo "[1/2] Starting backend → http://127.0.0.1:8000"
python3 -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!
sleep 4

echo "[2/2] Starting frontend → http://127.0.0.1:5173"
(cd frontend && npm run dev -- --host 0.0.0.0 --port 5173) &
FRONTEND_PID=$!

echo ""
echo "Ready:"
echo "  Frontend  http://127.0.0.1:5173"
echo "  Backend   http://127.0.0.1:8000"
echo "  Health    http://127.0.0.1:8000/api/health"
echo ""
echo "Ctrl+C to stop"
trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" INT TERM
wait
