#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Starting R-SCAN AI Backend on http://127.0.0.1:8000 ..."
cd "$ROOT_DIR/backend"
python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 &
BACK_PID=$!

cleanup() {
  echo "Stopping R-SCAN AI servers..."
  kill "$BACK_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

cd "$ROOT_DIR/frontend"
if [ -f ".next/BUILD_ID" ]; then
  echo "Starting R-SCAN AI Frontend (production build) on http://127.0.0.1:3000 ..."
  npm run start -- -p 3000 -H 127.0.0.1
else
  echo "Starting R-SCAN AI Frontend (dev mode) on http://127.0.0.1:3000 ..."
  npm run dev -- -p 3000 -H 127.0.0.1
fi
