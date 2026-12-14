#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$(cd "$ROOT/../gpu" && pwd)/.venv"
PORT="${MINIGPT_WEB_PORT:-8088}"

export PYTHONDONTWRITEBYTECODE=1

case "${1:-start}" in
    setup)
        "$VENV/bin/python" -m pip install --disable-pip-version-check fastapi uvicorn
        ;;
    start)
        cd "$ROOT"
        exec "$VENV/bin/python" -m uvicorn server:APP --host 127.0.0.1 --port "$PORT"
        ;;
    *)
        echo "Usage: ./run.sh [setup|start]"
        ;;
esac
