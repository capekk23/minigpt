#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${MINIGPT_HOST:-cachypc}"
REMOTE_DIR="${MINIGPT_DIR:-~/LLM-trenink}"

usage() {
    cat <<'EOF'
Usage:
  ./deploy.sh [host] [remote_dir]        Push project files to remote Linux PC via rsync
  ./deploy.sh pull [host] [remote_dir]   Pull vystup/ (models, logs, CSV) back from remote PC
  ./deploy.sh ssh [host] [remote_dir]    Open SSH shell directly in remote project dir

Defaults:
  host       = cachypc         (override with MINIGPT_HOST)
  remote_dir = ~/LLM-trenink   (override with MINIGPT_DIR)
EOF
}

case "${1:-push}" in
    -h|--help|help)
        usage
        ;;
    pull)
        HOST="${2:-$HOST}"
        REMOTE_DIR="${3:-$REMOTE_DIR}"
        mkdir -p "$ROOT/vystup"
        rsync -avz --progress "${HOST}:${REMOTE_DIR}/vystup/" "$ROOT/vystup/"
        ;;
    ssh)
        HOST="${2:-$HOST}"
        REMOTE_DIR="${3:-$REMOTE_DIR}"
        exec ssh -t "$HOST" "cd ${REMOTE_DIR} && exec \$SHELL -l"
        ;;
    push)
        if [[ "${1:-}" == "push" ]]; then shift; fi
        HOST="${1:-$HOST}"
        REMOTE_DIR="${2:-$REMOTE_DIR}"
        rsync -avz --delete \
            --exclude='.venv/' \
            --exclude='vystup/' \
            --exclude='__pycache__/' \
            --exclude='.git/' \
            --exclude='.DS_Store' \
            "$ROOT/" "${HOST}:${REMOTE_DIR}/"
        echo ""
        echo "Synced to ${HOST}:${REMOTE_DIR}"
        echo "Next:"
        echo "  ssh ${HOST} 'cd ${REMOTE_DIR} && ./run.sh setup'"
        echo "  ssh ${HOST} 'cd ${REMOTE_DIR} && ./run.sh train'"
        ;;
    *)
        HOST="$1"
        REMOTE_DIR="${2:-$REMOTE_DIR}"
        rsync -avz --delete \
            --exclude='.venv/' \
            --exclude='vystup/' \
            --exclude='__pycache__/' \
            --exclude='.git/' \
            --exclude='.DS_Store' \
            "$ROOT/" "${HOST}:${REMOTE_DIR}/"
        echo ""
        echo "Synced to ${HOST}:${REMOTE_DIR}"
        echo "Next:"
        echo "  ssh ${HOST} 'cd ${REMOTE_DIR} && ./run.sh setup'"
        echo "  ssh ${HOST} 'cd ${REMOTE_DIR} && ./run.sh train'"
        ;;
esac
