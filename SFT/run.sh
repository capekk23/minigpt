#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$(cd "$ROOT/../gpu" && pwd)/.venv"
SESSION="${MINIGPT_SFT_SESSION:-minigpt-sft}"
LOG_FILE="$ROOT/vystup/sft.log"

export PYTHONDONTWRITEBYTECODE=1
if [[ -d "$VENV/lib-compat" ]]; then
    export LD_LIBRARY_PATH="$VENV/lib-compat:${LD_LIBRARY_PATH:-}"
fi

usage() {
    cat <<'EOF'
Usage: ./run.sh <command> [args]

Commands:
  data                    Download and prepare Czech SFT datasets (Alpaca CS + CTU-AIC Q&A).
  train [--fg] [cfg.toml] Run SFT in detached tmux session 'minigpt-sft' (or --fg).
  all                     Download data (if missing) and run SFT in foreground.
  chat [--posledni]       Interactive Czech Q&A chat with SFT model.
  attach / logs / status / stop
EOF
}

cmd_data() {
    cd "$ROOT"
    "$VENV/bin/python" scripts/stahni_sft_data.py "$@"
}

cmd_train() {
    local fg=0
    if [[ "${1:-}" == "--fg" ]]; then fg=1; shift; fi
    mkdir -p "$ROOT/vystup"

    if [[ $fg -eq 1 ]] || ! command -v tmux >/dev/null 2>&1; then
        cd "$ROOT"
        exec "$VENV/bin/python" src/sft.py "$@"
    fi

    if tmux has-session -t "$SESSION" 2>/dev/null; then
        local dead
        dead="$(tmux list-panes -t "$SESSION" -F '#{pane_dead}' | head -n1)"
        if [[ "$dead" == "1" ]]; then
            tmux kill-session -t "$SESSION"
        else
            echo "Session '$SESSION' is already running." >&2
            exit 1
        fi
    fi

    : > "$LOG_FILE"
    local ld_prefix=""
    if [[ -d "$VENV/lib-compat" ]]; then
        ld_prefix="LD_LIBRARY_PATH=$(printf '%q' "$VENV/lib-compat:${LD_LIBRARY_PATH:-}") "
    fi
    local cmd_str="cd $(printf '%q' "$ROOT") && ${ld_prefix}$(printf '%q' "$VENV/bin/python") src/sft.py"
    for arg in "$@"; do cmd_str+=" $(printf '%q' "$arg")"; done

    tmux new-session -d -s "$SESSION" "bash -lc $(printf '%q' "$cmd_str")"
    tmux set-option -t "$SESSION" remain-on-exit on >/dev/null
    tmux pipe-pane -t "$SESSION" -o "cat >> $(printf '%q' "$LOG_FILE")"
    echo "SFT started in tmux session '$SESSION'."
}

case "${1:-help}" in
    data) shift; cmd_data "$@" ;;
    train) shift; cmd_train "$@" ;;
    all)
        [[ -f "$ROOT/data/train.jsonl" ]] || cmd_data
        cmd_train --fg
        ;;
    chat) shift; cd "$ROOT"; exec "$VENV/bin/python" src/chat.py "$@" ;;
    attach) exec tmux attach-session -t "$SESSION" ;;
    logs) tail -n 60 "$LOG_FILE" ;;
    stop) tmux send-keys -t "$SESSION" C-c 2>/dev/null || true ;;
    status)
        tmux has-session -t "$SESSION" 2>/dev/null && echo "tmux '$SESSION': ACTIVE" || echo "tmux '$SESSION': NOT RUNNING"
        [[ -f "$LOG_FILE" ]] && tail -n 15 "$LOG_FILE"
        ;;
    *) usage ;;
esac
