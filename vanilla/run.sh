#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
SESSION="${MINIGPT_SESSION:-minigpt}"
LOG_FILE="$ROOT/vystup/last.log"
ROCM_INDEX_URL="${ROCM_INDEX_URL:-https://rocm.nightlies.amd.com/v2/gfx120X-all/}"

export PYTHONDONTWRITEBYTECODE=1
if [[ -d "$VENV/lib-compat" ]]; then
    export LD_LIBRARY_PATH="$VENV/lib-compat:${LD_LIBRARY_PATH:-}"
fi

usage() {
    cat <<'EOF'
Usage: ./run.sh <command> [args]

Commands:
  setup [--cpu|--system|--rocm]
                          Create .venv and install PyTorch (default: --cpu;
                          use --system for CachyOS python-pytorch-rocm or --rocm for AMD wheel).
  check                   Show Python, PyTorch, ROCm/CUDA, and GPU status.
  train [--fg] [cfg.toml] Start training in a detached tmux session (or foreground with --fg).
  attach                  Attach to the running/finished tmux training session.
  logs                    Follow vystup/last.log (or print it if training already finished).
  status                  Show tmux session state, recent log lines, and latest CSV results.
  stop                    Gracefully interrupt training (Ctrl+C -> saves best model & CSV).
  kill                    Force-kill the tmux session.
  gen [--posledni]        Run interactive text generation in foreground.

Environment overrides:
  MINIGPT_DEVICE=auto|cuda|cpu   Force compute device (default: auto)
  MINIGPT_SESSION=minigpt        tmux session name
  ROCM_INDEX_URL=...             Override PyTorch ROCm wheel index URL
EOF
}

find_python() {
    for bin in python3 python3.13 python3.12 python3.11 python; do
        if command -v "$bin" >/dev/null 2>&1; then
            if "$bin" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
                echo "$bin"
                return 0
            fi
        fi
    done
    echo "ERROR: Python 3.11+ not found." >&2
    exit 1
}

ensure_venv() {
    if [[ ! -x "$VENV/bin/python" ]]; then
        echo "No .venv found, running setup (--cpu) first..."
        cmd_setup --cpu
    fi
}

cmd_setup() {
    local mode="${1:---cpu}"
    local py
    py="$(find_python)"
    echo "Using Python: $py ($("$py" --version))"

    rm -rf "$VENV"
    case "$mode" in
        --cpu)
            "$py" -m venv "$VENV"
            "$VENV/bin/python" -m pip install --disable-pip-version-check -r "$ROOT/src/pozadavky.txt"
            ;;
        --system)
            "$py" -m venv --system-site-packages "$VENV"
            if [[ ! -e /usr/lib/libaotriton_v2.so.0.13.0 && -e /usr/lib/libaotriton_v2.so.0.15.0 ]]; then
                mkdir -p "$VENV/lib-compat"
                ln -sf /usr/lib/libaotriton_v2.so.0.15.0 "$VENV/lib-compat/libaotriton_v2.so.0.13.0"
                export LD_LIBRARY_PATH="$VENV/lib-compat:${LD_LIBRARY_PATH:-}"
            fi
            if ! "$VENV/bin/python" -c 'import torch' 2>/dev/null; then
                echo "ERROR: System Python does not have torch installed." >&2
                echo "On CachyOS/Arch: sudo pacman -S python-pytorch-rocm" >&2
                exit 1
            fi
            ;;
        --rocm)
            "$py" -m venv "$VENV"
            "$VENV/bin/python" -m pip install --upgrade pip --disable-pip-version-check
            "$VENV/bin/python" -m pip install --pre --disable-pip-version-check torch --index-url "$ROCM_INDEX_URL"
            ;;
        *)
            echo "Unknown setup mode: $mode (use --cpu, --system, or --rocm)" >&2
            exit 1
            ;;
    esac

    echo ""
    cmd_check
}

cmd_check() {
    ensure_venv
    "$VENV/bin/python" - <<'PY'
import os, sys, torch
print("Python:   ", sys.version.split()[0])
print("PyTorch:  ", torch.__version__)
print("HIP/ROCm: ", torch.version.hip)
print("CUDA:     ", torch.version.cuda)
print("GPU ready:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device 0: ", torch.cuda.get_device_name(0))
print("MINIGPT_DEVICE:", os.environ.get("MINIGPT_DEVICE", "auto"))
PY
}

cmd_train() {
    ensure_venv
    local fg=0
    if [[ "${1:-}" == "--fg" ]]; then
        fg=1
        shift
    fi

    mkdir -p "$ROOT/vystup"

    if [[ $fg -eq 1 ]] || ! command -v tmux >/dev/null 2>&1; then
        if [[ $fg -eq 0 ]]; then
            echo "tmux not installed; running in foreground." >&2
        fi
        cd "$ROOT"
        exec "$VENV/bin/python" src/trenuj.py "$@"
    fi

    if tmux has-session -t "$SESSION" 2>/dev/null; then
        local dead
        dead="$(tmux list-panes -t "$SESSION" -F '#{pane_dead}' | head -n1)"
        if [[ "$dead" == "1" ]]; then
            tmux kill-session -t "$SESSION"
        else
            echo "Session '$SESSION' is already running. Use './run.sh attach', './run.sh logs', or './run.sh stop'." >&2
            exit 1
        fi
    fi

    : > "$LOG_FILE"
    local cmd_str="cd $(printf '%q' "$ROOT") && MINIGPT_DEVICE=$(printf '%q' "${MINIGPT_DEVICE:-auto}") $(printf '%q' "$VENV/bin/python") src/trenuj.py"
    for arg in "$@"; do
        cmd_str+=" $(printf '%q' "$arg")"
    done

    tmux new-session -d -s "$SESSION" "bash -lc $(printf '%q' "$cmd_str")"
    tmux set-option -t "$SESSION" remain-on-exit on >/dev/null
    tmux pipe-pane -t "$SESSION" -o "cat >> $(printf '%q' "$LOG_FILE")"

    echo "Training started in tmux session '$SESSION'."
    echo "  ./run.sh attach   # attach to live view (detach with Ctrl+B, D)"
    echo "  ./run.sh logs     # follow output log"
    echo "  ./run.sh status   # quick status check"
    echo "  ./run.sh stop     # graceful Ctrl+C"
}

cmd_attach() {
    if ! tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "No tmux session '$SESSION' found." >&2
        exit 1
    fi
    exec tmux attach-session -t "$SESSION"
}

cmd_logs() {
    if [[ ! -f "$LOG_FILE" ]]; then
        echo "No log file at $LOG_FILE yet." >&2
        exit 1
    fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        local dead
        dead="$(tmux list-panes -t "$SESSION" -F '#{pane_dead}' | head -n1)"
        if [[ "$dead" != "1" ]]; then
            exec tail -n 50 -f "$LOG_FILE"
        fi
    fi
    tail -n 80 "$LOG_FILE"
}

cmd_status() {
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        local dead
        dead="$(tmux list-panes -t "$SESSION" -F '#{pane_dead}' | head -n1)"
        if [[ "$dead" == "1" ]]; then
            echo "tmux session '$SESSION': FINISHED (attach to inspect or run train again)"
        else
            echo "tmux session '$SESSION': RUNNING"
        fi
    else
        echo "tmux session '$SESSION': NOT RUNNING"
    fi

    if [[ -f "$LOG_FILE" ]]; then
        echo ""
        echo "--- Last 15 log lines ---"
        tail -n 15 "$LOG_FILE"
    fi

    if [[ -f "$ROOT/vystup/vysledky.csv" ]]; then
        echo ""
        echo "--- Latest vystup/vysledky.csv ---"
        tail -n 6 "$ROOT/vystup/vysledky.csv"
    fi
}

cmd_stop() {
    if ! tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "No tmux session '$SESSION' running."
        exit 0
    fi
    tmux send-keys -t "$SESSION" C-c
    echo "Sent Ctrl+C to '$SESSION'. Best model will be tested and saved."
}

cmd_kill() {
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        tmux kill-session -t "$SESSION"
        echo "Killed tmux session '$SESSION'."
    else
        echo "No tmux session '$SESSION' found."
    fi
}

cmd_gen() {
    ensure_venv
    cd "$ROOT"
    exec "$VENV/bin/python" src/generuj.py "$@"
}

case "${1:-help}" in
    setup)  shift; cmd_setup "$@" ;;
    check)  shift; cmd_check "$@" ;;
    train)  shift; cmd_train "$@" ;;
    attach) shift; cmd_attach "$@" ;;
    logs)   shift; cmd_logs "$@" ;;
    status) shift; cmd_status "$@" ;;
    stop)   shift; cmd_stop "$@" ;;
    kill)   shift; cmd_kill "$@" ;;
    gen)    shift; cmd_gen "$@" ;;
    -h|--help|help) usage ;;
    *)
        echo "Unknown command: $1" >&2
        usage
        exit 1
        ;;
esac
