#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
SESSION="${MINIGPT_GPU_SESSION:-minigpt-gpu}"
LOG_FILE="$ROOT/vystup/last.log"

export PYTHONDONTWRITEBYTECODE=1
if [[ -d "$VENV/lib-compat" ]]; then
    export LD_LIBRARY_PATH="$VENV/lib-compat:${LD_LIBRARY_PATH:-}"
fi

usage() {
    cat <<'EOF'
Usage: ./run.sh <command> [args]

Commands:
  setup                   Create .venv (--system-site-packages for CachyOS python-pytorch-opt-rocm)
                          and install 'tokenizers' + 'numpy'.
  check                   Verify PyTorch ROCm + GPU + tokenizers.
  data [--max-wiki-mb N]  Download MLP books + Czech Wikipedia and build memmap .bin dataset.
  train [--fg] [cfg.toml] Train MiniGPTPro in detached tmux session 'minigpt-gpu'.
  attach                  Attach to tmux session.
  logs                    Follow vystup/last.log.
  status                  Show tmux state, recent logs, and CSV results.
  stop                    Graceful Ctrl+C (saves best checkpoint & CSV).
  gen [--posledni]        Interactive text generation.
EOF
}

cmd_setup() {
    rm -rf "$VENV"
    python3 -m venv --system-site-packages "$VENV"
    # Workaround for Arch/CachyOS soname gap if python-aotriton bumped ahead of python-pytorch-opt-rocm
    if [[ ! -e /usr/lib/libaotriton_v2.so.0.13.0 && -e /usr/lib/libaotriton_v2.so.0.15.0 ]]; then
        mkdir -p "$VENV/lib-compat"
        ln -sf /usr/lib/libaotriton_v2.so.0.15.0 "$VENV/lib-compat/libaotriton_v2.so.0.13.0"
        export LD_LIBRARY_PATH="$VENV/lib-compat:${LD_LIBRARY_PATH:-}"
    fi
    "$VENV/bin/python" -m pip install --disable-pip-version-check tokenizers numpy
    cmd_check
}

cmd_check() {
    "$VENV/bin/python" - <<'PY'
import torch, tokenizers, numpy
print("PyTorch:   ", torch.__version__)
print("HIP/ROCm:  ", torch.version.hip)
print("GPU ready: ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device 0:  ", torch.cuda.get_device_name(0))
print("tokenizers:", tokenizers.__version__)
print("numpy:     ", numpy.__version__)
PY
}

cmd_data() {
    cd "$ROOT"
    exec "$VENV/bin/python" scripts/stahni_data.py "$@"
}

cmd_train() {
    local fg=0
    if [[ "${1:-}" == "--fg" ]]; then
        fg=1
        shift
    fi
    mkdir -p "$ROOT/vystup"

    if [[ $fg -eq 1 ]] || ! command -v tmux >/dev/null 2>&1; then
        cd "$ROOT"
        exec "$VENV/bin/python" src/trenuj.py "$@"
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
    local cmd_str="cd $(printf '%q' "$ROOT") && ${ld_prefix}$(printf '%q' "$VENV/bin/python") src/trenuj.py"
    for arg in "$@"; do
        cmd_str+=" $(printf '%q' "$arg")"
    done

    tmux new-session -d -s "$SESSION" "bash -lc $(printf '%q' "$cmd_str")"
    tmux set-option -t "$SESSION" remain-on-exit on >/dev/null
    tmux pipe-pane -t "$SESSION" -o "cat >> $(printf '%q' "$LOG_FILE")"
    echo "GPU training started in tmux session '$SESSION'."
}

cmd_attach() { exec tmux attach-session -t "$SESSION"; }
cmd_stop() { tmux send-keys -t "$SESSION" C-c 2>/dev/null || true; }
cmd_gen() { cd "$ROOT"; exec "$VENV/bin/python" src/generuj.py "$@"; }

cmd_logs() {
    if [[ -f "$LOG_FILE" ]]; then
        tail -n 60 "$LOG_FILE"
    else
        echo "No log file yet."
    fi
}

cmd_status() {
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        local dead
        dead="$(tmux list-panes -t "$SESSION" -F '#{pane_dead}' | head -n1)"
        echo "tmux '$SESSION': $([[ "$dead" == "1" ]] && echo FINISHED || echo RUNNING)"
    else
        echo "tmux '$SESSION': NOT RUNNING"
    fi
    [[ -f "$LOG_FILE" ]] && tail -n 15 "$LOG_FILE"
    [[ -f "$ROOT/vystup/vysledky.csv" ]] && { echo "--- CSV ---"; tail -n 6 "$ROOT/vystup/vysledky.csv"; }
}

case "${1:-help}" in
    setup) shift; cmd_setup "$@" ;;
    check) shift; cmd_check "$@" ;;
    data) shift; cmd_data "$@" ;;
    train) shift; cmd_train "$@" ;;
    attach) shift; cmd_attach "$@" ;;
    logs) shift; cmd_logs "$@" ;;
    status) shift; cmd_status "$@" ;;
    stop) shift; cmd_stop "$@" ;;
    gen) shift; cmd_gen "$@" ;;
    *) usage ;;
esac
