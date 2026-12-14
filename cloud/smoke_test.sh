#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONFIGS="500m 1b"
MINUTES="2.0"
HOURLY_USD=""
WITH_DATA=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --configs)
      CONFIGS="$2"
      shift 2
      ;;
    --minutes)
      MINUTES="$2"
      shift 2
      ;;
    --hourly-usd)
      HOURLY_USD="$2"
      shift 2
      ;;
    --with-data)
      WITH_DATA=1
      shift
      ;;
    -h|--help)
      echo "Usage: ./smoke_test.sh [--configs '500m 1b'] [--minutes 2.0] [--hourly-usd 1.354] [--with-data]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

NGPUS=$(python3 - <<'PY'
import torch
print(max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1)
PY
)

COST_ARGS=()
if [[ -n "$HOURLY_USD" ]]; then
  COST_ARGS=(--hourly-usd "$HOURLY_USD")
fi

echo "=== MiniGPT Cloud Smoke Test ($NGPUS process(es), ${MINUTES} min/config) ==="
for cfg in $CONFIGS; do
  cfg_file="configs/${cfg}.toml"
  if [[ ! -f "$cfg_file" ]]; then
    echo "Missing config: $cfg_file" >&2
    exit 1
  fi
  echo ""
  echo "--- Synthetic benchmark: $cfg_file ---"
  torchrun --standalone --nproc_per_node="$NGPUS" src/train_ddp.py "$cfg_file" \
    --synthetic \
    --max-minutes "$MINUTES" \
    "${COST_ARGS[@]}"
done

if [[ "$WITH_DATA" -eq 1 ]]; then
  echo ""
  echo "--- Real-data + eval + HF backup smoke test ---"
  python3 scripts/prepare_corpus.py --preset smoke --out data/corpus_smoke

  TMP_TOML="/tmp/minigpt_smoke_real_$$.toml"
  python3 - <<PY
import re
from pathlib import Path
txt = Path("configs/500m.toml").read_text(encoding="utf-8")
txt = re.sub(r'(?m)^adresar\s*=\s*"[^"]*"', 'adresar = "data/corpus_smoke"', txt)
txt = re.sub(r'(?m)^nazev_pokusu\s*=\s*"[^"]*"', 'nazev_pokusu = "cloud_smoke_real"', txt)
txt = re.sub(r'(?m)^kroky\s*=\s*\d+', 'kroky = 20', txt)
txt = re.sub(r'(?m)^eval_kazdych\s*=\s*\d+', 'eval_kazdych = 10', txt)
txt = re.sub(r'(?m)^eval_davek\s*=\s*\d+', 'eval_davek = 4', txt)
Path("$TMP_TOML").write_text(txt, encoding="utf-8")
PY

  HF_ARGS=()
  if [[ -n "${HF_REPO:-}" && -n "${HF_TOKEN:-}" ]]; then
    HF_ARGS=(--hf-repo "$HF_REPO")
  fi

  torchrun --standalone --nproc_per_node="$NGPUS" src/train_ddp.py "$TMP_TOML" \
    --max-minutes "$MINUTES" \
    --out-dir "vystup/smoke_real_$(date +%Y%m%d_%H%M%S)" \
    "${HF_ARGS[@]}" \
    "${COST_ARGS[@]}"
  rm -f "$TMP_TOML"
fi

echo ""
echo "=== Smoke test finished successfully ==="
