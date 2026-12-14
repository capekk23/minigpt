#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=== MiniGPT Cloud Environment Setup ==="
python3 --version
command -v torchrun >/dev/null 2>&1 || echo "[warn] torchrun not found in PATH yet"

echo "Checking/installing data & HuggingFace dependencies (preserving container PyTorch)..."
python3 - <<'PY'
import importlib
import subprocess
import sys

pkgs = [
    ("numpy", "numpy"),
    ("tokenizers", "tokenizers"),
    ("pyarrow", "pyarrow"),
    ("huggingface_hub", "huggingface_hub"),
    ("hf_transfer", "hf_transfer"),
    ("fsspec", "fsspec"),
]
missing = []
for mod, pkg in pkgs:
    try:
        importlib.import_module(mod)
    except ImportError:
        missing.append(pkg)

if missing:
    print("Installing missing packages:", ", ".join(missing), flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *missing])
else:
    print("All required Python packages already installed.", flush=True)

try:
    import numpy  # noqa: F401
    import pyarrow.parquet  # noqa: F401
    import tokenizers  # noqa: F401
    import huggingface_hub  # noqa: F401
    import fsspec  # noqa: F401
except Exception as exc:
    import numpy
    major = int(str(numpy.__version__).split(".", 1)[0])
    print(f"[warn] Data stack import failed with numpy {numpy.__version__}: {exc}", flush=True)
    if major < 2:
        print("Pinning pyarrow<20 for numpy 1.x compatibility (preserving container PyTorch)...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", "pyarrow<20"])
        importlib.invalidate_caches()
        import pyarrow.parquet  # noqa: F401
    else:
        raise
PY

echo ""
echo "=== Hardware & PyTorch Check ==="
python3 - <<'PY'
import os
import torch
import torch.nn.functional as F

print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | HIP: {torch.version.hip}")
n = torch.cuda.device_count()
print(f"Visible GPUs: {n}")
for i in range(n):
    props = torch.cuda.get_device_properties(i)
    print(f"  [{i}] {props.name} | {props.total_memory / 1e9:.1f} GB VRAM | CC {props.major}.{props.minor}")

if n > 0:
    q = torch.randn(2, 4, 128, 64, device="cuda:0", dtype=torch.bfloat16)
    k = torch.randn(2, 4, 128, 64, device="cuda:0", dtype=torch.bfloat16)
    v = torch.randn(2, 4, 128, 64, device="cuda:0", dtype=torch.bfloat16)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print(f"BF16 SDPA check passed: output shape={tuple(out.shape)}, dtype={out.dtype}")
else:
    print("[warn] No CUDA GPUs detected.")

has_token = bool(os.environ.get("HF_TOKEN", "").strip())
print(f"HF_TOKEN set: {'yes' if has_token else 'no'}")
if has_token:
    try:
        from huggingface_hub import HfApi
        who = HfApi(token=os.environ["HF_TOKEN"]).whoami()
        print(f"HF auth valid for account: {who.get('name', 'unknown')}")
    except Exception as exc:
        print(f"[warn] HF auth check failed: {type(exc).__name__}: {exc}")
PY

echo ""
echo "Setup complete. Recommended env:"
echo "  export HF_HUB_ENABLE_HF_TRANSFER=1"
echo "  export HF_TOKEN=hf_..."
echo "  export HF_REPO=<your-hf-username>/minigpt-cz-cloud-ckpt"
echo "Cloud root: $CLOUD_ROOT"
