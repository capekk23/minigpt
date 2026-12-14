# MiniGPT Cloud (Multi-GPU DDP Pretraining)

Multi-GPU PyTorch DDP training pipeline for scaling **MiniGPTPro** (`350M` / `500M` / `1B`, context `2048`, custom Czech `32k` BPE) on rented cloud GPUs (e.g., Vast.ai / RunPod `2x-8x RTX 5090` or `H100/B200 SXM`).

Checkpoints (`model.pt` in `bfloat16` + `tokenizer.json`) remain 100% compatible with `SFT/` (`sft.py`, `dpo.py`) and `web/server.py` on `cachyPC`.

## Features

- **Multi-GPU DDP (`torchrun`):** Automatic `grad_accum` scaling from `global_batch_tokens = 524,288` across `1/2/4/8` GPUs, `no_sync()` on gradient accumulation micro-steps, `torch.compile`, BF16 AMP, fused AdamW, and optional activation checkpointing (`grad_checkpointing = true` in `1b.toml` for 32 GB RTX 5090).
- **WSD Schedule + Automatic HQ Annealing:** Warmup -> Stable plateau -> 15% Linear Decay (`schedule = "wsd"`, `decay_frac = 0.15`), automatically switching batch sampling to `90% hq_shards` + `10% main_shards` during the decay phase.
- **Column-pruned `epfml/FineWeb2-HQ` streaming:** Streams only `text`, `quality_score`, and `language_score` from the 90 Czech shards, skipping ~95 GB of unused `embeddings`, combined with `hynky/czech_news_dataset_v2`, clean `wikimedia/wikipedia` (footer sections stripped), `HuggingFaceFW/finepdfs-edu`, and Czech Wikisource.
- **Atomic Private HuggingFace Backup (`hf_backup.py`):** Hardlink/copy atomic snapshot staging + background async upload to a private HuggingFace model repo (`private=True`) every 60 minutes, on evals, and on `SIGINT`/`SIGTERM` shutdown.

---

## Quick Start on a Cloud Pod

### 1. Clone and verify environment
```bash
git clone https://github.com/capekk23/minigpt.git
cd minigpt/cloud
./scripts/setup_cloud.sh
```

Set HuggingFace credentials (never commit tokens):
```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_TOKEN="hf_your_write_token"
export HF_REPO="capekk23/minigpt-cz-cloud-ckpt"   # private repo, auto-created if missing
```

### 2. Run the 10-minute smoke test (~$0.23 / ~5 CZK)
Measures steady-state `tok/s`, `TFLOP/s`, `MFU %`, peak VRAM, and projected full-run cost:
```bash
./smoke_test.sh --hourly-usd 1.354
```
To also test streaming data prep, `val_velryba BPC` evaluation, and private HF backup upload:
```bash
./smoke_test.sh --with-data --hourly-usd 1.354
```

### 3. Prepare the full Czech pretraining corpus
Run inside `tmux` (streams `FineWeb2-HQ` without embeddings into `data/corpus_cz/`):
```bash
# For 350M or 500M (~10-15B tokens):
python3 scripts/prepare_corpus.py --preset 500m --out data/corpus_cz

# For 1B (~25B tokens, adds extra FineWeb-2 shards):
python3 scripts/prepare_corpus.py --preset 1b --out data/corpus_cz
```
Optional: pass `--extra-hq-dir /path/to/hq_cz` (e.g. if you copy `mlp_eknihy.txt`); `prepare_corpus.py` automatically filters any overlap with the `val_velryba` benchmark split.

### 4. Launch full DDP training inside `tmux`
```bash
tmux new -s minigpt-cloud
NGPUS=$(python3 -c "import torch; print(torch.cuda.device_count())")
torchrun --standalone --nproc_per_node="$NGPUS" src/train_ddp.py configs/500m.toml \
  --hf-repo "$HF_REPO" \
  --hourly-usd 1.354
```
Detach from `tmux` with `Ctrl+B` then `D`. Stop cleanly any time with `Ctrl+C` (`SIGINT`) — `checkpoint_last.pt` is saved atomically and flushed to HF before exit.

### 5. Resume after pod interruption or on a new host
Local resume:
```bash
torchrun --standalone --nproc_per_node="$NGPUS" src/train_ddp.py --resume vystup/<run_folder> --hf-repo "$HF_REPO"
```
Resume from private HuggingFace repo on a brand-new pod:
```bash
torchrun --standalone --nproc_per_node="$NGPUS" src/train_ddp.py --resume-hf "$HF_REPO"
```

### 6. Deploy trained base model back to `cachyPC`
Download `model.pt` and `tokenizer.json` from your private HF repo into `~/minigpt/gpu/vystup/<cloud_run>/` on `cachyPC`, then run `SFT/` (`sft.py`, `dpo.py`) and serve via `web/server.py`.
