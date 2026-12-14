# MiniGPT Cloud (Multi-GPU DDP Pretraining)

Multi-GPU PyTorch DDP training pipeline for scaling **MiniGPTPro** (`350M` / `500M` / `1B`, context `2048`, custom Czech `32k` BPE) on rented cloud GPUs (e.g., Vast.ai / RunPod `2x-8x RTX 5090` or `H100/B200 SXM`).

Checkpoints (`model.pt` in `bfloat16` + `tokenizer.json`) remain 100% compatible with `SFT/` (`sft.py`, `dpo.py`) and `web/server.py` on `cachyPC`.

## Features

- **Multi-GPU DDP (`torchrun`):** Automatic `grad_accum` scaling from `global_batch_tokens = 524,288` across `1/2/4/8` GPUs, `no_sync()` on gradient accumulation micro-steps, native GQA (`enable_gqa=True` in SDPA), `torch.compile`, BF16 AMP, fused AdamW, auxiliary `z_loss`, multi-rank NaN guard (`checkpoint_prev.pt` preservation), dataset RNG `state_dict` resume, and optional activation checkpointing (`grad_checkpointing = true` in `1b.toml` for 32 GB RTX 5090).
- **WSD Schedule (`1-sqrt`) + Automatic HQ Annealing:** Warmup -> Stable plateau -> `1 - sqrt(progress)` decay (`schedule = "wsd"`, `wsd_decay_shape = "1-sqrt"`, `decay_frac = 0.18` in `500m.toml`), automatically switching batch sampling to `90% hq_shards` + `10% main_shards` during the decay phase.
- **Multiprocess Czech HQ Corpus (`prepare_corpus.py`):** Balanced tokenizer sample, column-pruned `epfml/FineWeb2-HQ` streaming (`--workers` prefetch + `--clean-workers` `ProcessPoolExecutor`, skipping ~95 GB of `embeddings`, `--hq-score 0.50`), `hynky/czech_news_dataset_v2`, clean `wikimedia/wikipedia`, `HuggingFaceFW/finepdfs-edu`, Czech Wikisource, optional private `--extra-hq-dir` (`--extra-hq-repeat 2`), optional gated `BUT-FIT/BUT-LCC` & `BUT-LCC-Instruct` (gracefully skipped on 403), plus `audit_report.json` output. See [DATA_AUDIT.md](DATA_AUDIT.md).
- **Atomic Private HuggingFace Backup (`hf_backup.py`):** Hardlink/copy atomic snapshot staging + background async upload (`checkpoint_last.pt`, `model.pt`, `meta_run.json`, logs) to a private HuggingFace model repo (`private=True`) every 60 minutes (120 min in `1b.toml`), on evals, and on `SIGINT`/`SIGTERM` shutdown.
- **Cloud SFT Prep & Czech Eval Suite:** `scripts/prepare_sft_cloud.py` builds clean 2048-context multi-turn SFT + anti-Wiki/anti-loop DPO datasets; `scripts/eval_czech.py` runs `val_velryba` BPC + 16-prompt Czech evaluation + side-by-side `--compare`.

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
# For 500M on tight disk (~6.3B+ unique HQ tokens, skip extra raw FineWeb-2 shards):
python3 scripts/prepare_corpus.py --preset 500m --fineweb2-shards 0 --out data/corpus_cz

# With private HQ literature (e.g. mlp_eknihy.txt upsampled 2x in hq_shards):
python3 scripts/prepare_corpus.py --preset 500m --fineweb2-shards 0 --extra-hq-dir /tmp/minigpt_extra_hq --out data/corpus_cz

# For 1B (~25B tokens, adds extra FineWeb-2 shards):
python3 scripts/prepare_corpus.py --preset 1b --out data/corpus_cz
```
`prepare_corpus.py` automatically filters any overlap with the `val_velryba` benchmark split and skips gated `BUT-FIT/BUT-LCC*` datasets cleanly if access is not granted yet.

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

### 6. Evaluate, SFT, and deploy trained model back to `cachyPC`
Run Czech evaluation suite (compares `val_velryba` BPC + 16 Czech prompts against `v5_anneal`):
```bash
python3 scripts/eval_czech.py --checkpoint vystup/<run_folder>/model.pt --mode base --out-json vystup/eval_base.json
```
Prepare 2048-context multi-turn Czech SFT + DPO data on the cloud pod (if fine-tuning in the cloud):
```bash
python3 scripts/prepare_sft_cloud.py --out data/sft_cloud
```
Or download `model.pt` and `tokenizer.json` from your private HF repo into `~/minigpt/gpu/vystup/<cloud_run>/` on `cachyPC`, then run `SFT/` (`sft.py`, `dpo.py`) and serve via `web/server.py`.
