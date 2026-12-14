"""Multi-GPU DDP training loop for MiniGPTPro with WSD schedule, HQ decay mixing, and private HF backups."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import signal
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

SRC_DIR = Path(__file__).resolve().parent
CLOUD_ROOT = SRC_DIR.parent
REPO_ROOT = CLOUD_ROOT.parent
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(REPO_ROOT / 'gpu' / 'src'))

from config import (  # noqa: E402
    VYSTUP,
    compute_batch_layout,
    estimate_params,
    load_config,
    lookup_peak_tflops,
    lr_at_step,
)
from dataset import ShardedTokenDataset, SyntheticTokenDataset  # noqa: E402
from hf_backup import HFBackupManager, restore_from_hf  # noqa: E402
from model import SDPA_GQA, MiniGPTPro, pocet_parametru  # noqa: E402
from tokenizer import FastBPETokenizer  # noqa: E402

LINE_WIDTH = 90
CZK_PER_USD = 22.70
MAX_CONSECUTIVE_NONFINITE = 5
EXIT_NONFINITE = 3


def fmt_time(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f'{h}:{m:02d}:{sec:02d}' if h else f'{m}:{sec:02d}'


def fmt_params(n: int) -> str:
    if n >= 1e9:
        return f'{n / 1e9:.3f}B'
    if n >= 1e6:
        return f'{n / 1e6:.1f}M'
    return f'{n / 1e3:.0f}K'


def atomic_torch_save(obj: dict, path: Path) -> None:
    """Write checkpoint via temporary file and atomic os.replace to protect concurrent backups."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_save(obj: dict, path: Path) -> None:
    """Write strict JSON atomically (non-finite floats become null)."""
    clean = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in obj.items()}
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(clean, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def strip_state_prefixes(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for k, v in state.items():
        while k.startswith(('_orig_mod.', 'module.')):
            if k.startswith('_orig_mod.'):
                k = k[len('_orig_mod.'):]
            elif k.startswith('module.'):
                k = k[len('module.'):]
        cleaned[k] = v
    return cleaned


def resolve_data_dir(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand = (CLOUD_ROOT / p).resolve()
    if cand.exists():
        return cand
    return (REPO_ROOT / p).resolve()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Multi-GPU DDP training for MiniGPTPro')
    ap.add_argument('config', nargs='?', default=None, help='Path to TOML config (e.g. configs/500m.toml)')
    ap.add_argument('--resume', type=str, default=None, help='Local output directory to resume from')
    ap.add_argument('--resume-hf', type=str, default=None, help='Private HF repo "<owner>/<repo>" to restore and resume from')
    ap.add_argument('--hf-repo', type=str, default=None, help='Private HF repo "<owner>/<repo>" for periodic backups')
    ap.add_argument('--max-minutes', type=float, default=None, help='Override max_minut from config')
    ap.add_argument('--max-steps', type=int, default=None, help='Override kroky from config')
    ap.add_argument('--micro-batch', type=int, default=None, help='Override micro_batch from config')
    ap.add_argument('--grad-checkpointing', dest='grad_checkpointing', action='store_true', default=None)
    ap.add_argument('--no-grad-checkpointing', dest='grad_checkpointing', action='store_false')
    ap.add_argument('--no-compile', action='store_true', help='Disable torch.compile')
    ap.add_argument('--synthetic', action='store_true', help='Use synthetic in-memory batches (smoke/speed test)')
    ap.add_argument('--hourly-usd', type=float, default=None, help='Pod hourly USD price for full-run cost projection')
    ap.add_argument('--out-dir', type=str, default=None, help='Explicit output directory')
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    rank = int(os.environ.get('RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_ddp = world_size > 1
    is_master = rank == 0

    device_pref = os.environ.get('MINIGPT_DEVICE', 'auto').strip().lower()
    if device_pref != 'cpu' and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        backend = 'nccl'
    else:
        device = torch.device('cpu')
        backend = 'gloo'

    if is_ddp:
        dist.init_process_group(backend=backend)

    hf_backup: HFBackupManager | None = None
    try:
        run_training(args, rank, world_size, local_rank, is_ddp, is_master, device)
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def run_training(
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    local_rank: int,
    is_ddp: bool,
    is_master: bool,
    device: torch.device,
) -> None:
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')

    resume_dir = Path(args.resume).resolve() if args.resume else None
    slozka: Path | None = None

    if args.out_dir:
        slozka = Path(args.out_dir).resolve()
    elif resume_dir is not None:
        slozka = resume_dir
    elif args.resume_hf:
        if is_master:
            safe_repo = re.sub(r'[^\w\-]+', '-', args.resume_hf).strip('-') or 'hf_resume'
            slozka = VYSTUP / f'{datetime.now():%Y-%m-%d_%H%M%S}_{safe_repo}'
        if is_ddp:
            holder = [str(slozka) if slozka else '']
            dist.broadcast_object_list(holder, src=0)
            slozka = Path(holder[0])
        if is_master:
            print(f'Restoring checkpoint from private HF repo {args.resume_hf} -> {slozka} ...', flush=True)
            restore_from_hf(args.resume_hf, slozka)
        if is_ddp:
            dist.barrier()

    cfg_path: Path | None = Path(args.config).resolve() if args.config else None
    if cfg_path is None and slozka is not None and (slozka / 'nastaveni.toml').exists():
        cfg_path = slozka / 'nastaveni.toml'
    if cfg_path is None:
        raise ValueError('Provide a config TOML path or --resume / --resume-hf with nastaveni.toml.')

    cfg = load_config(cfg_path)
    d, m, tr, uk = cfg['data'], cfg['model'], cfg['trenink'], cfg['ukazka']

    if args.max_minutes is not None:
        tr['max_minut'] = float(args.max_minutes)
    if args.max_steps is not None:
        tr['kroky'] = int(args.max_steps)
    if args.micro_batch is not None:
        tr['micro_batch'] = int(args.micro_batch)
    if args.grad_checkpointing is not None:
        tr['grad_checkpointing'] = bool(args.grad_checkpointing)
    if args.no_compile:
        tr['compile'] = False

    if slozka is None:
        if is_master:
            nazev = re.sub(r'[^\w\-]+', '-', cfg['nazev_pokusu']).strip('-') or 'cloud'
            suffix = '_synthetic' if args.synthetic else ''
            slozka = VYSTUP / f'{datetime.now():%Y-%m-%d_%H%M%S}_{nazev}{suffix}'
        if is_ddp:
            holder = [str(slozka) if slozka else '']
            dist.broadcast_object_list(holder, src=0)
            slozka = Path(holder[0])

    if is_master:
        slozka.mkdir(parents=True, exist_ok=True)
        if not (slozka / 'nastaveni.toml').exists():
            shutil.copy2(cfg_path, slozka / 'nastaveni.toml')
    if is_ddp:
        dist.barrier()

    log_path = slozka / 'prubeh.txt'

    def log(text: str = '') -> None:
        if is_master:
            print(text, flush=True)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(text + '\n')

    seed = int(tr['seed'])
    torch.manual_seed(seed + rank)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed + rank)

    K = int(m['kontext'])
    micro_batch = int(tr['micro_batch'])
    grad_accum, tok_per_step = compute_batch_layout(
        int(tr['global_batch_tokens']),
        micro_batch,
        K,
        world_size,
    )
    use_bf16 = bool(tr['bf16'] and device.type == 'cuda')
    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()

    tok: FastBPETokenizer | None = None
    val_data: np.memmap | None = None
    velryba_data: np.memmap | None = None
    corpus_tpc = 0.25
    velryba_tpc = 0.25

    if args.synthetic:
        vocab_size = int(cfg['tokenizer']['slovnik'])
        dataset = SyntheticTokenDataset(K, vocab_size=vocab_size, rank=rank, seed=seed)
    else:
        data_dir = resolve_data_dir(d['adresar'])
        tok_candidates = [slozka / 'tokenizer.json', data_dir / 'tokenizer.json']
        tok_path = next((p for p in tok_candidates if p.exists()), None)
        if tok_path is None:
            raise FileNotFoundError(
                f'Missing tokenizer.json in {slozka} or {data_dir}. Run cloud/scripts/prepare_corpus.py first.'
            )
        tok = FastBPETokenizer.nacti(tok_path)
        vocab_size = tok.velikost()
        if is_master and not (slozka / 'tokenizer.json').exists():
            shutil.copy2(tok_path, slozka / 'tokenizer.json')

        dataset = ShardedTokenDataset(
            data_dir=data_dir,
            kontext=K,
            rank=rank,
            world_size=world_size,
            seed=seed,
            hq_ratio=float(tr['hq_ratio']),
        )

        meta_path = data_dir / 'meta.json'
        meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
        val_path = data_dir / 'val.bin'
        velryba_path = data_dir / 'val_velryba.bin'
        if val_path.exists() and val_path.stat().st_size > 2 * (K + 2):
            val_data = np.memmap(val_path, dtype=np.uint16, mode='r')
            if meta.get('val_chars', 0) > 0:
                corpus_tpc = meta['val_tokens'] / meta['val_chars']
            else:
                sample_ids = val_data[:min(len(val_data), 100_000)].tolist()
                corpus_tpc = len(sample_ids) / max(1, len(tok.decode(sample_ids)))
        if velryba_path.exists() and velryba_path.stat().st_size > 2 * (K + 2):
            velryba_data = np.memmap(velryba_path, dtype=np.uint16, mode='r')
            if meta.get('val_velryba_chars', 0) > 0:
                velryba_tpc = meta['val_velryba_tokens'] / meta['val_velryba_chars']
            else:
                sample_ids = velryba_data[:min(len(velryba_data), 100_000)].tolist()
                velryba_tpc = len(sample_ids) / max(1, len(tok.decode(sample_ids)))

    raw_model = MiniGPTPro(vocab_size, **m).to(device)
    raw_model.grad_checkpointing = bool(tr['grad_checkpointing'])
    total_params = pocet_parametru(raw_model)
    est_total, non_emb_params = estimate_params(m, vocab_size)
    if est_total != total_params and is_master:
        print(f'[note] parameter count mismatch: est={est_total}, actual={total_params}', flush=True)

    matice = [p for p in raw_model.parameters() if p.dim() >= 2]
    ostatni = [p for p in raw_model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {'params': matice, 'weight_decay': float(tr['weight_decay'])},
            {'params': ostatni, 'weight_decay': 0.0},
        ],
        lr=float(tr['uceni']),
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == 'cuda'),
    )

    nejlepsi = {'val_bpc': float('inf'), 'velryba_bpc': float('inf'), 'krok': 0}
    start_krok = 1
    resumed_from_msg = None
    skipped_steps = 0

    resume_ckpt_path = slozka / 'checkpoint_last.pt'
    if (resume_dir is not None or args.resume_hf) and resume_ckpt_path.exists():
        ck = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(strip_state_prefixes({k: v.float() for k, v in ck['stav'].items()}))
        if 'opt' in ck:
            opt.load_state_dict(ck['opt'])
        start_krok = int(ck['krok']) + 1
        nejlepsi = ck.get('nejlepsi', nejlepsi)
        skipped_steps = int(ck.get('skipped_steps', 0))
        resumed_from_msg = f'Resumed from {resume_ckpt_path.name} at step {ck["krok"]} (best val_bpc {nejlepsi["val_bpc"]:.3f})'
        ds_states = ck.get('dataset_states') or {}
        saved_world = ck.get('world_size')
        if saved_world == world_size and rank in ds_states:
            exact = dataset.load_state_dict(ds_states[rank])
            resumed_from_msg += '; data RNG restored' if exact else '; data RNG reseeded'
        else:
            dataset.reseed(int(ck['krok']))
            why = f'world_size {saved_world} -> {world_size}' if ds_states else 'no saved state'
            resumed_from_msg += f'; data RNG reseeded ({why})'
    elif tr.get('resume_from', '').strip():
        rp = Path(tr['resume_from'].strip())
        if not rp.is_absolute():
            rp = (CLOUD_ROOT / rp).resolve()
        if not rp.exists():
            raise FileNotFoundError(f'resume_from checkpoint does not exist: {rp}')
        ck = torch.load(rp, map_location=device, weights_only=False)
        raw_model.load_state_dict(strip_state_prefixes({k: v.float() for k, v in ck['stav'].items()}))
        resumed_from_msg = f'Initialized weights from {rp}'

    train_model: torch.nn.Module = raw_model
    if tr['compile'] and device.type == 'cuda':
        train_model = torch.compile(train_model)
    if is_ddp:
        train_model = DDP(train_model, device_ids=[local_rank] if device.type == 'cuda' else None)

    hf_repo = (args.hf_repo or os.environ.get('HF_REPO', '') or (args.resume_hf or '')).strip()
    hf_backup: HFBackupManager | None = None
    if is_master and hf_repo and not args.synthetic:
        hf_backup = HFBackupManager(repo_id=hf_repo, local_stage_dir=slozka / '.hf_stage')

    gpu_name = torch.cuda.get_device_name(local_rank) if device.type == 'cuda' else 'CPU'
    peak_per_gpu = lookup_peak_tflops(gpu_name) if device.type == 'cuda' else None

    log('=' * LINE_WIDTH)
    log(f'  MiniGPT Pro Cloud (DDP) - {cfg["nazev_pokusu"]}')
    log('=' * LINE_WIDTH)
    if device.type == 'cuda':
        backend_str = f'ROCm {torch.version.hip}' if torch.version.hip else f'CUDA {torch.version.cuda}'
        peak_note = f', peak ~{peak_per_gpu:.1f} TFLOP/s/GPU' if peak_per_gpu else ''
        log(f'Hardware:  {world_size}x {gpu_name} ({backend_str}, {"bf16" if use_bf16 else "fp32"}{peak_note})')
    else:
        log(f'Hardware:  {world_size}x CPU ({torch.get_num_threads()} threads/rank)')
    log(f'Data:      {dataset.summary()}')
    log(f'Attention: {"native GQA (SDPA enable_gqa)" if SDPA_GQA else "repeat_interleave fallback"}')
    log(
        f'Model:     {m["vrstvy"]}L x {m["sirka"]}d (FFN {m["ffn_sirka"]}), '
        f'{m["hlavy"]}H/{m["kv_hlavy"]}KV, ctx {K}, vocab {vocab_size} -> '
        f'{fmt_params(total_params)} total ({fmt_params(non_emb_params)} non-emb)'
    )
    log(
        f'Batching:  micro_batch={micro_batch} x grad_accum={grad_accum} x world={world_size} x ctx={K} '
        f'= {tok_per_step:,} tok/step'
    )
    log(
        f'Schedule:  {tr["schedule"].upper()} kroky={tr["kroky"]:,}, lr={tr["uceni"]:g}->{tr["min_uceni"]:g}, '
        f'warmup={tr["zahrati"]}, decay_frac={tr["decay_frac"]}, decay_shape={tr["wsd_decay_shape"]}, '
        f'z_loss={tr["z_loss_weight"]:g}, grad_ckpt={tr["grad_checkpointing"]}, compile={tr["compile"]}'
    )
    if hf_backup is not None:
        log(f'HF Backup: private repo "{hf_repo}" every {tr["backup_every_minutes"]} min and on eval/exit')
    if resumed_from_msg:
        log(f'Resume:    {resumed_from_msg}')
    log('')

    stop_state = {'requested': False}

    def _on_signal(signum, _frame):
        del signum
        stop_state['requested'] = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def to_device_pair(x_np: np.ndarray, y_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        xt = torch.from_numpy(x_np)
        yt = torch.from_numpy(y_np)
        if device.type == 'cuda':
            xt = xt.pin_memory().to(device, non_blocking=True)
            yt = yt.pin_memory().to(device, non_blocking=True)
        return xt, yt

    @torch.no_grad()
    def evaluate(arr: np.memmap, tok_per_char: float, max_batches: int | None) -> tuple[float, float]:
        raw_model.eval()
        total_loss = 0.0
        total_elems = 0
        eval_b = max(1, micro_batch)
        if max_batches is None:
            n_win = max(1, (len(arr) - 1) // K)
            for i in range(0, n_win, eval_b):
                end = min(i + eval_b, n_win)
                starts = [j * K for j in range(i, end)]
                x_np = np.stack([arr[s:s + K] for s in starts]).astype(np.int64)
                y_np = np.stack([arr[s + 1:s + 1 + K] for s in starts]).astype(np.int64)
                xt, yt = to_device_pair(x_np, y_np)
                with amp_ctx:
                    _, loss = raw_model(xt, yt)
                total_loss += float(loss.item()) * yt.numel()
                total_elems += yt.numel()
        else:
            eval_rng = np.random.default_rng(12345)
            max_start = max(1, len(arr) - K - 1)
            for _ in range(max_batches):
                ix = eval_rng.integers(0, max_start, size=(eval_b,))
                x_np = np.stack([arr[s:s + K] for s in ix]).astype(np.int64)
                y_np = np.stack([arr[s + 1:s + 1 + K] for s in ix]).astype(np.int64)
                xt, yt = to_device_pair(x_np, y_np)
                with amp_ctx:
                    _, loss = raw_model(xt, yt)
                total_loss += float(loss.item()) * yt.numel()
                total_elems += yt.numel()
        raw_model.train()
        avg_loss = total_loss / max(1, total_elems)
        bpc = avg_loss / math.log(2.0) * tok_per_char
        return avg_loss, bpc

    def save_best_model(krok: int, val_bpc: float, velryba_bpc: float) -> None:
        stav_bf16 = {k: v.detach().to(torch.bfloat16).cpu() for k, v in raw_model.state_dict().items()}
        atomic_torch_save(
            {
                'stav': stav_bf16,
                'model': m,
                'velikost_slovniku': vocab_size,
                'krok': krok,
                'val_bpc': val_bpc,
                'velryba_bpc': velryba_bpc,
                'dtype': 'bfloat16',
            },
            slozka / 'model.pt',
        )

    def gather_dataset_states() -> dict[int, dict]:
        """Collect every rank's sampler state; collective, so all ranks must call it together."""
        local = dataset.state_dict()
        if not is_ddp:
            return {0: local}
        gathered: list = [None] * world_size
        dist.all_gather_object(gathered, local)
        return dict(enumerate(gathered))

    def save_resume_checkpoint(krok: int, ds_states: dict[int, dict]) -> None:
        if not all(bool(torch.isfinite(p).all()) for p in raw_model.parameters()):
            log(f'[WARN] non-finite model weights at step {krok}, keeping previous checkpoint_last.pt')
            return
        atomic_torch_save(
            {
                'stav': {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                'opt': opt.state_dict(),
                'krok': krok,
                'nejlepsi': nejlepsi,
                'dataset_states': ds_states,
                'world_size': world_size,
                'skipped_steps': skipped_steps,
            },
            slozka / 'checkpoint_last.pt',
        )

    def preserve_previous_checkpoint() -> None:
        """Hardlink the current checkpoint_last.pt to checkpoint_prev.pt before an abort save."""
        last = slozka / 'checkpoint_last.pt'
        prev = slozka / 'checkpoint_prev.pt'
        if not last.exists():
            return
        try:
            prev.unlink(missing_ok=True)
            os.link(last, prev)
        except OSError as exc:
            log(f'[WARN] could not preserve previous checkpoint: {exc}')

    def mfu_percent(tok_s: float) -> float | None:
        if not peak_per_gpu:
            return None
        return 100.0 * (6.0 * non_emb_params * tok_s / 1e12) / (peak_per_gpu * world_size)

    def write_run_meta(step: int, tok_s: float) -> None:
        if not is_master:
            return
        atomic_json_save(
            {
                'step': step,
                'tokens_seen': step * tok_per_step,
                'val_bpc': last_eval['val_bpc'],
                'val_velryba_bpc': last_eval['val_velryba_bpc'],
                'steady_tok_s': tok_s,
                'mfu_pct': mfu_percent(tok_s),
                'peak_vram_gb': (
                    torch.cuda.max_memory_allocated(device) / 1e9 if device.type == 'cuda' else 0.0
                ),
                'skipped_steps': skipped_steps,
                'hf_uploads': hf_backup.completed_uploads if hf_backup is not None else 0,
                'hf_last_error': hf_backup.last_error if hf_backup is not None else None,
            },
            slozka / 'meta_run.json',
        )

    def trigger_hf_backup(krok: int, reason: str) -> None:
        if hf_backup is None:
            return
        files = {
            'checkpoint_last.pt': slozka / 'checkpoint_last.pt',
            'nastaveni.toml': slozka / 'nastaveni.toml',
            'prubeh.txt': slozka / 'prubeh.txt',
        }
        if (slozka / 'tokenizer.json').exists():
            files['tokenizer.json'] = slozka / 'tokenizer.json'
        if (slozka / 'model.pt').exists():
            files['model.pt'] = slozka / 'model.pt'
        if (slozka / 'meta_run.json').exists():
            files['meta_run.json'] = slozka / 'meta_run.json'
        hf_backup.upload_async(files, commit_message=f'{cfg["nazev_pokusu"]} step {krok} ({reason})')

    def generate_sample(prompt_text: str, length: int, seed_val: int = 0) -> str:
        if tok is None:
            return ''
        prompt_ids = tok.encode(prompt_text)
        g = torch.Generator(device=device).manual_seed(seed_val)
        with amp_ctx:
            out_ids = raw_model.generuj(
                prompt_ids,
                length,
                teplota=float(uk['teplota']),
                top_k=int(uk['top_k']),
                top_p=float(uk['top_p']),
                penale_opakovani=float(uk['penale_opakovani']),
                generator=g,
            )
        return tok.decode(out_ids)

    start_time = time.time()
    max_s = float(tr['max_minut']) * 60.0 if float(tr['max_minut']) > 0 else float('inf')
    backup_every_s = float(tr['backup_every_minutes']) * 60.0 if float(tr['backup_every_minutes']) > 0 else float('inf')
    last_backup_t = start_time
    t_window = start_time

    total_steps = int(tr['kroky'])
    steady_warmup = min(5, max(1, total_steps // 4))
    steady_start_t: float | None = None
    steady_tokens = 0
    last_phase: str | None = None

    loss_acc = 0.0
    loss_cnt = 0
    krok = start_krok - 1
    interrupted = False
    aborted = False
    consecutive_nonfinite = 0
    window_steps = 0
    last_finite_loss = float('nan')
    last_eval: dict[str, float | None] = {'val_bpc': None, 'val_velryba_bpc': None}
    z_loss_weight = float(tr['z_loss_weight'])
    grad_norm_warn = float(tr['max_grad_norm_skip'])

    def steady_rate() -> float:
        if steady_start_t is not None and steady_tokens > 0:
            return steady_tokens / max(time.time() - steady_start_t, 1e-6)
        done = max(1, krok - start_krok + 1) * tok_per_step
        return done / max(time.time() - start_time, 1e-6)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    train_model.train()

    for step_idx in range(start_krok, total_steps + 1):
        krok = step_idx
        lr, phase = lr_at_step(krok - 1, tr)
        for pg in opt.param_groups:
            pg['lr'] = lr

        if phase != last_phase:
            if last_phase is not None:
                hq_note = f' (HQ annealing ratio={tr["hq_ratio"]:.2f})' if (phase == 'decay' and dataset.has_hq) else ''
                log(f'  >>> Phase transition at step {krok}: {last_phase} -> {phase}{hq_note}')
            last_phase = phase

        use_hq_phase = (phase == 'decay')
        opt.zero_grad(set_to_none=True)
        step_loss_t = torch.zeros((), device=device, dtype=torch.float32)

        for micro in range(grad_accum):
            x_np, y_np = dataset.sample_batch(micro_batch, use_hq_phase=use_hq_phase)
            xt, yt = to_device_pair(x_np, y_np)
            sync_ctx = train_model.no_sync() if (is_ddp and micro < grad_accum - 1) else nullcontext()
            with sync_ctx:
                with amp_ctx:
                    ce_loss, total_loss = train_model(
                        xt, yt, z_loss_weight=z_loss_weight, return_logits=False
                    )
                (total_loss / grad_accum).backward()
            # Log pure cross-entropy so train and val BPC stay comparable.
            with torch.no_grad():
                step_loss_t.add_(ce_loss.float(), alpha=1.0 / grad_accum)
            del ce_loss, total_loss

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(tr['grad_clip'])))
        step_loss = float(step_loss_t.item())

        finite_flag = torch.tensor(
            [1 if (math.isfinite(step_loss) and math.isfinite(grad_norm)) else 0],
            device=device,
            dtype=torch.int32,
        )
        if is_ddp:
            dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
        all_finite = bool(finite_flag.item())

        if all_finite:
            consecutive_nonfinite = 0
            if grad_norm_warn > 0.0 and grad_norm > grad_norm_warn:
                log(f'  [WARN] large grad norm {grad_norm:.1f} at step {krok} (clipped to {tr["grad_clip"]})')
            opt.step()
        else:
            consecutive_nonfinite += 1
            skipped_steps += 1
            opt.zero_grad(set_to_none=True)
            log(f'  [WARN] non-finite loss/grad at step {krok}, skipping step')

        if is_ddp:
            loss_t = torch.tensor(step_loss, device=device, dtype=torch.float64)
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            step_loss = float(loss_t.item()) / world_size

        window_steps += 1
        if all_finite:
            loss_acc += step_loss
            loss_cnt += 1
            last_finite_loss = step_loss

        if consecutive_nonfinite > MAX_CONSECUTIVE_NONFINITE:
            aborted = True
            krok -= consecutive_nonfinite  # last step that actually updated the weights
            log(
                f'\n[ERROR] {consecutive_nonfinite} consecutive non-finite steps. '
                f'Aborting; last good step is {krok}.'
            )
            if not args.synthetic:
                ds_states = gather_dataset_states()
                if is_master:
                    preserve_previous_checkpoint()
                    save_resume_checkpoint(krok, ds_states)
            break

        if krok > start_krok - 1 + steady_warmup:
            if steady_start_t is None:
                steady_start_t = time.time()
            else:
                steady_tokens += tok_per_step

        # Synchronize stop/time-limit flags across all ranks so NCCL never deadlocks
        local_flags = torch.tensor(
            [
                1 if stop_state['requested'] else 0,
                1 if (is_master and (time.time() - start_time >= max_s)) else 0,
            ],
            device=device,
            dtype=torch.int32,
        )
        if is_ddp:
            dist.all_reduce(local_flags, op=dist.ReduceOp.MAX)
        sig_stop = bool(local_flags[0].item())
        time_stop = bool(local_flags[1].item())

        should_log = (krok % 25 == 0) or (krok in (5, 10)) or sig_stop or time_stop or (krok == total_steps)
        if should_log:
            now = time.time()
            dt = max(now - t_window, 1e-6)
            tok_s = (window_steps * tok_per_step) / dt
            tflops = 6.0 * non_emb_params * tok_s / 1e12
            mfu_str = f' ({100.0 * tflops / (peak_per_gpu * world_size):.1f}% MFU)' if peak_per_gpu else ''
            vram_str = (
                f' | vram {torch.cuda.max_memory_allocated(device) / 1e9:.1f}G'
                if device.type == 'cuda'
                else ''
            )
            elapsed = now - start_time
            steady_dt = (now - steady_start_t) if steady_start_t else elapsed
            rate_tok_s = (steady_tokens / steady_dt) if (steady_start_t and steady_tokens > 0 and steady_dt > 1.0) else tok_s
            rem_tokens = max(0, (total_steps - krok) * tok_per_step)
            eta_s = rem_tokens / max(rate_tok_s, 1.0)
            cost_str = ''
            if args.hourly_usd is not None:
                proj_h = (total_steps * tok_per_step) / max(rate_tok_s, 1.0) / 3600.0
                proj_usd = proj_h * args.hourly_usd
                cost_str = f' | proj {proj_h:.1f}h (${proj_usd:.0f} / {proj_usd * CZK_PER_USD:.0f} Kč)'

            log(
                f'  step {krok:5d}/{total_steps} [{phase:6s}] | '
                f'loss {loss_acc / loss_cnt if loss_cnt else float("nan"):.3f} | '
                f'gn {grad_norm:.2f} | lr {lr:.2e} | {tok_s / 1e3:.1f}k tok/s | '
                f'{tflops:.1f} TFLOP/s{mfu_str}{vram_str} | {fmt_time(elapsed)} | eta {fmt_time(eta_s)}{cost_str}'
            )
            loss_acc = 0.0
            loss_cnt = 0
            window_steps = 0
            t_window = now

        eval_every = int(tr['eval_kazdych'])
        is_eval = (
            (not args.synthetic and eval_every > 0 and krok % eval_every == 0)
            or (not args.synthetic and krok == total_steps)
            or sig_stop
            or time_stop
        )
        need_periodic_backup = (hf_backup is not None) and ((time.time() - last_backup_t) >= backup_every_s)
        if is_ddp:
            b_flag = torch.tensor([1 if need_periodic_backup else 0], device=device, dtype=torch.int32)
            dist.broadcast(b_flag, src=0)
            need_periodic_backup = bool(b_flag.item())

        if is_eval or need_periodic_backup:
            if is_ddp:
                dist.barrier()
            ds_states = gather_dataset_states()
            if is_master:
                if is_eval and not args.synthetic:
                    if val_data is not None:
                        v_loss, v_bpc = evaluate(val_data, corpus_tpc, max_batches=int(tr['eval_davek']))
                    else:
                        v_loss, v_bpc = last_finite_loss, last_finite_loss / math.log(2.0) * corpus_tpc
                    if velryba_data is not None:
                        w_loss, w_bpc = evaluate(velryba_data, velryba_tpc, max_batches=None)
                    else:
                        w_loss, w_bpc = float('nan'), float('nan')

                    flag = ''
                    if v_bpc < nejlepsi['val_bpc']:
                        nejlepsi.update(val_bpc=v_bpc, velryba_bpc=w_bpc, krok=krok)
                        save_best_model(krok, v_bpc, w_bpc)
                        flag = ' *best'

                    save_resume_checkpoint(krok, ds_states)
                    last_eval['val_bpc'] = v_bpc
                    last_eval['val_velryba_bpc'] = w_bpc
                    write_run_meta(krok, steady_rate())
                    w_str = f' | val_velryba BPC {w_bpc:.3f} (loss {w_loss:.3f})' if not math.isnan(w_bpc) else ''
                    log(f'\n  [EVAL step {krok}] val_corpus BPC {v_bpc:.3f} (loss {v_loss:.3f}){w_str}{flag}')
                    sample_txt = generate_sample(uk['zacatek'], int(uk['delka']), seed_val=0)
                    if sample_txt:
                        log('    ' + sample_txt.replace('\n', '\n    ') + '\n')
                    trigger_hf_backup(krok, 'eval')
                    last_backup_t = time.time()
                else:
                    if not args.synthetic:
                        save_resume_checkpoint(krok, ds_states)
                        reason = 'signal' if sig_stop else ('max_minutes' if time_stop else 'periodic')
                        trigger_hf_backup(krok, reason)
                        last_backup_t = time.time()
            if is_ddp:
                dist.barrier()
            t_window = time.time()

        if sig_stop:
            interrupted = True
            log('\nStop signal received. Checkpoint saved cleanly.')
            break
        if time_stop:
            log(f'\nReached max_minut = {tr["max_minut"]}. Stopping cleanly.')
            break

    total_elapsed = time.time() - start_time
    if steady_start_t is not None and steady_tokens > 0:
        avg_tok_s = steady_tokens / max(time.time() - steady_start_t, 1e-6)
    else:
        avg_tok_s = (max(1, krok - start_krok + 1) * tok_per_step) / max(total_elapsed, 1e-6)
    avg_tflops = 6.0 * non_emb_params * avg_tok_s / 1e12
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == 'cuda' else 0.0

    # Recover the last eval results when this session ran no eval of its own (e.g. early abort).
    meta_file = slozka / 'meta_run.json'
    if is_master and last_eval['val_bpc'] is None and resume_dir is not None and meta_file.exists():
        try:
            previous = json.loads(meta_file.read_text(encoding='utf-8'))
            last_eval.update({k: previous.get(k) for k in last_eval})
        except (OSError, ValueError):
            pass
    write_run_meta(krok, avg_tok_s)

    if is_master and hf_backup is not None:
        reason = 'nonfinite_abort' if aborted else 'final'
        trigger_hf_backup(krok, reason)
        log('Flushing pending HuggingFace backup...')
        hf_backup.flush(timeout=600.0)
        write_run_meta(krok, avg_tok_s)  # refresh upload counters after the flush

    if is_master:
        log('=' * LINE_WIDTH)
        log(f'  Summary: {cfg["nazev_pokusu"]} ({krok:,}/{total_steps:,} steps in {fmt_time(total_elapsed)})')
        log(
            f'  Steady throughput: {avg_tok_s / 1e3:.1f}k tok/s | {avg_tflops:.1f} TFLOP/s'
            + (f' ({100.0 * avg_tflops / (peak_per_gpu * world_size):.1f}% MFU)' if peak_per_gpu else '')
            + (f' | Peak VRAM: {peak_vram_gb:.2f} GB' if device.type == 'cuda' else '')
        )
        full_hours = (total_steps * tok_per_step) / max(avg_tok_s, 1.0) / 3600.0
        if args.hourly_usd is not None:
            full_usd = full_hours * args.hourly_usd
            log(
                f'  Full-run projection ({total_steps:,} steps = {total_steps * tok_per_step / 1e9:.2f}B tok): '
                f'{full_hours:.1f} h | ${full_usd:.2f} (~{full_usd * CZK_PER_USD:.0f} Kč)'
            )
        else:
            log(
                f'  Full-run projection ({total_steps:,} steps = {total_steps * tok_per_step / 1e9:.2f}B tok): '
                f'{full_hours:.1f} h'
            )
        if not args.synthetic:
            log(
                f'  Best checkpoint step {nejlepsi["krok"]}: val_corpus BPC {nejlepsi["val_bpc"]:.3f}, '
                f'val_velryba BPC {nejlepsi["velryba_bpc"]:.3f}'
            )
        log('=' * LINE_WIDTH)

        if not args.synthetic:
            VYSTUP.mkdir(parents=True, exist_ok=True)  # --out-dir may live elsewhere
            csv_path = VYSTUP / 'vysledky.csv'
            header = [
                'started', 'experiment', 'layers', 'heads', 'kv_heads', 'dim', 'ffn_dim', 'context',
                'vocab', 'params', 'steps', 'tokens_B', 'minutes', 'best_step',
                'val_corpus_bpc', 'val_velryba_bpc', 'folder',
            ]
            row = [
                datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M'),
                cfg['nazev_pokusu'] + (' (aborted)' if aborted else ' (stopped)' if interrupted else ''),
                m['vrstvy'], m['hlavy'], m['kv_hlavy'], m['sirka'], m['ffn_sirka'], K,
                vocab_size, total_params, krok, f'{krok * tok_per_step / 1e9:.3f}',
                f'{total_elapsed / 60.0:.1f}', nejlepsi['krok'],
                f'{nejlepsi["val_bpc"]:.3f}', f'{nejlepsi["velryba_bpc"]:.3f}', slozka.name,
            ]
            new_csv = not csv_path.exists()
            with open(csv_path, 'a', encoding='utf-8-sig' if new_csv else 'utf-8', newline='') as f:
                w = csv.writer(f, delimiter=';')
                if new_csv:
                    w.writerow(header)
                w.writerow(row)

    if is_ddp:
        dist.barrier()
    if aborted:
        sys.exit(EXIT_NONFINITE)


if __name__ == '__main__':
    main()
