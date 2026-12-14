"""Configuration loader, parameter estimator, WSD LR schedule, and GPU peak FLOPS table."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

CLOUD_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = CLOUD_ROOT.parent
VYSTUP = CLOUD_ROOT / 'vystup'

# Dense BF16 peak TFLOP/s (with FP32 accumulation on consumer/datacenter Tensor Cores)
# Note: GeForce RTX 5090 / 4090 values reflect FP32-accumulate BF16 dense Tensor Core throughput
# (209.5 and 165.2 TFLOP/s respectively), which matches PyTorch standard matmul accumulation.
GPU_PEAK_BF16_TFLOPS: tuple[tuple[str, float], ...] = (
    ('b200', 2250.0),
    ('h200', 989.0),
    ('h100', 989.0),
    ('a100', 312.0),
    ('5090', 209.5),
    ('4090', 165.2),
    ('9070', 115.0),
)

WSD_DECAY_SHAPES = ('1-sqrt', 'linear', 'cosine')

DEFAULTS: dict = {
    'nazev_pokusu': 'cloud_500m_cz',
    'data': {
        'adresar': 'data/corpus_cz',
        'velryba_soubor': '../vanilla/data/bila_velryba.txt',
        'velryba_validace': 0.1,
    },
    'tokenizer': {
        'slovnik': 32768,
    },
    'model': {
        'vrstvy': 24,
        'hlavy': 10,
        'kv_hlavy': 5,
        'sirka': 1280,
        'ffn_sirka': 3584,
        'kontext': 2048,
        'dropout': 0.0,
    },
    'trenink': {
        'kroky': 28600,
        'max_minut': 0,
        'micro_batch': 8,
        'global_batch_tokens': 524288,
        'uceni': 0.0003,
        'min_uceni': 0.00001,
        'zahrati': 600,
        'schedule': 'wsd',
        'wsd_decay_shape': '1-sqrt',
        'decay_frac': 0.15,
        'hq_ratio': 0.90,
        'z_loss_weight': 0.0001,
        'max_grad_norm_skip': 25.0,  # warn above this pre-clip grad norm (0 disables)
        'weight_decay': 0.1,
        'grad_clip': 1.0,
        'grad_checkpointing': False,
        'eval_kazdych': 500,
        'eval_davek': 24,
        'backup_every_minutes': 60,
        'bf16': True,
        'compile': True,
        'resume_from': '',
        'seed': 42,
    },
    'ukazka': {
        'zacatek': 'Kapitán Achab',
        'delka': 250,
        'teplota': 0.8,
        'top_k': 50,
        'top_p': 0.9,
        'penale_opakovani': 1.12,
    },
}


def load_config(path: Path | str) -> dict:
    """Load a cloud TOML configuration file and validate architecture and schedule options."""
    cfg_path = Path(path)
    raw = tomllib.loads(cfg_path.read_text(encoding='utf-8'))
    cfg: dict = {'nazev_pokusu': str(raw.get('nazev_pokusu', DEFAULTS['nazev_pokusu']))}
    for section, defaults in DEFAULTS.items():
        if isinstance(defaults, dict):
            merged = {**defaults, **raw.get(section, {})}
            cfg[section] = merged

    tr = cfg['trenink']
    if 'micro_batch' not in raw.get('trenink', {}) and 'davka' in raw.get('trenink', {}):
        tr['micro_batch'] = tr['davka']

    m = cfg['model']
    if m['sirka'] % m['hlavy'] != 0:
        raise ValueError(f'[model] sirka={m["sirka"]} must be divisible by hlavy={m["hlavy"]}.')
    if m['hlavy'] % m['kv_hlavy'] != 0:
        raise ValueError(f'[model] hlavy={m["hlavy"]} must be divisible by kv_hlavy={m["kv_hlavy"]}.')
    if (m['sirka'] // m['hlavy']) % 2 != 0:
        raise ValueError('[model] head dimension (sirka / hlavy) must be even for RoPE.')

    decay_frac = float(tr['decay_frac'])
    if not (0.0 <= decay_frac < 1.0):
        raise ValueError(f'[trenink] decay_frac={decay_frac} must satisfy 0.0 <= decay_frac < 1.0.')

    schedule = str(tr['schedule']).strip().lower()
    if schedule not in ('wsd', 'cosine'):
        raise ValueError(f'[trenink] schedule={schedule!r} must be "wsd" or "cosine".')
    tr['schedule'] = schedule

    shape = str(tr['wsd_decay_shape']).strip().lower()
    if shape not in WSD_DECAY_SHAPES:
        raise ValueError(f'[trenink] wsd_decay_shape={shape!r} must be one of {WSD_DECAY_SHAPES}.')
    tr['wsd_decay_shape'] = shape

    for key in ('z_loss_weight', 'max_grad_norm_skip'):
        value = float(tr[key])
        if not (math.isfinite(value) and value >= 0.0):
            raise ValueError(f'[trenink] {key}={value} must be a finite number >= 0.0.')
        tr[key] = value

    hq_ratio = float(tr['hq_ratio'])
    if not (0.0 <= hq_ratio <= 1.0):
        raise ValueError(f'[trenink] hq_ratio={hq_ratio} must be in [0.0, 1.0].')

    return cfg


def estimate_params(model_cfg: dict, vocab_size: int) -> tuple[int, int]:
    """Return (total_params, non_emb_params) for MiniGPTPro with tied embeddings/LM head."""
    vrstvy = int(model_cfg['vrstvy'])
    hlavy = int(model_cfg['hlavy'])
    kv_hlavy = int(model_cfg['kv_hlavy'])
    sirka = int(model_cfg['sirka'])
    ffn_sirka = int(model_cfg['ffn_sirka'])

    head_dim = sirka // hlavy
    kv_dim = kv_hlavy * head_dim

    per_block = (
        2 * sirka                    # norm1 + norm2 RMSNorm weights
        + 2 * sirka * sirka          # wq + wo
        + 2 * sirka * kv_dim         # wk + wv
        + 3 * sirka * ffn_sirka      # SwiGLU w_gate + w_up + w_down
    )
    non_emb_params = vrstvy * per_block + sirka  # final RMSNorm weight
    emb_params = int(vocab_size) * sirka         # tokeny.weight tied with hlava.weight
    return emb_params + non_emb_params, non_emb_params


def compute_batch_layout(
    global_batch_tokens: int,
    micro_batch: int,
    kontext: int,
    world_size: int,
) -> tuple[int, int]:
    """Auto-scale grad_accum from global_batch_tokens and world_size; return (grad_accum, tokens_per_step)."""
    per_micro_global = max(1, int(micro_batch) * int(kontext) * max(1, int(world_size)))
    grad_accum = max(1, round(int(global_batch_tokens) / per_micro_global))
    return grad_accum, grad_accum * per_micro_global


def lr_at_step(step: int, tr_cfg: dict) -> tuple[float, str]:
    """Compute (learning_rate, phase) for 0-indexed optimizer step under WSD or cosine schedule."""
    kroky = max(1, int(tr_cfg['kroky']))
    zahrati = max(0, int(tr_cfg['zahrati']))
    uceni = float(tr_cfg['uceni'])
    min_uceni = float(tr_cfg['min_uceni'])
    schedule = str(tr_cfg.get('schedule', 'wsd')).strip().lower()
    decay_frac = float(tr_cfg.get('decay_frac', 0.15))

    step = max(0, min(int(step), kroky - 1))

    if zahrati > 0 and step < zahrati:
        return uceni * (step + 1) / zahrati, 'warmup'

    if schedule == 'wsd':
        decay_steps = max(1, int(round(kroky * decay_frac))) if decay_frac > 0.0 else 0
        decay_start = max(zahrati, kroky - decay_steps)
        if decay_steps == 0 or step < decay_start:
            return uceni, 'stable'
        span = max(1, kroky - decay_start)
        progress = min(1.0, max(0.0, (step - decay_start + 1) / span))
        shape = str(tr_cfg.get('wsd_decay_shape', '1-sqrt')).strip().lower()
        if shape == '1-sqrt':
            factor = 1.0 - math.sqrt(progress)
        elif shape == 'linear':
            factor = 1.0 - progress
        elif shape == 'cosine':
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(f'Unknown wsd_decay_shape {shape!r}; expected one of {WSD_DECAY_SHAPES}.')
        return min_uceni + (uceni - min_uceni) * factor, 'decay'

    span = max(1, kroky - zahrati)
    progress = min(1.0, max(0.0, (step - zahrati + 1) / span))
    lr = min_uceni + (uceni - min_uceni) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr, 'decay'


def lookup_peak_tflops(device_name: str) -> float | None:
    """Lookup dense BF16 peak TFLOP/s for known GPUs via case-insensitive substring match."""
    low = (device_name or '').lower()
    for key, tflops in GPU_PEAK_BF16_TFLOPS:
        if key in low:
            return tflops
    return None
