"""Tokenize Claude's 3.4 GB HQ Czech corpus (gpu/data/hq_cz/) with the EXACT v5 tokenizer (32768)
and build a weighted ~800M-token annealing dataset in gpu/data/pripravene_v5_anneal/.

Target proportions (~800M tokens total, 1 full high-quality annealing pass):
  - wikipedie_cs.txt    (all ~205M tok, ~25%)
  - mlp_eknihy.txt      (all ~183M tok, ~23%)
  - finepdfs_edu_cs.txt (all ~183M tok, ~23%)
  - v5 replay           (120M tok sampled from pripravene_v5/train.bin, ~15%)
  - czech_pd.txt        (capped at 64M tok, ~8%)
  - titulky_cs.txt      (capped at 40M tok, ~5%)
  - wikiverzita/wikiknihy/wikizpravy/gutenberg (all ~7M tok, ~1%)
"""

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from tokenizer import FastBPETokenizer

SOURCES = [
    ('wikipedie_cs.txt', None),
    ('mlp_eknihy.txt', None),
    ('finepdfs_edu_cs.txt', None),
    ('czech_pd.txt', 64_000_000),
    ('titulky_cs.txt', 40_000_000),
    ('wikiverzita_cs.txt', None),
    ('wikiknihy_cs.txt', None),
    ('wikizpravy_cs.txt', None),
    ('gutenberg_cs.txt', None),
]
REPLAY_TOKENS = 120_000_000


def write_bin(path: Path, chunks: list[np.ndarray]) -> int:
    total = sum(len(c) for c in chunks)
    arr = np.memmap(path, dtype=np.uint16, mode='w+', shape=(total,))
    pos = 0
    for c in chunks:
        arr[pos:pos + len(c)] = c
        pos += len(c)
    arr.flush()
    return total


def main():
    hq_dir = ROOT / 'data' / 'hq_cz'
    v5_dir = ROOT / 'data' / 'pripravene_v5'
    out_dir = ROOT / 'data' / 'pripravene_v5_anneal'
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy(v5_dir / 'tokenizer.json', out_dir / 'tokenizer.json')
    shutil.copy(v5_dir / 'val_velryba.bin', out_dir / 'val_velryba.bin')
    v5_meta = json.loads((v5_dir / 'meta.json').read_text(encoding='utf-8'))

    tok = FastBPETokenizer.nacti(out_dir / 'tokenizer.json')
    print(f'Loaded v5 tokenizer ({tok.velikost()} tokens)', flush=True)

    t0 = time.time()
    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    train_chars = 0
    val_chars = 0
    per_source = {}

    for fname, max_tok in SOURCES:
        p = hq_dir / fname
        if not p.exists():
            print(f'  - missing {fname}, skipping', flush=True)
            continue
        fsize = p.stat().st_size
        val_cut = int(fsize * 0.99)
        src_tok = 0
        src_val_tok = 0
        bread = 0
        buf = []
        blen = 0

        def flush(is_val: bool):
            nonlocal src_tok, src_val_tok, train_chars, val_chars
            if not buf:
                return
            arr = np.array([tid for seq in tok.encode_batch(buf) for tid in seq], dtype=np.uint16)
            ch = sum(len(s) for s in buf)
            if is_val:
                val_chunks.append(arr)
                val_chars += ch
                src_val_tok += len(arr)
            else:
                if max_tok is not None and src_tok + len(arr) > max_tok:
                    keep = max(0, max_tok - src_tok)
                    if keep > 0:
                        arr = arr[:keep]
                        ch = int(ch * (keep / max(1, len(arr))))
                    else:
                        buf.clear()
                        return
                train_chunks.append(arr)
                train_chars += ch
                src_tok += len(arr)
            buf.clear()

        with open(p, 'r', encoding='utf-8') as f:
            for line in f:
                buf.append(line)
                blen += len(line)
                bread += len(line.encode('utf-8'))
                if len(buf) >= 20000 or blen >= 8_000_000:
                    flush(bread > val_cut)
                    blen = 0
                    if max_tok is not None and src_tok >= max_tok and bread <= val_cut:
                        # Jump to validation tail
                        break
            flush(bread > val_cut)

        per_source[fname] = int(src_tok)
        print(f'  + {fname:<22} {src_tok / 1e6:6.2f}M train tok | {src_val_tok / 1e6:.2f}M val tok', flush=True)

    # Add replay tokens sampled evenly from pripravene_v5/train.bin (FineWeb-2 + Czech News)
    v5_train = np.memmap(v5_dir / 'train.bin', dtype=np.uint16, mode='r')
    n_slices = 120
    slice_len = REPLAY_TOKENS // n_slices
    step = (len(v5_train) - slice_len) // n_slices
    replay_tok = 0
    for i in range(n_slices):
        s = i * step
        chunk = np.array(v5_train[s:s + slice_len], dtype=np.uint16)
        train_chunks.append(chunk)
        replay_tok += len(chunk)
    train_chars += int(replay_tok * (v5_meta['train_chars'] / v5_meta['train_tokens']))
    per_source['v5_replay'] = int(replay_tok)
    print(f'  + {"v5_replay":<22} {replay_tok / 1e6:6.2f}M train tok', flush=True)

    print('Writing train.bin and val.bin...', flush=True)
    n_train = write_bin(out_dir / 'train.bin', train_chunks)
    n_val = write_bin(out_dir / 'val.bin', val_chunks)

    meta = {
        'vocab_size': tok.velikost(),
        'train_tokens': int(n_train),
        'train_chars': int(train_chars),
        'val_tokens': int(n_val),
        'val_chars': int(val_chars),
        'val_velryba_tokens': int(v5_meta['val_velryba_tokens']),
        'val_velryba_chars': int(v5_meta['val_velryba_chars']),
        'sources_tokens': per_source,
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Done in {time.time() - t0:.1f}s! train={n_train / 1e6:.1f}M tok, val={n_val / 1e6:.2f}M tok', flush=True)


if __name__ == '__main__':
    main()
