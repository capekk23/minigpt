"""Download FineWeb-2 (ces_Latn) parquet shard(s) + cleaned Czech Wikipedia (no &nbsp;)
and tokenize into uint16 memmap .bin files in gpu/data/pripravene_v2/.

Usage:
  ./.venv/bin/python scripts/stahni_fineweb.py --shards 1 --max-fineweb-mb 1500 --vocab 16384
  # After deadline, for full scale:
  ./.venv/bin/python scripts/stahni_fineweb.py --shards 25 --max-fineweb-mb 25000 --vocab 16384
"""

import argparse
import html
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import nastaveni as N
from tokenizer import FastBPETokenizer


def write_bin(path: Path, chunks: list[np.ndarray]) -> int:
    total = sum(len(c) for c in chunks)
    arr = np.memmap(path, dtype=np.uint16, mode='w+', shape=(total,))
    pos = 0
    for c in chunks:
        arr[pos:pos + len(c)] = c
        pos += len(c)
    arr.flush()
    return total


def clean_text(s: str) -> str:
    s = html.unescape(s).replace('\u00a0', ' ').replace('\r\n', '\n').replace('\r', '\n')
    return s.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', type=int, default=1, help='Number of FineWeb-2 ces_Latn parquet shards (1..25)')
    ap.add_argument('--max-fineweb-mb', type=int, default=1200, help='Max MB of FineWeb-2 Czech text to use (0 = all in shards)')
    ap.add_argument('--vocab', type=int, default=16384, help='BPE vocabulary size')
    ap.add_argument('--val-ratio', type=float, default=0.01, help='Held-out corpus validation ratio')
    ap.add_argument('--out', type=str, default='data/pripravene_v2', help='Output directory relative to gpu/')
    ap.add_argument('--keep-txt', action='store_true', help='Keep intermediate extracted .txt files')
    args = ap.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    fw_dir = ROOT / 'data' / 'fineweb2'
    fw_dir.mkdir(parents=True, exist_ok=True)

    # 1) Download parquet shard(s) from HuggingFaceFW/fineweb-2 ces_Latn
    parquet_paths = []
    for i in range(args.shards):
        fname = f'data/ces_Latn/train/000_{i:05d}.parquet'
        print(f'[1/4] Downloading FineWeb-2 shard {i + 1}/{args.shards}: {fname} ...', flush=True)
        t0 = time.time()
        local_p = hf_hub_download(
            repo_id='HuggingFaceFW/fineweb-2',
            filename=fname,
            repo_type='dataset',
            local_dir=str(fw_dir),
        )
        print(f'  Ready: {local_p} ({Path(local_p).stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s', flush=True)
        parquet_paths.append(Path(local_p))

    # 2) Extract clean Czech text (FineWeb-2 + cleaned Wiki without &nbsp; + 90% Bila velryba)
    sample_txt = fw_dir / 'tok_sample.txt'
    fw_txt = fw_dir / f'fineweb_ces_{args.max_fineweb_mb}mb.txt'
    max_bytes = args.max_fineweb_mb * 1_000_000 if args.max_fineweb_mb > 0 else float('inf')

    print(f'[2/4] Extracting up to {args.max_fineweb_mb} MB of clean Czech text from FineWeb-2...', flush=True)
    t0 = time.time()
    written = 0
    sample_written = 0
    docs = 0

    with open(fw_txt, 'w', encoding='utf-8') as f_out, open(sample_txt, 'w', encoding='utf-8') as f_samp:
        for p in parquet_paths:
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=4096, columns=['text']):
                for val in batch.column(0).to_pylist():
                    if not val or len(val) < 200:
                        continue
                    txt = clean_text(val)
                    if len(txt) < 200:
                        continue
                    block = txt + '\n\n'
                    b_len = len(block.encode('utf-8'))
                    f_out.write(block)
                    written += b_len
                    docs += 1
                    # Keep 150 MB sample for fast tokenizer training
                    if sample_written < 150_000_000:
                        f_samp.write(block)
                        sample_written += b_len
                    if written >= max_bytes:
                        break
                if written >= max_bytes:
                    break
            if written >= max_bytes:
                break

    print(f'  Extracted {docs:,} docs ({written / 1e6:.1f} MB) in {time.time() - t0:.1f}s', flush=True)

    # Also clean existing Wikipedia file (fixing &nbsp;) if present
    wiki_clean = fw_dir / 'wiki_clean_unescaped.txt'
    wiki_src = ROOT / 'data' / 'wiki' / 'cswiki_clean_250mb.txt'
    wiki_mb = 0.0
    if wiki_src.exists():
        print('  Cleaning existing Wikipedia text (html.unescape)...', flush=True)
        w_txt = clean_text(wiki_src.read_text(encoding='utf-8'))
        wiki_clean.write_text(w_txt, encoding='utf-8')
        wiki_mb = wiki_clean.stat().st_size / 1e6
        # Add 30 MB of wiki to tokenizer sample
        with open(sample_txt, 'a', encoding='utf-8') as f_samp:
            f_samp.write('\n\n' + w_txt[:30_000_000])

    velryba_path = (ROOT / '../vanilla/data/bila_velryba.txt').resolve()
    velryba_train_txt, velryba_val_txt = N.rozdel_velrybu(velryba_path, 0.1)

    # 3) Train custom Rust ByteLevel BPE tokenizer on diverse Czech sample
    print(f'[3/4] Training custom Rust ByteLevel BPE tokenizer (vocab={args.vocab})...', flush=True)
    t0 = time.time()
    tok = FastBPETokenizer.natrenuj_ze_souboru([sample_txt], velikost_slovniku=args.vocab)
    tok.uloz(out_dir / 'tokenizer.json')
    print(f'  Tokenizer trained ({tok.velikost()} tokens) in {time.time() - t0:.1f}s', flush=True)

    # 4) Tokenize into uint16 memmap .bin files
    print('[4/4] Tokenizing corpus into uint16 memmap .bin files...', flush=True)
    t0 = time.time()
    eos = tok.eos_id()

    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    train_chars = 0
    val_chars = 0

    # Add Bila velryba train split (90%)
    ids = tok.encode(velryba_train_txt) + [eos]
    train_chunks.append(np.array(ids, dtype=np.uint16))
    train_chars += len(velryba_train_txt)

    # Stream Wiki + FineWeb-2
    sources = [p for p in (wiki_clean, fw_txt) if p.exists()]
    for src_path in sources:
        f_size = src_path.stat().st_size
        val_cutoff = int(f_size * (1.0 - args.val_ratio))
        bytes_read = 0
        buf = []
        buf_len = 0

        def flush_buf(is_val: bool):
            nonlocal train_chars, val_chars
            if not buf:
                return
            encoded = tok.encode_batch(buf)
            flat = [tid for seq in encoded for tid in seq]
            arr = np.array(flat, dtype=np.uint16)
            chars = sum(len(s) for s in buf)
            if is_val:
                val_chunks.append(arr)
                val_chars += chars
            else:
                train_chunks.append(arr)
                train_chars += chars
            buf.clear()

        with open(src_path, 'r', encoding='utf-8') as f:
            for line in f:
                buf.append(line)
                buf_len += len(line)
                bytes_read += len(line.encode('utf-8'))
                if len(buf) >= 20000 or buf_len >= 8_000_000:
                    flush_buf(bytes_read > val_cutoff)
                    buf_len = 0
            flush_buf(bytes_read > val_cutoff)

    n_train = write_bin(out_dir / 'train.bin', train_chunks)
    n_val = write_bin(out_dir / 'val.bin', val_chunks)
    velryba_val_ids = np.array(tok.encode(velryba_val_txt), dtype=np.uint16)
    n_velryba_val = write_bin(out_dir / 'val_velryba.bin', [velryba_val_ids])

    meta = {
        'vocab_size': tok.velikost(),
        'train_tokens': int(n_train),
        'train_chars': int(train_chars),
        'val_tokens': int(n_val),
        'val_chars': int(val_chars),
        'val_velryba_tokens': int(n_velryba_val),
        'val_velryba_chars': int(len(velryba_val_txt)),
        'fineweb_mb': round(written / 1e6, 1),
        'fineweb_docs': docs,
        'wiki_mb': round(wiki_mb, 1),
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

    if not args.keep_txt:
        for tmp_f in (fw_txt, sample_txt):
            if tmp_f.exists():
                tmp_f.unlink()

    print(f'  Done in {time.time() - t0:.1f}s!', flush=True)
    print(f'  train.bin:       {n_train / 1e6:.2f}M tokens ({train_chars / 1e6:.1f}M chars, {train_chars / n_train:.2f} chars/tok)')
    print(f'  val.bin:         {n_val / 1e6:.2f}M tokens ({val_chars / 1e6:.1f}M chars)')
    print(f'  val_velryba.bin: {n_velryba_val / 1e3:.1f}K tokens ({len(velryba_val_txt) / 1e3:.1f}K chars)')


if __name__ == '__main__':
    main()
