"""Extract full Czech Wikisource dump + Project Gutenberg Czech books + fresh FineWeb-2 mix,
tokenized with the EXISTING v3 tokenizer (24576 vocab) for continual pretraining from v3!

Outputs into gpu/data/pripravene_v4_lit/:
  - tokenizer.json  (copied from v3 so embeddings match 1:1!)
  - train.bin       (uint16 memmap: literature upsampled 3x + fresh FineWeb-2 ces_Latn)
  - val.bin         (uint16 memmap: held-out Czech literature + web)
  - val_velryba.bin (uint16 memmap: exact 10% tail of bila_velryba.txt)
  - meta.json
"""

import argparse
import bz2
import html
import json
import re
import shutil
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import nastaveni as N
from tokenizer import FastBPETokenizer

RE_COMMENT = re.compile(r'<!--.*?-->', re.S)
RE_REF = re.compile(r'<ref[^>]*>.*?</ref>|<ref[^/]*/>', re.S | re.I)
RE_TAG = re.compile(r'<[^>]+>')
RE_TABLE = re.compile(r'\{\|.*?\|\}', re.S)
RE_TEMPLATE = re.compile(r'\{\{[^{}]*\}\}')
RE_FILE = re.compile(r'\[\[(?:Soubor|File|Image|Obrázek|Kategorie|Category):[^\]]*\]\]', re.I)
RE_LINK_PIPE = re.compile(r'\[\[[^|\]]*\|([^\]]+)\]\]')
RE_LINK = re.compile(r'\[\[([^\]]+)\]\]')
RE_EXT_LINK = re.compile(r'\[https?://\S+\s+([^\]]+)\]|\[https?://\S+\]')
RE_HEADING = re.compile(r'^=+\s*(.*?)\s*=+$', re.M)
RE_BOLD_ITALIC = re.compile(r"'{2,5}")
RE_MULTI_NL = re.compile(r'\n{3,}')
RE_SPACES = re.compile(r'[ \t]{2,}')


def clean_wikisource(raw: str) -> str:
    if not raw or raw.lstrip().upper().startswith(('#REDIRECT', '#PŘESMĚRUJ')):
        return ''
    s = html.unescape(raw).replace('\u00a0', ' ')
    s = RE_COMMENT.sub('', s)
    s = RE_REF.sub('', s)
    s = RE_TABLE.sub('', s)
    for _ in range(4):
        s_new = RE_TEMPLATE.sub('', s)
        if s_new == s:
            break
        s = s_new
    s = RE_FILE.sub('', s)
    s = RE_LINK_PIPE.sub(r'\1', s)
    s = RE_LINK.sub(r'\1', s)
    s = RE_EXT_LINK.sub(r'\1', s)
    s = RE_TAG.sub('', s)
    s = RE_HEADING.sub(r'\1', s)
    s = RE_BOLD_ITALIC.sub('', s)

    lines = []
    for line in s.splitlines():
        line = RE_SPACES.sub(' ', line).strip()
        if not line:
            lines.append('')
            continue
        if line[0] in ('|', '!', '{', '}'):
            continue
        lines.append(line)

    out = RE_MULTI_NL.sub('\n\n', '\n'.join(lines)).strip()
    return out if len(out) >= 250 else ''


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
    ap = argparse.ArgumentParser()
    ap.add_argument('--v3-tok', type=str, default='vystup/2026-12-07_151502_gpu_72m_fineweb_v3/tokenizer.json')
    ap.add_argument('--lit-repeat', type=int, default=3, help='Upsample Czech literature N times relative to web mix')
    ap.add_argument('--fineweb-mb', type=int, default=800, help='Fresh FineWeb-2 Czech MB from shard 2 to mix in')
    ap.add_argument('--out', type=str, default='data/pripravene_v4_lit')
    args = ap.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    lit_dir = ROOT / 'data' / 'literatura'
    lit_dir.mkdir(parents=True, exist_ok=True)

    tok_src = ROOT / args.v3_tok
    shutil.copy(tok_src, out_dir / 'tokenizer.json')
    tok = FastBPETokenizer.nacti(out_dir / 'tokenizer.json')
    eos = tok.eos_id()
    print(f'Loaded v3 tokenizer ({tok.velikost()} tokens)', flush=True)

    # 1) Extract full Czech Wikisource dump (ns 0 = main works, ns 104 = Page scans!)
    ws_bz2 = lit_dir / 'cswikisource-latest-pages-articles.xml.bz2'
    ws_txt = lit_dir / 'cswikisource_clean.txt'
    if not ws_txt.exists() or ws_txt.stat().st_size < 1_000_000:
        print('[1/3] Extracting full Czech Wikisource (ns=0 works + ns=104 proofread pages)...', flush=True)
        t0 = time.time()
        pages = 0
        written = 0
        with bz2.open(ws_bz2, 'rb') as f_in, open(ws_txt, 'w', encoding='utf-8') as f_out:
            keep_ns = False
            for _, elem in ET.iterparse(f_in, events=('end',)):
                tag = elem.tag
                if tag.endswith('}ns') or tag == 'ns':
                    keep_ns = elem.text in ('0', '104')
                elif tag.endswith('}text') or tag == 'text':
                    if keep_ns and elem.text:
                        cleaned = clean_wikisource(elem.text)
                        if cleaned:
                            block = cleaned + '\n\n'
                            f_out.write(block)
                            written += len(block.encode('utf-8'))
                            pages += 1
                            if pages % 10000 == 0:
                                print(f'  extracted {pages:,} pages ({written / 1e6:.1f} MB) in {time.time() - t0:.0f}s', flush=True)
                if tag.endswith('}page') or tag == 'page':
                    elem.clear()
                    keep_ns = False
        print(f'  Czech Wikisource done: {pages:,} pages, {written / 1e6:.1f} MB in {time.time() - t0:.1f}s', flush=True)
    else:
        print(f'[1/3] Reusing {ws_txt} ({ws_txt.stat().st_size / 1e6:.1f} MB)', flush=True)

    # 2) Tokenize Czech literature (Wikisource + 90% Bila velryba)
    print('[2/3] Tokenizing Czech literature (multi-threaded Rust BPE)...', flush=True)
    t0 = time.time()
    velryba_path = (ROOT / '../vanilla/data/bila_velryba.txt').resolve()
    velryba_train_txt, velryba_val_txt = N.rozdel_velrybu(velryba_path, 0.1)

    lit_train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    lit_chars = 0
    val_chars = 0

    lit_train_chunks.append(np.array(tok.encode(velryba_train_txt) + [eos], dtype=np.uint16))
    lit_chars += len(velryba_train_txt)

    ws_size = ws_txt.stat().st_size
    ws_val_cut = int(ws_size * 0.97)
    bytes_read = 0
    buf = []
    buf_len = 0

    def flush_lit(is_val: bool):
        nonlocal lit_chars, val_chars
        if not buf:
            return
        encoded = tok.encode_batch(buf)
        arr = np.array([tid for seq in encoded for tid in seq], dtype=np.uint16)
        ch = sum(len(s) for s in buf)
        if is_val:
            val_chunks.append(arr)
            val_chars += ch
        else:
            lit_train_chunks.append(arr)
            lit_chars += ch
        buf.clear()

    with open(ws_txt, 'r', encoding='utf-8') as f:
        for line in f:
            buf.append(line)
            buf_len += len(line)
            bytes_read += len(line.encode('utf-8'))
            if len(buf) >= 20000 or buf_len >= 8_000_000:
                flush_lit(bytes_read > ws_val_cut)
                buf_len = 0
        flush_lit(bytes_read > ws_val_cut)

    lit_tokens_1x = sum(len(c) for c in lit_train_chunks)
    print(f'  Literature tokenized: {lit_tokens_1x / 1e6:.2f}M tokens ({lit_chars / 1e6:.1f}M chars) in {time.time() - t0:.1f}s', flush=True)

    # 3) Mix in fresh FineWeb-2 from shard 1 (000_00001.parquet, tail end so model sees brand new Czech web text too!)
    print(f'[3/3] Mixing {args.lit_repeat}x Czech literature + {args.fineweb_mb} MB fresh FineWeb-2...', flush=True)
    t0 = time.time()
    train_chunks: list[np.ndarray] = []
    train_chars = 0
    for _ in range(args.lit_repeat):
        train_chunks.extend(lit_train_chunks)
        train_chars += lit_chars

    fw_shard = ROOT / 'data' / 'fineweb2' / 'data' / 'ces_Latn' / 'train' / '000_00001.parquet'
    if not fw_shard.exists():
        fw_shard = ROOT / 'data' / 'fineweb2' / 'data' / 'ces_Latn' / 'train' / '000_00000.parquet'

    fw_written = 0
    fw_target = args.fineweb_mb * 1_000_000
    pf = pq.ParquetFile(fw_shard)
    # Start from second half of shard 1 (unseen during v3!)
    start_rg = max(0, pf.num_row_groups // 2)
    fw_buf = []
    fw_buf_len = 0

    def flush_fw(is_val: bool):
        nonlocal train_chars, val_chars
        if not fw_buf:
            return
        encoded = tok.encode_batch(fw_buf)
        arr = np.array([tid for seq in encoded for tid in seq], dtype=np.uint16)
        ch = sum(len(s) for s in fw_buf)
        if is_val:
            val_chunks.append(arr)
            val_chars += ch
        else:
            train_chunks.append(arr)
            train_chars += ch
        fw_buf.clear()

    for rg in range(start_rg, pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=['text'])
        for val in tbl.column(0).to_pylist():
            if not val or len(val) < 200:
                continue
            txt = html.unescape(val).replace('\u00a0', ' ').replace('\r\n', '\n').strip() + '\n\n'
            fw_buf.append(txt)
            fw_buf_len += len(txt)
            fw_written += len(txt.encode('utf-8'))
            if len(fw_buf) >= 10000 or fw_buf_len >= 8_000_000:
                flush_fw(fw_written > int(fw_target * 0.98))
                fw_buf_len = 0
            if fw_written >= fw_target:
                break
        if fw_written >= fw_target:
            break
    flush_fw(fw_written > int(fw_target * 0.98))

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
        'wikisource_mb': round(ws_size / 1e6, 1),
        'lit_tokens_1x': int(lit_tokens_1x),
        'lit_repeat': args.lit_repeat,
        'fresh_fineweb_mb': round(fw_written / 1e6, 1),
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Done in {time.time() - t0:.1f}s!', flush=True)
    print(f'  train.bin: {n_train / 1e6:.2f}M tok | val.bin: {n_val / 1e6:.2f}M tok | velryba: {n_velryba_val / 1e3:.1f}K tok', flush=True)


if __name__ == '__main__':
    main()
