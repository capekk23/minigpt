"""Build mega ~3.2B-token Czech pretraining corpus for 175M model (vocab=32768) in gpu/data/pripravene_v5/:
  - Czech Wikisource (full dump, ~195 MB classic Czech literature, upsampled 3x)
  - hynky/czech_news_dataset_v2 (5 shards, ~1.2 GB edited Czech journalism)
  - FineWeb-2 ces_Latn (~10 GB diverse Czech web from local shards 0 & 1)
  - 90% train split of bila_velryba.txt (10% tail kept as val_velryba.bin benchmark)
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
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import nastaveni as N
from tokenizer import FastBPETokenizer

WS_URL = 'https://dumps.wikimedia.org/cswikisource/latest/cswikisource-latest-pages-articles.xml.bz2'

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


def clean_ws(raw: str) -> str:
    if not raw or raw.lstrip().upper().startswith(('#REDIRECT', '#PŘESMĚRUJ')):
        return ''
    s = html.unescape(raw).replace('\u00a0', ' ')
    s = RE_COMMENT.sub('', s)
    s = RE_REF.sub('', s)
    s = RE_TABLE.sub('', s)
    for _ in range(4):
        s2 = RE_TEMPLATE.sub('', s)
        if s2 == s:
            break
        s = s2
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
        elif line[0] not in ('|', '!', '{', '}'):
            lines.append(line)
    out = RE_MULTI_NL.sub('\n\n', '\n'.join(lines)).strip()
    return out if len(out) >= 250 else ''


def clean_plain(s: str) -> str:
    return html.unescape(s).replace('\u00a0', ' ').replace('\r\n', '\n').replace('\r', '\n').strip()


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
    ap.add_argument('--vocab', type=int, default=32768)
    ap.add_argument('--news-shards', type=int, default=5)
    ap.add_argument('--fineweb-mb', type=int, default=10000)
    ap.add_argument('--lit-repeat', type=int, default=3)
    ap.add_argument('--out', type=str, default='data/pripravene_v5')
    args = ap.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / 'data' / 'tmp_v5'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sample_txt = tmp_dir / 'tok_sample.txt'

    # 1) Czech Wikisource (literature)
    print('[1/5] Downloading & extracting Czech Wikisource...', flush=True)
    t0 = time.time()
    ws_bz2 = tmp_dir / 'cswikisource.xml.bz2'
    ws_txt = tmp_dir / 'cswikisource.txt'
    req = urllib.request.Request(WS_URL, headers={'User-Agent': 'MiniGPT-Czech-Edu/1.0'})
    with urllib.request.urlopen(req, timeout=60) as resp, open(ws_bz2, 'wb') as out_f:
        shutil.copyfileobj(resp, out_f)
    ws_bytes = 0
    with bz2.open(ws_bz2, 'rb') as fin, open(ws_txt, 'w', encoding='utf-8') as fout:
        keep = False
        for _, elem in ET.iterparse(fin, events=('end',)):
            tag = elem.tag
            if tag.endswith('}ns') or tag == 'ns':
                keep = elem.text in ('0', '104')
            elif tag.endswith('}text') or tag == 'text':
                if keep and elem.text:
                    c = clean_ws(elem.text)
                    if c:
                        blk = c + '\n\n'
                        fout.write(blk)
                        ws_bytes += len(blk.encode('utf-8'))
            if tag.endswith('}page') or tag == 'page':
                elem.clear()
                keep = False
    ws_bz2.unlink(missing_ok=True)
    print(f'  Wikisource ready: {ws_bytes / 1e6:.1f} MB in {time.time() - t0:.1f}s', flush=True)

    # 2) Czech News Dataset v2
    print(f'[2/5] Downloading {args.news_shards} shards of hynky/czech_news_dataset_v2...', flush=True)
    t0 = time.time()
    api = HfApi()
    news_files = sorted(f for f in api.list_repo_files('hynky/czech_news_dataset_v2', repo_type='dataset')
                        if f.startswith('data/train-') and f.endswith('.parquet'))[:args.news_shards]
    news_txt = tmp_dir / 'czech_news.txt'
    news_bytes = 0
    news_docs = 0
    with open(news_txt, 'w', encoding='utf-8') as fout:
        for nf in news_files:
            lp = hf_hub_download('hynky/czech_news_dataset_v2', nf, repo_type='dataset', local_dir=str(tmp_dir / 'news'))
            tbl = pq.read_table(lp, columns=['headline', 'brief', 'content'])
            for row in tbl.to_pylist():
                parts = [clean_plain(row.get(k) or '') for k in ('headline', 'brief', 'content')]
                txt = '\n'.join(p for p in parts if p)
                if len(txt) >= 200:
                    blk = txt + '\n\n'
                    fout.write(blk)
                    news_bytes += len(blk.encode('utf-8'))
                    news_docs += 1
    shutil.rmtree(tmp_dir / 'news', ignore_errors=True)
    print(f'  Czech News ready: {news_docs:,} articles ({news_bytes / 1e6:.1f} MB) in {time.time() - t0:.1f}s', flush=True)

    # 3) Build balanced 220 MB sample for training custom 32k BPE tokenizer
    print(f'[3/5] Training custom Rust ByteLevel BPE tokenizer (vocab={args.vocab})...', flush=True)
    t0 = time.time()
    fw_shards = sorted((ROOT / 'data' / 'fineweb2' / 'data' / 'ces_Latn' / 'train').glob('*.parquet'))
    with open(sample_txt, 'w', encoding='utf-8') as fs:
        fs.write(ws_txt.read_text(encoding='utf-8')[:60_000_000] + '\n\n')
        fs.write(news_txt.read_text(encoding='utf-8')[:60_000_000] + '\n\n')
        fw_samp = 0
        for sp in fw_shards:
            pf = pq.ParquetFile(sp)
            for batch in pf.iter_batches(batch_size=2048, columns=['text']):
                for val in batch.column(0).to_pylist():
                    if val and len(val) >= 200:
                        blk = clean_plain(val) + '\n\n'
                        fs.write(blk)
                        fw_samp += len(blk.encode('utf-8'))
                        if fw_samp >= 100_000_000:
                            break
                if fw_samp >= 100_000_000:
                    break
            if fw_samp >= 100_000_000:
                break

    tok = FastBPETokenizer.natrenuj_ze_souboru([sample_txt], velikost_slovniku=args.vocab)
    tok.uloz(out_dir / 'tokenizer.json')
    sample_txt.unlink(missing_ok=True)
    eos = tok.eos_id()
    print(f'  Tokenizer trained ({tok.velikost()} tokens) in {time.time() - t0:.1f}s', flush=True)

    # 4) Tokenize Wikisource + Czech News + Bila velryba train + 10 GB FineWeb-2
    print('[4/5] Tokenizing mega Czech corpus (multi-threaded Rust BPE)...', flush=True)
    t0 = time.time()
    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    train_chars = 0
    val_chars = 0

    velryba_path = (ROOT / '../vanilla/data/bila_velryba.txt').resolve()
    velryba_train_txt, velryba_val_txt = N.rozdel_velrybu(velryba_path, 0.1)
    train_chunks.append(np.array(tok.encode(velryba_train_txt) + [eos], dtype=np.uint16))
    train_chars += len(velryba_train_txt)

    def tok_file(path: Path, val_frac: float, repeat: int = 1):
        nonlocal train_chars, val_chars
        fsize = path.stat().st_size
        cutoff = int(fsize * (1.0 - val_frac))
        local_train = []
        local_chars = 0
        bread = 0
        buf = []
        blen = 0

        def flush(is_val: bool):
            nonlocal local_chars, val_chars
            if not buf:
                return
            arr = np.array([tid for seq in tok.encode_batch(buf) for tid in seq], dtype=np.uint16)
            ch = sum(len(s) for s in buf)
            if is_val:
                val_chunks.append(arr)
                val_chars += ch
            else:
                local_train.append(arr)
                local_chars += ch
            buf.clear()

        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                buf.append(line)
                blen += len(line)
                bread += len(line.encode('utf-8'))
                if len(buf) >= 20000 or blen >= 8_000_000:
                    flush(bread > cutoff)
                    blen = 0
            flush(bread > cutoff)

        for _ in range(repeat):
            train_chunks.extend(local_train)
            train_chars += local_chars
        return sum(len(a) for a in local_train)

    ws_tok = tok_file(ws_txt, 0.02, repeat=args.lit_repeat)
    print(f'  Wikisource tokenized: {ws_tok / 1e6:.1f}M tok (×{args.lit_repeat})', flush=True)
    news_tok = tok_file(news_txt, 0.01, repeat=1)
    print(f'  Czech News tokenized: {news_tok / 1e6:.1f}M tok', flush=True)

    # FineWeb-2 streaming directly from local parquet shards (zero huge .txt!)
    fw_target = args.fineweb_mb * 1_000_000
    fw_written = 0
    fw_tok_total = 0
    fw_buf = []
    fw_blen = 0

    def flush_fw(is_val: bool):
        nonlocal train_chars, val_chars, fw_tok_total
        if not fw_buf:
            return
        arr = np.array([tid for seq in tok.encode_batch(fw_buf) for tid in seq], dtype=np.uint16)
        ch = sum(len(s) for s in fw_buf)
        if is_val:
            val_chunks.append(arr)
            val_chars += ch
        else:
            train_chunks.append(arr)
            train_chars += ch
            fw_tok_total += len(arr)
        fw_buf.clear()

    for sp in fw_shards:
        pf = pq.ParquetFile(sp)
        for batch in pf.iter_batches(batch_size=4096, columns=['text']):
            for val in batch.column(0).to_pylist():
                if not val or len(val) < 200:
                    continue
                txt = clean_plain(val) + '\n\n'
                fw_buf.append(txt)
                fw_blen += len(txt)
                fw_written += len(txt.encode('utf-8'))
                if len(fw_buf) >= 12000 or fw_blen >= 8_000_000:
                    flush_fw(fw_written > int(fw_target * 0.995))
                    fw_blen = 0
                    if fw_written % (1000 * 1_000_000) < 12_000_000:
                        print(f'  FineWeb-2 tokenized {fw_written / 1e6:.0f}/{args.fineweb_mb} MB ({fw_tok_total / 1e6:.0f}M tok)...', flush=True)
                if fw_written >= fw_target:
                    break
            if fw_written >= fw_target:
                break
        if fw_written >= fw_target:
            break
    flush_fw(fw_written > int(fw_target * 0.995))

    print('[5/5] Writing memmap .bin files...', flush=True)
    n_train = write_bin(out_dir / 'train.bin', train_chunks)
    n_val = write_bin(out_dir / 'val.bin', val_chunks)
    velryba_val_ids = np.array(tok.encode(velryba_val_txt), dtype=np.uint16)
    n_velryba_val = write_bin(out_dir / 'val_velryba.bin', [velryba_val_ids])

    shutil.rmtree(tmp_dir, ignore_errors=True)

    meta = {
        'vocab_size': tok.velikost(),
        'train_tokens': int(n_train),
        'train_chars': int(train_chars),
        'val_tokens': int(n_val),
        'val_chars': int(val_chars),
        'val_velryba_tokens': int(n_velryba_val),
        'val_velryba_chars': int(len(velryba_val_txt)),
        'wikisource_mb': round(ws_bytes / 1e6, 1),
        'czech_news_mb': round(news_bytes / 1e6, 1),
        'fineweb_mb': round(fw_written / 1e6, 1),
        'lit_repeat': args.lit_repeat,
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'ALL DONE in {time.time() - t0:.1f}s!', flush=True)
    print(f'  train.bin: {n_train / 1e6:.1f}M tok ({train_chars / 1e6:.0f}M chars, {train_chars / n_train:.2f} ch/tok)', flush=True)
    print(f'  val.bin:   {n_val / 1e6:.2f}M tok | val_velryba.bin: {n_velryba_val / 1e3:.1f}K tok', flush=True)


if __name__ == '__main__':
    main()
