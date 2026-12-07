"""Download and prepare Czech corpus (MLP books + Czech Wikipedia) and tokenize to memmap .bin files.

Outputs into gpu/data/pripravene/:
  - tokenizer.json
  - train.bin       (uint16 token IDs)
  - val.bin         (uint16 token IDs, held-out corpus)
  - val_velryba.bin (uint16 token IDs, exact 10% tail of bila_velryba.txt for BPC comparison)
  - meta.json       (stats: chars, tokens, chars_per_token for accurate BPC)
"""

import argparse
import bz2
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import nastaveni as N
from tokenizer import FastBPETokenizer

WIKI_URL = 'https://dumps.wikimedia.org/cswiki/latest/cswiki-latest-pages-articles.xml.bz2'

# Public-domain Czech literature TXT editions from Městská knihovna v Praze (mlp.cz)
MLP_TITLES = [
    # Direct MLP catalog IDs (scraped for .txt link automatically)
    '4430883',  # Bílá velryba (only train 90% used; 10% tail is held-out benchmark)
    '4178114',  # Karel Čapek - R.U.R.
    '4178122',  # Karel Čapek - Válka s mloky
    '4178111',  # Karel Čapek - Krakatit
    '4178118',  # Karel Čapek - Továrna na absolutno
    '4178102',  # Karel Čapek - Bílá nemoc
    '4178112',  # Karel Čapek - Povídky z jedné kapsy
    '4178113',  # Karel Čapek - Povídky z druhé kapsy
    '4178106',  # Karel Čapek - Hordubal
    '4178110',  # Karel Čapek - Povětroň
    '4178109',  # Karel Čapek - Obyčejný život
    '4178105',  # Karel Čapek - Dášeňka
    '4178103',  # Karel Čapek - Boží muka
    '4178121',  # Karel Čapek - Trapné povídky
    '4409982',  # Božena Němcová - Babička
    '4410002',  # Jan Neruda - Povídky malostranské
    '4409986',  # Karel Jaromír Erben - Kytice
    '4409996',  # Alois Jirásek - Staré pověsti české
    '4409994',  # Jaroslav Hašek - Osudy dobrého vojáka Švejka
    '4410018',  # Karel Poláček - Bylo nás pět
    '4410025',  # Vladislav Vančura - Rozmarné léto
    '4410024',  # Vladislav Vančura - Marketa Lazarová
    '4409991',  # Viktor Dyk - Krysař
    '4409997',  # Franz Kafka - Proměna
    '4409998',  # Franz Kafka - Proces
    '4410004',  # Karel Hynek Mácha - Máj
    '4410015',  # Jaroslav Vrchlický - Noc na Karlštejně
    '4410010',  # Svatopluk Čech - Nový epochální výlet pana Broučka
    '4409992',  # Ignát Herrmann - U snědeného krámu
    '4409984',  # Jakub Arbes - Svatý Xaverius
    '4409985',  # Jakub Arbes - Newtonův mozek
    '4409995',  # Alois Jirásek - Psohlavci
    '4410000',  # Ladislav Klíma - Utrpení knížete Sternenhocha
    '4410012',  # Ivan Olbracht - Nikola Šuhaj loupežník
]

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

STOP_SECTIONS = (
    '== Reference ==', '== Odkazy ==', '== Externí odkazy ==',
    '== Související články ==', '== Literatura ==', '== Poznámky ==',
)


def clean_wikitext(raw: str) -> str:
    if not raw or raw.lstrip().upper().startswith(('#REDIRECT', '#PŘESMĚRUJ')):
        return ''
    for sec in STOP_SECTIONS:
        idx = raw.find(sec)
        if idx != -1:
            raw = raw[:idx]
    s = RE_COMMENT.sub('', raw)
    s = RE_REF.sub('', s)
    s = RE_TABLE.sub('', s)
    # Iteratively strip nested templates (up to 4 levels)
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
        if line[0] in ('|', '!', '*', '#', ':', ';', '{', '}'):
            continue
        if len(line) < 25 and not line.endswith(('.', '!', '?')):
            continue
        lines.append(line)

    out = RE_MULTI_NL.sub('\n\n', '\n'.join(lines)).strip()
    return out if len(out) >= 300 else ''


def fetch_url(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': 'MiniGPT-Czech-Edu/1.0'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_mlp_books(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    txt_re = re.compile(r'https://web2\.mlp\.cz/koweb/[^\s"\'<>]+\.txt', re.I)

    print(f'[1/4] Downloading Czech books from MLP ({len(MLP_TITLES) - 1} titles)...', flush=True)
    for tid in MLP_TITLES[1:]:
        dest = out_dir / f'mlp_{tid}.txt'
        if dest.exists() and dest.stat().st_size > 10_000:
            saved.append(dest)
            continue
        try:
            html = fetch_url(f'https://www.mlp.cz/cz/katalog-on-line/titul/x/{tid}/', timeout=15).decode('utf-8', errors='ignore')
            m = txt_re.search(html)
            if not m:
                continue
            raw = fetch_url(m.group(0), timeout=20)
            try:
                text = raw.decode('utf-8-sig')
            except UnicodeDecodeError:
                text = raw.decode('cp1250', errors='replace')
            text = text.replace('\r\n', '\n').replace('\r', '\n').strip()
            if len(text) > 10_000:
                dest.write_text(text, encoding='utf-8')
                saved.append(dest)
                print(f'  + mlp_{tid}.txt ({len(text) / 1e3:.0f} KB)', flush=True)
        except Exception as e:
            print(f'  - skip {tid}: {e}', flush=True)

    total_mb = sum(p.stat().st_size for p in saved) / 1e6
    print(f'  MLP books ready: {len(saved)} files ({total_mb:.1f} MB)', flush=True)
    return saved


def download_and_extract_wiki(wiki_dir: Path, max_mb: int) -> Path:
    wiki_dir.mkdir(parents=True, exist_ok=True)
    bz2_path = wiki_dir / 'cswiki-latest-pages-articles.xml.bz2'
    txt_path = wiki_dir / f'cswiki_clean_{max_mb}mb.txt'

    if txt_path.exists() and txt_path.stat().st_size > 10_000_000:
        print(f'[2/4] Reusing cleaned Czech Wikipedia: {txt_path} ({txt_path.stat().st_size / 1e6:.1f} MB)', flush=True)
        return txt_path

    if not bz2_path.exists():
        print(f'[2/4] Downloading Czech Wikipedia dump from {WIKI_URL} ...', flush=True)
        t0 = time.time()
        req = urllib.request.Request(WIKI_URL, headers={'User-Agent': 'MiniGPT-Czech-Edu/1.0'})
        with urllib.request.urlopen(req, timeout=60) as resp, open(bz2_path, 'wb') as out:
            total = int(resp.headers.get('Content-Length') or 0)
            got = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
                if got % (50 * 1024 * 1024) < 1024 * 1024:
                    pct = f' ({100 * got / total:.0f}%)' if total else ''
                    print(f'  downloaded {got / 1e6:.0f} MB{pct} in {time.time() - t0:.0f}s', flush=True)
        print(f'  Download finished ({bz2_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s', flush=True)

    print(f'[2/4] Extracting clean Czech prose from Wikipedia (target {max_mb} MB)...', flush=True)
    t0 = time.time()
    max_bytes = max_mb * 1_000_000 if max_mb > 0 else float('inf')
    written = 0
    articles = 0

    with bz2.open(bz2_path, 'rb') as f_in, open(txt_path, 'w', encoding='utf-8') as f_out:
        ns = ''
        in_ns0 = False
        for event, elem in ET.iterparse(f_in, events=('end',)):
            tag = elem.tag
            if tag.endswith('}ns') or tag == 'ns':
                in_ns0 = (elem.text == '0')
            elif tag.endswith('}text') or tag == 'text':
                if in_ns0 and elem.text:
                    cleaned = clean_wikitext(elem.text)
                    if cleaned:
                        block = cleaned + '\n\n'
                        f_out.write(block)
                        written += len(block.encode('utf-8'))
                        articles += 1
                        if articles % 10000 == 0:
                            print(f'  extracted {articles} articles ({written / 1e6:.1f} MB) in {time.time() - t0:.0f}s', flush=True)
                        if written >= max_bytes:
                            elem.clear()
                            break
            if tag.endswith('}page') or tag == 'page':
                elem.clear()
                in_ns0 = False

    print(f'  Wikipedia extracted: {articles} articles, {written / 1e6:.1f} MB in {time.time() - t0:.0f}s', flush=True)
    return txt_path


def write_bin(path: Path, token_chunks: list[np.ndarray]) -> int:
    total = sum(len(c) for c in token_chunks)
    arr = np.memmap(path, dtype=np.uint16, mode='w+', shape=(total,))
    pos = 0
    for c in token_chunks:
        arr[pos:pos + len(c)] = c
        pos += len(c)
    arr.flush()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vocab', type=int, default=16384, help='BPE vocabulary size')
    ap.add_argument('--max-wiki-mb', type=int, default=250, help='Max clean Wikipedia MB (0 = all)')
    ap.add_argument('--val-ratio', type=float, default=0.02, help='Held-out corpus validation ratio')
    args = ap.parse_args()

    out_dir = ROOT / 'data' / 'pripravene'
    out_dir.mkdir(parents=True, exist_ok=True)

    velryba_path = (ROOT / '../vanilla/data/bila_velryba.txt').resolve()
    velryba_train_txt, velryba_val_txt = N.rozdel_velrybu(velryba_path, 0.1)

    book_files = download_mlp_books(ROOT / 'data' / 'knihy')
    wiki_file = download_and_extract_wiki(ROOT / 'data' / 'wiki', args.max_wiki_mb)

    # Save 90% train split of bila_velryba as a training file (exact same train/val boundary as vanilla!)
    velryba_train_file = ROOT / 'data' / 'knihy' / 'bila_velryba_train.txt'
    velryba_train_file.write_text(velryba_train_txt, encoding='utf-8')

    all_train_sources = [velryba_train_file] + book_files + [wiki_file]

    print(f'[3/4] Training Rust ByteLevel BPE tokenizer (vocab={args.vocab})...', flush=True)
    t0 = time.time()
    tok = FastBPETokenizer.natrenuj_ze_souboru(all_train_sources, velikost_slovniku=args.vocab)
    tok.uloz(out_dir / 'tokenizer.json')
    print(f'  Tokenizer trained ({tok.velikost()} tokens) in {time.time() - t0:.1f}s', flush=True)

    print('[4/4] Tokenizing corpus into uint16 memmap .bin files...', flush=True)
    t0 = time.time()
    eos = tok.eos_id()

    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    train_chars = 0
    val_chars = 0

    # Books (including 90% of Bila velryba) go fully into train (books are ~5-10% of corpus)
    for f in [velryba_train_file] + book_files:
        text = f.read_text(encoding='utf-8')
        ids = tok.encode(text) + [eos]
        train_chunks.append(np.array(ids, dtype=np.uint16))
        train_chars += len(text)

    # Stream Wikipedia line-by-line in ~4 MB blocks, hold out last val_ratio for corpus validation
    wiki_size = wiki_file.stat().st_size
    val_cutoff = int(wiki_size * (1.0 - args.val_ratio))
    bytes_read = 0
    buf = []
    buf_len = 0

    def flush_buf(is_val: bool):
        nonlocal train_chars, val_chars
        if not buf:
            return
        chunk_txt = ''.join(buf)
        ids = tok.encode(chunk_txt)
        arr = np.array(ids, dtype=np.uint16)
        if is_val:
            val_chunks.append(arr)
            val_chars += len(chunk_txt)
        else:
            train_chunks.append(arr)
            train_chars += len(chunk_txt)
        buf.clear()

    with open(wiki_file, 'r', encoding='utf-8') as f:
        for line in f:
            buf.append(line)
            buf_len += len(line)
            bytes_read += len(line.encode('utf-8'))
            if buf_len >= 2_000_000:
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
        'mlp_books': len(book_files),
        'wiki_mb': round(wiki_size / 1e6, 1),
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f'  Done in {time.time() - t0:.1f}s!', flush=True)
    print(f'  train.bin:       {n_train / 1e6:.2f}M tokens ({train_chars / 1e6:.1f}M chars, {train_chars / n_train:.2f} chars/tok)')
    print(f'  val.bin:         {n_val / 1e6:.2f}M tokens ({val_chars / 1e6:.1f}M chars)')
    print(f'  val_velryba.bin: {n_velryba_val / 1e3:.1f}K tokens ({len(velryba_val_txt) / 1e3:.1f}K chars)')


if __name__ == '__main__':
    main()
