"""Prepare sharded Czech pretraining + HQ annealing corpus for cloud MiniGPTPro.

Streams epfml/FineWeb2-HQ (reading only text/quality_score/language_score and skipping ~95 GB
of embeddings), Czech News v2, clean Czech Wikipedia, FinePDFs-edu, Czech Wikisource, optional
FineWeb-2 shards, and optional private local HQ files (checking against val_velryba leakage).
"""

from __future__ import annotations

import argparse
import ast
import bz2
import collections
import html
import json
import os
import re
import shutil
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
CLOUD_ROOT = SCRIPTS_DIR.parent
REPO_ROOT = CLOUD_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / 'gpu' / 'scripts'))
sys.path.insert(0, str(REPO_ROOT / 'gpu' / 'src'))

from hq_cz_utils import (  # noqa: E402
    RE_EMAIL,
    RE_HYPHEN_BREAK,
    RE_MULTI_NL,
    RE_URL,
    doc_key,
    fix_mojibake,
    is_good_czech,
    normalize,
)
import nastaveni as gpu_cfg  # noqa: E402

WS_URL = 'https://dumps.wikimedia.org/cswikisource/latest/cswikisource-latest-pages-articles.xml.bz2'
UA = 'Mozilla/5.0 (X11; Linux x86_64) minigpt-cloud-prep'

WIKI_STOP = {
    'Reference', 'Poznámky', 'Související články', 'Externí odkazy', 'Literatura', 'Odkazy',
    'Galerie', 'Bibliografie', 'Prameny', 'Zdroje', 'Dílo', 'Diskografie', 'Filmografie',
    'Ocenění', 'Seznam děl',
}
BAD_TITLE = re.compile(
    r'^(Seznam|Rozcestník)|\(rozcestník\)|^\d{3,4}$|^\d+\. (leden|únor|březen|duben|květen|červen|'
    r'červenec|srpen|září|říjen|listopad|prosinec)',
    re.I,
)
RE_WIKI_CAT = re.compile(r'^(Kategorie|Category):', re.I)

RE_PAGE_NUM = re.compile(r'^(\d{1,4}|[-–—]\s*\d{1,4}\s*[-–—]|strana \d+( z \d+)?|\d+ / \d+)$', re.I)
RE_DOTS = re.compile(r'\.{5,}|…{3,}|_{5,}')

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


def log(msg: str) -> None:
    print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)


def clean_wiki_article(text: str) -> str:
    """Strip Wikipedia footer sections (Odkazy/Reference/Kategorie) and keep clean prose."""
    lines = [ln.strip() for ln in normalize(text).split('\n')]
    out: list[str] = []
    for i, ln in enumerate(lines):
        if ln in WIKI_STOP or RE_WIKI_CAT.match(ln):
            break
        if not ln:
            continue
        if len(ln) >= 80 or (len(ln) >= 40 and ln[-1] in '.!?:“"'):
            out.append(ln)
        elif len(ln) <= 60 and ln[-1] not in '.,;' and i + 1 < len(lines) and len(lines[i + 1]) >= 80:
            out.append('\n' + ln)
    return RE_MULTI_NL.sub('\n\n', '\n'.join(out)).strip()


def clean_pdf_text(text: str) -> str | None:
    """Clean FinePDFs-edu extracted text and reject mojibake or table-heavy layouts."""
    fixed = fix_mojibake(text)
    if fixed is None:
        return None
    norm = normalize(fixed)
    norm = RE_HYPHEN_BREAK.sub(r'\1\2', norm)
    lines: list[str] = []
    short = 0
    for ln in norm.split('\n'):
        if not ln:
            lines.append('')
            continue
        if RE_PAGE_NUM.match(ln) or RE_DOTS.search(ln) or ln.startswith(('|', '<!--', '![')):
            continue
        if RE_URL.search(ln) or RE_EMAIL.search(ln):
            ln = RE_EMAIL.sub('', RE_URL.sub('', ln)).strip()
            if len(ln) < 20:
                continue
        if len(ln) < 30:
            short += 1
        lines.append(ln.lstrip('#').strip() if ln.startswith('#') else ln)
    nonempty = [x for x in lines if x]
    if not nonempty or short / len(nonempty) > 0.45:
        return None
    return RE_MULTI_NL.sub('\n\n', '\n'.join(lines)).strip()


def clean_ws(raw: str) -> str:
    """Clean Czech Wikisource wikitext markup into plain prose paragraphs."""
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
        line = re.sub(r'[ \t]{2,}', ' ', line).strip()
        if not line:
            lines.append('')
        elif line[0] not in ('|', '!', '{', '}'):
            lines.append(line)
    out = RE_MULTI_NL.sub('\n\n', '\n'.join(lines)).strip()
    return out if len(out) >= 250 else ''


def build_velryba_leak_fingerprints(velryba_val_txt: Path | str, from_text: str | None = None) -> list[str]:
    """Extract normalized 100-char snippets from val_velryba text to prevent benchmark leakage."""
    txt = from_text if from_text is not None else Path(velryba_val_txt).read_text(encoding='utf-8')
    compact = re.sub(r'\s+', ' ', txt).strip().lower()
    if len(compact) < 100:
        return [compact] if compact else []
    step = max(400, len(compact) // 60)
    return [compact[i:i + 100] for i in range(0, len(compact) - 100 + 1, step)]


def has_velryba_leak(doc_text: str, fingerprints: list[str]) -> bool:
    """Return True if document contains any val_velryba validation snippet."""
    if not fingerprints or not doc_text:
        return False
    compact = re.sub(r'\s+', ' ', doc_text).lower()
    return any(fp in compact for fp in fingerprints)


class _StreamBuffer:
    def __init__(self, out_dir: Path | None, shard_tokens: int, single_file: Path | None = None):
        self.out_dir = out_dir
        self.shard_tokens = int(shard_tokens)
        self.single_file = single_file
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.single_file is not None:
            self.single_file.parent.mkdir(parents=True, exist_ok=True)
        self.chunks: list[np.ndarray] = []
        self.buf_tokens = 0
        self.total_tokens = 0
        self.total_chars = 0
        self.shard_idx = 0

    def add(self, ids: np.ndarray, char_count: int) -> None:
        self.chunks.append(ids)
        self.buf_tokens += len(ids)
        self.total_tokens += len(ids)
        self.total_chars += char_count
        if self.out_dir is not None and self.buf_tokens >= self.shard_tokens:
            self._flush_shards(final=False)

    def _flush_shards(self, final: bool) -> None:
        if self.out_dir is None or not self.chunks:
            return
        merged = np.concatenate(self.chunks) if len(self.chunks) > 1 else self.chunks[0]
        pos = 0
        while len(merged) - pos >= self.shard_tokens:
            chunk = merged[pos:pos + self.shard_tokens]
            path = self.out_dir / f'shard_{self.shard_idx:04d}.bin'
            chunk.astype(np.uint16, copy=False).tofile(path)
            self.shard_idx += 1
            pos += self.shard_tokens
        rem = merged[pos:]
        if final and len(rem) > 0:
            path = self.out_dir / f'shard_{self.shard_idx:04d}.bin'
            rem.astype(np.uint16, copy=False).tofile(path)
            self.shard_idx += 1
            self.chunks = []
            self.buf_tokens = 0
        elif len(rem) > 0:
            self.chunks = [rem.copy()]
            self.buf_tokens = len(rem)
        else:
            self.chunks = []
            self.buf_tokens = 0

    def close(self) -> None:
        if self.out_dir is not None:
            self._flush_shards(final=True)
        elif self.single_file is not None:
            arr = np.concatenate(self.chunks) if len(self.chunks) > 1 else (
                self.chunks[0] if self.chunks else np.empty(0, dtype=np.uint16)
            )
            arr.astype(np.uint16, copy=False).tofile(self.single_file)
            self.chunks = []
            self.buf_tokens = 0


class ShardWriter:
    """Streams tokenized documents into uint16 main_shards, hq_shards, and val.bin."""

    def __init__(
        self,
        out_dir: Path,
        tokenizer,
        shard_tokens: int = 200_000_000,
        val_frac: float = 0.005,
        max_val_tokens: int = 10_000_000,
    ):
        self.out_dir = Path(out_dir)
        self.tok = tokenizer
        self.eos = int(tokenizer.eos_id())
        self.val_frac = float(val_frac)
        self.max_val_tokens = int(max_val_tokens)
        self.main = _StreamBuffer(self.out_dir / 'main_shards', shard_tokens)
        self.hq = _StreamBuffer(self.out_dir / 'hq_shards', shard_tokens)
        self.val = _StreamBuffer(None, shard_tokens, single_file=self.out_dir / 'val.bin')

        self.seen_docs: set[bytes] = set()
        self.source_tokens: collections.Counter[str] = collections.Counter()
        self.source_docs: collections.Counter[str] = collections.Counter()
        self._doc_counter = 0

    def write_batch(self, texts: list[str], source: str, to_hq: list[bool] | bool = False) -> int:
        """Deduplicate, batch-encode, and stream documents to val / main_shards / hq_shards."""
        dedup_texts: list[str] = []
        dedup_hq: list[bool] = []
        hq_flags = [bool(to_hq)] * len(texts) if isinstance(to_hq, bool) else list(to_hq)

        for txt, is_hq in zip(texts, hq_flags):
            if not txt:
                continue
            k = doc_key(txt)
            if k in self.seen_docs:
                continue
            self.seen_docs.add(k)
            dedup_texts.append(txt)
            dedup_hq.append(is_hq)

        if not dedup_texts:
            return 0

        encoded = self.tok.encode_batch(dedup_texts)
        added_tokens = 0
        val_every = max(1, int(round(1.0 / self.val_frac))) if self.val_frac > 0 else 0

        for txt, ids_list, is_hq in zip(dedup_texts, encoded, dedup_hq):
            if not ids_list:
                continue
            ids = np.array(ids_list + [self.eos], dtype=np.uint16)
            self._doc_counter += 1
            to_val = (
                val_every > 0
                and self.val.total_tokens < self.max_val_tokens
                and (self._doc_counter % val_every == 0)
            )
            if to_val:
                self.val.add(ids, len(txt))
            else:
                self.main.add(ids, len(txt))
                if is_hq:
                    self.hq.add(ids, len(txt))
            self.source_tokens[source] += len(ids)
            self.source_docs[source] += 1
            added_tokens += len(ids)

        return added_tokens

    def close(self) -> dict:
        self.main.close()
        self.hq.close()
        self.val.close()
        return {
            'train_tokens': int(self.main.total_tokens),
            'train_chars': int(self.main.total_chars),
            'main_shards': int(self.main.shard_idx),
            'hq_tokens': int(self.hq.total_tokens),
            'hq_chars': int(self.hq.total_chars),
            'hq_shards': int(self.hq.shard_idx),
            'val_tokens': int(self.val.total_tokens),
            'val_chars': int(self.val.total_chars),
            'unique_docs': len(self.seen_docs),
            'source_tokens': dict(self.source_tokens),
            'source_docs': dict(self.source_docs),
        }


def list_hf_parquets(api, repo_id: str, subdir: str) -> list[str]:
    try:
        items = api.list_repo_tree(repo_id, path_in_repo=subdir, repo_type='dataset')
        files = [item.path for item in items if getattr(item, 'path', '').endswith('.parquet')]
        if files:
            return sorted(files)
    except Exception:  # noqa: BLE001
        pass
    all_files = api.list_repo_files(repo_id, repo_type='dataset')
    prefix = subdir.rstrip('/') + '/'
    return sorted(f for f in all_files if f.startswith(prefix) and f.endswith('.parquet'))


def stream_fineweb2_hq(
    api,
    hf_token: str | None,
    shard_paths: list[str],
    mode: str,
    tmp_dir: Path,
    hq_score_threshold: float,
    max_tokens: int | None,
    writer: ShardWriter,
    leak_fps: list[str],
) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    fs = HfFileSystem(token=hf_token) if mode == 'stream' else None
    wanted_cols = ['text', 'quality_score', 'language_score']
    written = 0

    for idx, rel in enumerate(shard_paths, start=1):
        for attempt in range(1, 4):
            local_tmp: Path | None = None
            try:
                if mode == 'stream' and fs is not None:
                    f_handle = fs.open(f'datasets/epfml/FineWeb2-HQ/{rel}', 'rb')
                else:
                    local_tmp = Path(
                        hf_hub_download(
                            'epfml/FineWeb2-HQ',
                            rel,
                            repo_type='dataset',
                            local_dir=str(tmp_dir / 'fw2hq'),
                            token=hf_token,
                        )
                    )
                    f_handle = open(local_tmp, 'rb')

                with f_handle:
                    pf = pq.ParquetFile(f_handle)
                    avail = set(pf.schema_arrow.names)
                    cols = [c for c in wanted_cols if c in avail]
                    for batch in pf.iter_batches(batch_size=4096, columns=cols):
                        data = batch.to_pydict()
                        texts_raw = data.get('text', [])
                        q_scores = data.get('quality_score', [0.0] * len(texts_raw))
                        l_scores = data.get('language_score', [1.0] * len(texts_raw))

                        out_texts: list[str] = []
                        out_hq: list[bool] = []
                        for raw_t, q_s, l_s in zip(texts_raw, q_scores, l_scores):
                            if l_s is not None and float(l_s) < 0.85:
                                continue
                            if not raw_t or len(raw_t) < 250:
                                continue
                            fixed = fix_mojibake(raw_t)
                            if fixed is None:
                                continue
                            norm = normalize(fixed)
                            if len(norm) < 250 or has_velryba_leak(norm, leak_fps):
                                continue
                            out_texts.append(norm)
                            out_hq.append(q_s is not None and float(q_s) >= hq_score_threshold)

                        if out_texts:
                            written += writer.write_batch(out_texts, 'fineweb2_hq', to_hq=out_hq)
                        if max_tokens and written >= max_tokens:
                            break
                if local_tmp is not None and local_tmp.exists():
                    local_tmp.unlink()
                break
            except Exception as exc:  # noqa: BLE001
                if local_tmp is not None and local_tmp.exists():
                    local_tmp.unlink()
                if attempt == 3:
                    log(f'  [warn] FineWeb2-HQ shard {rel} failed after 3 attempts: {exc}')
                else:
                    time.sleep(2 ** attempt)

        if idx % 5 == 0 or idx == len(shard_paths) or (max_tokens and written >= max_tokens):
            log(f'  FineWeb2-HQ {idx}/{len(shard_paths)} shards: {written / 1e6:.1f}M tok')
        if max_tokens and written >= max_tokens:
            break


def stream_czech_news(
    api,
    hf_token: str | None,
    max_shards: int,
    tmp_dir: Path,
    max_tokens: int | None,
    writer: ShardWriter,
    leak_fps: list[str],
) -> None:
    if max_shards <= 0:
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    files = sorted(
        f for f in api.list_repo_files('hynky/czech_news_dataset_v2', repo_type='dataset')
        if f.startswith('data/train-') and f.endswith('.parquet')
    )[:max_shards]
    written = 0
    for idx, nf in enumerate(files, start=1):
        lp = Path(hf_hub_download('hynky/czech_news_dataset_v2', nf, repo_type='dataset', local_dir=str(tmp_dir / 'news'), token=hf_token))
        pf = pq.ParquetFile(lp)
        buf: list[str] = []
        for batch in pf.iter_batches(batch_size=4096, columns=['headline', 'brief', 'content']):
            data = batch.to_pydict()
            for h, b, c in zip(data['headline'], data['brief'], data['content']):
                parts = [normalize(p) for p in (h, b, c) if p]
                txt = '\n'.join(p for p in parts if p)
                if len(txt) >= 250 and not has_velryba_leak(txt, leak_fps):
                    buf.append(txt)
                if len(buf) >= 2000:
                    written += writer.write_batch(buf, 'czech_news', to_hq=False)
                    buf.clear()
                if max_tokens and written >= max_tokens:
                    break
            if max_tokens and written >= max_tokens:
                break
        if buf:
            written += writer.write_batch(buf, 'czech_news', to_hq=False)
        lp.unlink(missing_ok=True)
        log(f'  Czech News {idx}/{len(files)}: {written / 1e6:.1f}M tok')
        if max_tokens and written >= max_tokens:
            break


def stream_wikipedia(
    hf_token: str | None,
    max_shards: int,
    tmp_dir: Path,
    max_tokens: int | None,
    writer: ShardWriter,
    leak_fps: list[str],
) -> None:
    if max_shards <= 0:
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    written = 0
    for i in range(min(4, max_shards)):
        fn = f'20231101.cs/train-{i:05d}-of-00004.parquet'
        lp = Path(hf_hub_download('wikimedia/wikipedia', fn, repo_type='dataset', local_dir=str(tmp_dir / 'wiki'), token=hf_token))
        pf = pq.ParquetFile(lp)
        buf: list[str] = []
        for batch in pf.iter_batches(batch_size=2048, columns=['title', 'text']):
            data = batch.to_pydict()
            for title, text in zip(data['title'], data['text']):
                if not title or not text or BAD_TITLE.search(title):
                    continue
                body = clean_wiki_article(text)
                if len(body) < 1500:
                    continue
                if not is_good_czech(body, min_diac=0.03, min_stop=0.07, max_digits=0.06):
                    continue
                doc = f'{title}\n\n{body}'
                if not has_velryba_leak(doc, leak_fps):
                    buf.append(doc)
                if len(buf) >= 1000:
                    written += writer.write_batch(buf, 'wikipedia_cs', to_hq=True)
                    buf.clear()
                if max_tokens and written >= max_tokens:
                    break
            if max_tokens and written >= max_tokens:
                break
        if buf:
            written += writer.write_batch(buf, 'wikipedia_cs', to_hq=True)
        lp.unlink(missing_ok=True)
        log(f'  Wikipedia {i + 1}/{min(4, max_shards)}: {written / 1e6:.1f}M tok')
        if max_tokens and written >= max_tokens:
            break


def stream_finepdfs(
    hf_token: str | None,
    max_shards: int,
    tmp_dir: Path,
    writer: ShardWriter,
    leak_fps: list[str],
) -> None:
    if max_shards <= 0:
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    written = 0
    for i in range(min(8, max_shards)):
        fn = f'data/ces_Latn/train/000_{i:05d}.parquet'
        lp = Path(hf_hub_download('HuggingFaceFW/finepdfs-edu', fn, repo_type='dataset', local_dir=str(tmp_dir / 'finepdfs'), token=hf_token))
        pf = pq.ParquetFile(lp)
        buf: list[str] = []
        for batch in pf.iter_batches(batch_size=1024, columns=['text', 'fw_edu_scores', 'full_doc_lid_score']):
            data = batch.to_pydict()
            for text, sc, lid in zip(data['text'], data['fw_edu_scores'], data['full_doc_lid_score']):
                sc_val = ast.literal_eval(sc) if isinstance(sc, str) else sc
                if not sc_val or (sum(sc_val) / len(sc_val)) < 2.5 or float(lid or 0) < 0.9:
                    continue
                if not text or len(text) > 400_000:
                    continue
                cleaned = clean_pdf_text(text)
                if cleaned is None or len(cleaned) < 1000 or not is_good_czech(cleaned):
                    continue
                if not has_velryba_leak(cleaned, leak_fps):
                    buf.append(cleaned)
                if len(buf) >= 1000:
                    written += writer.write_batch(buf, 'finepdfs_edu', to_hq=True)
                    buf.clear()
        if buf:
            written += writer.write_batch(buf, 'finepdfs_edu', to_hq=True)
        lp.unlink(missing_ok=True)
        log(f'  FinePDFs-edu {i + 1}/{min(8, max_shards)}: {written / 1e6:.1f}M tok')


def stream_wikisource(tmp_dir: Path, writer: ShardWriter, leak_fps: list[str]) -> None:
    ws_bz2 = tmp_dir / 'cswikisource.xml.bz2'
    req = urllib.request.Request(WS_URL, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=120) as resp, open(ws_bz2, 'wb') as out_f:
        shutil.copyfileobj(resp, out_f)
    written = 0
    buf: list[str] = []
    with bz2.open(ws_bz2, 'rb') as fin:
        keep = False
        for _, elem in ET.iterparse(fin, events=('end',)):
            tag = elem.tag
            if tag.endswith('}ns') or tag == 'ns':
                keep = elem.text in ('0', '104')
            elif tag.endswith('}text') or tag == 'text':
                if keep and elem.text:
                    c = clean_ws(elem.text)
                    if c and not has_velryba_leak(c, leak_fps):
                        buf.append(c)
                        if len(buf) >= 1000:
                            written += writer.write_batch(buf, 'wikisource_cs', to_hq=True)
                            buf.clear()
            if tag.endswith('}page') or tag == 'page':
                elem.clear()
                keep = False
    if buf:
        written += writer.write_batch(buf, 'wikisource_cs', to_hq=True)
    ws_bz2.unlink(missing_ok=True)
    log(f'  Wikisource cs: {written / 1e6:.1f}M tok')


def stream_fineweb2(
    api,
    hf_token: str | None,
    max_shards: int,
    tmp_dir: Path,
    writer: ShardWriter,
    leak_fps: list[str],
) -> None:
    if max_shards <= 0:
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    files = list_hf_parquets(api, 'HuggingFaceFW/fineweb-2', 'data/ces_Latn/train')[:max_shards]
    written = 0
    for idx, fn in enumerate(files, start=1):
        lp = Path(hf_hub_download('HuggingFaceFW/fineweb-2', fn, repo_type='dataset', local_dir=str(tmp_dir / 'fw2'), token=hf_token))
        pf = pq.ParquetFile(lp)
        buf: list[str] = []
        for batch in pf.iter_batches(batch_size=4096, columns=['text']):
            for raw_t in batch.column(0).to_pylist():
                if not raw_t or len(raw_t) < 250:
                    continue
                norm = normalize(raw_t)
                if len(norm) >= 250 and not has_velryba_leak(norm, leak_fps):
                    buf.append(norm)
                if len(buf) >= 2000:
                    written += writer.write_batch(buf, 'fineweb2_extra', to_hq=False)
                    buf.clear()
        if buf:
            written += writer.write_batch(buf, 'fineweb2_extra', to_hq=False)
        lp.unlink(missing_ok=True)
        log(f'  FineWeb-2 extra {idx}/{len(files)}: {written / 1e6:.1f}M tok')


def stream_extra_hq_dir(extra_dir: Path, writer: ShardWriter, leak_fps: list[str]) -> None:
    if not extra_dir.exists():
        return
    for txt_path in sorted(extra_dir.glob('*.txt')):
        written = 0
        skipped_leak = 0
        raw = txt_path.read_text(encoding='utf-8')
        docs = [d.strip() for d in raw.split('\n\n\n') if len(d.strip()) >= 400]
        buf: list[str] = []
        for doc in docs:
            if has_velryba_leak(doc, leak_fps):
                skipped_leak += 1
                continue
            buf.append(doc)
            if len(buf) >= 500:
                written += writer.write_batch(buf, f'extra_{txt_path.stem}', to_hq=True)
                buf.clear()
        if buf:
            written += writer.write_batch(buf, f'extra_{txt_path.stem}', to_hq=True)
        log(f'  Extra HQ {txt_path.name}: {written / 1e6:.1f}M tok (skipped {skipped_leak} val_velryba overlaps)')


def build_tokenizer(
    out_dir: Path,
    tmp_dir: Path,
    vocab_size: int,
    sample_mb: int,
    fw_hq_shards: list[str],
    fw_hq_mode: str,
    hf_token: str | None,
):
    from tokenizer import FastBPETokenizer
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    log(f'Training custom Rust ByteLevel BPE tokenizer (vocab={vocab_size}, sample={sample_mb} MB)...')
    sample_file = tmp_dir / 'tok_sample.txt'
    target_bytes = sample_mb * 1_000_000
    written = 0

    with open(sample_file, 'w', encoding='utf-8') as fout:
        fs = HfFileSystem(token=hf_token) if fw_hq_mode == 'stream' else None
        for rel in fw_hq_shards[:2]:
            local_tmp: Path | None = None
            if fw_hq_mode == 'stream' and fs is not None:
                f_handle = fs.open(f'datasets/epfml/FineWeb2-HQ/{rel}', 'rb')
            else:
                local_tmp = Path(
                    hf_hub_download('epfml/FineWeb2-HQ', rel, repo_type='dataset', local_dir=str(tmp_dir / 'tok_fw'), token=hf_token)
                )
                f_handle = open(local_tmp, 'rb')
            with f_handle:
                pf = pq.ParquetFile(f_handle)
                for batch in pf.iter_batches(batch_size=2048, columns=['text']):
                    for val in batch.column(0).to_pylist():
                        if val and len(val) >= 250:
                            blk = normalize(val) + '\n\n'
                            fout.write(blk)
                            written += len(blk.encode('utf-8'))
                            if written >= target_bytes:
                                break
                    if written >= target_bytes:
                        break
            if local_tmp is not None and local_tmp.exists():
                local_tmp.unlink()
            if written >= target_bytes:
                break

    tok = FastBPETokenizer.natrenuj_ze_souboru([sample_file], velikost_slovniku=vocab_size)
    tok.uloz(out_dir / 'tokenizer.json')
    sample_file.unlink(missing_ok=True)
    log(f'Tokenizer ready ({tok.velikost()} tokens).')
    return tok


def apply_preset(args: argparse.Namespace) -> None:
    if args.preset == 'smoke':
        args.fwhq_shards = 1 if args.fwhq_shards is None else args.fwhq_shards
        args.fwhq_max_tokens = 30_000_000 if args.fwhq_max_tokens is None else args.fwhq_max_tokens
        args.news_shards = 1 if args.news_shards is None else args.news_shards
        args.news_max_tokens = 15_000_000 if args.news_max_tokens is None else args.news_max_tokens
        args.wiki_shards = 1 if args.wiki_shards is None else args.wiki_shards
        args.wiki_max_tokens = 10_000_000 if args.wiki_max_tokens is None else args.wiki_max_tokens
        args.finepdfs_shards = 0 if args.finepdfs_shards is None else args.finepdfs_shards
        args.wikisource = False if args.wikisource is None else args.wikisource
        args.fineweb2_shards = 0 if args.fineweb2_shards is None else args.fineweb2_shards
        args.shard_tokens = 20_000_000 if args.shard_tokens is None else args.shard_tokens
        args.tok_sample_mb = 25 if args.tok_sample_mb is None else args.tok_sample_mb
    elif args.preset == '500m':
        args.fwhq_shards = 90 if args.fwhq_shards is None else args.fwhq_shards
        args.news_shards = 11 if args.news_shards is None else args.news_shards
        args.wiki_shards = 4 if args.wiki_shards is None else args.wiki_shards
        args.finepdfs_shards = 8 if args.finepdfs_shards is None else args.finepdfs_shards
        args.wikisource = True if args.wikisource is None else args.wikisource
        args.fineweb2_shards = 2 if args.fineweb2_shards is None else args.fineweb2_shards
        args.shard_tokens = 200_000_000 if args.shard_tokens is None else args.shard_tokens
        args.tok_sample_mb = 200 if args.tok_sample_mb is None else args.tok_sample_mb
    else:  # 1b
        args.fwhq_shards = 90 if args.fwhq_shards is None else args.fwhq_shards
        args.news_shards = 11 if args.news_shards is None else args.news_shards
        args.wiki_shards = 4 if args.wiki_shards is None else args.wiki_shards
        args.finepdfs_shards = 8 if args.finepdfs_shards is None else args.finepdfs_shards
        args.wikisource = True if args.wikisource is None else args.wikisource
        args.fineweb2_shards = 6 if args.fineweb2_shards is None else args.fineweb2_shards
        args.shard_tokens = 200_000_000 if args.shard_tokens is None else args.shard_tokens
        args.tok_sample_mb = 200 if args.tok_sample_mb is None else args.tok_sample_mb


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Prepare sharded Czech pretraining + HQ corpus')
    ap.add_argument('--preset', choices=['smoke', '500m', '1b'], default='500m')
    ap.add_argument('--out', type=str, default='data/corpus_cz')
    ap.add_argument('--vocab', type=int, default=32768)
    ap.add_argument('--tokenizer', type=str, default=None, help='Reuse an existing tokenizer.json')
    ap.add_argument('--hq-score', type=float, default=0.70, help='FineWeb2-HQ quality_score threshold for hq_shards')
    ap.add_argument('--fw-hq-mode', choices=['stream', 'download'], default='stream')
    ap.add_argument('--fwhq-shards', type=int, default=None)
    ap.add_argument('--fwhq-max-tokens', type=int, default=None)
    ap.add_argument('--news-shards', type=int, default=None)
    ap.add_argument('--news-max-tokens', type=int, default=None)
    ap.add_argument('--wiki-shards', type=int, default=None)
    ap.add_argument('--wiki-max-tokens', type=int, default=None)
    ap.add_argument('--finepdfs-shards', type=int, default=None)
    ap.add_argument('--fineweb2-shards', type=int, default=None)
    ap.add_argument('--wikisource', action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument('--extra-hq-dir', type=str, default=None, help='Optional local dir with HQ .txt files (e.g. mlp_eknihy.txt)')
    ap.add_argument('--shard-tokens', type=int, default=None)
    ap.add_argument('--tok-sample-mb', type=int, default=None)
    return ap.parse_args()


def main() -> None:
    from huggingface_hub import HfApi
    from tokenizer import FastBPETokenizer

    args = parse_args()
    apply_preset(args)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (CLOUD_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / '_tmp_prep'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get('HF_TOKEN')
    api = HfApi(token=hf_token)

    velryba_path = (REPO_ROOT / 'vanilla' / 'data' / 'bila_velryba.txt').resolve()
    velryba_train_txt, velryba_val_txt = gpu_cfg.rozdel_velrybu(velryba_path, 0.1)
    leak_fps = build_velryba_leak_fingerprints(velryba_path, from_text=velryba_val_txt)

    fwhq_all = list_hf_parquets(api, 'epfml/FineWeb2-HQ', 'ces_Latn')
    fwhq_selected = fwhq_all[:args.fwhq_shards]
    log(f'FineWeb2-HQ ces_Latn: using {len(fwhq_selected)}/{len(fwhq_all)} shards (mode={args.fw_hq_mode})')

    if args.tokenizer:
        tok = FastBPETokenizer.nacti(Path(args.tokenizer).resolve())
        tok.uloz(out_dir / 'tokenizer.json')
        log(f'Reused tokenizer from {args.tokenizer} ({tok.velikost()} tokens).')
    else:
        tok = build_tokenizer(
            out_dir=out_dir,
            tmp_dir=tmp_dir,
            vocab_size=args.vocab,
            sample_mb=args.tok_sample_mb,
            fw_hq_shards=fwhq_selected or fwhq_all,
            fw_hq_mode=args.fw_hq_mode,
            hf_token=hf_token,
        )

    writer = ShardWriter(out_dir=out_dir, tokenizer=tok, shard_tokens=args.shard_tokens)
    t0 = time.time()

    # Add 90% train split of Bila velryba cleanly to both main and HQ
    writer.write_batch([velryba_train_txt], 'velryba_train', to_hq=True)

    log('[1/6] Streaming epfml/FineWeb2-HQ (text, quality_score, language_score only)...')
    stream_fineweb2_hq(
        api=api,
        hf_token=hf_token,
        shard_paths=fwhq_selected,
        mode=args.fw_hq_mode,
        tmp_dir=tmp_dir,
        hq_score_threshold=args.hq_score,
        max_tokens=args.fwhq_max_tokens,
        writer=writer,
        leak_fps=leak_fps,
    )

    log(f'[2/6] Downloading & streaming hynky/czech_news_dataset_v2 ({args.news_shards} shards)...')
    stream_czech_news(api, hf_token, args.news_shards, tmp_dir, args.news_max_tokens, writer, leak_fps)

    log(f'[3/6] Downloading & cleaning wikimedia/wikipedia 20231101.cs ({args.wiki_shards} shards)...')
    stream_wikipedia(hf_token, args.wiki_shards, tmp_dir, args.wiki_max_tokens, writer, leak_fps)

    log(f'[4/6] Downloading & cleaning HuggingFaceFW/finepdfs-edu ({args.finepdfs_shards} shards)...')
    stream_finepdfs(hf_token, args.finepdfs_shards, tmp_dir, writer, leak_fps)

    if args.wikisource:
        log('[5/6] Downloading & cleaning Czech Wikisource...')
        stream_wikisource(tmp_dir, writer, leak_fps)

    if args.fineweb2_shards > 0:
        log(f'[5b/6] Downloading extra HuggingFaceFW/fineweb-2 ({args.fineweb2_shards} shards)...')
        stream_fineweb2(api, hf_token, args.fineweb2_shards, tmp_dir, writer, leak_fps)

    if args.extra_hq_dir:
        log(f'[6/6] Adding local extra HQ files from {args.extra_hq_dir}...')
        stream_extra_hq_dir(Path(args.extra_hq_dir).resolve(), writer, leak_fps)

    stats = writer.close()
    val_velryba_ids = np.array(tok.encode(velryba_val_txt), dtype=np.uint16)
    val_velryba_ids.tofile(out_dir / 'val_velryba.bin')

    shutil.rmtree(tmp_dir, ignore_errors=True)

    meta = {
        'preset': args.preset,
        'vocab_size': tok.velikost(),
        'val_velryba_tokens': int(len(val_velryba_ids)),
        'val_velryba_chars': int(len(velryba_val_txt)),
        'hq_score_threshold': float(args.hq_score),
        'elapsed_s': round(time.time() - t0, 1),
        **stats,
    }
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    log(
        f'DONE in {time.time() - t0:.1f}s -> main {stats["train_tokens"] / 1e6:.1f}M tok '
        f'({stats["main_shards"]} shards), hq {stats["hq_tokens"] / 1e6:.1f}M tok '
        f'({stats["hq_shards"]} shards), val {stats["val_tokens"] / 1e6:.2f}M tok'
    )


if __name__ == '__main__':
    main()
