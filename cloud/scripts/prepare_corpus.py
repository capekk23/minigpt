"""Prepare sharded Czech pretraining + HQ annealing corpus for cloud MiniGPTPro.

Streams epfml/FineWeb2-HQ (reading only text/quality_score/language_score and skipping ~95 GB
of embeddings), Czech News v2, clean Czech Wikipedia, FinePDFs-edu, Czech Wikisource, BUT-LCC /
BUT-LCC-Instruct (gated, skipped cleanly without access), optional HPLT 2.0 and FineWeb-2 shards,
and optional private local HQ files (checking against val_velryba leakage).

Only numpy and the standard library are imported at module level, so the helpers can be imported
and unit-tested without pyarrow, huggingface_hub or tokenizers.
"""

from __future__ import annotations

import argparse
import ast
import bz2
import collections
import contextlib
import gzip
import html
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
    text_stats,
)
import nastaveni as gpu_cfg  # noqa: E402

WS_URL = 'https://dumps.wikimedia.org/cswikisource/latest/cswikisource-latest-pages-articles.xml.bz2'
UA = 'Mozilla/5.0 (X11; Linux x86_64) minigpt-cloud-prep'

# Maximum number of news tokens in hq_shards, so news does not crowd out books / Wiki / FinePDFs.
NEWS_HQ_CAP = 250_000_000
NEWS_HQ_MIN_CHARS = 1500
# Cleaned FineWeb2-HQ batches buffered per prefetch worker (bounds memory use).
PREFETCH_QUEUE_BATCHES = 8
TOKENIZER_MIX = {'fineweb2_hq': 0.45, 'czech_news': 0.25, 'wikipedia_cs': 0.15, 'literature': 0.15}
BUT_LCC_TRAIN_SHARDS = 10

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

RE_NECYKLOPEDIE = re.compile(r'necyklopedi', re.I)
RE_BOILERPLATE = re.compile(
    r'(\bcookies?\b|všechna práva vyhrazena|all rights reserved|©|\bcopyright\b|přidat do košíku|'
    r'zapomněli jste heslo|zapomenuté heslo|přihlásit se|registrovat se|obchodní podmínky|'
    r'sdílet na (facebooku|twitteru))',
    re.I,
)

# Raw Wikipedia footers / politician bio stubs that leaked into earlier instruction data.
WIKI_LEAK_MARKERS = (
    'Externí odkazy',
    'Narození v roce',
    'Úmrtí v roce',
    'Českoslovenští politici',
    'Čeští politici',
    'Odkazy\n',
    'Reference\n',
    'Kategorie:',
    'Související články\n',
)
RE_WIKI_FOOTER_LINE = re.compile(r'(?m)^[ \t]*(Odkazy|Reference|Související články)[ \t]*$')
RE_WIKI_MP_LINE = re.compile(r'(?m)^Poslanci .*(shromáždění|sněmovny|sněmu|Říšské rady)')
RE_WIKI_BIO_STUB = re.compile(r'\(\*\s*\d{1,2}\.\s*[a-záéěíóúůýčďňřšťž]+\s+\d{4}', re.I)

RE_AI_REFUSAL = re.compile(
    r'jako (textový |virtuální )?jazykový model|jsem (jen |pouze )?(velký )?(jazykový model|umělá inteligence)|'
    r'(?-i:(^|[.!?]\s+)Jako (AI|umělá inteligence)\b)|jako AI model|'
    r'nemám (žádné )?(osobní )?(názory|pocity|zkušenosti)\b.{0,40}\b(AI|model|inteligence)|'
    r'as an ai\b|language model|openai|chatgpt',
    re.I | re.M,
)

ROLE_MAP = {
    'user': 'user', 'human': 'user', 'prompter': 'user', 'uživatel': 'user',
    'assistant': 'assistant', 'gpt': 'assistant', 'bot': 'assistant', 'model': 'assistant',
    'asistent': 'assistant',
}

ChatPairs = tuple  # tuple[tuple[str, str], ...] of (user, assistant) turns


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


def web_doc_reject_reason(text: str) -> str | None:
    """Return why a web/news document is unusable, or None if it is clean Czech prose."""
    if not text:
        return 'empty'
    if RE_NECYKLOPEDIE.search(text):
        return 'necyklopedie'
    lines = [ln for ln in text.split('\n') if ln.strip()]
    n_lines = max(1, len(lines))
    if text.count('|') >= 8 and sum('|' in ln for ln in lines) / n_lines > 0.15:
        return 'table_pipes'
    # Long prose paragraphs that merely mention e.g. cookies are not boilerplate lines.
    bad = sum(
        1 for ln in lines
        if len(ln) < 200 and (RE_URL.search(ln) or RE_BOILERPLATE.search(ln))
    )
    if bad >= 3 and bad / n_lines > 0.2:
        return 'boilerplate'
    urls = RE_URL.findall(text)
    if len(urls) >= 5 and sum(map(len, urls)) / len(text) > 0.10:
        return 'boilerplate'
    if not is_good_czech(text, min_words=45, min_diac=0.03, min_stop=0.08, max_en=0.06,
                         min_alpha=0.60, max_digits=0.10):
        return 'not_good_czech'
    return None


def is_clean_web_doc(text: str) -> bool:
    return web_doc_reject_reason(text) is None


def has_wiki_leak(text: str) -> bool:
    """Detect Wikipedia footer sections, category lists and politician bio stubs."""
    if any(m in text for m in WIKI_LEAK_MARKERS):
        return True
    if RE_WIKI_FOOTER_LINE.search(text) or RE_WIKI_MP_LINE.search(text):
        return True
    if RE_WIKI_BIO_STUB.search(text):
        low = text.lower()
        return 'poslanec' in low or 'politi' in low
    return False


def has_ai_refusal(text: str) -> bool:
    """Detect 'as a language model' boilerplate and mentions of commercial assistants."""
    return RE_AI_REFUSAL.search(text) is not None


def czech_ok(text: str, short_ok: bool = True) -> bool:
    """Lenient Czech check for chat turns, which are often too short for is_good_czech."""
    st = text_stats(text)
    if st['words'] < 12:
        return short_ok and st['en_stop'] <= 0.15
    min_stop = 0.0 if st['digits'] > 0.05 else 0.06  # math answers have few stopwords
    return (st['diac'] >= 0.03 and st['cz_stop'] >= min_stop and st['en_stop'] <= 0.04
            and st['upper_words'] <= 0.15 and st['alpha'] >= 0.45)


def extract_turns(row: dict) -> list[tuple[str, str]]:
    """Return [(role, content)] from the common chat / instruction dataset schemas."""
    msgs = row.get('messages') or row.get('conversations') or row.get('conversation')
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except json.JSONDecodeError:
            return []
    if isinstance(msgs, list):
        out: list[tuple[str, str]] = []
        system = ''
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get('role') or m.get('from') or '').lower()
            content = str(m.get('content') or m.get('value') or '').strip()
            if role == 'system':
                system = content
                continue
            role = ROLE_MAP.get(role)
            if not role or not content:
                continue
            # A long system message usually carries the document the conversation is about.
            if role == 'user' and len(system) >= 200:
                content = f'{system}\n\n{content}'
                system = ''
            out.append((role, content))
        return out
    q = row.get('prompt') or row.get('instruction') or row.get('question')
    a = row.get('response') or row.get('output') or row.get('answer') or row.get('completion')
    if q and a:
        if row.get('input'):
            q = f'{q}\n\n{row["input"]}'
        return [('user', str(q).strip()), ('assistant', str(a).strip())]
    return []


def pair_turns(turns: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Keep the leading run of complete, alternating (user, assistant) pairs."""
    pairs: list[tuple[str, str]] = []
    for i in range(0, len(turns) - 1, 2):
        if turns[i][0] != 'user' or turns[i + 1][0] != 'assistant':
            break
        pairs.append((turns[i][1], turns[i + 1][1]))
    return pairs


def chat_segments(pairs: ChatPairs) -> list[tuple[str, str]]:
    """Split a conversation into (prompt, answer) strings exactly as SFT/src/sft.py encodes them."""
    out = []
    for i, (user, assistant) in enumerate(pairs):
        prefix = '\n' if i > 0 else ''
        out.append((f'{prefix}Uživatel: {user.strip()}\nAsistent: ', assistant.strip()))
    return out


def render_chat(pairs: ChatPairs) -> str:
    return ''.join(p + a for p, a in chat_segments(pairs))


def clean_ws(raw: str) -> str:
    """Clean Czech Wikisource wikitext markup into plain prose paragraphs."""
    if not raw or raw.lstrip().upper().startswith(('#REDIRECT', '#PŘESMĚRUJ')):
        return ''
    s = html.unescape(raw).replace(' ', ' ')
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
        hq_caps: dict[str, int] | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.tok = tokenizer
        self.eos = int(tokenizer.eos_id())
        self.val_frac = float(val_frac)
        self.max_val_tokens = int(max_val_tokens)
        self.hq_caps = dict(hq_caps or {})
        self.main = _StreamBuffer(self.out_dir / 'main_shards', shard_tokens)
        self.hq = _StreamBuffer(self.out_dir / 'hq_shards', shard_tokens)
        self.val = _StreamBuffer(None, shard_tokens, single_file=self.out_dir / 'val.bin')

        self.seen_docs: set[bytes] = set()
        self.source_tokens: collections.Counter[str] = collections.Counter()
        self.source_docs: collections.Counter[str] = collections.Counter()
        self.main_source_tokens: collections.Counter[str] = collections.Counter()
        self.main_source_chars: collections.Counter[str] = collections.Counter()
        self.hq_source_tokens: collections.Counter[str] = collections.Counter()
        self.hq_source_chars: collections.Counter[str] = collections.Counter()
        self.hq_capped_docs: collections.Counter[str] = collections.Counter()
        self.rejected: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        self._doc_counter = 0

    def reject(self, source: str, reason: str, count: int = 1) -> None:
        self.rejected[source][reason] += count

    def write_batch(
        self,
        texts: list,
        source: str,
        to_hq: list[bool] | bool = False,
        hq_repeat: int = 1,
    ) -> int:
        """Deduplicate, batch-encode, and stream documents to val / main_shards / hq_shards.

        Each item is either a plain document string or a tuple of (user, assistant) chat pairs.
        Documents flagged for HQ are written once to main_shards and `hq_repeat` times to
        hq_shards; deduplication happens once, before the repeats.
        """
        docs: list[tuple[str, object, bool]] = []
        hq_flags = [bool(to_hq)] * len(texts) if isinstance(to_hq, bool) else list(to_hq)

        for item, is_hq in zip(texts, hq_flags):
            if not item:
                continue
            is_chat = not isinstance(item, str)
            txt = render_chat(item) if is_chat else item
            # Chats can share a long opening context, so hash the whole conversation.
            k = doc_key(txt, n=len(txt)) if is_chat else doc_key(txt)
            if k in self.seen_docs:
                self.reject(source, 'duplicate')
                continue
            self.seen_docs.add(k)
            docs.append((txt, item, is_hq))

        if not docs:
            return 0

        flat: list[str] = []
        spans: list[tuple[int, int]] = []
        for _, item, _ in docs:
            start = len(flat)
            if isinstance(item, str):
                flat.append(item)
                spans.append((start, 0))
            else:
                segments = chat_segments(item)
                for prompt, answer in segments:
                    flat.extend((prompt, answer))
                spans.append((start, len(segments)))

        encoded = self.tok.encode_batch(flat)
        added_tokens = 0
        val_every = max(1, int(round(1.0 / self.val_frac))) if self.val_frac > 0 else 0

        for (txt, _, is_hq), (start, n_turns) in zip(docs, spans):
            ids_list: list[int] = []
            if n_turns == 0:
                if not encoded[start]:
                    continue
                ids_list = list(encoded[start]) + [self.eos]
            else:
                for j in range(n_turns):
                    ids_list += list(encoded[start + 2 * j]) + list(encoded[start + 2 * j + 1]) + [self.eos]
            ids = np.array(ids_list, dtype=np.uint16)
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
                self.main_source_tokens[source] += len(ids)
                self.main_source_chars[source] += len(txt)
                if is_hq:
                    cap = self.hq_caps.get(source)
                    for _ in range(max(0, int(hq_repeat))):
                        if cap is not None and self.hq_source_tokens[source] + len(ids) > cap:
                            self.hq_capped_docs[source] += 1
                            break
                        self.hq.add(ids, len(txt))
                        self.hq_source_tokens[source] += len(ids)
                        self.hq_source_chars[source] += len(txt)
            self.source_tokens[source] += len(ids)
            self.source_docs[source] += 1
            added_tokens += len(ids)

        return added_tokens

    def audit(self) -> dict:
        """Per-source token shares, fertility and rejection counts."""
        sources = sorted(set(self.source_tokens) | set(self.rejected))
        report = {}
        for src in sources:
            main_tok = self.main_source_tokens[src]
            hq_tok = self.hq_source_tokens[src]
            chars = self.main_source_chars[src]
            report[src] = {
                'docs': self.source_docs[src],
                'main_tokens': main_tok,
                'main_share_pct': round(100.0 * main_tok / max(1, self.main.total_tokens), 2),
                'hq_tokens': hq_tok,
                'hq_share_pct': round(100.0 * hq_tok / max(1, self.hq.total_tokens), 2),
                'chars_per_token': round(chars / main_tok, 3) if main_tok else None,
                'hq_capped_docs': self.hq_capped_docs[src],
                'rejected': dict(self.rejected.get(src, {})),
            }
        return {
            'main_tokens': int(self.main.total_tokens),
            'hq_tokens': int(self.hq.total_tokens),
            'main_chars_per_token': round(self.main.total_chars / max(1, self.main.total_tokens), 3),
            'hq_chars_per_token': round(self.hq.total_chars / max(1, self.hq.total_tokens), 3),
            'sources': report,
        }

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


def can_access_hf_file(repo_id: str, filename: str, hf_token: str | None) -> bool:
    """Probe a dataset file with a tiny HTTP Range request (used for gated repositories)."""
    page = f'https://huggingface.co/datasets/{repo_id}'
    req = urllib.request.Request(f'{page}/resolve/main/{filename}', headers={'Range': 'bytes=0-64'})
    if hf_token:
        # Unredirected: the token must not be forwarded to the CDN host.
        req.add_unredirected_header('Authorization', f'Bearer {hf_token}')
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            resp.read(65)
        return True
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            log(f'  [skip] {repo_id}: no access (HTTP {exc.code}). Accept the terms at {page} '
                'and set HF_TOKEN.')
        else:
            log(f'  [skip] {repo_id}: HTTP {exc.code} for {filename} ({page})')
    except (OSError, ValueError) as exc:
        log(f'  [skip] {repo_id}: cannot reach {filename}: {exc} ({page})')
    return False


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


def clean_fineweb_batch(
    texts_raw: list,
    q_scores: list,
    l_scores: list,
    hq_score_threshold: float,
    leak_fps: list[str],
) -> tuple[list[str], list[bool], collections.Counter]:
    """Filter one FineWeb2-HQ record batch (runs on prefetch worker threads)."""
    out_texts: list[str] = []
    out_hq: list[bool] = []
    rejected: collections.Counter[str] = collections.Counter()
    for raw_t, q_s, l_s in zip(texts_raw, q_scores, l_scores):
        if l_s is not None and float(l_s) < 0.90:
            rejected['low_language_score'] += 1
            continue
        if not raw_t or len(raw_t) < 250:
            rejected['too_short'] += 1
            continue
        fixed = fix_mojibake(raw_t)
        if fixed is None:
            rejected['mojibake'] += 1
            continue
        norm = normalize(fixed)
        if len(norm) < 250:
            rejected['too_short'] += 1
            continue
        reason = web_doc_reject_reason(norm)
        if reason:
            rejected[reason] += 1
            continue
        if has_velryba_leak(norm, leak_fps):
            rejected['velryba_leak'] += 1
            continue
        out_texts.append(norm)
        out_hq.append(q_s is not None and float(q_s) >= hq_score_threshold)
    return out_texts, out_hq, rejected


def _put_unless_stopped(out_q: queue.Queue, item, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            out_q.put(item, timeout=0.2)
            return
        except queue.Full:
            continue


def _prefetch_fineweb_shard(
    rel: str,
    hf_token: str | None,
    mode: str,
    tmp_dir: Path,
    hq_score_threshold: float,
    leak_fps: list[str],
    out_q: queue.Queue,
    stop: threading.Event,
    clean_pool: ProcessPoolExecutor | None = None,
) -> None:
    """Read and clean one shard into a bounded queue; a None item marks the end of the shard."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    wanted_cols = ['text', 'quality_score', 'language_score']
    batches_done = 0  # batches already queued, skipped again after a retry
    try:
        for attempt in range(1, 4):
            if stop.is_set():
                return
            local_tmp: Path | None = None
            try:
                if mode == 'stream':
                    fs = HfFileSystem(token=hf_token)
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
                    for i, batch in enumerate(pf.iter_batches(batch_size=4096, columns=cols)):
                        if stop.is_set():
                            return
                        if i < batches_done:
                            continue
                        data = batch.to_pydict()
                        texts_raw = data.get('text', [])
                        q_scores = data.get('quality_score', [0.0] * len(texts_raw))
                        l_scores = data.get('language_score', [1.0] * len(texts_raw))
                        if clean_pool is not None:
                            result = clean_pool.submit(
                                clean_fineweb_batch,
                                texts_raw,
                                q_scores,
                                l_scores,
                                hq_score_threshold,
                                leak_fps,
                            ).result()
                        else:
                            result = clean_fineweb_batch(texts_raw, q_scores, l_scores, hq_score_threshold, leak_fps)
                        _put_unless_stopped(out_q, result, stop)
                        batches_done = i + 1
                return
            except Exception as exc:  # noqa: BLE001
                if attempt == 3:
                    log(f'  [warn] FineWeb2-HQ shard {rel} failed after 3 attempts: {exc}')
                    _put_unless_stopped(out_q, ([], [], collections.Counter(failed_shards=1)), stop)
                else:
                    stop.wait(2 ** attempt)
            finally:
                if local_tmp is not None and local_tmp.exists():
                    local_tmp.unlink()
    finally:
        _put_unless_stopped(out_q, None, stop)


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
    workers: int = 4,
    clean_workers: int | None = None,
) -> None:
    """Prefetch shards on `workers` threads and clean CPU batches across processes when available."""
    workers = max(1, int(workers))
    if clean_workers is None:
        clean_workers = min(16, max(1, (os.cpu_count() or 1) // 2)) if workers > 1 else 0
    else:
        clean_workers = max(0, int(clean_workers))
    stop = threading.Event()
    written = 0
    todo = iter(enumerate(shard_paths, start=1))
    pending: collections.deque = collections.deque()

    pool_ctx = ProcessPoolExecutor(max_workers=clean_workers) if clean_workers > 1 else contextlib.nullcontext()
    with pool_ctx as clean_pool, ThreadPoolExecutor(max_workers=workers) as pool:

        def submit_next() -> None:
            entry = next(todo, None)
            if entry is None:
                return
            idx, rel = entry
            out_q: queue.Queue = queue.Queue(maxsize=PREFETCH_QUEUE_BATCHES)
            future = pool.submit(
                _prefetch_fineweb_shard,
                rel, hf_token, mode, tmp_dir, hq_score_threshold, leak_fps, out_q, stop, clean_pool,
            )
            pending.append((idx, out_q, future))

        try:
            # At most `workers` shards are in flight, so the oldest one is always running.
            for _ in range(workers):
                submit_next()
            while pending and not stop.is_set():
                idx, out_q, future = pending.popleft()
                while True:
                    item = out_q.get()
                    if item is None:
                        future.result()
                        break
                    texts, hq_flags, rejected = item
                    for reason, count in rejected.items():
                        writer.reject('fineweb2_hq', reason, count)
                    if texts:
                        written += writer.write_batch(texts, 'fineweb2_hq', to_hq=hq_flags)
                    if max_tokens and written >= max_tokens:
                        stop.set()
                        break
                if idx % 5 == 0 or idx == len(shard_paths) or stop.is_set():
                    log(f'  FineWeb2-HQ {idx}/{len(shard_paths)} shards: {written / 1e6:.1f}M tok')
                submit_next()
        finally:
            stop.set()


def news_document(headline, brief, content) -> str:
    parts = [normalize(p) for p in (headline, brief, content) if p]
    return '\n'.join(p for p in parts if p)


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
    buf: list[str] = []

    def flush() -> None:
        nonlocal written
        if buf:
            # Long clean articles also go to HQ, limited by writer.hq_caps['czech_news'].
            flags = [len(t) >= NEWS_HQ_MIN_CHARS for t in buf]
            written += writer.write_batch(buf, 'czech_news', to_hq=flags)
            buf.clear()

    for idx, nf in enumerate(files, start=1):
        lp = Path(hf_hub_download('hynky/czech_news_dataset_v2', nf, repo_type='dataset', local_dir=str(tmp_dir / 'news'), token=hf_token))
        pf = pq.ParquetFile(lp)
        for batch in pf.iter_batches(batch_size=4096, columns=['headline', 'brief', 'content']):
            data = batch.to_pydict()
            for h, b, c in zip(data['headline'], data['brief'], data['content']):
                txt = news_document(h, b, c)
                if len(txt) < 250:
                    writer.reject('czech_news', 'too_short')
                    continue
                reason = web_doc_reject_reason(txt)
                if reason:
                    writer.reject('czech_news', reason)
                    continue
                if has_velryba_leak(txt, leak_fps):
                    writer.reject('czech_news', 'velryba_leak')
                    continue
                buf.append(txt)
                if len(buf) >= 2000:
                    flush()
                if max_tokens and written >= max_tokens:
                    break
            if max_tokens and written >= max_tokens:
                break
        flush()
        lp.unlink(missing_ok=True)
        log(f'  Czech News {idx}/{len(files)}: {written / 1e6:.1f}M tok')
        if max_tokens and written >= max_tokens:
            break


def wiki_document(title: str, text: str) -> tuple[str | None, str | None]:
    """Return (document, None) for a usable article, else (None, rejection reason)."""
    if not title or not text or BAD_TITLE.search(title):
        return None, 'bad_title_or_empty'
    body = clean_wiki_article(text)
    if len(body) < 1500:
        return None, 'too_short'
    if not is_good_czech(body, min_diac=0.03, min_stop=0.07, max_digits=0.06):
        return None, 'not_good_czech'
    return f'{title}\n\n{body}', None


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
                doc, reason = wiki_document(title, text)
                if doc is None:
                    writer.reject('wikipedia_cs', reason)
                    continue
                if has_velryba_leak(doc, leak_fps):
                    writer.reject('wikipedia_cs', 'velryba_leak')
                    continue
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
                    writer.reject('finepdfs_edu', 'low_score')
                    continue
                if not text or len(text) > 400_000:
                    writer.reject('finepdfs_edu', 'bad_length')
                    continue
                cleaned = clean_pdf_text(text)
                if cleaned is None or len(cleaned) < 1000 or not is_good_czech(cleaned):
                    writer.reject('finepdfs_edu', 'dirty_text')
                    continue
                if has_velryba_leak(cleaned, leak_fps):
                    writer.reject('finepdfs_edu', 'velryba_leak')
                    continue
                buf.append(cleaned)
                if len(buf) >= 1000:
                    written += writer.write_batch(buf, 'finepdfs_edu', to_hq=True)
                    buf.clear()
        if buf:
            written += writer.write_batch(buf, 'finepdfs_edu', to_hq=True)
        lp.unlink(missing_ok=True)
        log(f'  FinePDFs-edu {i + 1}/{min(8, max_shards)}: {written / 1e6:.1f}M tok')


def download_wikisource(tmp_dir: Path) -> Path:
    """Download the cswikisource dump once; the tokenizer sample and the corpus share it."""
    ws_bz2 = tmp_dir / 'cswikisource.xml.bz2'
    if ws_bz2.exists():
        return ws_bz2
    part = tmp_dir / 'cswikisource.xml.bz2.part'
    req = urllib.request.Request(WS_URL, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=120) as resp, open(part, 'wb') as out_f:
        shutil.copyfileobj(resp, out_f)
    part.replace(ws_bz2)
    return ws_bz2


def iter_wikisource_docs(ws_bz2: Path):
    with bz2.open(ws_bz2, 'rb') as fin:
        keep = False
        for _, elem in ET.iterparse(fin, events=('end',)):
            tag = elem.tag
            if tag.endswith('}ns') or tag == 'ns':
                keep = elem.text in ('0', '104')
            elif tag.endswith('}text') or tag == 'text':
                if keep and elem.text:
                    doc = clean_ws(elem.text)
                    if doc:
                        yield doc
            if tag.endswith('}page') or tag == 'page':
                elem.clear()
                keep = False


def stream_wikisource(tmp_dir: Path, writer: ShardWriter, leak_fps: list[str]) -> None:
    ws_bz2 = download_wikisource(tmp_dir)
    written = 0
    buf: list[str] = []
    for doc in iter_wikisource_docs(ws_bz2):
        if has_velryba_leak(doc, leak_fps):
            writer.reject('wikisource_cs', 'velryba_leak')
            continue
        buf.append(doc)
        if len(buf) >= 1000:
            written += writer.write_batch(buf, 'wikisource_cs', to_hq=True)
            buf.clear()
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
                    writer.reject('fineweb2_extra', 'too_short')
                    continue
                norm = normalize(raw_t)
                if len(norm) < 250:
                    writer.reject('fineweb2_extra', 'too_short')
                    continue
                if has_velryba_leak(norm, leak_fps):
                    writer.reject('fineweb2_extra', 'velryba_leak')
                    continue
                buf.append(norm)
                if len(buf) >= 2000:
                    written += writer.write_batch(buf, 'fineweb2_extra', to_hq=False)
                    buf.clear()
        if buf:
            written += writer.write_batch(buf, 'fineweb2_extra', to_hq=False)
        lp.unlink(missing_ok=True)
        log(f'  FineWeb-2 extra {idx}/{len(files)}: {written / 1e6:.1f}M tok')


def _stream_web_texts(
    texts,
    source: str,
    max_tokens: int | None,
    written: int,
    writer: ShardWriter,
    leak_fps: list[str],
) -> int:
    """Clean an iterable of raw web texts into main_shards; returns the running token count."""
    buf: list[str] = []
    for raw_t in texts:
        if not raw_t or len(raw_t) < 250:
            writer.reject(source, 'too_short')
            continue
        fixed = fix_mojibake(raw_t)
        if fixed is None:
            writer.reject(source, 'mojibake')
            continue
        norm = normalize(fixed)
        if len(norm) < 250:
            writer.reject(source, 'too_short')
            continue
        reason = web_doc_reject_reason(norm)
        if reason:
            writer.reject(source, reason)
            continue
        if has_velryba_leak(norm, leak_fps):
            writer.reject(source, 'velryba_leak')
            continue
        buf.append(norm)
        if len(buf) >= 2000:
            written += writer.write_batch(buf, source, to_hq=False)
            buf.clear()
            if max_tokens and written >= max_tokens:
                return written
    if buf:
        written += writer.write_batch(buf, source, to_hq=False)
    return written


def _iter_jsonl_gz_texts(path: Path, writer: ShardWriter, source: str):
    with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                writer.reject(source, 'bad_json')
                continue
            yield obj.get('text') or obj.get('content')


def stream_but_lcc(
    hf_token: str | None,
    max_shards: int,
    tmp_dir: Path,
    max_tokens: int | None,
    writer: ShardWriter,
    leak_fps: list[str],
) -> None:
    """BUT-FIT/BUT-LCC (gated) train_*.jsonl.gz -> main_shards."""
    if max_shards <= 0:
        return
    repo = 'BUT-FIT/BUT-LCC'
    if not can_access_hf_file(repo, 'train_0.jsonl.gz', hf_token):
        return
    from huggingface_hub import hf_hub_download

    n_shards = min(BUT_LCC_TRAIN_SHARDS, max_shards)
    written = 0
    for i in range(n_shards):
        fn = f'train_{i}.jsonl.gz'
        lp: Path | None = None
        try:
            lp = Path(hf_hub_download(repo, fn, repo_type='dataset', local_dir=str(tmp_dir / 'but_lcc'), token=hf_token))
            texts = _iter_jsonl_gz_texts(lp, writer, 'but_lcc')
            written = _stream_web_texts(texts, 'but_lcc', max_tokens, written, writer, leak_fps)
        except Exception as exc:  # noqa: BLE001
            log(f'  [warn] BUT-LCC {fn} failed: {type(exc).__name__}: {exc}')
            writer.reject('but_lcc', 'failed_shards')
        finally:
            if lp is not None:
                lp.unlink(missing_ok=True)
        log(f'  BUT-LCC {i + 1}/{n_shards}: {written / 1e6:.1f}M tok')
        if max_tokens and written >= max_tokens:
            break


def instruct_row_pairs(row: dict, leak_fps: list[str]) -> tuple[ChatPairs | None, str | None]:
    """Return (chat pairs, None) for a clean Czech conversation, else (None, reason)."""
    pairs = pair_turns(extract_turns(row))
    if not pairs:
        return None, 'unparsed'
    pairs = tuple((normalize(q), normalize(a)) for q, a in pairs)
    if any(not q or not a for q, a in pairs):
        return None, 'empty_turn'
    text = render_chat(pairs)
    if any(has_wiki_leak(t) for pair in pairs for t in pair):
        return None, 'wiki_leak'
    if any(has_ai_refusal(a) for _, a in pairs):
        return None, 'ai_refusal'
    if len(text) > 400_000 or fix_mojibake(text) != text:
        return None, 'bad_text'
    if not all(czech_ok(q) and czech_ok(a) for q, a in pairs):
        return None, 'not_czech'
    if has_velryba_leak(text, leak_fps):
        return None, 'velryba_leak'
    return pairs, None


def stream_but_lcc_instruct(
    api,
    hf_token: str | None,
    max_tokens: int,
    tmp_dir: Path,
    writer: ShardWriter,
    leak_fps: list[str],
) -> None:
    """BUT-FIT/BUT-LCC-Instruct (gated) chats in the SFT template -> main_shards + hq_shards."""
    if not max_tokens or max_tokens <= 0:
        return
    repo = 'BUT-FIT/BUT-LCC-Instruct'
    source = 'but_lcc_instruct'
    if not can_access_hf_file(repo, 'data/part1-00000.parquet', hf_token):
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    try:
        files = sorted(
            f for f in api.list_repo_files(repo, repo_type='dataset')
            if f.startswith('data/part1-') and f.endswith('.parquet')
        )
    except Exception as exc:  # noqa: BLE001
        log(f'  [warn] cannot list {repo}: {type(exc).__name__}: {exc}')
        return

    written = 0
    parsed_any = False
    for idx, fn in enumerate(files, start=1):
        lp: Path | None = None
        try:
            lp = Path(hf_hub_download(repo, fn, repo_type='dataset', local_dir=str(tmp_dir / 'but_instruct'), token=hf_token))
            pf = pq.ParquetFile(lp)
            buf: list[ChatPairs] = []
            for batch in pf.iter_batches(batch_size=1024):
                data = batch.to_pydict()
                names = list(data)
                for values in zip(*(data[n] for n in names)):
                    pairs, reason = instruct_row_pairs(dict(zip(names, values)), leak_fps)
                    if reason != 'unparsed':
                        parsed_any = True
                    if pairs is None:
                        writer.reject(source, reason)
                        continue
                    buf.append(pairs)
                    if len(buf) >= 500:
                        written += writer.write_batch(buf, source, to_hq=True)
                        buf = []
                        if written >= max_tokens:
                            break
                if not parsed_any:
                    log(f'  [warn] {repo}: unrecognized schema, columns={names}')
                    return
                if written >= max_tokens:
                    break
            if buf and written < max_tokens:
                written += writer.write_batch(buf, source, to_hq=True)
        except Exception as exc:  # noqa: BLE001
            log(f'  [warn] {repo} {fn} failed: {type(exc).__name__}: {exc}')
            writer.reject(source, 'failed_shards')
        finally:
            if lp is not None:
                lp.unlink(missing_ok=True)
        log(f'  BUT-LCC-Instruct {idx}/{len(files)}: {written / 1e6:.1f}M tok')
        if written >= max_tokens:
            break


def stream_hplt(
    api,
    hf_token: str | None,
    max_shards: int,
    tmp_dir: Path,
    writer: ShardWriter,
    leak_fps: list[str],
) -> None:
    """Optional HPLT/HPLT2.0_cleaned ces_Latn parquet shards -> main_shards."""
    if max_shards <= 0:
        return
    repo = 'HPLT/HPLT2.0_cleaned'
    try:
        files = list_hf_parquets(api, repo, 'ces_Latn_1')[:max_shards]
    except Exception as exc:  # noqa: BLE001
        log(f'  [warn] cannot list {repo}: {type(exc).__name__}: {exc}')
        return
    if not files or not can_access_hf_file(repo, files[0], hf_token):
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    written = 0
    for idx, fn in enumerate(files, start=1):
        lp: Path | None = None
        try:
            lp = Path(hf_hub_download(repo, fn, repo_type='dataset', local_dir=str(tmp_dir / 'hplt'), token=hf_token))
            pf = pq.ParquetFile(lp)
            texts = (
                t for batch in pf.iter_batches(batch_size=4096, columns=['text'])
                for t in batch.column(0).to_pylist()
            )
            written = _stream_web_texts(texts, 'hplt', None, written, writer, leak_fps)
        except Exception as exc:  # noqa: BLE001
            log(f'  [warn] {repo} {fn} failed: {type(exc).__name__}: {exc}')
            writer.reject('hplt', 'failed_shards')
        finally:
            if lp is not None:
                lp.unlink(missing_ok=True)
        log(f'  HPLT {idx}/{len(files)}: {written / 1e6:.1f}M tok')


def extra_hq_documents(txt_path: Path) -> list[str]:
    raw = txt_path.read_text(encoding='utf-8')
    return [d.strip() for d in raw.split('\n\n\n') if len(d.strip()) >= 400]


def stream_extra_hq_dir(extra_dir: Path, writer: ShardWriter, leak_fps: list[str], hq_repeat: int = 2) -> None:
    if not extra_dir.is_dir():
        log(f'  [warn] extra HQ dir {extra_dir} does not exist')
        return
    for txt_path in sorted(extra_dir.glob('*.txt')):
        source = f'extra_{txt_path.stem}'
        written = 0
        skipped_leak = 0
        buf: list[str] = []
        for doc in extra_hq_documents(txt_path):
            if has_velryba_leak(doc, leak_fps):
                skipped_leak += 1
                writer.reject(source, 'velryba_leak')
                continue
            buf.append(doc)
            if len(buf) >= 500:
                written += writer.write_batch(buf, source, to_hq=True, hq_repeat=hq_repeat)
                buf.clear()
        if buf:
            written += writer.write_batch(buf, source, to_hq=True, hq_repeat=hq_repeat)
        log(f'  Extra HQ {txt_path.name}: {written / 1e6:.1f}M tok, {hq_repeat}x in HQ '
            f'(skipped {skipped_leak} val_velryba overlaps)')


def _write_sample(fout, texts, budget: int) -> int:
    """Append documents until `budget` UTF-8 bytes are written; returns the bytes written."""
    written = 0
    if budget <= 0:
        return 0
    for text in texts:
        if not text:
            continue
        blk = text + '\n\n'
        fout.write(blk)
        written += len(blk.encode('utf-8'))
        if written >= budget:
            break
    return written


def _sample_parquet(fout, pf, columns: list[str], to_text, budget: int, rng) -> int:
    """Sample documents spread over the row groups of one parquet file."""
    groups = rng.permutation(pf.num_row_groups)
    per_group = budget // max(1, min(len(groups), 16)) + 1
    written = 0
    for g in groups:
        if written >= budget:
            break
        data = pf.read_row_group(int(g), columns=columns).to_pydict()
        docs = (to_text(*row) for row in zip(*(data[c] for c in columns)))
        written += _write_sample(fout, docs, min(per_group, budget - written))
    return written


def build_tokenizer_sample(
    sample_file: Path,
    tmp_dir: Path,
    target_bytes: int,
    api,
    fw_hq_shards: list[str],
    fw_hq_mode: str,
    hf_token: str | None,
    extra_hq_dir: Path | None,
    leak_fps: list[str],
) -> dict[str, int]:
    """Write a balanced tokenizer training sample; returns the bytes taken per source.

    FineWeb2-HQ is sampled last and takes whatever the other sources could not fill.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    rng = np.random.default_rng(42)
    mix = dict.fromkeys(TOKENIZER_MIX, 0)
    quota = {k: int(target_bytes * v) for k, v in TOKENIZER_MIX.items()}

    def web_text(raw):
        if not raw or len(raw) < 250:
            return None
        norm = normalize(raw)
        return norm if is_clean_web_doc(norm) and not has_velryba_leak(norm, leak_fps) else None

    def news_text(headline, brief, content):
        txt = news_document(headline, brief, content)
        return txt if len(txt) >= 250 and is_clean_web_doc(txt) and not has_velryba_leak(txt, leak_fps) else None

    def wiki_text(title, text):
        doc, _ = wiki_document(title, text)
        return doc if doc and not has_velryba_leak(doc, leak_fps) else None

    with open(sample_file, 'w', encoding='utf-8') as fout:
        # Literature: private .txt books (half of the quota) and Wikisource.
        txt_files = sorted(extra_hq_dir.glob('*.txt')) if extra_hq_dir and extra_hq_dir.is_dir() else []
        ws_budget = quota['literature'] // 2 if txt_files else quota['literature']
        def wikisource_docs():  # lazy: the download runs inside take_wikisource's try block
            for i, d in enumerate(iter_wikisource_docs(download_wikisource(tmp_dir))):
                if i % 4 == 0 and not has_velryba_leak(d, leak_fps):
                    yield d

        ws_docs = wikisource_docs()

        def take_wikisource(budget: int) -> None:
            try:
                mix['literature'] += _write_sample(fout, ws_docs, budget)
            except Exception as exc:  # noqa: BLE001
                log(f'  [warn] tokenizer sample: Wikisource unavailable: {type(exc).__name__}: {exc}')

        take_wikisource(ws_budget)
        for n, txt_path in enumerate(txt_files):
            books = extra_hq_documents(txt_path)
            docs = (books[i] for i in rng.permutation(len(books)) if not has_velryba_leak(books[i], leak_fps))
            share = (quota['literature'] - mix['literature']) // (len(txt_files) - n)
            mix['literature'] += _write_sample(fout, docs, share)
        # Small books cannot fill their half; Wikisource takes up the rest.
        take_wikisource(quota['literature'] - mix['literature'])

        try:
            lp = Path(hf_hub_download('wikimedia/wikipedia', '20231101.cs/train-00000-of-00004.parquet',
                                      repo_type='dataset', local_dir=str(tmp_dir / 'wiki'), token=hf_token))
            mix['wikipedia_cs'] = _sample_parquet(
                fout, pq.ParquetFile(lp), ['title', 'text'], wiki_text, quota['wikipedia_cs'], rng)
        except Exception as exc:  # noqa: BLE001
            log(f'  [warn] tokenizer sample: Wikipedia unavailable: {type(exc).__name__}: {exc}')

        try:
            files = sorted(
                f for f in api.list_repo_files('hynky/czech_news_dataset_v2', repo_type='dataset')
                if f.startswith('data/train-') and f.endswith('.parquet')
            )
            picks = files[:1] if target_bytes <= 50_000_000 else files[::max(1, len(files) // 3)][:3]
            for n, nf in enumerate(picks):
                lp = Path(hf_hub_download('hynky/czech_news_dataset_v2', nf, repo_type='dataset',
                                          local_dir=str(tmp_dir / 'news'), token=hf_token))
                share = (quota['czech_news'] - mix['czech_news']) // (len(picks) - n)
                mix['czech_news'] += _sample_parquet(
                    fout, pq.ParquetFile(lp), ['headline', 'brief', 'content'], news_text, share, rng)
        except Exception as exc:  # noqa: BLE001
            log(f'  [warn] tokenizer sample: Czech News unavailable: {type(exc).__name__}: {exc}')

        fw_budget = target_bytes - sum(mix.values())
        picks = fw_hq_shards[::max(1, len(fw_hq_shards) // 4)][:4]
        for n, rel in enumerate(picks):
            if fw_budget - mix['fineweb2_hq'] <= 0:
                break
            local_tmp: Path | None = None
            if fw_hq_mode == 'stream':
                f_handle = HfFileSystem(token=hf_token).open(f'datasets/epfml/FineWeb2-HQ/{rel}', 'rb')
            else:
                local_tmp = Path(hf_hub_download('epfml/FineWeb2-HQ', rel, repo_type='dataset',
                                                 local_dir=str(tmp_dir / 'tok_fw'), token=hf_token))
                f_handle = open(local_tmp, 'rb')
            with f_handle:
                share = (fw_budget - mix['fineweb2_hq']) // (len(picks) - n)
                mix['fineweb2_hq'] += _sample_parquet(
                    fout, pq.ParquetFile(f_handle), ['text'], web_text, share, rng)
            if local_tmp is not None and local_tmp.exists():
                local_tmp.unlink()

    return mix


def build_tokenizer(
    out_dir: Path,
    tmp_dir: Path,
    vocab_size: int,
    sample_mb: int,
    api,
    fw_hq_shards: list[str],
    fw_hq_mode: str,
    hf_token: str | None,
    extra_hq_dir: Path | None,
    leak_fps: list[str],
):
    from tokenizer import FastBPETokenizer

    log(f'Training custom Rust ByteLevel BPE tokenizer (vocab={vocab_size}, sample={sample_mb} MB)...')
    sample_file = tmp_dir / 'tok_sample.txt'
    mix = build_tokenizer_sample(
        sample_file, tmp_dir, sample_mb * 1_000_000, api, fw_hq_shards, fw_hq_mode, hf_token,
        extra_hq_dir, leak_fps,
    )
    total = max(1, sum(mix.values()))
    log('  tokenizer sample mix: ' + ', '.join(
        f'{k} {v / 1e6:.1f} MB ({100 * v / total:.0f}%)' for k, v in mix.items()))

    tok = FastBPETokenizer.natrenuj_ze_souboru([sample_file], velikost_slovniku=vocab_size)
    tok.uloz(out_dir / 'tokenizer.json')
    sample_file.unlink(missing_ok=True)
    log(f'Tokenizer ready ({tok.velikost()} tokens).')
    return tok


def sample_snippets(shard_dir: Path, tok, count: int = 3, chars: int = 200, seed: int = 0) -> list[str]:
    """Decode a few random snippets from the written shards for a visual sanity check."""
    paths = [p for p in sorted(shard_dir.glob('*.bin')) if p.stat().st_size >= 4]
    if not paths:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        arr = np.memmap(paths[int(rng.integers(len(paths)))], dtype=np.uint16, mode='r')
        start = int(rng.integers(0, max(1, len(arr) - chars)))
        text = tok.decode(arr[start:start + chars].tolist()).strip('�')
        out.append(text[:chars])
    return out


def write_audit_report(out_dir: Path, writer: ShardWriter, tok) -> dict:
    report = writer.audit()
    report['snippets'] = {
        'main': sample_snippets(out_dir / 'main_shards', tok, seed=1),
        'hq': sample_snippets(out_dir / 'hq_shards', tok, seed=2),
    }
    (out_dir / 'audit_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f'\n{"source":<24}{"main %":>8}{"hq %":>8}{"chars/tok":>11}{"docs":>12}{"rejected":>12}')
    for src, row in report['sources'].items():
        fertility = f'{row["chars_per_token"]:.2f}' if row['chars_per_token'] else '-'
        print(f'{src:<24}{row["main_share_pct"]:>8.2f}{row["hq_share_pct"]:>8.2f}{fertility:>11}'
              f'{row["docs"]:>12,}{sum(row["rejected"].values()):>12,}')
    print(f'chars/token: main {report["main_chars_per_token"]:.2f}, hq {report["hq_chars_per_token"]:.2f}')
    for name, snippets in report['snippets'].items():
        for snippet in snippets:
            print(f'[{name}] {snippet!r}')
    print(flush=True)
    return report


def apply_preset(args: argparse.Namespace) -> None:
    def default(name: str, value) -> None:
        if getattr(args, name) is None:
            setattr(args, name, value)

    if args.preset == 'smoke':
        values = {
            'fwhq_shards': 1, 'fwhq_max_tokens': 30_000_000,
            'news_shards': 1, 'news_max_tokens': 15_000_000,
            'wiki_shards': 1, 'wiki_max_tokens': 10_000_000,
            'finepdfs_shards': 0, 'wikisource': False, 'fineweb2_shards': 0,
            'but_lcc_shards': 0, 'but_lcc_max_tokens': 10_000_000, 'but_instruct_max_tokens': 0,
            'shard_tokens': 20_000_000, 'tok_sample_mb': 25,
        }
    else:  # 500m / 1b
        big = args.preset == '1b'
        values = {
            'fwhq_shards': 90, 'news_shards': 11, 'wiki_shards': 4, 'finepdfs_shards': 8,
            'wikisource': True, 'fineweb2_shards': 6 if big else 2,
            'but_lcc_shards': 2 if big else 1,
            'but_lcc_max_tokens': 6_000_000_000 if big else 4_000_000_000,
            'but_instruct_max_tokens': 150_000_000,
            'shard_tokens': 200_000_000, 'tok_sample_mb': 200,
        }
    for name, value in values.items():
        default(name, value)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='Prepare sharded Czech pretraining + HQ corpus')
    ap.add_argument('--preset', choices=['smoke', '500m', '1b'], default='500m')
    ap.add_argument('--out', type=str, default='data/corpus_cz')
    ap.add_argument('--vocab', type=int, default=32768)
    ap.add_argument('--tokenizer', type=str, default=None, help='Reuse an existing tokenizer.json')
    ap.add_argument('--hq-score', type=float, default=0.50, help='FineWeb2-HQ quality_score threshold for hq_shards')
    ap.add_argument('--fw-hq-mode', choices=['stream', 'download'], default='stream')
    ap.add_argument('--workers', type=int, default=4, help='FineWeb2-HQ prefetch threads')
    ap.add_argument('--clean-workers', type=int, default=None, help='ProcessPoolExecutor workers for FineWeb2-HQ cleaning (default: auto)')
    ap.add_argument('--fwhq-shards', type=int, default=None)
    ap.add_argument('--fwhq-max-tokens', type=int, default=None)
    ap.add_argument('--news-shards', type=int, default=None)
    ap.add_argument('--news-max-tokens', type=int, default=None)
    ap.add_argument('--wiki-shards', type=int, default=None)
    ap.add_argument('--wiki-max-tokens', type=int, default=None)
    ap.add_argument('--finepdfs-shards', type=int, default=None)
    ap.add_argument('--fineweb2-shards', type=int, default=None)
    ap.add_argument('--but-lcc-shards', type=int, default=None, help='BUT-LCC train shards (gated)')
    ap.add_argument('--but-lcc-max-tokens', type=int, default=None)
    ap.add_argument('--but-instruct-max-tokens', type=int, default=None, help='BUT-LCC-Instruct tokens (gated)')
    ap.add_argument('--hplt-shards', type=int, default=0, help='HPLT2.0_cleaned ces_Latn shards')
    ap.add_argument('--wikisource', action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument('--extra-hq-dir', type=str, default=None, help='Optional local dir with HQ .txt files (e.g. mlp_eknihy.txt)')
    ap.add_argument('--extra-hq-repeat', type=int, default=2, help='Copies of each extra HQ doc in hq_shards')
    ap.add_argument('--shard-tokens', type=int, default=None)
    ap.add_argument('--tok-sample-mb', type=int, default=None)
    return ap


def parse_args() -> argparse.Namespace:
    return build_arg_parser().parse_args()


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
    extra_dir = Path(args.extra_hq_dir).resolve() if args.extra_hq_dir else None

    velryba_path = (REPO_ROOT / 'vanilla' / 'data' / 'bila_velryba.txt').resolve()
    velryba_train_txt, velryba_val_txt = gpu_cfg.rozdel_velrybu(velryba_path, 0.1)
    leak_fps = build_velryba_leak_fingerprints(velryba_path, from_text=velryba_val_txt)

    fwhq_all = list_hf_parquets(api, 'epfml/FineWeb2-HQ', 'ces_Latn')
    fwhq_selected = fwhq_all[:args.fwhq_shards]
    log(f'FineWeb2-HQ ces_Latn: using {len(fwhq_selected)}/{len(fwhq_all)} shards '
        f'(mode={args.fw_hq_mode}, workers={args.workers})')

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
            api=api,
            fw_hq_shards=fwhq_selected or fwhq_all,
            fw_hq_mode=args.fw_hq_mode,
            hf_token=hf_token,
            extra_hq_dir=extra_dir,
            leak_fps=leak_fps,
        )

    writer = ShardWriter(out_dir=out_dir, tokenizer=tok, shard_tokens=args.shard_tokens,
                         hq_caps={'czech_news': NEWS_HQ_CAP})
    t0 = time.time()

    # Add 90% train split of Bila velryba cleanly to both main and HQ
    writer.write_batch([velryba_train_txt], 'velryba_train', to_hq=True)

    log('[1/8] Streaming epfml/FineWeb2-HQ (text, quality_score, language_score only)...')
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
        workers=args.workers,
        clean_workers=args.clean_workers,
    )

    log(f'[2/8] Downloading & streaming hynky/czech_news_dataset_v2 ({args.news_shards} shards)...')
    stream_czech_news(api, hf_token, args.news_shards, tmp_dir, args.news_max_tokens, writer, leak_fps)

    log(f'[3/8] Downloading & cleaning wikimedia/wikipedia 20231101.cs ({args.wiki_shards} shards)...')
    stream_wikipedia(hf_token, args.wiki_shards, tmp_dir, args.wiki_max_tokens, writer, leak_fps)

    log(f'[4/8] Downloading & cleaning HuggingFaceFW/finepdfs-edu ({args.finepdfs_shards} shards)...')
    stream_finepdfs(hf_token, args.finepdfs_shards, tmp_dir, writer, leak_fps)

    if args.wikisource:
        log('[5/8] Downloading & cleaning Czech Wikisource...')
        stream_wikisource(tmp_dir, writer, leak_fps)

    log(f'[6/8] BUT-LCC ({args.but_lcc_shards} shards) and BUT-LCC-Instruct...')
    stream_but_lcc(hf_token, args.but_lcc_shards, tmp_dir, args.but_lcc_max_tokens, writer, leak_fps)
    stream_but_lcc_instruct(api, hf_token, args.but_instruct_max_tokens, tmp_dir, writer, leak_fps)

    if args.fineweb2_shards > 0 or args.hplt_shards > 0:
        log(f'[7/8] Extra web shards: FineWeb-2 ({args.fineweb2_shards}), HPLT ({args.hplt_shards})...')
        stream_fineweb2(api, hf_token, args.fineweb2_shards, tmp_dir, writer, leak_fps)
        stream_hplt(api, hf_token, args.hplt_shards, tmp_dir, writer, leak_fps)

    if extra_dir:
        log(f'[8/8] Adding local extra HQ files from {extra_dir}...')
        stream_extra_hq_dir(extra_dir, writer, leak_fps, hq_repeat=args.extra_hq_repeat)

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
    write_audit_report(out_dir, writer, tok)
    log(
        f'DONE in {time.time() - t0:.1f}s -> main {stats["train_tokens"] / 1e6:.1f}M tok '
        f'({stats["main_shards"]} shards), hq {stats["hq_tokens"] / 1e6:.1f}M tok '
        f'({stats["hq_shards"]} shards), val {stats["val_tokens"] / 1e6:.2f}M tok'
    )


if __name__ == '__main__':
    main()
