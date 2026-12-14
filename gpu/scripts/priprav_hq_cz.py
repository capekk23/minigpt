"""Sestaví vysoce kvalitní český korpus pro annealing / mid-training do gpu/data/hq_cz/.

Zdroje (každý -> jeden .txt, dokumenty oddělené prázdnými řádky '\n\n\n'):
  mlp          e-knihy Městské knihovny v Praze (nejdřív spusť stahni_mlp_eknihy.py)
  gutenberg    Project Gutenberg, české knihy (gutendex API)
  wiki         česká Wikipedie (wikimedia/wikipedia 20231101.cs), ořezané sekce Reference/Odkazy
  wikimedia    Wikiknihy + Wikiverzita + Wikizprávy (aktuální dumpy dumps.wikimedia.org)
  finepdfs     HuggingFaceFW/finepdfs-edu ces_Latn (vzdělávací PDF), průměrné edu skóre >= 2.5
  czpd         PleIAs/Czech-PD (veřejně volná díla před 1884), jen dokumenty s dobrým OCR
  titulky      OPUS OpenSubtitles v2018 mono cs, bloky dialogů s dobrou diakritikou

Použití:  python -I priprav_hq_cz.py --only wiki,finepdfs ...
Pracuje čistě na CPU.
"""

import argparse
import ast
import bz2
import collections
import gzip
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hq_cz_utils import (ParaDedup, RE_EMAIL, RE_HYPHEN_BREAK, RE_MULTI_NL, RE_URL, RE_WORD, doc_key,  # noqa: E402
                         fix_mojibake, is_good_czech, normalize, text_stats)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data' / 'hq_cz'
RAW = OUT / '_raw'
STATS = OUT / '_stats'
SEP = '\n\n\n'
UA = 'Mozilla/5.0 (X11; Linux x86_64) minigpt-czech-research'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Writer:
    def __init__(self, name: str, dedup: ParaDedup | None = None):
        self.name = name
        self.path = OUT / f'{name}.txt'
        self.f = open(self.path, 'w', encoding='utf-8')
        self.docs = 0
        self.chars = 0
        self.rejected = collections.Counter()
        self.seen_docs: set[bytes] = set()
        self.dedup = dedup
        self.extra: dict = {}

    def add(self, doc: str, min_chars: int = 500) -> bool:
        k = doc_key(doc)
        if k in self.seen_docs:
            self.rejected['dup_doc'] += 1
            return False
        if self.dedup is not None:
            doc = self.dedup(doc)
        if len(doc) < min_chars:
            self.rejected['short_after_dedup'] += 1
            return False
        self.seen_docs.add(k)
        self.f.write(doc + SEP)
        self.docs += 1
        self.chars += len(doc)
        return True

    def reject(self, why: str):
        self.rejected[why] += 1

    def close(self, **info):
        self.f.close()
        st = {'source': self.name, 'file': self.path.name, 'docs': self.docs, 'chars': self.chars,
              'bytes': self.path.stat().st_size, 'rejected': dict(self.rejected), **self.extra, **info}
        STATS.mkdir(parents=True, exist_ok=True)
        (STATS / f'{self.name}.json').write_text(json.dumps(st, ensure_ascii=False, indent=1))
        log(f'[{self.name}] docs={self.docs:,} chars={self.chars / 1e6:.1f}M rejected={dict(self.rejected)}')


def get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------------------------------------------------------- MLP
MLP_BOILER = re.compile(r'(www\.mlp\.cz|e-knihovna|Městská knihovna v Praze|Creative Commons|ISBN|'
                        r'Verze \d|Licence|Upozornění pro čtenáře|Text neprošel|vydala Městská knihovna)', re.I)


def unwrap_hard_breaks(doc: str) -> str:
    """Spojí řádky tvrdě zalomené uvnitř odstavce (próza), poezii nechá být."""
    lines = doc.split('\n')
    cand = sum(1 for a, b in zip(lines, lines[1:]) if 50 <= len(a) <= 95 and b[:1].islower())
    if cand < 0.25 * max(1, len(lines)):
        return doc
    out = []
    for ln in lines:
        if out and out[-1] and ln[:1].islower() and 50 <= len(out[-1].rsplit('\n', 1)[-1]) and out[-1][-1:] not in '.!?':
            out[-1] = out[-1] + ' ' + ln
        else:
            out.append(ln)
    return '\n'.join(out)


def src_mlp(dedup):
    w = Writer('mlp_eknihy', dedup)
    raw = RAW / 'mlp' / 'mlp_eknihy_raw.txt'
    buf = raw.read_text(encoding='utf-8')
    for doc in buf.split(SEP):
        doc = normalize(doc)
        lines = [ln for ln in doc.split('\n') if not (len(ln) < 300 and MLP_BOILER.search(ln))]
        doc = unwrap_hard_breaks('\n'.join(lines).strip())
        if len(doc) < 3000:
            w.reject('short')
            continue
        # poezie má kratší řádky, ale pořád musí být česky
        if not is_good_czech(doc[:200000], min_diac=0.03, min_stop=0.08):
            w.reject('not_czech_quality')
            continue
        w.add(doc, 3000)
    meta = [json.loads(l) for l in open(RAW / 'mlp' / 'mlp_eknihy_meta.jsonl', encoding='utf-8')]
    w.close(titles_in_catalog=len(meta), download_errors=sum(1 for m in meta if m.get('error')),
            origin='https://www.mlp.cz/katalog (e-knihy, deskriptor „elektronické knihy“) -> web2.mlp.cz/koweb/*.epub')


# ---------------------------------------------------------------- Gutenberg
PG_START = re.compile(r'\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*', re.I)
PG_END = re.compile(r'\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG', re.I)


def src_gutenberg(dedup):
    w = Writer('gutenberg_cs', dedup)
    url = 'https://gutendex.com/books/?languages=cs'
    books = []
    while url:
        d = json.loads(get(url))
        books += d['results']
        url = d.get('next')
    for b in books:
        fm = b.get('formats', {})
        u = next((v for k, v in fm.items() if k.startswith('text/plain') and 'utf-8' in k), None) \
            or next((v for k, v in fm.items() if k.startswith('text/plain')), None)
        if not u:
            w.reject('no_txt')
            continue
        try:
            t = get(u).decode('utf-8', 'ignore')
        except Exception:  # noqa: BLE001
            w.reject('download')
            continue
        m = PG_START.search(t)
        if m:
            t = t[m.end():]
        m = PG_END.search(t)
        if m:
            t = t[:m.start()]
        # PG txt má tvrdé zalomení řádků -> spoj řádky v odstavci
        paras = [' '.join(p.split('\n')) for p in re.split(r'\n\s*\n', t.replace('\r', ''))]
        t = normalize('\n'.join(p.strip() for p in paras if p.strip()
                                 and not re.match(r'(Produced by|Thanks to|This (e)?book|E-text|Transcriber)', p.strip(), re.I)))
        t = re.sub(r'-{5,}\s*\(?[^)\n]{0,30}\)?\s*-{0,}|\(\d+\. ?str\.\)|~{3,}', '', t)
        t = normalize(t)
        if not is_good_czech(t[:200000], min_diac=0.03, min_stop=0.08):
            w.reject('not_czech_quality')
            continue
        w.add(t, 3000)
        time.sleep(1)
    w.close(books_listed=len(books), origin='gutendex.com/books/?languages=cs')


# ---------------------------------------------------------------- Wikipedia
WIKI_STOP = {'Reference', 'Poznámky', 'Související články', 'Externí odkazy', 'Literatura', 'Odkazy',
             'Galerie', 'Bibliografie', 'Prameny', 'Zdroje', 'Dílo', 'Diskografie', 'Filmografie',
             'Ocenění', 'Seznam děl'}
BAD_TITLE = re.compile(r'^(Seznam|Rozcestník)|\(rozcestník\)|^\d{3,4}$|^\d+\. (leden|únor|březen|duben|květen|červen|'
                       r'červenec|srpen|září|říjen|listopad|prosinec)', re.I)


def clean_wiki_article(text: str) -> str:
    lines = [ln.strip() for ln in normalize(text).split('\n')]
    out = []
    for i, ln in enumerate(lines):
        if ln in WIKI_STOP:
            break
        if not ln:
            continue
        if len(ln) >= 80 or (len(ln) >= 40 and ln[-1] in '.!?:“"'):
            out.append(ln)
        elif len(ln) <= 60 and ln[-1] not in '.,;' and i + 1 < len(lines) and len(lines[i + 1]) >= 80:
            out.append('\n' + ln)  # nadpis sekce před odstavcem
    return RE_MULTI_NL.sub('\n\n', '\n'.join(out)).strip()


def src_wiki(dedup, vocab_out: Path):
    w = Writer('wikipedie_cs', dedup)
    vocab = collections.Counter()
    for p in sorted((RAW / 'wiki').rglob('*.parquet')):
        t = pq.read_table(p, columns=['title', 'text'])
        for title, text in zip(t['title'].to_pylist(), t['text'].to_pylist()):
            if BAD_TITLE.search(title):
                w.reject('bad_title')
                continue
            body = clean_wiki_article(text)
            if len(body) < 1500:
                w.reject('short')
                continue
            if not is_good_czech(body, min_diac=0.03, min_stop=0.07, max_digits=0.06):
                w.reject('quality')
                continue
            if w.add(f'{title}\n\n{body}', 1500):
                vocab.update(x.lower() for x in RE_WORD.findall(body))
        log(f'  wiki {p.name}: {w.docs:,}')
    keep = [k for k, v in vocab.items() if v >= 3]
    vocab_out.write_text('\n'.join(keep), encoding='utf-8')
    w.close(origin='HF wikimedia/wikipedia 20231101.cs', vocab_words=len(keep))


# ---------------------------------------------------------------- Wikiknihy/verzita/zprávy
RE_COMMENT = re.compile(r'<!--.*?-->', re.S)
RE_REF = re.compile(r'<ref[^>]*>.*?</ref>|<ref[^/]*/>', re.S | re.I)
RE_TAG = re.compile(r'<[^>]+>')
RE_TABLE = re.compile(r'\{\|.*?\|\}', re.S)
RE_TEMPLATE = re.compile(r'\{\{[^{}]*\}\}')
RE_FILE = re.compile(r'\[\[(?:Soubor|File|Image|Obrázek|Kategorie|Category|Media):[^\]]*\]\]', re.I)
RE_LINK_PIPE = re.compile(r'\[\[[^|\]]*\|([^\]]+)\]\]')
RE_LINK = re.compile(r'\[\[([^\]]+)\]\]')
RE_EXT_LINK = re.compile(r'\[https?://\S+\s+([^\]]+)\]|\[https?://\S+\]')
RE_HEADING = re.compile(r'^=+\s*(.*?)\s*=+$', re.M)
RE_BOLD_ITALIC = re.compile(r"'{2,5}")
RE_MATH = re.compile(r'<math>.*?</math>|<syntaxhighlight.*?</syntaxhighlight>|<source.*?</source>|<pre>.*?</pre>',
                     re.S | re.I)


def clean_wikitext(raw: str) -> str:
    if not raw or raw.lstrip().upper().startswith(('#REDIRECT', '#PŘESMĚRUJ')):
        return ''
    s = normalize(raw)
    s = RE_COMMENT.sub('', s)
    s = RE_REF.sub('', s)
    s = RE_MATH.sub('', s)
    s = RE_TABLE.sub('', s)
    for _ in range(5):
        s2 = RE_TEMPLATE.sub('', s)
        if s2 == s:
            break
        s = s2
    s = RE_FILE.sub('', s)
    s = RE_LINK_PIPE.sub(r'\1', s)
    s = RE_LINK.sub(r'\1', s)
    s = RE_EXT_LINK.sub(r'\1', s)
    s = RE_TAG.sub('', s)
    out = []
    for ln in s.split('\n'):
        ln = ln.strip()
        h = RE_HEADING.match(ln)
        if h:
            if h.group(1).strip() in WIKI_STOP:
                break
            out.append('\n' + h.group(1).strip())
            continue
        ln = RE_BOLD_ITALIC.sub('', ln)
        if not ln or ln[0] in '|!{}':
            continue
        if ln[0] in '*#:;':
            ln = '– ' + ln.lstrip('*#:; ')
            if len(ln) < 20:
                continue
        out.append(ln)
    return RE_MULTI_NL.sub('\n\n', '\n'.join(out)).strip()


def iter_dump(path: Path):
    ns = None
    with bz2.open(path, 'rb') as f:
        for _, elem in ET.iterparse(f, events=('end',)):
            tag = elem.tag.rsplit('}', 1)[-1]
            if tag == 'page':
                title = elem.findtext('{*}title') or ''
                nsv = elem.findtext('{*}ns')
                text = elem.findtext('{*}revision/{*}text') or ''
                if nsv == '0':
                    yield title, text
                elem.clear()


def src_wikimedia(dedup):
    for proj, name, min_len in [('cswikibooks', 'wikiknihy_cs', 600), ('cswikiversity', 'wikiverzita_cs', 600),
                                ('cswikinews', 'wikizpravy_cs', 500)]:
        w = Writer(name, dedup)
        for title, text in iter_dump(RAW / 'wm' / f'{proj}-latest-pages-articles.xml.bz2'):
            body = clean_wikitext(text)
            if len(body) < min_len:
                w.reject('short')
                continue
            if not is_good_czech(body, min_words=80, min_diac=0.03, min_stop=0.07):
                w.reject('quality')
                continue
            w.add(f'{title.split("/")[-1]}\n\n{body}', min_len)
        w.close(origin=f'https://dumps.wikimedia.org/{proj}/latest/')


# ---------------------------------------------------------------- FinePDFs-edu
RE_PAGE_NUM = re.compile(r'^(\d{1,4}|[-–—]\s*\d{1,4}\s*[-–—]|strana \d+( z \d+)?|\d+ / \d+)$', re.I)
RE_DOTS = re.compile(r'\.{5,}|…{3,}|_{5,}')


def clean_pdf_text(t: str) -> str | None:
    t = fix_mojibake(t)
    if t is None:
        return None
    t = normalize(t)
    t = RE_HYPHEN_BREAK.sub(r'\1\2', t)
    lines, short = [], 0
    for ln in t.split('\n'):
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
    if not nonempty or short / len(nonempty) > 0.45:  # tabulky, formuláře, rozsypané sazby
        return None
    return RE_MULTI_NL.sub('\n\n', '\n'.join(lines)).strip()


def src_finepdfs(dedup, shards: int, min_score: float):
    from huggingface_hub import hf_hub_download
    w = Writer('finepdfs_edu_cs', dedup)
    for i in range(shards):
        fn = f'data/ces_Latn/train/000_{i:05d}.parquet'
        local = RAW / 'finepdfs' / fn
        if not local.exists():
            log(f'  stahuji {fn}')
            hf_hub_download('HuggingFaceFW/finepdfs-edu', fn, repo_type='dataset', local_dir=str(RAW / 'finepdfs'))
        pf = pq.ParquetFile(local)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=['text', 'fw_edu_scores', 'full_doc_lid_score'])
            for text, sc, lid in zip(t['text'].to_pylist(), t['fw_edu_scores'].to_pylist(),
                                     t['full_doc_lid_score'].to_pylist()):
                sc = ast.literal_eval(sc) if isinstance(sc, str) else sc
                if not sc or sum(sc) / len(sc) < min_score:
                    w.reject('edu_score')
                    continue
                if float(lid or 0) < 0.9:
                    w.reject('lid')
                    continue
                if len(text) > 400_000:
                    w.reject('too_long')
                    continue
                c = clean_pdf_text(text)
                if c is None:
                    w.reject('mojibake_or_tables')
                    continue
                if len(c) < 1000 or not is_good_czech(c):
                    w.reject('quality')
                    continue
                w.add(c, 1000)
        log(f'  finepdfs shard {i}: docs={w.docs:,} chars={w.chars / 1e6:.0f}M')
        local.unlink()  # šetříme disk
    w.close(origin='HF HuggingFaceFW/finepdfs-edu ces_Latn', min_edu_score=min_score, shards=shards)


# ---------------------------------------------------------------- Czech-PD
def src_czpd(dedup, vocab_path: Path, min_known: float):
    vocab = set(vocab_path.read_text(encoding='utf-8').split('\n'))
    w = Writer('czech_pd', dedup)
    scores = []
    for p in sorted((RAW / 'czpd').glob('*.parquet')):
        t = pq.read_table(p, columns=['title', 'creator', 'publication_date', 'text'])
        for title, creator, year, text in zip(*(t[c].to_pylist() for c in ['title', 'creator', 'publication_date', 'text'])):
            if not text or len(text) < 5000:
                w.reject('short')
                continue
            t2 = normalize(re.sub(r'(\w)¬\s*', r'\1', RE_HYPHEN_BREAK.sub(r'\1\2', text)))
            words = [x.lower() for x in RE_WORD.findall(t2)]
            if not words:
                w.reject('empty')
                continue
            known = sum(1 for x in words if x in vocab) / len(words)
            scores.append(known)
            if known < min_known:
                w.reject('ocr_or_archaic')
                continue
            # OCR řádky -> odstavce: spoj řádky, které nekončí koncem věty
            paras, cur = [], []
            for ln in t2.split('\n'):
                if not ln:
                    if cur:
                        paras.append(' '.join(cur))
                        cur = []
                    continue
                cur.append(ln)
            if cur:
                paras.append(' '.join(cur))
            paras = [x for x in paras if len(x) >= 40 and text_stats(x)['alpha'] > 0.7]
            doc = '\n'.join(paras)
            if not is_good_czech(doc, min_diac=0.03, min_stop=0.08):
                w.reject('quality')
                continue
            w.add(f'{title}\n{creator or ""} ({year})\n\n{doc}', 5000)
    scores.sort()
    w.extra['known_word_ratio_quantiles'] = [round(scores[int(q * (len(scores) - 1))], 3)
                                             for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if scores else []
    w.close(origin='HF PleIAs/Czech-PD', min_known_word_ratio=min_known)


# ---------------------------------------------------------------- Titulky
SUB_BAD = re.compile(r'(titulky|přeložil|překlad|subtitles|opensubtitles|www\.|\.com|\.cz|synchro|'
                     r'přečas|úprava|korekce|ripped|sync|♪|#)', re.I)


def src_titulky(max_mb: int, keep_every: int):
    w = Writer('titulky_cs', None)
    url = 'https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/cs.txt.gz'
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    block, nblk = [], 0
    with urllib.request.urlopen(req, timeout=300) as r, gzip.open(r, 'rt', encoding='utf-8', errors='ignore') as f:
        for line in f:
            ln = line.strip().lstrip('-– ').strip()
            if not ln or SUB_BAD.search(ln):
                continue
            block.append(ln)
            if len(block) < 60:
                continue
            nblk += 1
            if nblk % keep_every == 0:
                doc = normalize('\n'.join(block))
                st = text_stats(doc)
                if st['diac'] >= 0.05 and st['cz_stop'] >= 0.12 and st['en_stop'] <= 0.03 and st['upper_words'] < 0.05:
                    w.add(doc, 800)
                else:
                    w.reject('quality')
            block = []
            if w.chars >= max_mb * 1_000_000:
                break
    w.close(origin=url, keep_every_nth_block=keep_every, lines_per_block=60)


def ensure_raw(only: list[str]):
    """Stáhne chybějící surová data (HF parquet, Wikimedia dumpy) do _raw/."""
    from huggingface_hub import hf_hub_download
    if 'wiki' in only and not list((RAW / 'wiki').rglob('*.parquet')):
        for i in range(4):
            hf_hub_download('wikimedia/wikipedia', f'20231101.cs/train-0000{i}-of-00004.parquet',
                            repo_type='dataset', local_dir=str(RAW / 'wiki'))
    if 'czpd' in only and not list((RAW / 'czpd').glob('*.parquet')):
        for fn in ('czech_pd_1.parquet', 'czech_pd_2.parquet'):
            hf_hub_download('PleIAs/Czech-PD', fn, repo_type='dataset', local_dir=str(RAW / 'czpd'))
    if 'wikimedia' in only:
        (RAW / 'wm').mkdir(parents=True, exist_ok=True)
        for proj in ('cswikibooks', 'cswikiversity', 'cswikinews'):
            dst = RAW / 'wm' / f'{proj}-latest-pages-articles.xml.bz2'
            if not dst.exists():
                dst.write_bytes(get(f'https://dumps.wikimedia.org/{proj}/latest/{dst.name}', timeout=600))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='mlp,gutenberg,wiki,wikimedia,finepdfs,czpd,titulky')
    ap.add_argument('--finepdfs-shards', type=int, default=8)
    ap.add_argument('--finepdfs-min-score', type=float, default=2.5)
    ap.add_argument('--czpd-min-known', type=float, default=0.90)
    ap.add_argument('--titulky-mb', type=int, default=500)
    ap.add_argument('--titulky-every', type=int, default=3)
    a = ap.parse_args()
    only = a.only.split(',')
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_raw(only)
    # Pořadí = priorita při deduplikaci odstavců (knihy > wiki > pdf > OCR)
    dedup = ParaDedup(150)
    vocab = OUT / '_stats' / 'wiki_vocab.txt'
    vocab.parent.mkdir(parents=True, exist_ok=True)
    if 'mlp' in only:
        src_mlp(dedup)
    if 'gutenberg' in only:
        src_gutenberg(dedup)
    if 'wiki' in only:
        src_wiki(dedup, vocab)
    if 'wikimedia' in only:
        src_wikimedia(dedup)
    if 'finepdfs' in only:
        src_finepdfs(dedup, a.finepdfs_shards, a.finepdfs_min_score)
    if 'czpd' in only:
        src_czpd(dedup, vocab, a.czpd_min_known)
    if 'titulky' in only:
        src_titulky(a.titulky_mb, a.titulky_every)
    log(f'paragraph dedup dropped: {dedup.dropped:,}')


if __name__ == '__main__':
    main()
