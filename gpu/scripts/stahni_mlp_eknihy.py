"""Stáhne volně dostupné e-knihy Městské knihovny v Praze (cca 3000 titulů) a převede EPUB na čistý UTF-8 text.

Postup:
  1. katalogové API https://www.mlp.cz/katalog/api/titul/search (dotaz na deskriptor "elektronické knihy")
  2. pro každý titul s polem `digi` (formát epub) stáhne
     https://web2.mlp.cz/koweb/AA/BB/CC/DD/EE/<digi_ptr_soubor>.epub  (titul_key doplněný na 10 číslic)
  3. EPUB (zip s XHTML) -> text: odstavce, html.unescape, bez tiráže/obálky MLP

Výstup: <out>/mlp_eknihy.txt (dokumenty oddělené prázdným řádkem + '\n\n') a <out>/mlp_eknihy_meta.jsonl
"""

import argparse
import html
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

UA = 'Mozilla/5.0 (X11; Linux x86_64) minigpt-czech-research'
API = 'https://www.mlp.cz/katalog/api/titul/search'
KOWEB = 'https://web2.mlp.cz/koweb/'
# Bílá velryba = validační benchmark val_velryba -> nesmí být v trénovacích datech
EXCLUDE = {4430883}


def get(url: str, timeout: int = 60, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))
    return b''


def list_titles(query: str) -> list[dict]:
    out, frm, size = [], 0, 100
    while True:
        qs = urllib.parse.urlencode({'size': size, 'from': frm, 'query': query, 'source': 'full'})
        d = json.loads(get(f'{API}?{qs}'))
        hits = d['hits']['hits']
        if not hits:
            break
        for h in hits:
            out.append(h['_source'])
        frm += size
        print(f'  katalog: {frm}/{d["hits"]["total"]["value"]}', flush=True)
        if frm >= d['hits']['total']['value']:
            break
        time.sleep(0.5)
    return out


def koweb_dir(key: int) -> str:
    s = f'{int(key):010d}'
    return KOWEB + '/'.join(s[i:i + 2] for i in range(0, 10, 2)) + '/'


RE_SCRIPT = re.compile(r'<(script|style|head)[^>]*>.*?</\1>', re.S | re.I)
RE_BLOCK = re.compile(r'</?(p|div|h[1-6]|br|li|tr|blockquote|section|title)[^>]*>', re.I)
RE_TAG = re.compile(r'<[^>]+>')
RE_WS = re.compile(r'[ \t   ]+')
SKIP_FILE = re.compile(r'(cover|obalka|titul|tiraz|tiráž|copyright|toc|nav|obsah|about|colophon|impressum)', re.I)
BOILER = re.compile(r'(Městská knihovna v Praze|www\.mlp\.cz|e-knihovna|Creative Commons|ISBN|Tato e-kniha|'
                    r'Licence|licenc|Verze \d|Vydání v elektronické podobě|Online verze|Odpovědný redaktor)', re.I)


def xhtml_to_text(raw: str) -> str:
    s = RE_SCRIPT.sub(' ', raw)
    s = RE_BLOCK.sub('\n', s)
    s = RE_TAG.sub('', s)
    s = html.unescape(s)
    lines = [RE_WS.sub(' ', ln).strip() for ln in s.split('\n')]
    return '\n'.join(ln for ln in lines if ln)


def epub_to_text(data: bytes) -> str:
    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    # pořadí kapitol z OPF spine
    order = []
    opf = next((n for n in names if n.endswith('.opf')), None)
    if opf:
        o = z.read(opf).decode('utf-8', 'ignore')
        base = opf.rsplit('/', 1)[0] + '/' if '/' in opf else ''
        manifest = dict(re.findall(r'<item[^>]*?id="([^"]+)"[^>]*?href="([^"]+)"', o))
        manifest.update({i: h for h, i in re.findall(r'<item[^>]*?href="([^"]+)"[^>]*?id="([^"]+)"', o)})
        for idref in re.findall(r'<itemref[^>]*idref="([^"]+)"', o):
            if idref in manifest:
                order.append(base + urllib.parse.unquote(manifest[idref]))
    if not order:
        order = sorted(n for n in names if n.lower().endswith(('.xhtml', '.html', '.htm')))
    parts = []
    for n in order:
        if n not in names or SKIP_FILE.search(n.rsplit('/', 1)[-1]):
            continue
        t = xhtml_to_text(z.read(n).decode('utf-8', 'ignore'))
        # krátké soubory s tiráží / licencí vynech
        if len(t) < 1500 and BOILER.search(t):
            continue
        parts.append(t)
    return '\n\n'.join(parts).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--sleep', type=float, default=0.7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cat_p = out / '_mlp_katalog.json'
    if cat_p.exists():
        titles = json.loads(cat_p.read_text())
    else:
        titles = list_titles('elektronické knihy Městská knihovna v Praze')
        cat_p.write_text(json.dumps(titles, ensure_ascii=False))
    seen, todo = set(), []
    for t in titles:
        if 'čeština' not in (t.get('jazyk') or []):
            continue
        ep = [d for d in (t.get('digi') or []) if d.get('digi_format') == 'epub']
        if t['titul_key'] in EXCLUDE:
            continue
        if ep and t['titul_key'] not in seen:
            seen.add(t['titul_key'])
            todo.append((t, ep[0]))
    print(f'Titulů s EPUB v češtině: {len(todo)}', flush=True)

    done_p = out / 'mlp_eknihy_meta.jsonl'
    done = set()
    if done_p.exists():
        done = {json.loads(l)['titul_key'] for l in done_p.open()}
    with open(out / 'mlp_eknihy_raw.txt', 'a', encoding='utf-8') as ft, open(done_p, 'a', encoding='utf-8') as fm:
        for i, (t, d) in enumerate(todo):
            key = t['titul_key']
            if key in done:
                continue
            url = koweb_dir(key) + urllib.parse.quote(d['digi_ptr_soubor']) + '.epub'
            meta = {'titul_key': key, 'nazev': (t.get('nazev') or [''])[0],
                    'autor': (t.get('zahlavi') or t.get('autor_zahlavi') or [''])[0],
                    'rok': (t.get('rok') or [''])[0], 'url': url}
            try:
                txt = epub_to_text(get(url))
                meta['chars'] = len(txt)
                if len(txt) >= 2000:
                    ft.write(txt.replace('\x00', '') + '\n\n\n')
            except Exception as e:  # noqa: BLE001
                meta['error'] = str(e)[:200]
                meta['chars'] = 0
            fm.write(json.dumps(meta, ensure_ascii=False) + '\n')
            fm.flush()
            if i % 50 == 0:
                print(f'  [{i}/{len(todo)}] {meta["nazev"][:50]} {meta["chars"]}', flush=True)
            time.sleep(a.sleep)


if __name__ == '__main__':
    main()
