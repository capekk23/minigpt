"""Společné čisticí a kvalitativní funkce pro HQ český korpus (annealing) a SFT v3."""

import hashlib
import html
import re
import unicodedata

CZ_DIAC = set('áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ')
CZ_STOP = set('a i v ve na se je že to s z do o k ke by jako ale jsem jsou byl byla bylo není pro po od za '
              'jeho její jen už tak co když než aby nebo který která které což tam tak také ještě při '
              'mezi před pod nad bez proto podle jak kde kdy tento této tohoto mu mi mě si jsme jste'.split())
EN_STOP = set('the and of in is that it for with as was are be this not or have from which an with '
              'you your can will what how'.split())

MOJIBAKE = re.compile(r'(Ä›|Å¡|Å™|Ã¡|Ã­|Ã©|Ã½|Å¯|â€|Ä\u008d|Å¾|Ã³|Ä\u008f|Å¥)')
RE_CTRL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​‌‍﻿­]')
RE_SPACES = re.compile(r'[ \t  -   　]+')
RE_MULTI_NL = re.compile(r'\n{3,}')
RE_URL = re.compile(r'https?://\S+|www\.\S+')
RE_EMAIL = re.compile(r'\S+@\S+\.\w+')
RE_WORD = re.compile(r'[^\W\d_]+', re.U)
RE_HYPHEN_BREAK = re.compile(r'(\w)-\s*\n\s*(\w)')


def fix_mojibake(s: str) -> str | None:
    """UTF-8 přečtené jako cp1252 -> zkusí opravit; když nejde, vrátí None."""
    if not MOJIBAKE.search(s):
        return s
    try:
        fixed = s.encode('cp1252', errors='strict').decode('utf-8', errors='strict')
        return fixed if not MOJIBAKE.search(fixed) else None
    except (UnicodeEncodeError, UnicodeDecodeError):
        return None


def normalize(s: str) -> str:
    s = html.unescape(html.unescape(s)) if '&' in s else s
    s = unicodedata.normalize('NFC', s)
    s = RE_CTRL.sub('', s).replace('\r\n', '\n').replace('\r', '\n')
    lines = [RE_SPACES.sub(' ', ln).strip() for ln in s.split('\n')]
    s = '\n'.join(lines)
    return RE_MULTI_NL.sub('\n\n', s).strip()


def text_stats(s: str) -> dict:
    words = RE_WORD.findall(s)
    nw = len(words) or 1
    letters = sum(len(w) for w in words) or 1
    low = [w.lower() for w in words]
    return {
        'words': len(words),
        'diac': sum(1 for ch in s if ch in CZ_DIAC) / letters,
        'cz_stop': sum(1 for w in low if w in CZ_STOP) / nw,
        'en_stop': sum(1 for w in low if w in EN_STOP) / nw,
        'alpha': letters / max(1, len(s)),
        'digits': sum(ch.isdigit() for ch in s) / max(1, len(s)),
        'upper_words': sum(1 for w in words if len(w) > 2 and w.isupper()) / nw,
        'mean_word': letters / nw,
    }


def is_good_czech(s: str, min_words: int = 50, min_diac: float = 0.035, min_stop: float = 0.10,
                  max_en: float = 0.05, min_alpha: float = 0.62, max_digits: float = 0.08) -> bool:
    st = text_stats(s)
    return (st['words'] >= min_words and st['diac'] >= min_diac and st['cz_stop'] >= min_stop
            and st['en_stop'] <= max_en and st['alpha'] >= min_alpha and st['digits'] <= max_digits
            and st['upper_words'] <= 0.08 and 3.0 <= st['mean_word'] <= 9.0)


def doc_key(s: str, n: int = 800) -> bytes:
    """Klíč pro deduplikaci dokumentů (normalizovaný začátek + délka v řádu)."""
    norm = re.sub(r'\W+', '', s[:n].lower())
    return hashlib.blake2b(norm.encode(), digest_size=8).digest()


def para_key(p: str) -> int:
    norm = re.sub(r'\W+', '', p.lower())
    return int.from_bytes(hashlib.blake2b(norm.encode(), digest_size=8).digest(), 'little')


class ParaDedup:
    """Odstraňuje odstavce (>= min_len znaků), které už se v korpusu objevily."""

    def __init__(self, min_len: int = 150):
        self.seen: set[int] = set()
        self.min_len = min_len
        self.dropped = 0

    def __call__(self, doc: str) -> str:
        out = []
        for p in doc.split('\n'):
            if len(p) >= self.min_len:
                k = para_key(p)
                if k in self.seen:
                    self.dropped += 1
                    continue
                self.seen.add(k)
            out.append(p)
        return RE_MULTI_NL.sub('\n\n', '\n'.join(out)).strip()
