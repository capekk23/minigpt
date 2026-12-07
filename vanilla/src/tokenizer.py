"""Tokenizery: převod textu na čísla (tokeny) a zpět.

Model nepracuje s písmeny, ale s čísly. Tokenizer určí, na jaké kousky se text rozseká:

- "znaky": každý znak je jeden token. Slovník je malý (asi 120 znaků), ale text je dlouhý
  a model se musí naučit i to, jak se píšou slova.
- "bpe": byte-pair encoding. Začne se znaky a opakovaně se slučuje nejčastější sousední
  dvojice, dokud slovník nemá zadanou velikost. Častá slova pak jsou jeden token
  (" velryba"), vzácná se rozpadnou na kousky. Text je asi 3× kratší než po znacích.
  Mezery a konce řádků zůstávají součástí tokenů, takže decode() vrátí přesně původní text.

Neznámý znak (který v trénovacím textu nebyl) se stane tokenem <UNK> a vypíše se jako „�“.
"""

import heapq
import json
import re
from collections import Counter

UNK = '<UNK>'

# Kousky textu pro BPE: konec řádku | slovo s mezerou před ním | interpunkce s mezerou | mezery | jiné
KOUSKY = re.compile(r'\n| ?\w+| ?[^\w\s]+| +|\s')


class ZnakovyTokenizer:
    druh = 'znaky'

    def __init__(self, slovnik=None):
        self.slovnik = slovnik or [UNK]
        self._id = {z: i for i, z in enumerate(self.slovnik)}

    def natrenuj(self, text):
        self.__init__([UNK] + sorted(set(text)))

    def encode(self, text):
        return [self._id.get(z, 0) for z in text]

    def decode(self, ids):
        return ''.join(self.slovnik[i] if i > 0 else '�' for i in ids)

    def velikost(self):
        return len(self.slovnik)

    def to_dict(self):
        return {'druh': self.druh, 'slovnik': self.slovnik}


class BPETokenizer:
    """Sennrichův BPE nad znaky (převzato z projektu MiniGPT, varianta se zachováním mezer)."""
    druh = 'bpe'

    def __init__(self, velikost_slovniku=3000):
        self.velikost_slovniku = velikost_slovniku
        self.slovnik = [UNK]
        self.merges = []
        self._postav_indexy()

    def _postav_indexy(self):
        self._id = {t: i for i, t in enumerate(self.slovnik)}
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}

    def natrenuj(self, text):
        pocty_slov = Counter(KOUSKY.findall(text))
        slova = [list(w) for w in pocty_slov]
        pocty = list(pocty_slov.values())

        # výchozí abeceda: všechny znaky podle četnosti
        pocty_znaku = Counter()
        for slovo, c in zip(slova, pocty):
            for z in slovo:
                pocty_znaku[z] += c
        abeceda = sorted(pocty_znaku, key=lambda z: (-pocty_znaku[z], z))
        rozpocet = self.velikost_slovniku - 1
        abeceda = abeceda[:rozpocet]

        # počty sousedních dvojic a kde se vyskytují
        pary = Counter()
        par_ve_slovech = {}
        for wi, (slovo, c) in enumerate(zip(slova, pocty)):
            for par in zip(slovo, slovo[1:]):
                pary[par] += c
                par_ve_slovech.setdefault(par, set()).add(wi)
        halda = [(-c, par) for par, c in pary.items()]
        heapq.heapify(halda)

        self.merges = []
        while len(self.merges) < rozpocet - len(abeceda):
            nejlepsi = None
            while halda:
                neg_c, par = heapq.heappop(halda)
                aktualni = pary.get(par, 0)
                if -neg_c != aktualni:          # zastaralý záznam v haldě
                    if aktualni > 0:
                        heapq.heappush(halda, (-aktualni, par))
                    continue
                nejlepsi, pocet = par, aktualni
                break
            if nejlepsi is None or pocet < 2:
                break
            a, b = nejlepsi
            for wi in list(par_ve_slovech.get(nejlepsi, ())):
                stare = slova[wi]
                nove = self._sluc(stare, a, b)
                c = pocty[wi]
                stare_pary, nove_pary = Counter(zip(stare, stare[1:])), Counter(zip(nove, nove[1:]))
                for par in set(stare_pary) | set(nove_pary):
                    delta = (nove_pary.get(par, 0) - stare_pary.get(par, 0)) * c
                    if delta:
                        n = pary.get(par, 0) + delta
                        if n > 0:
                            pary[par] = n
                            heapq.heappush(halda, (-n, par))
                        else:
                            pary.pop(par, None)
                    if par in nove_pary:
                        par_ve_slovech.setdefault(par, set()).add(wi)
                    else:
                        par_ve_slovech.get(par, set()).discard(wi)
                slova[wi] = nove
            par_ve_slovech.pop(nejlepsi, None)
            self.merges.append((a, b))

        slovnik, videno = [], set()
        for t in [UNK] + abeceda + [a + b for a, b in self.merges]:
            if t not in videno:
                videno.add(t)
                slovnik.append(t)
        self.slovnik = slovnik
        self._postav_indexy()

    @staticmethod
    def _sluc(symboly, a, b):
        out, i = [], 0
        while i < len(symboly):
            if i < len(symboly) - 1 and symboly[i] == a and symboly[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(symboly[i])
                i += 1
        return out

    def _zakoduj_kousek(self, kousek):
        hotovo = self._cache.get(kousek)
        if hotovo is not None:
            return hotovo
        symboly = list(kousek)
        while len(symboly) > 1:
            par = min(zip(symboly, symboly[1:]), key=lambda p: self._rank.get(p, float('inf')))
            if par not in self._rank:
                break
            symboly = self._sluc(symboly, *par)
        ids = [self._id.get(s, 0) for s in symboly]
        self._cache[kousek] = ids
        return ids

    def encode(self, text):
        ids = []
        for kousek in KOUSKY.findall(text):
            ids.extend(self._zakoduj_kousek(kousek))
        return ids

    def decode(self, ids):
        return ''.join(self.slovnik[i] if i > 0 else '�' for i in ids)

    def velikost(self):
        return len(self.slovnik)

    def to_dict(self):
        return {'druh': self.druh, 'velikost_slovniku': self.velikost_slovniku,
                'slovnik': self.slovnik, 'merges': [list(p) for p in self.merges]}


def vytvor(druh, velikost_slovniku):
    return ZnakovyTokenizer() if druh == 'znaky' else BPETokenizer(velikost_slovniku)


def uloz(tok, cesta):
    cesta.write_text(json.dumps(tok.to_dict(), ensure_ascii=False), encoding='utf-8')


def nacti(cesta):
    d = json.loads(cesta.read_text(encoding='utf-8'))
    if d['druh'] == 'znaky':
        return ZnakovyTokenizer(d['slovnik'])
    tok = BPETokenizer(d['velikost_slovniku'])
    tok.slovnik = d['slovnik']
    tok.merges = [tuple(p) for p in d['merges']]
    tok._postav_indexy()
    return tok
