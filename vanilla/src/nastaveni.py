"""Načtení nastaveni.toml, kontrola hodnot a načtení trénovacího textu."""

import sys
import tomllib
from pathlib import Path

KOREN = Path(__file__).resolve().parent.parent
SOUBOR = KOREN / 'nastaveni.toml'
VYSTUP = KOREN / 'vystup'

# Konzole Windows zvládne češtinu sama; přesměrovaný výstup (do souboru) pište v UTF-8
for _proud in (sys.stdout, sys.stderr):
    if not _proud.isatty():
        _proud.reconfigure(encoding='utf-8', errors='replace')

VYCHOZI = {
    'nazev_pokusu': 'pokus',
    'data': {'soubor': 'data/bila_velryba.txt', 'validace': 0.1},
    'tokenizer': {'druh': 'bpe', 'slovnik': 3000},
    'model': {'vrstvy': 4, 'hlavy': 4, 'sirka': 128, 'kontext': 64, 'dropout': 0.1},
    'trenink': {'epochy': 10, 'max_minut': 20, 'davka': 32, 'uceni': 0.002, 'seed': 42},
    'ukazka': {'zacatek': 'Kapitán Achab', 'delka': 200, 'teplota': 0.8},
}

# (sekce, klíč, typ, minimum, maximum)
PRAVIDLA = [
    ('data', 'validace', float, 0.01, 0.5),
    ('tokenizer', 'slovnik', int, 50, 30000),
    ('model', 'vrstvy', int, 1, 32),
    ('model', 'hlavy', int, 1, 64),
    ('model', 'sirka', int, 8, 2048),
    ('model', 'kontext', int, 4, 2048),
    ('model', 'dropout', float, 0.0, 0.9),
    ('trenink', 'epochy', float, 0.01, 1000),
    ('trenink', 'max_minut', float, 0, 10000),
    ('trenink', 'davka', int, 1, 4096),
    ('trenink', 'uceni', float, 1e-6, 1.0),
    ('trenink', 'seed', int, 0, 2**31),
    ('ukazka', 'delka', int, 1, 100000),
    ('ukazka', 'teplota', float, 0.01, 10),
]


def chyba(zprava):
    print(f'\nCHYBA: {zprava}\n', flush=True)
    sys.exit(1)


def nacti(cesta=SOUBOR):
    try:
        data = tomllib.loads(cesta.read_text(encoding='utf-8'))
    except FileNotFoundError:
        chyba(f'Nenašel jsem {cesta}.')
    except tomllib.TOMLDecodeError as e:
        chyba(f'V souboru {cesta.name} je chyba zápisu: {e}\n'
              '(Text musí být v uvozovkách, desetinná čísla s tečkou: 0.1, ne 0,1.)')
    cfg = {'nazev_pokusu': str(data.get('nazev_pokusu', VYCHOZI['nazev_pokusu']))}
    for sekce, hodnoty in VYCHOZI.items():
        if isinstance(hodnoty, dict):
            cfg[sekce] = {**hodnoty, **data.get(sekce, {})}
    for sekce, klic, typ, lo, hi in PRAVIDLA:
        h = cfg[sekce][klic]
        if isinstance(h, bool) or not isinstance(h, (int, float)) or (typ is int and h != int(h)):
            chyba(f'[{sekce}] {klic} = {h!r}: čekám {"celé číslo" if typ is int else "číslo"}.')
        if not lo <= h <= hi:
            chyba(f'[{sekce}] {klic} = {h}: povolený rozsah je {lo} až {hi}.')
        cfg[sekce][klic] = typ(h)
    if cfg['tokenizer']['druh'] not in ('bpe', 'znaky'):
        chyba(f'[tokenizer] druh = "{cfg["tokenizer"]["druh"]}": povoleno je "bpe" nebo "znaky".')
    m = cfg['model']
    if m['sirka'] % m['hlavy']:
        chyba(f'[model] sirka = {m["sirka"]} nejde rozdělit na hlavy = {m["hlavy"]} beze zbytku '
              f'(zkus třeba hlavy = {next(h for h in (8, 4, 2, 1) if m["sirka"] % h == 0)}).')
    return cfg


def nacti_text(soubor):
    cesta = Path(soubor)
    if not cesta.is_absolute():
        cesta = KOREN / cesta
    if cesta.is_dir():
        soubory = sorted(cesta.glob('*.txt'))
        if not soubory:
            chyba(f'Ve složce {cesta} není žádný .txt soubor.')
    elif cesta.exists():
        soubory = [cesta]
    else:
        chyba(f'Trénovací data {cesta} neexistují. Zkontroluj [data] soubor v nastaveni.toml.')
    casti = []
    for f in soubory:
        surove = f.read_bytes()
        try:
            casti.append(surove.decode('utf-8-sig'))
        except UnicodeDecodeError:
            casti.append(surove.decode('cp1250', errors='replace'))
            print(f'Pozor: {f.name} není v UTF-8, čtu ho jako Windows-1250. '
                  'Kdyby byla divná písmena, ulož soubor jako UTF-8.')
    text = '\n'.join(casti).replace('\r\n', '\n').replace('\r', '\n')
    return text, soubory


def rozdel(text, podil):
    """Trénovací a validační část; řez na konci řádku poblíž hranice."""
    hranice = int(len(text) * (1 - podil))
    rez = text.rfind('\n', 0, hranice)
    if rez < hranice * 0.9:
        rez = hranice
    return text[:rez], text[rez:]
