"""Configuration loader and validator for the GPU MiniGPT track."""

import sys
import tomllib
from pathlib import Path

KOREN = Path(__file__).resolve().parent.parent
SOUBOR = KOREN / 'nastaveni.toml'
VYSTUP = KOREN / 'vystup'

VYCHOZI = {
    'nazev_pokusu': 'gpu_v1',
    'data': {
        'adresar': 'data/pripravene',
        'velryba_soubor': '../vanilla/data/bila_velryba.txt',
        'velryba_validace': 0.1,
    },
    'tokenizer': {
        'slovnik': 16384,
    },
    'model': {
        'vrstvy': 10,
        'hlavy': 8,
        'kv_hlavy': 4,
        'sirka': 512,
        'ffn_sirka': 1408,
        'kontext': 512,
        'dropout': 0.05,
    },
    'trenink': {
        'kroky': 4000,
        'max_minut': 30,
        'davka': 16,
        'akumulace': 4,
        'uceni': 0.0006,
        'min_uceni': 0.00006,
        'zahrati': 200,
        'weight_decay': 0.1,
        'eval_kazdych': 250,
        'eval_davek': 40,
        'bf16': True,
        'compile': False,
        'resume_from': '',
        'seed': 42,
    },
    'ukazka': {
        'zacatek': 'Kapitán Achab',
        'delka': 300,
        'teplota': 0.8,
        'top_k': 50,
        'top_p': 0.9,
        'penale_opakovani': 1.12,
    },
}


def chyba(zprava):
    print(f'\nCHYBA: {zprava}\n', flush=True)
    sys.exit(1)


def nacti(cesta=SOUBOR):
    try:
        data = tomllib.loads(Path(cesta).read_text(encoding='utf-8'))
    except FileNotFoundError:
        chyba(f'Nenašel jsem {cesta}.')
    except tomllib.TOMLDecodeError as e:
        chyba(f'Chyba zápisu v {cesta}: {e}')

    cfg = {'nazev_pokusu': str(data.get('nazev_pokusu', VYCHOZI['nazev_pokusu']))}
    for sekce, hodnoty in VYCHOZI.items():
        if isinstance(hodnoty, dict):
            cfg[sekce] = {**hodnoty, **data.get(sekce, {})}

    m = cfg['model']
    if m['sirka'] % m['hlavy'] != 0:
        chyba(f'[model] sirka={m["sirka"]} není dělitelná hlavy={m["hlavy"]}.')
    if m['hlavy'] % m['kv_hlavy'] != 0:
        chyba(f'[model] hlavy={m["hlavy"]} není dělitelné kv_hlavy={m["kv_hlavy"]}.')
    if (m['sirka'] // m['hlavy']) % 2 != 0:
        chyba('[model] dimenze hlavy (sirka / hlavy) musí být sudá kvůli RoPE.')
    return cfg


def rozdel_velrybu(cesta, podil=0.1):
    """Exact same validation split as vanilla/src/nastaveni.py for fair BPC comparison."""
    text = Path(cesta).read_text(encoding='utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')
    hranice = int(len(text) * (1 - podil))
    rez = text.rfind('\n', 0, hranice)
    if rez < hranice * 0.9:
        rez = hranice
    return text[:rez], text[rez:]
