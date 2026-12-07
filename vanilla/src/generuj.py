"""Psaní s natrénovaným modelem: zadáš začátek textu, model pokračuje.

Spouští ho generuj.bat (vybereš si model) a START.bat po tréninku (poslední model).
Příkazy: /teplota 1.2   /delka 500   /model (jiný model)   prázdný řádek = konec
"""

import os
import sys
import tomllib

import torch

torch.set_flush_denormal(True)      # rychlejší výpočet na procesoru (viz trenuj.py)

import nastaveni as N
import tokenizer as T
from model import MiniGPT


def modely():
    return sorted(p for p in N.VYSTUP.glob('*/model.pt'))


def vyber():
    seznam = modely()
    if not seznam:
        N.chyba('Zatím tu není žádný natrénovaný model. Spusť nejdřív START.bat.')
    print('\nNatrénované modely:')
    for i, p in enumerate(seznam, 1):
        stav = torch.load(p, map_location='cpu', weights_only=False)
        print(f'  {i:>2}) {p.parent.name}   BPC {stav["val_bpc"]:.3f}'.replace('.', ','))
    volba = input(f'Číslo modelu (Enter = poslední, {len(seznam)}): ').strip()
    if volba.isdigit() and 1 <= int(volba) <= len(seznam):
        return seznam[int(volba) - 1]
    return seznam[-1]


def vyber_zarizeni():
    volba = os.environ.get('MINIGPT_DEVICE', 'auto').strip().lower()
    if volba == 'cpu':
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def nacti_model(cesta, zarizeni):
    stav = torch.load(cesta, map_location=zarizeni, weights_only=False)
    model = MiniGPT(stav['velikost_slovniku'], **stav['model']).to(zarizeni)
    model.load_state_dict(stav['stav'])
    tok = T.nacti(cesta.parent / 'tokenizer.json')
    uk = tomllib.loads((cesta.parent / 'nastaveni.toml').read_text(encoding='utf-8')).get('ukazka', {})
    return model, tok, uk


def main():
    zarizeni = vyber_zarizeni()
    cesta = modely()[-1] if '--posledni' in sys.argv and modely() else vyber()
    model, tok, uk = nacti_model(cesta, zarizeni)
    teplota, delka = float(uk.get('teplota', 0.8)), int(uk.get('delka', 200))
    print(f'\nModel: {cesta.parent.name} ({zarizeni})')
    print('Napiš začátek textu a Enter. Příkazy: /teplota 1.2  /delka 500  /model   (prázdný řádek = konec)')
    while True:
        try:
            vstup = input(f'\n[teplota {teplota:g}, délka {delka}] Začátek> ')
        except (EOFError, KeyboardInterrupt):
            break
        if not vstup.strip():
            break
        if vstup.startswith('/'):
            prikaz, _, hodnota = vstup[1:].partition(' ')
            try:
                if prikaz == 'teplota':
                    teplota = min(5.0, max(0.05, float(hodnota.replace(',', '.'))))
                elif prikaz == 'delka':
                    delka = min(5000, max(1, int(hodnota)))
                elif prikaz == 'model':
                    cesta = vyber()
                    model, tok, _ = nacti_model(cesta, zarizeni)
                    print(f'Model: {cesta.parent.name} ({zarizeni})')
                else:
                    print('Neznámý příkaz. Znám /teplota, /delka a /model.')
            except ValueError:
                print('Za příkazem čekám číslo, třeba /teplota 1.2')
            continue
        ids = tok.encode(vstup)
        zacatek = len(tok.decode(ids))
        vystup = model.generuj(ids, delka, teplota, stop=lambda x: len(tok.decode(x)) >= zacatek + delka)
        print(tok.decode(vystup))


if __name__ == '__main__':
    main()
