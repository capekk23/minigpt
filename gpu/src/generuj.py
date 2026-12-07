"""Interactive text generation CLI for MiniGPTPro (GPU/CPU)."""

import os
import sys
import tomllib
from pathlib import Path

import torch

import nastaveni as N
from model import MiniGPTPro
from tokenizer import FastBPETokenizer


def vyber_zarizeni():
    volba = os.environ.get('MINIGPT_DEVICE', 'auto').strip().lower()
    if volba == 'cpu':
        return torch.device('cpu')
    if torch.cuda.is_available():
        if torch.version.hip:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        return torch.device('cuda')
    return torch.device('cpu')


def modely():
    return sorted(p for p in N.VYSTUP.glob('*/model.pt'))


def vyber():
    seznam = modely()
    if not seznam:
        N.chyba('Zatím není žádný natrénovaný GPU model. Spusť ./run.sh train.')
    print('\nNatrénované modely:')
    for i, p in enumerate(seznam, 1):
        stav = torch.load(p, map_location='cpu', weights_only=False)
        print(f'  {i:>2}) {p.parent.name}   val_corpus BPC {stav["val_bpc"]:.3f} | velryba BPC {stav["velryba_bpc"]:.3f}')
    volba = input(f'Číslo modelu (Enter = poslední, {len(seznam)}): ').strip()
    if volba.isdigit() and 1 <= int(volba) <= len(seznam):
        return seznam[int(volba) - 1]
    return seznam[-1]


def nacti_model(cesta, zarizeni):
    stav = torch.load(cesta, map_location=zarizeni, weights_only=False)
    model = MiniGPTPro(stav['velikost_slovniku'], **stav['model']).to(zarizeni)
    model.load_state_dict({k: v.float() for k, v in stav['stav'].items()})
    if zarizeni.type == 'cuda':
        model = model.to(torch.bfloat16)
    tok = FastBPETokenizer.nacti(cesta.parent / 'tokenizer.json')
    uk = tomllib.loads((cesta.parent / 'nastaveni.toml').read_text(encoding='utf-8')).get('ukazka', {})
    return model, tok, uk


def main():
    zarizeni = vyber_zarizeni()
    cesta = modely()[-1] if '--posledni' in sys.argv and modely() else vyber()
    model, tok, uk = nacti_model(cesta, zarizeni)
    teplota = float(uk.get('teplota', 0.8))
    delka = int(uk.get('delka', 250))
    top_k = int(uk.get('top_k', 50))
    top_p = float(uk.get('top_p', 0.9))
    penale = float(uk.get('penale_opakovani', 1.12))

    print(f'\nModel: {cesta.parent.name} ({zarizeni})')
    print('Příkazy: /teplota 0.8  /delka 300  /top_p 0.9  /top_k 50  /penale 1.12  /model  (prázdný řádek = konec)')
    while True:
        try:
            vstup = input(f'\n[T={teplota:g} p={top_p:g} k={top_k} L={delka}] Začátek> ')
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
                    delka = min(2000, max(1, int(hodnota)))
                elif prikaz == 'top_p':
                    top_p = min(1.0, max(0.05, float(hodnota.replace(',', '.'))))
                elif prikaz == 'top_k':
                    top_k = max(0, int(hodnota))
                elif prikaz == 'penale':
                    penale = min(2.0, max(1.0, float(hodnota.replace(',', '.'))))
                elif prikaz == 'model':
                    cesta = vyber()
                    model, tok, _ = nacti_model(cesta, zarizeni)
                else:
                    print('Neznámý příkaz.')
            except ValueError:
                print('Neplatná číselná hodnota.')
            continue
        ids = tok.encode(vstup)
        out = model.generuj(ids, delka, teplota=teplota, top_k=top_k, top_p=top_p, penale_opakovani=penale)
        print(tok.decode(out))


if __name__ == '__main__':
    main()
