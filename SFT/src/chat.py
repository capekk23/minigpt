"""Interactive Czech Q&A chat CLI for SFT MiniGPTPro."""

import os
import sys
import tomllib
from pathlib import Path

import torch

SFT_ROOT = Path(__file__).resolve().parent.parent
GPU_SRC = (SFT_ROOT / '../gpu/src').resolve()
sys.path.insert(0, str(GPU_SRC))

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
    return sorted(p for p in (SFT_ROOT / 'vystup').glob('*/model.pt'))


def vyber():
    seznam = modely()
    if not seznam:
        print('Zatím není žádný SFT model. Spusť ./run.sh train.')
        sys.exit(1)
    for i, p in enumerate(seznam, 1):
        stav = torch.load(p, map_location='cpu', weights_only=False)
        print(f'  {i:>2}) {p.parent.name}   val_loss {stav["val_loss"]:.3f}')
    v = input(f'Číslo modelu (Enter = poslední, {len(seznam)}): ').strip()
    if v.isdigit() and 1 <= int(v) <= len(seznam):
        return seznam[int(v) - 1]
    return seznam[-1]


def main():
    zarizeni = vyber_zarizeni()
    cesta = modely()[-1] if '--posledni' in sys.argv and modely() else vyber()
    stav = torch.load(cesta, map_location=zarizeni, weights_only=False)
    model = MiniGPTPro(stav['velikost_slovniku'], **stav['model']).to(zarizeni)
    model.load_state_dict({k: v.float() for k, v in stav['stav'].items()})
    if zarizeni.type == 'cuda':
        model = model.to(torch.bfloat16)
    tok = FastBPETokenizer.nacti(cesta.parent / 'tokenizer.json')
    eos_id = tok.eos_id()
    ch = tomllib.loads((cesta.parent / 'nastaveni.toml').read_text(encoding='utf-8')).get('chat', {})

    teplota = float(ch.get('teplota', 0.7))
    delka = int(ch.get('delka', 220))
    top_k = int(ch.get('top_k', 40))
    top_p = float(ch.get('top_p', 0.9))
    penale = float(ch.get('penale_opakovani', 1.15))

    print(f'\nSFT Chat: {cesta.parent.name} ({zarizeni})')
    print('Příkazy: /teplota 0.7  /delka 250  /top_p 0.9  /penale 1.15  (prázdný řádek = konec)')
    while True:
        try:
            q = input('\nTy> ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        if q.startswith('/'):
            cmd, _, val = q[1:].partition(' ')
            try:
                if cmd == 'teplota': teplota = float(val.replace(',', '.'))
                elif cmd == 'delka': delka = int(val)
                elif cmd == 'top_p': top_p = float(val.replace(',', '.'))
                elif cmd == 'penale': penale = float(val.replace(',', '.'))
                else: print('Neznámý příkaz.')
            except ValueError:
                print('Neplatné číslo.')
            continue
        p_ids = tok.encode(f'Uživatel: {q}\nAsistent: ')
        out_ids = model.generuj(
            p_ids, delka, teplota=teplota, top_k=top_k, top_p=top_p,
            penale_opakovani=penale, stop=lambda ids: ids[-1] == eos_id,
        )
        ans = tok.decode(out_ids[len(p_ids):]).split('Uživatel:')[0].strip()
        print(f'Asistent> {ans}')


if __name__ == '__main__':
    main()
