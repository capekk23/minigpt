"""Trénink modelu podle nastaveni.toml. Spouští ho START.bat.

Postup: načte text -> natrénuje tokenizer -> postaví model -> trénuje po krocích (dávkách)
-> po každé epoše změří model na validačním textu a ukáže ukázku -> nejlepší model uloží
-> na konci ho otestuje a zapíše výsledek do vystup/vysledky.csv.
"""

import csv
import hashlib
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta

import torch

import nastaveni as N
import tokenizer as T
from model import MiniGPT, pocet_parametru

DOPORUCENA_EPOCHA_MIN = 5     # delší epocha už se do vyučovací hodiny špatně vejde
MAX_VAL_OKEN = 2000           # validace nejvýš na tolika úsecích (rychlost)
SIRKA_RADKU = 78


def cas(s):
    s = max(0, int(round(s)))
    h, zb = divmod(s, 3600)
    return f'{h}:{zb // 60:02d}:{zb % 60:02d}' if h else f'{zb // 60}:{zb % 60:02d}'


def hodiny_za(s):
    return (datetime.now() + timedelta(seconds=s)).strftime('%H:%M')


def c(x, d=2):
    """Číslo s desetinnou čárkou."""
    return f'{x:.{d}f}'.replace('.', ',')


def lidsky(n):
    return f'{c(n / 1e6)} mil.' if n >= 1e6 else f'{n / 1e3:.0f} tis.'


class Log:
    def __init__(self):
        self.soubor = None

    radek_prubehu = False      # na obrazovce je rozepsaný řádek s průběhem (přepisuje se přes \r)

    def __call__(self, text=''):
        if self.radek_prubehu:
            print('\r' + ' ' * SIRKA_RADKU + '\r', end='')
            self.radek_prubehu = False
        print(text, flush=True)
        if self.soubor:
            with open(self.soubor, 'a', encoding='utf-8', newline='\n') as f:
                f.write(text + '\n')


log = Log()


def priprav_tokenizer(druh, velikost, text):
    klic = hashlib.sha1(f'{druh}|{velikost}|'.encode() + text.encode('utf-8')).hexdigest()[:16]
    mezipamet = N.VYSTUP / '.mezipamet' / f'tokenizer-{druh}-{klic}.json'
    if mezipamet.exists():
        return T.nacti(mezipamet), True
    tok = T.vytvor(druh, velikost)
    tok.natrenuj(text)
    mezipamet.parent.mkdir(parents=True, exist_ok=True)
    T.uloz(tok, mezipamet)
    return tok, False


def odsad(text, odsazeni='     '):
    return odsazeni + text.replace('\n', '\n' + odsazeni)


def vyber_zarizeni():
    volba = os.environ.get('MINIGPT_DEVICE', 'auto').strip().lower()
    if volba == 'cpu':
        return torch.device('cpu')
    if volba in ('cuda', 'gpu', 'rocm'):
        if not torch.cuda.is_available():
            N.chyba('MINIGPT_DEVICE žádá GPU, ale PyTorch žádné GPU (CUDA/ROCm) nevidí.')
        return torch.device('cuda')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def main():
    soubor_nastaveni = N.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else N.SOUBOR
    cfg = N.nacti(soubor_nastaveni)
    d, tk, m, tr, uk = cfg['data'], cfg['tokenizer'], cfg['model'], cfg['trenink'], cfg['ukazka']
    zarizeni = vyber_zarizeni()
    torch.manual_seed(tr['seed'])
    if zarizeni.type == 'cuda':
        torch.cuda.manual_seed_all(tr['seed'])
        if torch.version.hip:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
    # Velmi malá (denormální) čísla ve vahách procesor počítá několikanásobně pomaleji;
    # nastaví se na nulu (bez vlivu na výsledek, trénink s velkým learning rate jinak zpomalí 2–3×)
    torch.set_flush_denormal(True)
    start = time.time()

    print('=' * SIRKA_RADKU)
    print(f'  MiniGPT – pokus „{cfg["nazev_pokusu"]}“')
    print('=' * SIRKA_RADKU)

    # --- data ---------------------------------------------------------------------------
    text, soubory = N.nacti_text(d['soubor'])
    if len(text) < 2000:
        N.chyba(f'Trénovací text má jen {len(text)} znaků, potřebuju aspoň 2000.')
    trenovaci, validacni = N.rozdel(text, d['validace'])
    nazev_dat = soubory[0].name if len(soubory) == 1 else f'{soubory[0].parent.name}/ ({len(soubory)} souborů)'
    print(f'Data:      {nazev_dat}: {lidsky(len(text))} znaků '
          f'(trénink {lidsky(len(trenovaci))}, validace {lidsky(len(validacni))})')

    # --- tokenizer ----------------------------------------------------------------------
    t = time.time()
    if tk['druh'] == 'bpe':
        print(f'Tokenizer: BPE, slovník {tk["slovnik"]} … ', end='', flush=True)
    tok, z_mezipameti = priprav_tokenizer(tk['druh'], tk['slovnik'], trenovaci)
    trenovaci_ids = torch.tensor(tok.encode(trenovaci), dtype=torch.long)
    validacni_ids = torch.tensor(tok.encode(validacni), dtype=torch.long)
    znaku_na_token = len(trenovaci) / len(trenovaci_ids)
    popis_tok = (f'po znacích, slovník {tok.velikost()} znaků' if tk['druh'] == 'znaky'
                 else f'BPE, slovník {tok.velikost()} tokenů')
    if tk['druh'] == 'bpe':
        print(f'{"z mezipaměti" if z_mezipameti else f"natrénován za {cas(time.time() - t)}"}')
    print(f'Tokenizer: {popis_tok}; text = {lidsky(len(trenovaci_ids))} tokenů '
          f'({c(znaku_na_token)} znaku na token)')
    K, B = m['kontext'], tr['davka']
    if len(validacni_ids) < K + 2:
        N.chyba(f'Validační část má jen {len(validacni_ids)} tokenů, méně než kontext {K}. '
                'Zvětši [data] validace, nebo zmenši [model] kontext.')
    if len(trenovaci_ids) < K + 2:
        N.chyba(f'Trénovací text má jen {len(trenovaci_ids)} tokenů, méně než kontext {K}.')

    # --- model --------------------------------------------------------------------------
    model = MiniGPT(tok.velikost(), **m).to(zarizeni)
    parametru = pocet_parametru(model)
    print(f'Model:     {m["vrstvy"]} vrstvy × šířka {m["sirka"]}, {m["hlavy"]} hlavy, '
          f'kontext {K} tokenů, dropout {c(m["dropout"])} → {lidsky(parametru)} parametrů')
    matice = [p for p in model.parameters() if p.dim() >= 2]
    ostatni = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{'params': matice, 'weight_decay': 0.1},
                             {'params': ostatni, 'weight_decay': 0.0}],
                            lr=tr['uceni'], betas=(0.9, 0.99))

    kroku_na_epochu = max(1, math.ceil(len(trenovaci_ids) / (B * K)))
    plan = max(1, round(tr['epochy'] * kroku_na_epochu))
    print(f'Trénink:   epocha = {kroku_na_epochu} kroků po {B} úsecích × {K} tokenů, '
          f'learning rate {tr["uceni"]:g}, seed {tr["seed"]}')
    if zarizeni.type == 'cuda':
        backend = f'ROCm {torch.version.hip}' if torch.version.hip else f'CUDA {torch.version.cuda}'
        print(f'           počítám na GPU ({torch.cuda.get_device_name(0)}, {backend})')
    else:
        print(f'           počítám na procesoru ({torch.get_num_threads()} vláken)')

    nazev = re.sub(r'[^\w\-]+', '-', cfg['nazev_pokusu']).strip('-') or 'pokus'
    slozka = N.VYSTUP / f'{datetime.now():%Y-%m-%d_%H%M%S}_{nazev}'
    slozka.mkdir(parents=True, exist_ok=True)
    shutil.copy(soubor_nastaveni, slozka / 'nastaveni.toml')
    T.uloz(tok, slozka / 'tokenizer.json')
    log.soubor = slozka / 'prubeh.txt'
    with open(log.soubor, 'w', encoding='utf-8', newline='\n') as f:
        f.write(f'Pokus „{cfg["nazev_pokusu"]}“, {datetime.now():%d. %m. %Y %H:%M}\n'
                f'{nazev_dat}; {popis_tok}; {m}; {tr}; {lidsky(parametru)} parametrů\n\n')

    # --- pomocné funkce -----------------------------------------------------------------
    gen_dat = torch.Generator().manual_seed(tr['seed'])
    posun = torch.arange(K + 1)

    def davka():
        ix = torch.randint(len(trenovaci_ids) - K - 1, (B,), generator=gen_dat)
        okna = trenovaci_ids[ix[:, None] + posun]
        return okna[:, :-1].to(zarizeni), okna[:, 1:].to(zarizeni)

    vzn = len(validacni_ids) / len(validacni)   # tokenů na znak validace (pro bity na znak)

    @torch.no_grad()
    def validuj():
        model.eval()
        n = min((len(validacni_ids) - 1) // K, MAX_VAL_OKEN)
        zacatky = torch.arange(n) * K
        soucet = pocet = 0
        for i in range(0, n, 64):
            okna = validacni_ids[zacatky[i:i + 64, None] + posun]
            x_v = okna[:, :-1].to(zarizeni)
            y_v = okna[:, 1:].to(zarizeni)
            _, loss = model(x_v, y_v)
            soucet += loss.item() * y_v.numel()
            pocet += y_v.numel()
        model.train()
        loss = soucet / pocet
        return loss, loss / math.log(2) * vzn

    prompt_ids = tok.encode(uk['zacatek']) or tok.encode('\n') or [0]
    delka_promptu = len(tok.decode(prompt_ids))

    def ukazka(teplota=None):
        g = torch.Generator(device=zarizeni).manual_seed(0)    # stejná náhoda pro každou ukázku → jde srovnávat
        ids = model.generuj(prompt_ids, uk['delka'], teplota or uk['teplota'], generator=g,
                            stop=lambda ids: len(tok.decode(ids)) >= delka_promptu + uk['delka'])
        return tok.decode(ids)

    def lr_v(krok):
        zahrati = max(1, int(0.05 * plan))
        if krok < zahrati:
            return tr['uceni'] * (krok + 1) / zahrati
        p = min(1.0, (krok - zahrati) / max(1, plan - zahrati))
        return tr['uceni'] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    historie = []          # (popis, trénink loss, val loss, bpc)
    nejlepsi = {'bpc': float('inf'), 'popis': None}
    casy_kontrol = []

    def kontrola(popis, trenink_loss, trvani=None):
        t = time.time()
        val_loss, bpc = validuj()
        ukazkovy = ukazka()
        hlaseni = ''
        if bpc < nejlepsi['bpc']:
            nejlepsi.update(bpc=bpc, popis=popis)
            stav_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({'stav': stav_cpu, 'model': m, 'velikost_slovniku': tok.velikost(),
                        'kdy': popis, 'val_bpc': bpc}, slozka / 'model.pt')
            hlaseni = '  ★ nejlepší, uloženo'
        historie.append((popis, trenink_loss, val_loss, bpc))
        casy_kontrol.append(time.time() - t)
        tl = f'trénink loss {c(trenink_loss)} │ ' if trenink_loss is not None else ''
        doba = f' ({cas(trvani)})' if trvani is not None else ''
        log(f'\n  ✔ {popis}{doba} │ {tl}validace loss {c(val_loss)} │ BPC {c(bpc, 3)}{hlaseni}')
        if not hlaseni and len(historie) > 2:
            if not nejlepsi.get('varovano'):
                nejlepsi['varovano'] = True
                log(f'    ↑ Validace je horší než nejlepší → model se možná začíná učit text nazpaměť\n'
                    f'      (přeučení). Uložený zůstává nejlepší model ({nejlepsi["popis"]}).')
            else:
                log(f'    ↑ pořád horší než nejlepší ({nejlepsi["popis"]})')
        log(odsad(ukazkovy))

    # --- kontrola před tréninkem (náhodný model) -----------------------------------------
    print()
    print('Před tréninkem má model náhodné váhy, takže píše náhodné tokeny:')
    kontrola('Před tréninkem', None)

    # --- trénink -------------------------------------------------------------------------
    tty = sys.stdout.isatty()
    kalibrace = min(12, plan)
    krok = 0
    cas_treninku = 0.0          # čistý čas kroků (bez kontrol)
    cas_epochy_start = time.time()
    soucet_loss = pocet_loss = 0
    posledni_vypis = 0.0
    posledni_procenta = -1
    t_kal = None
    naplanovano = False
    preruseno = False

    def pocet_kontrol_po(krok):
        return sum(1 for k in range(krok + 1, plan + 1) if k % kroku_na_epochu == 0 or k == plan)

    def zbyva():
        if not naplanovano:
            return None
        na_krok = cas_treninku / krok
        na_kontrolu = sum(casy_kontrol) / len(casy_kontrol)
        return (plan - krok) * na_krok + (pocet_kontrol_po(krok) + 1) * na_kontrolu

    def epoch_celkem():
        return math.ceil(plan / kroku_na_epochu)

    log(f'\nTrénuji… (přerušit jde klávesami Ctrl+C, nejlepší model zůstane uložený)')
    try:
        while krok < plan:
            t = time.time()
            for skupina in opt.param_groups:
                skupina['lr'] = lr_v(krok)
            x, y = davka()
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            krok += 1
            cas_treninku += time.time() - t
            soucet_loss += loss.item()
            pocet_loss += 1

            if krok == 2:
                t_kal = time.time()
            if krok == kalibrace and not naplanovano:
                na_krok = (time.time() - t_kal) / (krok - 2) if krok > 2 else cas_treninku / krok
                na_kontrolu = casy_kontrol[0]
                cas_epochy = kroku_na_epochu * na_krok + na_kontrolu
                if tr['max_minut'] > 0:
                    zbyva_s = tr['max_minut'] * 60 - (time.time() - start) - na_kontrolu
                    max_kroku = krok + int(zbyva_s / (na_krok + na_kontrolu / kroku_na_epochu))
                    if max_kroku < plan:
                        plan = max(krok, max_kroku)
                        log(f'  Limit max_minut = {tr["max_minut"]:g} stačí na '
                            f'{c(plan / kroku_na_epochu, 1)} epochy z {tr["epochy"]:g}, trénink zkracuji.')
                naplanovano = True
                z = zbyva()
                log(f'  Jedna epocha potrvá asi {cas(cas_epochy)}, celý trénink asi '
                    f'{cas(time.time() - start + z)} → hotovo kolem {hodiny_za(z)}.')
                if cas_epochy > DOPORUCENA_EPOCHA_MIN * 60:
                    log(f'  POZOR: epocha přes {DOPORUCENA_EPOCHA_MIN} minut je na hodinu dlouhá. Zmenši model '
                        '(vrstvy, sirka, kontext), dávku nebo data.')

            epocha = (krok - 1) // kroku_na_epochu + 1
            v_epose = krok - (epocha - 1) * kroku_na_epochu
            delka_epochy = min(kroku_na_epochu, plan - (epocha - 1) * kroku_na_epochu)
            podil = v_epose / delka_epochy
            ted = time.time()
            if tty and (ted - posledni_vypis > 0.3 or v_epose == delka_epochy):
                posledni_vypis = ted
                plne = int(15 * podil)
                z = zbyva()
                eta = f'zbývá {cas(z)} (do {hodiny_za(z)})' if z is not None else 'měřím rychlost…'
                radek = (f'  Epocha {epocha}/{epoch_celkem()} [{"█" * plne}{"░" * (15 - plne)}] '
                         f'{int(100 * podil):3d} % │ loss {c(soucet_loss / pocet_loss)} │ {eta}')
                print('\r' + radek.ljust(SIRKA_RADKU), end='', flush=True)
                log.radek_prubehu = True
            elif not tty and int(4 * podil) != posledni_procenta:
                posledni_procenta = int(4 * podil)
                z = zbyva()
                print(f'  epocha {epocha}: {int(100 * podil)} %, loss {c(soucet_loss / pocet_loss)}'
                      + (f', zbývá {cas(z)}' if z is not None else ''), flush=True)

            if krok % kroku_na_epochu == 0 or krok == plan:
                if tty:
                    print()
                    log.radek_prubehu = False
                popis = f'Epocha {epocha}/{epoch_celkem()}'
                if krok == plan and krok % kroku_na_epochu:
                    popis += f' (zkrácená na {round(100 * v_epose / kroku_na_epochu)} %)'
                kontrola(popis, soucet_loss / pocet_loss, time.time() - cas_epochy_start)
                cas_epochy_start = time.time()
                soucet_loss = pocet_loss = 0
                posledni_procenta = -1
    except KeyboardInterrupt:
        preruseno = True
        print()
        log('\nTrénink přerušen (Ctrl+C). Pokračuji se závěrečným testem nejlepšího modelu.')

    celkem = time.time() - start

    # --- shrnutí -------------------------------------------------------------------------
    log('\n' + '=' * SIRKA_RADKU)
    log(f'  Hotovo za {cas(celkem)}. Nejlepší model: {nejlepsi["popis"]}, BPC {c(nejlepsi["bpc"], 3)}')
    log('=' * SIRKA_RADKU)
    log('\nPrůběh na validačním textu (BPC = bity na znak, nižší je lepší):')
    nejvic = max(h[3] for h in historie)
    for popis, _, _, bpc in historie:
        kratce = 'start' if popis.startswith('Před') else 'ep. ' + popis.split()[1].split('/')[0]
        log(f'  {kratce:>7} {"█" * max(1, round(40 * bpc / nejvic)):<40} {c(bpc, 3)}'
            + ('  ★' if popis == nejlepsi['popis'] else ''))

    # --- závěrečný test nejlepšího modelu -----------------------------------------------
    stav = torch.load(slozka / 'model.pt', map_location=zarizeni, weights_only=False)
    model.load_state_dict(stav['stav'])
    log(f'\nZávěrečný test nejlepšího modelu – stejný začátek, různé teploty:')
    for teplota in sorted({0.5, uk['teplota'], 1.2}):
        log(f'\n  teplota {c(teplota, 1)}:')
        log(odsad(ukazka(teplota)))

    # --- tabulka výsledků -------------------------------------------------------------
    vysledky = N.VYSTUP / 'vysledky.csv'
    hlavicka = ['spusteno', 'pokus', 'data', 'tokenizer', 'slovnik', 'vrstvy', 'hlavy', 'sirka',
                'kontext', 'dropout', 'epochy', 'davka', 'uceni', 'seed', 'parametry', 'minut',
                'nejlepsi', 'val_bpc', 'slozka']
    radek = [datetime.fromtimestamp(start).strftime('%Y-%m-%d %H:%M'),
             cfg['nazev_pokusu'] + (' (přerušeno)' if preruseno else ''), nazev_dat, tk['druh'],
             tok.velikost(), m['vrstvy'], m['hlavy'], m['sirka'], K, c(m['dropout']),
             c(krok / kroku_na_epochu, 1), B, f'{tr["uceni"]:g}'.replace('.', ','), tr['seed'],
             parametru, c(celkem / 60, 1), nejlepsi['popis'], c(nejlepsi['bpc'], 3), slozka.name]
    novy = not vysledky.exists()
    with open(vysledky, 'a', encoding='utf-8-sig' if novy else 'utf-8', newline='') as f:
        w = csv.writer(f, delimiter=';')
        if novy:
            w.writerow(hlavicka)
        w.writerow(radek)

    with open(vysledky, encoding='utf-8-sig', newline='') as f:
        radky = list(csv.DictReader(f, delimiter=';'))[-12:]
    nej = min(float(r['val_bpc'].replace(',', '.')) for r in radky)
    log(f'\nTvoje pokusy (celá tabulka: vystup/vysledky.csv), nižší BPC je lepší:')
    log(f'  {"pokus":<20} {"tokenizer":<10} {"model":<16} {"param.":>10} {"epoch":>6} {"min":>5} {"BPC":>6}')
    for r in radky:
        modelpopis = f'{r["vrstvy"]}×{r["sirka"]} k{r["kontext"]}'
        tokpopis = r['tokenizer'] + (f' {r["slovnik"]}' if r['tokenizer'] == 'bpe' else '')
        hvezda = ' ★' if float(r['val_bpc'].replace(',', '.')) == nej else ''
        log(f'  {r["pokus"][:20]:<20} {tokpopis:<10} {modelpopis:<16} {lidsky(int(r["parametry"])):>10} '
            f'{r["epochy"]:>6} {r["minut"]:>5} {r["val_bpc"]:>6}{hvezda}')
    if len({r['data'] for r in radky}) > 1:
        log('  (Pozor: pokusy s různými daty spolu srovnávat nejdou.)')
    log(f'\nModel, ukázky a průběh jsou ve složce vystup/{slozka.name}')


if __name__ == '__main__':
    main()
