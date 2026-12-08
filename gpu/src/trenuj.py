"""GPU training loop for MiniGPTPro (RMSNorm, RoPE, GQA, SwiGLU, bf16, grad accum)."""

import csv
import json
import math
import os
import re
import shutil
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

import nastaveni as N
from model import MiniGPTPro, pocet_parametru
from tokenizer import FastBPETokenizer

SIRKA_RADKU = 82


def cas(s):
    s = max(0, int(round(s)))
    h, zb = divmod(s, 3600)
    return f'{h}:{zb // 60:02d}:{zb % 60:02d}' if h else f'{zb // 60}:{zb % 60:02d}'


def c(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',')


def lidsky(n):
    return f'{c(n / 1e6)} mil.' if n >= 1e6 else f'{n / 1e3:.0f} tis.'


def vyber_zarizeni():
    volba = os.environ.get('MINIGPT_DEVICE', 'auto').strip().lower()
    if volba == 'cpu':
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def main():
    args = sys.argv[1:]
    resume_dir = None
    if '--resume' in args:
        i = args.index('--resume')
        resume_dir = Path(args[i + 1]).resolve()
        args = args[:i] + args[i + 2:]

    soubor_nastaveni = Path(args[0]).resolve() if args else (resume_dir / 'nastaveni.toml' if resume_dir else N.SOUBOR)
    cfg = N.nacti(soubor_nastaveni)
    d, m, tr, uk = cfg['data'], cfg['model'], cfg['trenink'], cfg['ukazka']

    zarizeni = vyber_zarizeni()
    torch.manual_seed(tr['seed'])
    if zarizeni.type == 'cuda':
        torch.cuda.manual_seed_all(tr['seed'])
        torch.backends.cuda.matmul.allow_tf32 = True

    data_dir = Path(d['adresar'])
    if not data_dir.is_absolute():
        data_dir = N.KOREN / data_dir
    meta_path = data_dir / 'meta.json'
    if not meta_path.exists():
        N.chyba(f'Chybí připravená data v {data_dir}. Spusť nejdřív: ./run.sh data')

    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    tok = FastBPETokenizer.nacti(data_dir / 'tokenizer.json')
    train_data = np.memmap(data_dir / 'train.bin', dtype=np.uint16, mode='r')
    val_data = np.memmap(data_dir / 'val.bin', dtype=np.uint16, mode='r')
    velryba_data = np.memmap(data_dir / 'val_velryba.bin', dtype=np.uint16, mode='r')

    K = m['kontext']
    B = tr['davka']
    ACC = tr['akumulace']
    use_bf16 = bool(tr['bf16'] and zarizeni.type == 'cuda')
    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()

    nazev = re.sub(r'[^\w\-]+', '-', cfg['nazev_pokusu']).strip('-') or 'gpu'
    if resume_dir is not None:
        slozka = resume_dir
    else:
        slozka = N.VYSTUP / f'{datetime.now():%Y-%m-%d_%H%M%S}_{nazev}'
        slozka.mkdir(parents=True, exist_ok=True)
        shutil.copy(soubor_nastaveni, slozka / 'nastaveni.toml')
        shutil.copy(data_dir / 'tokenizer.json', slozka / 'tokenizer.json')
    log_path = slozka / 'prubeh.txt'

    def log(text=''):
        print(text, flush=True)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(text + '\n')

    model = MiniGPTPro(tok.velikost(), **m).to(zarizeni)
    parametru = pocet_parametru(model)
    raw_model = model
    resume_path = tr.get('resume_from', '').strip()
    if resume_path:
        rp = Path(resume_path)
        if not rp.is_absolute():
            rp = (N.KOREN / rp).resolve()
        if not rp.exists():
            N.chyba(f'Checkpoint resume_from neexistuje: {rp}')
        ckpt = torch.load(rp, map_location=zarizeni, weights_only=False)
        raw_model.load_state_dict({k: v.float() for k, v in ckpt['stav'].items()})
        print(f'Navazuji na checkpoint: {rp.parent.name}', flush=True)
    if tr['compile'] and zarizeni.type == 'cuda':
        model = torch.compile(model)

    matice = [p for p in raw_model.parameters() if p.dim() >= 2]
    ostatni = [p for p in raw_model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{'params': matice, 'weight_decay': tr['weight_decay']},
         {'params': ostatni, 'weight_decay': 0.0}],
        lr=tr['uceni'], betas=(0.9, 0.95),
        fused=(zarizeni.type == 'cuda'),
    )

    log('=' * SIRKA_RADKU)
    log(f'  MiniGPT Pro (GPU) – pokus "{cfg["nazev_pokusu"]}"')
    log('=' * SIRKA_RADKU)
    if zarizeni.type == 'cuda':
        backend = f'ROCm {torch.version.hip}' if torch.version.hip else f'CUDA {torch.version.cuda}'
        log(f'Zařízení:  {torch.cuda.get_device_name(0)} ({backend}, {"bf16" if use_bf16 else "fp32"})')
    else:
        log(f'Zařízení:  CPU ({torch.get_num_threads()} vláken)')
    log(f'Data:      train {meta["train_tokens"] / 1e6:.2f}M tok ({meta["train_chars"] / 1e6:.1f}M zn.), '
        f'val {meta["val_tokens"] / 1e6:.2f}M tok, velryba_val {meta["val_velryba_tokens"] / 1e3:.1f}K tok')
    log(f'Model:     {m["vrstvy"]}L × {m["sirka"]}d (FFN {m["ffn_sirka"]}), {m["hlavy"]}H/{m["kv_hlavy"]}KV, '
        f'kontext {K}, slovník {tok.velikost()} -> {lidsky(parametru)} parametrů')
    tok_per_step = B * ACC * K
    log(f'Trénink:   {tr["kroky"]} kroků × {tok_per_step:,} tok/krok '
        f'(celkem {tr["kroky"] * tok_per_step / 1e6:.1f}M tok), lr {tr["uceni"]:g}, max {tr["max_minut"]} min')
    log('')

    rng = np.random.default_rng(tr['seed'])

    def davka(arr, batch_size):
        ix = rng.integers(0, len(arr) - K - 1, size=(batch_size,))
        x = np.stack([arr[i:i + K] for i in ix]).astype(np.int64)
        y = np.stack([arr[i + 1:i + 1 + K] for i in ix]).astype(np.int64)
        return (
            torch.from_numpy(x).to(zarizeni, non_blocking=True),
            torch.from_numpy(y).to(zarizeni, non_blocking=True),
        )

    @torch.no_grad()
    def evaluuj(arr, tok_na_znak, n_davek=None):
        model.eval()
        soucet = 0.0
        pocet = 0
        if n_davek is None:
            # Full sequential pass (for val_velryba benchmark)
            n_okna = (len(arr) - 1) // K
            for i in range(0, n_okna, B):
                end = min(i + B, n_okna)
                starts = [j * K for j in range(i, end)]
                x = np.stack([arr[s:s + K] for s in starts]).astype(np.int64)
                y = np.stack([arr[s + 1:s + 1 + K] for s in starts]).astype(np.int64)
                xt = torch.from_numpy(x).to(zarizeni)
                yt = torch.from_numpy(y).to(zarizeni)
                with amp_ctx:
                    _, loss = model(xt, yt)
                soucet += loss.item() * yt.numel()
                pocet += yt.numel()
        else:
            eval_rng = np.random.default_rng(12345)
            for _ in range(n_davek):
                ix = eval_rng.integers(0, len(arr) - K - 1, size=(B,))
                x = np.stack([arr[i:i + K] for i in ix]).astype(np.int64)
                y = np.stack([arr[i + 1:i + 1 + K] for i in ix]).astype(np.int64)
                xt = torch.from_numpy(x).to(zarizeni)
                yt = torch.from_numpy(y).to(zarizeni)
                with amp_ctx:
                    _, loss = model(xt, yt)
                soucet += loss.item() * yt.numel()
                pocet += yt.numel()
        model.train()
        loss = soucet / max(1, pocet)
        bpc = loss / math.log(2) * tok_na_znak
        return loss, bpc

    corpus_tpc = meta['val_tokens'] / meta['val_chars']
    velryba_tpc = meta['val_velryba_tokens'] / meta['val_velryba_chars']

    prompt_ids = tok.encode(uk['zacatek'])

    def ukazka(teplota=None):
        g = torch.Generator(device=zarizeni).manual_seed(0)
        with amp_ctx:
            ids = raw_model.generuj(
                prompt_ids,
                uk['delka'],
                teplota=teplota or uk['teplota'],
                top_k=uk['top_k'],
                top_p=uk['top_p'],
                penale_opakovani=uk['penale_opakovani'],
                generator=g,
            )
        return tok.decode(ids)

    def lr_v(krok):
        if krok < tr['zahrati']:
            return tr['uceni'] * (krok + 1) / max(1, tr['zahrati'])
        p = min(1.0, (krok - tr['zahrati']) / max(1, tr['kroky'] - tr['zahrati']))
        return tr['min_uceni'] + (tr['uceni'] - tr['min_uceni']) * 0.5 * (1.0 + math.cos(math.pi * p))

    nejlepsi = {'val_bpc': float('inf'), 'velryba_bpc': float('inf'), 'krok': 0}
    start_krok = 1

    if resume_dir is not None and (slozka / 'checkpoint_last.pt').exists():
        ck = torch.load(slozka / 'checkpoint_last.pt', map_location=zarizeni, weights_only=False)
        raw_model.load_state_dict(ck['stav'])
        opt.load_state_dict(ck['opt'])
        start_krok = int(ck['krok']) + 1
        nejlepsi = ck.get('nejlepsi', nejlepsi)
        log(f'*** RESUME z kroku {ck["krok"]} (nejlepší val_corpus BPC {c(nejlepsi["val_bpc"], 3)}) ***')

    def uloz_model(krok, val_bpc, velryba_bpc):
        stav_bf16 = {k: v.detach().to(torch.bfloat16).cpu() for k, v in raw_model.state_dict().items()}
        torch.save({
            'stav': stav_bf16,
            'model': m,
            'velikost_slovniku': tok.velikost(),
            'krok': krok,
            'val_bpc': val_bpc,
            'velryba_bpc': velryba_bpc,
            'dtype': 'bfloat16',
        }, slozka / 'model.pt')

    def uloz_resume(krok):
        torch.save({
            'stav': {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
            'opt': opt.state_dict(),
            'krok': krok,
            'nejlepsi': nejlepsi,
        }, slozka / 'checkpoint_last.pt')

    start = time.time()
    max_s = tr['max_minut'] * 60 if tr['max_minut'] > 0 else float('inf')
    preruseno = False
    krok = start_krok - 1
    loss_acc = 0.0
    loss_cnt = 0
    t_last = time.time()

    try:
        for krok in range(start_krok, tr['kroky'] + 1):
            lr = lr_v(krok - 1)
            for pg in opt.param_groups:
                pg['lr'] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(ACC):
                x, y = davka(train_data, B)
                with amp_ctx:
                    _, loss = model(x, y)
                    loss = loss / ACC
                loss.backward()
                step_loss += loss.item()

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()

            loss_acc += step_loss
            loss_cnt += 1

            if krok % 50 == 0 or krok == 10:
                dt = time.time() - t_last
                tok_s = (loss_cnt * tok_per_step) / max(dt, 1e-6)
                elapsed = time.time() - start
                done_here = max(1, krok - start_krok + 1)
                eta = (tr['kroky'] - krok) * (elapsed / done_here)
                log(f'  krok {krok:5d}/{tr["kroky"]} │ loss {c(loss_acc / loss_cnt, 3)} │ '
                    f'lr {lr:.2e} │ {tok_s / 1e3:.1f}k tok/s │ čas {cas(elapsed)} │ zbývá ~{cas(eta)}')
                loss_acc = 0.0
                loss_cnt = 0
                t_last = time.time()

            is_eval = (krok % tr['eval_kazdych'] == 0) or (krok == tr['kroky']) or (time.time() - start >= max_s)
            if is_eval:
                v_loss, v_bpc = evaluuj(val_data, corpus_tpc, n_davek=tr['eval_davek'])
                w_loss, w_bpc = evaluuj(velryba_data, velryba_tpc, n_davek=None)
                flag = ''
                if v_bpc < nejlepsi['val_bpc']:
                    nejlepsi.update(val_bpc=v_bpc, velryba_bpc=w_bpc, krok=krok)
                    uloz_model(krok, v_bpc, w_bpc)
                    flag = '  * nejlepší, uloženo'
                uloz_resume(krok)
                log(f'\n  [EVAL krok {krok}] val_corpus BPC {c(v_bpc, 3)} (loss {c(v_loss, 3)}) │ '
                    f'val_velryba BPC {c(w_bpc, 3)} (loss {c(w_loss, 3)}){flag}')
                log('     ' + ukazka().replace('\n', '\n     ') + '\n')
                t_last = time.time()

                if time.time() - start >= max_s:
                    log(f'Dosažen časový limit max_minut = {tr["max_minut"]}. Ukončuji trénink.')
                    break

    except KeyboardInterrupt:
        preruseno = True
        log('\nTrénink přerušen (Ctrl+C). Ukládám checkpoint_last.pt pro pozdější --resume.')
        if krok >= start_krok:
            uloz_resume(krok)
        if nejlepsi['krok'] == 0:
            v_loss, v_bpc = evaluuj(val_data, corpus_tpc, n_davek=tr['eval_davek'])
            w_loss, w_bpc = evaluuj(velryba_data, velryba_tpc, n_davek=None)
            nejlepsi.update(val_bpc=v_bpc, velryba_bpc=w_bpc, krok=krok)
            uloz_model(krok, v_bpc, w_bpc)

    celkem = time.time() - start
    log('=' * SIRKA_RADKU)
    log(f'  Hotovo za {cas(celkem)} ({krok} kroků, {krok * tok_per_step / 1e6:.1f}M tokenů).')
    log(f'  Nejlepší krok {nejlepsi["krok"]}: val_corpus BPC {c(nejlepsi["val_bpc"], 3)}, '
        f'val_velryba BPC {c(nejlepsi["velryba_bpc"], 3)}')
    log('=' * SIRKA_RADKU)

    # Load best checkpoint for final showcase
    stav = torch.load(slozka / 'model.pt', map_location=zarizeni, weights_only=False)
    raw_model.load_state_dict({k: v.float() for k, v in stav['stav'].items()})
    for prompt in [uk['zacatek'], 'Česká republika je', 'Jednoho zimního večera']:
        log(f'\n--- Ukázka: "{prompt}" ---')
        p_ids = tok.encode(prompt)
        g = torch.Generator(device=zarizeni).manual_seed(42)
        with amp_ctx:
            out_ids = raw_model.generuj(
                p_ids, 250, teplota=uk['teplota'], top_k=uk['top_k'],
                top_p=uk['top_p'], penale_opakovani=uk['penale_opakovani'], generator=g,
            )
        log('  ' + tok.decode(out_ids).replace('\n', '\n  '))

    vysledky = N.VYSTUP / 'vysledky.csv'
    hlavicka = [
        'spusteno', 'pokus', 'vrstvy', 'hlavy', 'kv_hlavy', 'sirka', 'ffn_sirka', 'kontext',
        'slovnik', 'parametry', 'kroky', 'tokeny_M', 'minut', 'nejlepsi_krok',
        'val_corpus_bpc', 'val_velryba_bpc', 'slozka',
    ]
    radek = [
        datetime.fromtimestamp(start).strftime('%Y-%m-%d %H:%M'),
        cfg['nazev_pokusu'] + (' (přerušeno)' if preruseno else ''),
        m['vrstvy'], m['hlavy'], m['kv_hlavy'], m['sirka'], m['ffn_sirka'], K,
        tok.velikost(), parametru, krok, c(krok * tok_per_step / 1e6, 1),
        c(celkem / 60, 1), nejlepsi['krok'], c(nejlepsi['val_bpc'], 3),
        c(nejlepsi['velryba_bpc'], 3), slozka.name,
    ]
    novy = not vysledky.exists()
    with open(vysledky, 'a', encoding='utf-8-sig' if novy else 'utf-8', newline='') as f:
        w = csv.writer(f, delimiter=';')
        if novy:
            w.writerow(hlavicka)
        w.writerow(radek)

    size_mb = (slozka / 'model.pt').stat().st_size / 1e6
    log(f'\nUloženo: vystup/{slozka.name}/model.pt ({size_mb:.1f} MB)')


if __name__ == '__main__':
    main()
