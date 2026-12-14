"""Supervised Fine-Tuning (SFT) for MiniGPTPro with assistant-only loss masking."""

import csv
import json
import math
import os
import re
import shutil
import sys
import time
import tomllib
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

SFT_ROOT = Path(__file__).resolve().parent.parent
GPU_SRC = (SFT_ROOT / '../gpu/src').resolve()
sys.path.insert(0, str(GPU_SRC))

from model import MiniGPTPro, pocet_parametru
from tokenizer import FastBPETokenizer

TEST_PROMPTS = [
    'Kdo byl Karel Čapek?',
    'Vysvětli jednoduše, jak funguje internet.',
    'Napiš krátký tip, jak se učit na maturitu.',
]


def vyber_zarizeni():
    volba = os.environ.get('MINIGPT_DEVICE', 'auto').strip().lower()
    if volba == 'cpu':
        return torch.device('cpu')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def format_prompt(prompt: str) -> str:
    return f'Uživatel: {prompt.strip()}\nAsistent: '


def encode_dataset(jsonl_path: Path, tok: FastBPETokenizer, max_len: int) -> list[tuple[list[int], list[int]]]:
    eos = tok.eos_id()
    samples = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if 'messages' in r:
                msgs = r['messages']
            else:
                msgs = [
                    {'role': 'user', 'content': r['prompt']},
                    {'role': 'assistant', 'content': r['response']},
                ]
            tokens: list[int] = []
            mask: list[bool] = []  # True = compute loss (assistant tokens + EOS)
            for idx_m, m in enumerate(msgs):
                role = m['role']
                content = m['content'].strip()
                if role == 'user':
                    prefix = '\n' if idx_m > 0 else ''
                    u_ids = tok.encode(f'{prefix}Uživatel: {content}\nAsistent: ')
                    tokens.extend(u_ids)
                    mask.extend([False] * len(u_ids))
                elif role == 'assistant':
                    a_ids = tok.encode(content) + [eos]
                    tokens.extend(a_ids)
                    mask.extend([True] * len(a_ids))
            tokens = tokens[:max_len]
            mask = mask[:max_len]
            if len(tokens) < 4 or not any(mask[1:]):
                continue
            x = tokens[:-1]
            y = [tok_id if m_flag else -100 for tok_id, m_flag in zip(tokens[1:], mask[1:])]
            samples.append((x, y))
    return samples


def make_batch(batch, pad_id: int, device: torch.device):
    max_t = max(len(x) for x, _ in batch)
    xs, ys = [], []
    for x, y in batch:
        pad = max_t - len(x)
        xs.append(x + [pad_id] * pad)
        ys.append(y + [-100] * pad)
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


def main():
    cfg_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (SFT_ROOT / 'nastaveni.toml')
    cfg = tomllib.loads(cfg_path.read_text(encoding='utf-8'))
    tr = cfg['trenink']
    ch = cfg['chat']

    zarizeni = vyber_zarizeni()
    torch.manual_seed(tr['seed'])
    if zarizeni.type == 'cuda':
        torch.cuda.manual_seed_all(tr['seed'])

    base_path = Path(cfg['model']['base_model'])
    if not base_path.is_absolute():
        base_path = (SFT_ROOT / base_path).resolve()
    if not base_path.exists():
        print(f'CHYBA: Base model {base_path} neexistuje.', flush=True)
        sys.exit(1)

    tok_path = base_path.parent / 'tokenizer.json'
    tok = FastBPETokenizer.nacti(tok_path)
    eos_id = tok.eos_id()

    stav = torch.load(base_path, map_location=zarizeni, weights_only=False)
    m_cfg = stav['model']
    model = MiniGPTPro(stav['velikost_slovniku'], **m_cfg).to(zarizeni)
    model.load_state_dict({k: v.float() for k, v in stav['stav'].items()})

    K = m_cfg['kontext']
    train_path = SFT_ROOT / cfg['data']['train_jsonl']
    val_path = SFT_ROOT / cfg['data']['val_jsonl']
    if not train_path.exists():
        print(f'CHYBA: Chybí {train_path}. Spusť nejdřív ./run.sh data', flush=True)
        sys.exit(1)

    train_samples = encode_dataset(train_path, tok, K)
    val_samples = encode_dataset(val_path, tok, K)

    nazev = re.sub(r'[^\w\-]+', '-', cfg['nazev_pokusu']).strip('-') or 'sft'
    slozka = SFT_ROOT / 'vystup' / f'{datetime.now():%Y-%m-%d_%H%M%S}_{nazev}'
    slozka.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, slozka / 'nastaveni.toml')
    shutil.copy(tok_path, slozka / 'tokenizer.json')
    log_path = slozka / 'prubeh.txt'

    def log(text=''):
        print(text, flush=True)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(text + '\n')

    use_bf16 = bool(tr['bf16'] and zarizeni.type == 'cuda')
    amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()

    B = tr['davka']
    ACC = tr['akumulace']
    epochs = tr['epochy']
    steps_per_epoch = max(1, math.ceil(len(train_samples) / (B * ACC)))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * tr['zahrati_podil']))

    matice = [p for p in model.parameters() if p.dim() >= 2]
    ostatni = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{'params': matice, 'weight_decay': tr['weight_decay']},
         {'params': ostatni, 'weight_decay': 0.0}],
        lr=tr['uceni'], betas=(0.9, 0.95),
        fused=(zarizeni.type == 'cuda'),
    )

    log('=' * 78)
    log(f'  MiniGPT SFT – "{cfg["nazev_pokusu"]}"')
    log('=' * 78)
    log(f'Base:     {base_path.parent.name} ({pocet_parametru(model) / 1e6:.2f}M param)')
    log(f'Zařízení: {torch.cuda.get_device_name(0) if zarizeni.type == "cuda" else "CPU"} ({"bf16" if use_bf16 else "fp32"})')
    log(f'Data:     train {len(train_samples):,} | val {len(val_samples):,} příkladů')
    log(f'Trénink:  {epochs} epoch × {steps_per_epoch} kroků (batch {B}×{ACC}), lr {tr["uceni"]:g}\n')

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return tr['uceni'] * (step + 1) / warmup_steps
        p = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return tr['min_uceni'] + (tr['uceni'] - tr['min_uceni']) * 0.5 * (1.0 + math.cos(math.pi * p))

    @torch.no_grad()
    def eval_val() -> float:
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        for i in range(0, min(len(val_samples), 1000), B):
            xb, yb = make_batch(val_samples[i:i + B], eos_id, zarizeni)
            with amp_ctx:
                logits, _ = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), ignore_index=-100, reduction='sum')
            valid = (yb != -100).sum().item()
            tot_loss += loss.item()
            tot_tok += valid
        model.train()
        return tot_loss / max(1, tot_tok)

    def show_samples():
        for q in TEST_PROMPTS:
            p_ids = tok.encode(format_prompt(q))
            g = torch.Generator(device=zarizeni).manual_seed(42)
            with amp_ctx:
                out_ids = model.generuj(
                    p_ids, ch['delka'], teplota=ch['teplota'], top_k=ch['top_k'],
                    top_p=ch['top_p'], penale_opakovani=ch['penale_opakovani'],
                    generator=g, stop=lambda ids: ids[-1] == eos_id,
                )
            ans = tok.decode(out_ids[len(p_ids):]).split('Uživatel:')[0].strip()
            log(f'  Q: {q}')
            log(f'  A: {ans}\n')

    best_val = eval_val()
    log(f'[Před SFT] val_loss = {best_val:.3f}')
    show_samples()

    start = time.time()
    global_step = 0
    best_epoch = 0

    try:
        for ep in range(1, epochs + 1):
            perm = torch.randperm(len(train_samples)).tolist()
            model.train()
            ep_loss, ep_cnt = 0.0, 0
            idx = 0
            while idx < len(perm):
                lr = lr_at(global_step)
                for pg in opt.param_groups:
                    pg['lr'] = lr
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                micro_used = 0
                for _ in range(ACC):
                    if idx >= len(perm):
                        break
                    chunk = [train_samples[j] for j in perm[idx:idx + B]]
                    idx += B
                    xb, yb = make_batch(chunk, eos_id, zarizeni)
                    with amp_ctx:
                        logits, _ = model(xb)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), ignore_index=-100)
                        loss = loss / ACC
                    loss.backward()
                    step_loss += loss.item()
                    micro_used += 1
                if micro_used == 0:
                    break
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                global_step += 1
                ep_loss += step_loss * (ACC / micro_used)
                ep_cnt += 1

                if global_step % 100 == 0:
                    log(f'  ep {ep}/{epochs} │ krok {global_step}/{total_steps} │ '
                        f'train_loss {ep_loss / ep_cnt:.3f} │ lr {lr:.2e} │ čas {(time.time() - start) / 60:.1f} min')

            val_loss = eval_val()
            flag = ''
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = ep
                stav_bf16 = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
                torch.save({
                    'stav': stav_bf16,
                    'model': m_cfg,
                    'velikost_slovniku': tok.velikost(),
                    'base_model': base_path.parent.name,
                    'epoch': ep,
                    'val_loss': val_loss,
                    'dtype': 'bfloat16',
                }, slozka / 'model.pt')
                flag = '  * nejlepší, uloženo'
            log(f'\n[Epocha {ep}/{epochs}] train_loss {ep_loss / max(1, ep_cnt):.3f} │ val_loss {val_loss:.3f}{flag}\n')
            show_samples()
    except KeyboardInterrupt:
        log('\nSFT přerušeno (Ctrl+C).')

    elapsed_min = (time.time() - start) / 60
    vysledky = SFT_ROOT / 'vystup' / 'vysledky.csv'
    novy = not vysledky.exists()
    with open(vysledky, 'a', encoding='utf-8-sig' if novy else 'utf-8', newline='') as f:
        w = csv.writer(f, delimiter=';')
        if novy:
            w.writerow(['spusteno', 'pokus', 'base_model', 'priklady', 'epochy', 'nejlepsi_ep', 'val_loss', 'minut', 'slozka'])
        w.writerow([
            datetime.fromtimestamp(start).strftime('%Y-%m-%d %H:%M'),
            cfg['nazev_pokusu'], base_path.parent.name, len(train_samples),
            epochs, best_epoch, f'{best_val:.3f}'.replace('.', ','),
            f'{elapsed_min:.1f}'.replace('.', ','), slozka.name,
        ])
    log(f'Hotovo za {elapsed_min:.1f} min. Nejlepší val_loss = {best_val:.3f} (ep. {best_epoch}).')


if __name__ == '__main__':
    main()
