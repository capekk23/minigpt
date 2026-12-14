"""Direct Preference Optimization (DPO) for MiniGPTPro (anti-Wiki-stub & anti-repetition pass)."""

import json
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

SFT_ROOT = Path(__file__).resolve().parent.parent
GPU_SRC = (SFT_ROOT / '../gpu/src').resolve()
sys.path.insert(0, str(GPU_SRC))

from model import MiniGPTPro
from tokenizer import FastBPETokenizer

TEST_PROMPTS = [
    'Kdo byl Karel Čapek?',
    'Vysvětli jednoduše, jak funguje internet.',
    'Napiš krátký tip, jak se učit na maturitu.',
]


def seq_logprobs(model: MiniGPTPro, ids: list[int], prompt_len: int, device: torch.device) -> torch.Tensor:
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits, _ = model(x)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_logp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
    start = max(0, prompt_len - 1)
    return tok_logp[start:].sum()


def main():
    if len(sys.argv) < 2:
        print('Usage: python src/dpo.py <sft_model.pt> [dpo_jsonl] [beta=0.1] [lr=5e-6]')
        sys.exit(1)

    sft_path = Path(sys.argv[1]).resolve()
    dpo_path = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else (SFT_ROOT / 'data/dpo_v4.jsonl')
    beta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    lr = float(sys.argv[4]) if len(sys.argv) > 4 else 5e-6

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)

    tok = FastBPETokenizer.nacti(sft_path.parent / 'tokenizer.json')
    eos = tok.eos_id()

    stav = torch.load(sft_path, map_location=device, weights_only=False)
    m_cfg = stav['model']
    K = m_cfg['kontext']

    policy = MiniGPTPro(stav['velikost_slovniku'], **m_cfg).to(device)
    policy.load_state_dict({k: v.float() for k, v in stav['stav'].items()})

    ref = MiniGPTPro(stav['velikost_slovniku'], **m_cfg).to(device)
    ref.load_state_dict({k: v.to(torch.bfloat16) for k, v in stav['stav'].items()})
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    pairs = []
    with open(dpo_path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            p_ids = tok.encode(f'Uživatel: {r["prompt"].strip()}\nAsistent: ')
            c_ids = (p_ids + tok.encode(r['chosen'].strip()) + [eos])[:K]
            r_ids = (p_ids + tok.encode(r['rejected'].strip()) + [eos])[:K]
            if len(c_ids) > len(p_ids) + 2 and len(r_ids) > len(p_ids) + 2:
                pairs.append((len(p_ids), c_ids, r_ids))

    slozka = SFT_ROOT / 'vystup' / f'{datetime.now():%Y-%m-%d_%H%M%S}_sft_173m_v4_dpo'
    slozka.mkdir(parents=True, exist_ok=True)
    shutil.copy(sft_path.parent / 'tokenizer.json', slozka / 'tokenizer.json')
    if (sft_path.parent / 'nastaveni.toml').exists():
        shutil.copy(sft_path.parent / 'nastaveni.toml', slozka / 'nastaveni.toml')
    log_path = slozka / 'prubeh.txt'

    def log(msg=''):
        print(msg, flush=True)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01, fused=(device.type == 'cuda'))
    acc = 16
    total_steps = max(1, len(pairs) // acc)
    log(f'=== DPO on {sft_path.parent.name}: {len(pairs)} pairs, {total_steps} steps, beta={beta}, lr={lr:g} ===')

    t0 = time.time()
    policy.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    loss_sum = 0.0
    acc_hits = 0
    cnt = 0

    for i, (plen, c_ids, r_ids) in enumerate(pairs, 1):
        with torch.no_grad():
            ref_c = seq_logprobs(ref, c_ids, plen, device)
            ref_r = seq_logprobs(ref, r_ids, plen, device)
        pol_c = seq_logprobs(policy, c_ids, plen, device)
        pol_r = seq_logprobs(policy, r_ids, plen, device)

        margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
        loss = -F.logsigmoid(margin) / acc
        loss.backward()

        loss_sum += loss.item() * acc
        acc_hits += int(margin.item() > 0)
        cnt += 1

        if i % acc == 0 or i == len(pairs):
            step += 1
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / total_steps)))
            for pg in opt.param_groups:
                pg['lr'] = max(lr * 0.1, cur_lr)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 25 == 0 or step == total_steps:
                log(f'  DPO step {step:3d}/{total_steps} │ loss {loss_sum / cnt:.3f} │ pref_acc {100 * acc_hits / cnt:.1f}% │ {(time.time() - t0) / 60:.1f} min')
                loss_sum = 0.0
                acc_hits = 0
                cnt = 0

    stav_bf16 = {k: v.detach().to(torch.bfloat16).cpu() for k, v in policy.state_dict().items()}
    torch.save({
        'stav': stav_bf16,
        'model': m_cfg,
        'velikost_slovniku': tok.velikost(),
        'base_model': sft_path.parent.name,
        'val_loss': stav.get('val_loss', 0.0),
        'dpo_beta': beta,
        'dtype': 'bfloat16',
    }, slozka / 'model.pt')

    policy.eval()
    log('\n=== Post-DPO samples (T=0.2 & T=0.7) ===')
    for q in TEST_PROMPTS:
        p_ids = tok.encode(f'Uživatel: {q}\nAsistent: ')
        g = torch.Generator(device=device).manual_seed(42)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = policy.generuj(p_ids, 220, teplota=0.5, top_k=40, top_p=0.9, penale_opakovani=1.15,
                                 generator=g, stop=lambda ids: ids[-1] == eos)
        ans = tok.decode(out[len(p_ids):]).split('Uživatel:')[0].strip()
        log(f'  Q: {q}\n  A: {ans}\n')
    log(f'Saved DPO model: {slozka / "model.pt"}')


if __name__ == '__main__':
    main()
