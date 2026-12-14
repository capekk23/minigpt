"""Build clean SFT v4 multi-turn dataset (SFT/data/train_v4.jsonl, val_v4.jsonl)
and DPO anti-wiki/anti-repetition preference pairs (SFT/data/dpo_v4.jsonl).

Fixes the SFT v3 Wiki-stub leakage bug:
  - Drops 'muri' completely (3,750/4,873 examples were raw Wikipedia stubs with Odkazy/Reference/Muži).
  - Hard-filters any remaining Wiki category/stub footers across all sources.
  - Fetches genuine multi-turn Czech dialogues from cognia-czech-dialogues.
  - Builds ~3,000 DPO preference pairs (chosen clean Czech answer vs. rejected Wiki-stub / looping response).
"""

import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'

WIKI_BAD_MARKERS = (
    'Externí odkazy',
    'Narození v roce',
    'Úmrtí v roce',
    'Poslanci ',
    'Českoslovenští politici',
    'Čeští politici',
    'Odkazy\n',
    'Reference\n',
    'Kategorie:',
    'Související články\n',
)

RE_WIKI_BIO_STUB = re.compile(r'\(\*\s*\d{1,2}\.\s*[a-záéěíóúůýčďňřšťž]+\s+\d{4}', re.I)


def is_wiki_leak(text: str) -> bool:
    if any(m in text for m in WIKI_BAD_MARKERS):
        return True
    if RE_WIKI_BIO_STUB.search(text) and ('poslanec' in text.lower() or 'politik' in text.lower()):
        return True
    return False


def clean(s) -> str:
    return str(s).replace('\r\n', '\n').replace('\r', '\n').strip() if s else ''


def load_cognia_multiturn() -> list[dict]:
    """Load full multi-turn conversations from havelm3/cognia-czech-dialogues."""
    out = []
    try:
        api = HfApi()
        fs = [f for f in api.list_repo_files('havelm3/cognia-czech-dialogues', repo_type='dataset')
              if f.endswith(('.parquet', '.json', '.jsonl'))]
        tmp = DATA_DIR / '_tmp_cognia'
        tmp.mkdir(parents=True, exist_ok=True)
        for fn in fs[:2]:
            lp = hf_hub_download('havelm3/cognia-czech-dialogues', fn, repo_type='dataset', local_dir=str(tmp))
            if fn.endswith('.parquet'):
                rows = pq.read_table(lp).to_pylist()
            elif fn.endswith('.jsonl'):
                rows = [json.loads(l) for l in open(lp, encoding='utf-8') if l.strip()]
            else:
                rows = json.loads(Path(lp).read_text(encoding='utf-8'))
            for r in rows:
                msgs = r.get('messages') or r.get('conversations') or []
                if not isinstance(msgs, list) or len(msgs) < 4:
                    continue
                norm = []
                for m in msgs:
                    if not isinstance(m, dict):
                        continue
                    role = m.get('role') or m.get('from') or ''
                    content = clean(m.get('content') or m.get('value') or '')
                    if role in ('user', 'human') and content:
                        norm.append({'role': 'user', 'content': content})
                    elif role in ('assistant', 'gpt', 'bot') and content:
                        norm.append({'role': 'assistant', 'content': content})
                # Keep valid alternating user/assistant pairs with >= 2 turns and <= 3200 chars
                if len(norm) >= 4 and norm[0]['role'] == 'user':
                    pairs = []
                    for i in range(0, len(norm) - 1, 2):
                        if norm[i]['role'] == 'user' and norm[i + 1]['role'] == 'assistant':
                            pairs.extend([norm[i], norm[i + 1]])
                        else:
                            break
                    total_ch = sum(len(x['content']) for x in pairs)
                    if len(pairs) >= 4 and total_ch <= 3200 and not any(is_wiki_leak(x['content']) for x in pairs):
                        out.append({'messages': pairs, 'source': 'cognia_mt'})
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception as e:
        print(f'  (note: cognia multiturn skipped: {e})', flush=True)
    print(f'  + cognia multi-turn dialogues: {len(out):,}', flush=True)
    return out


def make_loop_corruption(text: str) -> str:
    """Create a realistic repetition-loop negative for DPO."""
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 15]
    if not sents:
        return text + ' ' + text[:60] * 3
    base = sents[0]
    return f'{base} {base} {base} {base}'


def main():
    rng = random.Random(42)
    clean_rows = []
    muri_leaks = []
    dropped_wiki = 0

    for fname in ('train_v3_hq.jsonl', 'val_v3_hq.jsonl'):
        p = DATA_DIR / fname
        if not p.exists():
            continue
        with open(p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                src = r.get('source', '')
                prompt = clean(r.get('prompt', ''))
                resp = clean(r.get('response', ''))
                if not prompt or not resp:
                    continue
                if src == 'muri':
                    if is_wiki_leak(resp):
                        muri_leaks.append((prompt, resp))
                    dropped_wiki += 1
                    continue
                if is_wiki_leak(resp):
                    dropped_wiki += 1
                    continue
                item = {
                    'messages': [
                        {'role': 'user', 'content': prompt},
                        {'role': 'assistant', 'content': resp},
                    ],
                    'source': src,
                }
                clean_rows.append(item)
                # Upsample high-signal native Czech Q&A sources 2x
                if src in ('ask_library', 'ujc', 'oasst_cz'):
                    clean_rows.append(item)

    print(f'Loaded {len(clean_rows):,} clean single-turn rows (dropped {dropped_wiki:,} Wiki-stub/muri rows)', flush=True)

    # Add multi-turn Czech dialogues (upsampled 2x so multi-turn format sticks well)
    mt_rows = load_cognia_multiturn()
    clean_rows.extend(mt_rows)
    clean_rows.extend(mt_rows)

    # Add synthetic 2-turn stitched Q&A pairs (15,000 examples) so model learns topic switching in multi-turn chat!
    rng.shuffle(clean_rows)
    stitched = []
    single_pool = [r for r in clean_rows if len(r['messages']) == 2 and r['source'] in ('dfm12', 'bactrian', 'ask_library', 'ujc', 'oasst_cz')]
    for i in range(0, min(30000, len(single_pool) - 1), 2):
        a, b = single_pool[i]['messages'], single_pool[i + 1]['messages']
        tot = sum(len(x['content']) for x in a + b)
        if tot <= 3000:
            stitched.append({'messages': a + b, 'source': 'stitched_2turn'})
    print(f'  + stitched 2-turn Czech chats: {len(stitched):,}', flush=True)
    clean_rows.extend(stitched)

    rng.shuffle(clean_rows)
    n_val = max(2000, int(len(clean_rows) * 0.04))
    val_rows = clean_rows[:n_val]
    train_rows = clean_rows[n_val:]

    for name, rows in (('train_v4.jsonl', train_rows), ('val_v4.jsonl', val_rows)):
        with open(DATA_DIR / name, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # Build DPO preference pairs (chosen clean Czech answer vs rejected Wiki-footer / stub / loop)
    wiki_footers = [
        '\n\nOdkazy\n\nReference\n\nExterní odkazy\n\nNarození v roce 1862\nÚmrtí v roce 1918\nPoslanci československého Národního shromáždění\nMuži',
        '\n\nBiografie\nPůsobil jako poslanec Národního shromáždění za Československou stranu národně socialistickou.\n\nOdkazy\nReference\nExterní odkazy\nČeskoslovenští politici české národnosti\nMuži',
        '\n\nSouvisející články\nExterní odkazy\nReference\nKategorie:Čeští politici\nKategorie:Muži',
    ]
    dpo_pairs = []
    qa_pool = [r['messages'] for r in single_pool if len(r['messages'][1]['content']) >= 60]
    rng.shuffle(qa_pool)

    # 1) 1,800 anti-Wiki-footer/stub pairs
    for i in range(min(1800, len(qa_pool))):
        p_txt = qa_pool[i][0]['content']
        chosen = qa_pool[i][1]['content']
        if i < len(muri_leaks) and i % 2 == 0:
            # Pair with an actual raw Wikipedia stub response from dropped muri
            rejected = muri_leaks[i][1][:1200]
        else:
            rejected = chosen[:200] + rng.choice(wiki_footers)
        dpo_pairs.append({'prompt': p_txt, 'chosen': chosen, 'rejected': rejected, 'kind': 'anti_wiki'})

    # 2) 1,000 anti-repetition-loop pairs
    for i in range(1800, min(2800, len(qa_pool))):
        p_txt = qa_pool[i][0]['content']
        chosen = qa_pool[i][1]['content']
        rejected = make_loop_corruption(chosen)
        dpo_pairs.append({'prompt': p_txt, 'chosen': chosen, 'rejected': rejected, 'kind': 'anti_loop'})

    rng.shuffle(dpo_pairs)
    with open(DATA_DIR / 'dpo_v4.jsonl', 'w', encoding='utf-8') as f:
        for r in dpo_pairs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f'Saved train_v4.jsonl ({len(train_rows):,}), val_v4.jsonl ({len(val_rows):,}), dpo_v4.jsonl ({len(dpo_pairs):,})', flush=True)


if __name__ == '__main__':
    main()
