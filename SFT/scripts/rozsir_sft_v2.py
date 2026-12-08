"""Build expanded SFT v2 dataset (SFT/data/train_v2.jsonl & val_v2.jsonl) by combining:
  - existing SFT v1 examples (alpaca-cleaned-cs + ask_library_cs + questions_ujc_cas_cs)
  - up to 15,000 Czech NLI reasoning examples (ctu-aic/nli_it_collection)
  - up to 15,000 Czech legal/formal Q&A examples (udold/czech-legal-sft-dataset)
"""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
TMP_DIR = DATA_DIR / 'tmp_v2'


def clean(s) -> str:
    return str(s).replace('\r\n', '\n').replace('\r', '\n').strip() if s else ''


def main():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    all_rows = []
    for base_f in (DATA_DIR / 'train.jsonl', DATA_DIR / 'val.jsonl'):
        if base_f.exists():
            with open(base_f, 'r', encoding='utf-8') as f:
                for line in f:
                    all_rows.append(json.loads(line))
    print(f'Loaded {len(all_rows):,} existing SFT v1 examples', flush=True)

    # 1) ctu-aic/nli_it_collection (Czech NLI reasoning)
    p_nli = hf_hub_download(
        'ctu-aic/nli_it_collection',
        'cs/train-00000-of-00002.parquet',
        repo_type='dataset',
        local_dir=str(TMP_DIR / 'nli'),
    )
    t_nli = pq.read_table(p_nli, columns=['input', 'output'])
    nli_rows = []
    for row in t_nli.to_pylist():
        q = clean(row.get('input'))
        a = clean(row.get('output'))
        if 10 <= len(q) <= 1200 and 1 <= len(a) <= 1800:
            nli_rows.append({'prompt': q, 'response': a, 'source': 'ctu-nli'})
    rng.shuffle(nli_rows)
    nli_rows = nli_rows[:15000]
    print(f'  + ctu-aic/nli_it_collection: {len(nli_rows):,} examples', flush=True)
    all_rows.extend(nli_rows)

    # 2) udold/czech-legal-sft-dataset (Czech formal/legal Q&A)
    p_leg = hf_hub_download(
        'udold/czech-legal-sft-dataset',
        'data/train-00000-of-00001.parquet',
        repo_type='dataset',
        local_dir=str(TMP_DIR / 'legal'),
    )
    t_leg = pq.read_table(p_leg, columns=['messages'])
    leg_rows = []
    for row in t_leg.to_pylist():
        msgs = row.get('messages') or []
        user_txt = next((clean(m.get('content')) for m in msgs if isinstance(m, dict) and m.get('role') == 'user'), '')
        asst_txt = next((clean(m.get('content')) for m in msgs if isinstance(m, dict) and m.get('role') == 'assistant'), '')
        if 10 <= len(user_txt) <= 1200 and 15 <= len(asst_txt) <= 1800:
            leg_rows.append({'prompt': user_txt, 'response': asst_txt, 'source': 'czech-legal'})
    rng.shuffle(leg_rows)
    leg_rows = leg_rows[:15000]
    print(f'  + udold/czech-legal-sft-dataset: {len(leg_rows):,} examples', flush=True)
    all_rows.extend(leg_rows)

    rng.shuffle(all_rows)
    n_val = max(500, int(len(all_rows) * 0.04))
    val_rows = all_rows[:n_val]
    train_rows = all_rows[n_val:]

    for name, rows in (('train_v2.jsonl', train_rows), ('val_v2.jsonl', val_rows)):
        with open(DATA_DIR / name, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # Clean temp downloaded parquets immediately
    import shutil
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f'Saved train_v2.jsonl ({len(train_rows):,}) and val_v2.jsonl ({len(val_rows):,})', flush=True)


if __name__ == '__main__':
    main()
