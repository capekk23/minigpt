"""Download and format Czech SFT instruction/Q&A datasets into SFT/data/{train,val}.jsonl.

Sources (all public on HuggingFace):
  - pinzhenchen/alpaca-cleaned-cs      (~52k Czech instruction-output pairs)
  - ctu-aic/ask_library_cs             (Ptejte se knihovny Q&A)
  - ctu-aic/questions_ujc_cas_cs       (ÚJČ AV ČR Czech language Q&A)
"""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'


def clean(s) -> str:
    if not s:
        return ''
    return str(s).replace('\r\n', '\n').replace('\r', '\n').strip()


def load_alpaca_cs() -> list[dict]:
    p = hf_hub_download(
        repo_id='pinzhenchen/alpaca-cleaned-cs',
        filename='alpaca_data_cleaned.cs.json',
        repo_type='dataset',
        local_dir=str(RAW_DIR / 'alpaca'),
    )
    rows = json.loads(Path(p).read_text(encoding='utf-8'))
    out = []
    for r in rows:
        inst = clean(r.get('instruction'))
        inp = clean(r.get('input'))
        ans = clean(r.get('output'))
        if not inst or not ans:
            continue
        prompt = f'{inst}\n\n{inp}' if inp else inst
        out.append({'prompt': prompt, 'response': ans, 'source': 'alpaca-cs'})
    print(f'  + alpaca-cleaned-cs: {len(out):,} examples', flush=True)
    return out


def load_ctu_parquet(repo_id: str, tag: str) -> list[dict]:
    p = hf_hub_download(
        repo_id=repo_id,
        filename='data/train-00000-of-00001.parquet',
        repo_type='dataset',
        local_dir=str(RAW_DIR / tag),
    )
    table = pq.read_table(p)
    cols = set(table.column_names)
    q_col = next((c for c in ('question', 'prompt', 'instruction', 'input', 'query') if c in cols), None)
    a_col = next((c for c in ('answer', 'response', 'output', 'completion') if c in cols), None)
    if not q_col or not a_col:
        print(f'  - skip {repo_id}: unrecognized columns {sorted(cols)}', flush=True)
        return []
    out = []
    for row in table.to_pylist():
        q = clean(row.get(q_col))
        a = clean(row.get(a_col))
        if len(q) >= 8 and len(a) >= 10:
            out.append({'prompt': q, 'response': a, 'source': tag})
    print(f'  + {repo_id}: {len(out):,} examples', flush=True)
    return out


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print('Downloading Czech SFT datasets...', flush=True)
    all_rows = []
    all_rows.extend(load_alpaca_cs())
    for repo_id, tag in [
        ('ctu-aic/ask_library_cs', 'ask_library'),
        ('ctu-aic/questions_ujc_cas_cs', 'ujc_cas'),
    ]:
        try:
            all_rows.extend(load_ctu_parquet(repo_id, tag))
        except Exception as e:
            print(f'  - skip {repo_id}: {e}', flush=True)

    # Filter extreme lengths (keeps examples fitting nicely in 512-token context)
    filtered = [
        r for r in all_rows
        if 5 <= len(r['prompt']) <= 1200 and 5 <= len(r['response']) <= 1800
    ]

    rng = random.Random(42)
    rng.shuffle(filtered)

    n_val = max(200, int(len(filtered) * 0.05))
    val_rows = filtered[:n_val]
    train_rows = filtered[n_val:]

    for name, rows in (('train.jsonl', train_rows), ('val.jsonl', val_rows)):
        with open(DATA_DIR / name, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f'Saved SFT/data/train.jsonl ({len(train_rows):,}) and val.jsonl ({len(val_rows):,})', flush=True)


if __name__ == '__main__':
    main()
