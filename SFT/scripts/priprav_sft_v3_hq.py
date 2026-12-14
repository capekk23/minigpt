"""SFT v3 HQ: sjednocený, přísně filtrovaný český instruct dataset pro 173M v5 model (kontext 1024 tok ~ 4100 znaků).

Výstup: SFT/data/train_v3_hq.jsonl, val_v3_hq.jsonl  ({"prompt","response","source"}), 95/5 split
         SFT/data/_raw_v3/sft_v3_stats.json

Zdroje (HF):
  schneiderkamplab/dfm12-eu-instruct-cs   nativně česky generované instrukce, LLM audit >=4/5   -> dfm12
  ctu-aic/cs_instruction_tuning_collection
      bactrian-x-alpaca / bactrian-x-dolly  (instrukce přeložené, odpovědi GPT-3.5 přímo česky)  -> bactrian
      muri-it-*                             (reverse instructions nad lidskými českými texty)  -> muri
      ask_library, questions_ujc_cas        (lidské dotazy a odpovědi knihovníků / ÚJČ AV ČR)   -> ask_library, ujc
  alka3tras/oasst1_CZ                     OASST1 v češtině, nejlépe hodnocená odpověď na úvodní dotaz -> oasst_cz
  OpenAssistant/oasst2                    nativní české konverzace (lang=cs)                     -> oasst2_cs
  CIIRC-NLP/gsm8k-cs (jen train)          slovní úlohy s postupem                                -> gsm8k_cs
  fewshot-goes-multilingual/cs_squad-3.0  čtení s porozuměním (krátké kontexty)                  -> squad_cs
  havelm3/cognia-czech-dialogues          syntetické české dialogy (PolyForm Noncommercial)      -> cognia
"""

import collections
import gzip
import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gpu' / 'scripts'))
from hq_cz_utils import MOJIBAKE, normalize, text_stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RAW = DATA / '_raw_v3'
MAX_TOTAL = 3500
SEED = 42

FOREIGN = re.compile(r'[łąęśżźćńőűľĺŕôäãõñçøåæœßЀ-ӿ一-鿿؀-ۿ]', re.I)
REFUSAL = re.compile(r'(jako (jazykový )?model( umělé inteligence| AI)?|jako AI(?! )|jsem (jen )?(jazykový )?model|'
                     r'as an ai|language model|nemám (osobní )?(názory|pocity|přístup k internetu)|'
                     r'OpenAI|ChatGPT|nemohu (procházet|přistupovat))', re.I)
CODEY = re.compile(r'```|^\s*[{\[]\s*"|</?\w+>|\bdef \w+\(|\bfunction\b|;\s*$|^\s*(import|#include) ', re.M)
MT_ARTIFACT = re.compile(r'(\binput\b|\boutput\b|\binstruction\b|<noinput>|\bN/A\b|\bnan\b|Překlad:|Translation:)', re.I)
# umělá formální omezení (IFEval styl) -> nepřirozené odpovědi
CONSTRAINT = re.compile(r'(velkým písmenem|velkými písmeny|malými písmeny|každé slovo|každá věta|každý odstavec|'
                        r'bez (použití )?(písmene|čárek|slova)|přesně \d+ (slov|vět|odstavc)|nejvýše \d+ slov|'
                        r'alespoň \d+ (slov|krát)|dodrž(et|uj)? (jedno |toto |tato )?pravidl|nepoužívej|obsahovat slovo|'
                        r'odrážk|ve formátu|klíčov(é|á) slov|zakonči (odpověď|svou)|začni (odpověď|svou))', re.I)
STATS = collections.defaultdict(collections.Counter)


def dl(repo: str, fn: str) -> str:
    return hf_hub_download(repo, fn, repo_type='dataset', local_dir=str(RAW / repo.replace('/', '__')))


def czech_ok(s: str, short_ok: bool = True) -> bool:
    st = text_stats(s)
    if st['words'] < 12:
        # krátké odpovědi (čísla, jména, ano/ne): jen nesmí být anglicky
        return short_ok and st['en_stop'] <= 0.15
    min_stop = 0.0 if st['digits'] > 0.05 else 0.06  # výpočty/matematika mají málo spojek
    return (st['diac'] >= 0.03 and st['cz_stop'] >= min_stop and st['en_stop'] <= 0.04
            and st['upper_words'] <= 0.15 and st['alpha'] >= 0.45)


def repetitive(s: str) -> bool:
    w = s.lower().split()
    if len(w) < 60:
        return False
    grams = [' '.join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(grams)) / len(grams) < 0.6


def accept(src: str, prompt: str, response: str, allow_code: bool = False) -> dict | None:
    st = STATS[src]
    st['seen'] += 1
    p, r = normalize(prompt or ''), normalize(response or '')
    if len(p) < 5 or len(r) < 1:
        st['empty'] += 1
        return None
    if len(p) + len(r) > MAX_TOTAL:
        st['too_long'] += 1
        return None
    if MOJIBAKE.search(p + r) or '�' in p + r:
        st['mojibake'] += 1
        return None
    if len(FOREIGN.findall(p + r)) >= 2:
        st['foreign_chars'] += 1
        return None
    if not allow_code and (CODEY.search(r) or CODEY.search(p)):
        st['code_json'] += 1
        return None
    if REFUSAL.search(r):
        st['ai_refusal'] += 1
        return None
    if MT_ARTIFACT.search(r):
        st['mt_artifact'] += 1
        return None
    if not czech_ok(r) or not czech_ok(p):
        st['not_czech'] += 1
        return None
    ws = r.split()
    if len(ws) >= 20 and sum(1 for x in ws if x[:1].isupper()) / len(ws) > 0.5:
        st['titlecase'] += 1
        return None
    if repetitive(r):
        st['repetitive'] += 1
        return None
    st['kept'] += 1
    return {'prompt': p, 'response': r, 'source': src}


def load_dfm12():
    out = []
    files = [f for f in HfApi().list_repo_files('schneiderkamplab/dfm12-eu-instruct-cs', repo_type='dataset')
             if f.startswith('data/') and f.endswith('.jsonl.gz')]
    for f in files:
        for line in gzip.open(dl('schneiderkamplab/dfm12-eu-instruct-cs', f), 'rt', encoding='utf-8'):
            x = json.loads(line)
            m = x['messages']
            if len(m) >= 2 and m[0]['role'] == 'user' and m[1]['role'] == 'assistant':
                # vynech úlohy překladu z/do angličtiny a vynucené výstupní formáty
                if re.search(r'(přelož|z angličtiny|do angličtiny|JSON|YAML|tabulk|markdown)', m[0]['content'], re.I) \
                        or CONSTRAINT.search(m[0]['content']):
                    STATS['dfm12']['translation_or_format'] += 1
                    continue
                r = accept('dfm12', m[0]['content'], m[1]['content'])
                if r:
                    out.append(r)
    return out


def load_ctu():
    out = []
    t = pq.read_table(dl('ctu-aic/cs_instruction_tuning_collection', 'data/train-00000-of-00001.parquet'))
    for conv, origin in zip(t['conversations'].to_pylist(), t['origin'].to_pylist()):
        if origin.startswith('bactrian-x'):
            src = 'bactrian'
        elif origin.startswith('muri-it-SuperNatural'):
            continue  # překladové úlohy cs<->en
        elif origin in ('muri-it-MRI-wikipedia', 'muri-it-WikiHow'):
            src = 'muri'  # culturax/mC4/OSCAR varianty jsou webové texty -> vynechány
        elif origin == 'ask_library':
            src = 'ask_library'
        elif origin == 'questions_ujc_cas':
            src = 'ujc'
        else:
            continue
        if not conv or len(conv) < 2 or conv[0]['role'] != 'user':
            continue
        r = accept(src, conv[0]['content'], conv[1]['content'])
        if r:
            out.append(r)
    return out


def best_pairs(msgs: list[dict], src: str, lang_ok) -> list[dict]:
    by_id = {m['message_id']: m for m in msgs}
    children = collections.defaultdict(list)
    for m in msgs:
        if m.get('parent_id'):
            children[m['parent_id']].append(m)
    out = []
    for m in msgs:
        if m['role'] != 'prompter' or m.get('parent_id') is not None or not lang_ok(m):
            continue
        if m.get('deleted') or m.get('review_result') is False:
            continue
        reps = [c for c in children.get(m['message_id'], []) if c['role'] == 'assistant'
                and not c.get('deleted') and c.get('review_result') is not False and lang_ok(c)]
        if not reps:
            continue
        reps.sort(key=lambda c: (c.get('rank') if c.get('rank') is not None else 99))
        r = accept(src, m['text'], reps[0]['text'])
        if r:
            out.append(r)
    _ = by_id
    return out


def load_oasst():
    t = pq.read_table(dl('alka3tras/oasst1_CZ', 'data/train-00000-of-00001.parquet'),
                      columns=['message_id', 'parent_id', 'text', 'role', 'lang', 'review_result', 'deleted', 'rank'])
    msgs = t.to_pylist()
    out = best_pairs(msgs, 'oasst_cz', lambda m: True)
    m2 = [json.loads(l) for l in gzip.open(dl('OpenAssistant/oasst2', '2023-11-05_oasst2_ready.messages.jsonl.gz'), 'rt')]
    out += best_pairs(m2, 'oasst2_cs', lambda m: m.get('lang') == 'cs')
    return out


def load_gsm8k():
    out = []
    t = pq.read_table(dl('CIIRC-NLP/gsm8k-cs', 'data/train-00000-of-00001.parquet'))
    for q, a, th in zip(t['question'].to_pylist(), t['answer'].to_pylist(), t['thoughts'].to_pylist()):
        r = accept('gsm8k_cs', q, f'{(th or "").strip()}\n\nOdpověď: {a}')
        if r:
            out.append(r)
    return out


def load_squad(limit: int = 6000):
    rows = [json.loads(l) for l in open(dl('fewshot-goes-multilingual/cs_squad-3.0', 'train.json'), encoding='utf-8')]
    random.Random(SEED).shuffle(rows)
    out, used_ctx = [], collections.Counter()
    for x in rows:
        ctx = (x.get('context') or '').strip()
        if not x.get('answers') or len(ctx) > 2200 or used_ctx[ctx] >= 1:
            continue
        ans = x['answers'][0].strip()
        r = accept('squad_cs', f'Přečti si text a odpověz na otázku.\n\nText: {ctx}\n\nOtázka: {x["question"]}', ans)
        if r:
            used_ctx[ctx] += 1
            out.append(r)
        if len(out) >= limit:
            break
    return out


def load_cognia():
    out = []
    files = [f for f in HfApi().list_repo_files('havelm3/cognia-czech-dialogues', repo_type='dataset')
             if f.startswith('data/') and f.endswith('.jsonl')]
    for f in files:
        for line in open(dl('havelm3/cognia-czech-dialogues', f), encoding='utf-8'):
            x = json.loads(line)
            m = [y for y in x.get('messages', []) if y['role'] in ('user', 'assistant')]
            if len(m) >= 2 and m[0]['role'] == 'user' and m[1]['role'] == 'assistant':
                r = accept('cognia', m[0]['content'], m[1]['content'])
                if r:
                    out.append(r)
    return out


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, fn in [('dfm12', load_dfm12), ('ctu', load_ctu), ('oasst', load_oasst), ('gsm8k', load_gsm8k),
                     ('squad', load_squad), ('cognia', load_cognia)]:
        try:
            got = fn()
            print(f'{name}: {len(got):,}', flush=True)
            rows += got
        except Exception as e:  # noqa: BLE001
            print(f'!! {name} selhal: {e}', flush=True)

    # deduplikace podle normalizovaného promptu (+ krátké odpovědi)
    seen, uniq = set(), []
    for r in rows:
        k = re.sub(r'\W+', '', r['prompt'].lower())[:400]
        if k in seen:
            STATS[r['source']]['dup_prompt'] += 1
            continue
        seen.add(k)
        uniq.append(r)

    rng = random.Random(SEED)
    rng.shuffle(uniq)
    n_val = int(len(uniq) * 0.05)
    val, train = uniq[:n_val], uniq[n_val:]
    for name, part in (('train_v3_hq.jsonl', train), ('val_v3_hq.jsonl', val)):
        with open(DATA / name, 'w', encoding='utf-8') as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    final = collections.Counter(r['source'] for r in uniq)
    stats = {'train': len(train), 'val': len(val), 'per_source_final': dict(final.most_common()),
             'filter_stats': {k: dict(v) for k, v in STATS.items()}, 'max_total_chars': MAX_TOTAL}
    (RAW / 'sft_v3_stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
