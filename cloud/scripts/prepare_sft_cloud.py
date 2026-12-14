"""Build a clean 2048-context multi-turn Czech SFT + DPO dataset directly on a cloud pod.

Outputs (in --out):
  train_sft_cloud.jsonl, val_sft_cloud.jsonl   {"messages": [...], "source": ...}   (SFT/src/sft.py)
  dpo_cloud.jsonl                              {"prompt","chosen","rejected","kind"} (SFT/src/dpo.py)

The muri subsets are excluded, and every conversation is filtered for Wikipedia footer / bio-stub
leakage and AI refusal boilerplate. pyarrow and huggingface_hub are imported lazily.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import random
import re
import shutil
from pathlib import Path

from prepare_corpus import (
    CLOUD_ROOT,
    can_access_hf_file,
    czech_ok,
    extract_turns,
    has_ai_refusal,
    has_wiki_leak,
    log,
    pair_turns,
    render_chat,
)
from hq_cz_utils import MOJIBAKE, normalize  # sys.path is set up by prepare_corpus

FOREIGN = re.compile(r'[łąęśżźćńőűãõñçøåæœßЀ-ӿ一-鿿؀-ۿ]', re.I)
CODEY = re.compile(r'```|^\s*[{\[]\s*"|</?\w+>|\bdef \w+\(|;\s*$|^\s*(#include|import \w+) ', re.M)
MT_ARTIFACT = re.compile(r'(\binput\b|\boutput\b|\binstruction\b|<noinput>|\bN/A\b|\bnan\b|Překlad:|Translation:)', re.I)
# Artificial formatting constraints (IFEval style) produce unnatural answers.
CONSTRAINT = re.compile(
    r'(velkým písmenem|velkými písmeny|malými písmeny|každé slovo|každá věta|každý odstavec|'
    r'bez (použití )?(písmene|čárek|slova)|přesně \d+ (slov|vět|odstavc)|nejvýše \d+ slov|'
    r'alespoň \d+ (slov|krát)|nepoužívej|obsahovat slovo|ve formátu|klíčov(é|á) slov|'
    r'zakonči (odpověď|svou)|začni (odpověď|svou))',
    re.I,
)
DFM_SKIP = re.compile(r'(přelož|z angličtiny|do angličtiny|JSON|YAML|tabulk|markdown)', re.I)

SLOVAK_WORDS = frozenset(
    'som sú sa čo ako alebo nie pre ktorý ktorá ktoré ktorí tiež keď ešte ďakujem prečo môžem môže '
    'môžete veľmi nemôžem treba iba lebo'.split()
)
RE_SLOVAK_CHARS = re.compile(r'[ľĺŕô]', re.I)
RE_WORD = re.compile(r'[^\W\d_]+')

NATIVE_SOURCES = ('ask_library', 'ujc', 'oasst_cz', 'cognia')
STITCH_SOURCES = ('dfm12', 'bactrian', 'ask_library', 'ujc', 'oasst_cz')

WIKI_FOOTERS = (
    '\n\nOdkazy\n\nReference\n\nExterní odkazy\n\nNarození v roce {born}\nÚmrtí v roce {died}\n'
    'Poslanci československého Národního shromáždění\nMuži',
    '\n\nBiografie\nPůsobil jako poslanec Národního shromáždění za Československou stranu národně '
    'socialistickou.\n\nOdkazy\nReference\nExterní odkazy\nČeskoslovenští politici české národnosti\nMuži',
    '\n\nSouvisející články\nExterní odkazy\nReference\nKategorie:Čeští politici\nKategorie:Muži',
    '\n\nReference\n\nExterní odkazy\n Obrázky, zvuky či videa k tématu na Wikimedia Commons\nKategorie:Narození v roce {born}',
    '\n\nLiteratura\n\nExterní odkazy\n\nNarození v roce {born}\nŽijící lidé\nČeští spisovatelé\nŽeny',
)


def is_slovak(text: str) -> bool:
    words = RE_WORD.findall(text.lower())
    if not words:
        return False
    hits = sum(w in SLOVAK_WORDS for w in words)
    chars = len(RE_SLOVAK_CHARS.findall(text))
    return (hits >= 2 and hits / len(words) >= 0.05) or (hits >= 1 and chars >= 1) or chars >= 3


def is_repetitive(text: str) -> bool:
    w = text.lower().split()
    if len(w) < 60:
        return False
    grams = [' '.join(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(grams)) / len(grams) < 0.6


def turn_reject_reason(user: str, assistant: str) -> str | None:
    """Quality filters for one (user, assistant) exchange."""
    both = f'{user}\n{assistant}'
    if len(user) < 2 or not assistant:
        return 'empty'
    if has_wiki_leak(user) or has_wiki_leak(assistant):
        return 'wiki_leak'
    if has_ai_refusal(assistant):
        return 'ai_refusal'
    if MOJIBAKE.search(both) or '�' in both:
        return 'mojibake'
    if len(FOREIGN.findall(both)) >= 2:
        return 'foreign_chars'
    if CODEY.search(both):
        return 'code_json'
    if MT_ARTIFACT.search(assistant):
        return 'mt_artifact'
    if CONSTRAINT.search(user):
        return 'format_constraint'
    if is_slovak(user) or is_slovak(assistant):
        return 'slovak'
    if not czech_ok(user) or not czech_ok(assistant):
        return 'not_czech'
    words = assistant.split()
    if len(words) >= 20 and sum(w[:1].isupper() for w in words) / len(words) > 0.5:
        return 'titlecase'
    if is_repetitive(assistant):
        return 'repetitive'
    return None


def accept_conversation(
    turns: list[tuple[str, str]],
    source: str,
    stats: dict,
    max_chars: int = 6500,
    min_pairs: int = 1,
) -> dict | None:
    """Turn [(role, content)] into a clean {"messages", "source"} row, or None.

    A conversation with any leaking or refusing turn is dropped entirely. For the other quality
    filters and the length limit, the clean leading turns are kept.
    """
    st = stats.setdefault(source, collections.Counter())
    st['seen'] += 1
    pairs = [(normalize(q), normalize(a)) for q, a in pair_turns(turns)]
    if not pairs:
        st['unparsed'] += 1
        return None
    kept: list[tuple[str, str]] = []
    reason = None
    for user, assistant in pairs:
        reason = turn_reject_reason(user, assistant)
        if reason in ('wiki_leak', 'ai_refusal'):
            st[reason] += 1
            return None
        if reason is None and len(render_chat(tuple(kept + [(user, assistant)]))) > max_chars:
            reason = 'too_long'
        if reason:
            break
        kept.append((user, assistant))
    if len(kept) < min_pairs:
        st[reason or 'too_few_turns'] += 1
        return None
    st['kept'] += 1
    messages = []
    for user, assistant in kept:
        messages.append({'role': 'user', 'content': user})
        messages.append({'role': 'assistant', 'content': assistant})
    return {'messages': messages, 'source': source}


def conversation_key(row: dict) -> bytes:
    users = ' '.join(m['content'] for m in row['messages'] if m['role'] == 'user')
    return hashlib.blake2b(re.sub(r'\W+', '', users.lower()).encode(), digest_size=12).digest()


def dedup_rows(rows: list[dict], stats: dict) -> list[dict]:
    seen: set[bytes] = set()
    out = []
    for r in rows:
        k = conversation_key(r)
        if k in seen:
            stats.setdefault(r['source'], collections.Counter())['duplicate'] += 1
            continue
        seen.add(k)
        out.append(r)
    return out


def qa_turns(question, answer) -> list[tuple[str, str]]:
    return [('user', str(question or '').strip()), ('assistant', str(answer or '').strip())]


class Hub:
    """Small download helper around huggingface_hub with everything under one temp directory."""

    def __init__(self, tmp_dir: Path, token: str | None):
        self.tmp_dir = tmp_dir
        self.token = token

    def files(self, repo: str) -> list[str]:
        from huggingface_hub import HfApi

        return sorted(HfApi(token=self.token).list_repo_files(repo, repo_type='dataset'))

    def download(self, repo: str, filename: str) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo, filename, repo_type='dataset', token=self.token,
                                    local_dir=str(self.tmp_dir / repo.replace('/', '__'))))

    def parquet_rows(self, repo: str, filename: str, columns: list[str] | None = None):
        yield from self.read_parquet(self.download(repo, filename), columns)

    @staticmethod
    def read_parquet(path: Path, columns: list[str] | None = None):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=columns):
            yield from batch.to_pylist()

    def train_parquet_rows(self, repo: str, columns: list[str] | None = None):
        files = [f for f in self.files(repo) if f.startswith('data/train-') and f.endswith('.parquet')]
        if not files:
            raise FileNotFoundError(f'no data/train-*.parquet in {repo}')
        for f in files:
            yield from self.parquet_rows(repo, f, columns)


def load_dfm12(hub: Hub, stats: dict, max_chars: int) -> list[dict]:
    repo = 'schneiderkamplab/dfm12-eu-instruct-cs'
    out = []
    for f in hub.files(repo):
        if not (f.startswith('data/') and f.endswith('.jsonl.gz')):
            continue
        with gzip.open(hub.download(repo, f), 'rt', encoding='utf-8') as fin:
            for line in fin:
                turns = extract_turns(json.loads(line))
                # Skip translation tasks and forced output formats.
                if turns and DFM_SKIP.search(turns[0][1]):
                    stats.setdefault('dfm12', collections.Counter())['translation_or_format'] += 1
                    continue
                row = accept_conversation(turns, 'dfm12', stats, max_chars)
                if row:
                    out.append(row)
    return out


def load_bactrian(hub: Hub, stats: dict, max_chars: int) -> list[dict]:
    out = []
    repo = 'ctu-aic/cs_instruction_tuning_collection'
    for r in hub.train_parquet_rows(repo, ['conversations', 'origin']):
        # Only Bactrian-X; muri and everything else is excluded on purpose.
        if not str(r.get('origin', '')).startswith('bactrian-x'):
            continue
        row = accept_conversation(extract_turns(r), 'bactrian', stats, max_chars)
        if row:
            out.append(row)
    return out


def load_ask_library(hub: Hub, stats: dict, max_chars: int) -> list[dict]:
    out = []
    for r in hub.train_parquet_rows('ctu-aic/ask_library_cs', ['question', 'answer']):
        row = accept_conversation(qa_turns(r['question'], r['answer']), 'ask_library', stats, max_chars)
        if row:
            out.append(row)
    return out


def load_ujc(hub: Hub, stats: dict, max_chars: int) -> list[dict]:
    out = []
    for r in hub.train_parquet_rows('ctu-aic/questions_ujc_cas_cs', ['conversations']):
        row = accept_conversation(extract_turns(r), 'ujc', stats, max_chars)
        if row:
            out.append(row)
    return out


def oasst_threads(messages: list[dict]) -> list[list[tuple[str, str]]]:
    """Follow the best-ranked assistant reply from every root prompt of an OASST tree."""
    children: dict[str, list[dict]] = collections.defaultdict(list)
    for m in messages:
        if m.get('parent_id'):
            children[m['parent_id']].append(m)

    def usable(m: dict) -> bool:
        return bool(m.get('text')) and not m.get('deleted') and m.get('review_result') is not False

    def replies(m: dict, role: str) -> list[dict]:
        found = [c for c in children.get(m['message_id'], []) if c['role'] == role and usable(c)]
        return sorted(found, key=lambda c: c.get('rank') if c.get('rank') is not None else 99)

    threads = []
    for root in messages:
        if root.get('parent_id') or root['role'] != 'prompter' or not usable(root):
            continue
        turns: list[tuple[str, str]] = []
        prompt = root
        while prompt is not None:
            answers = replies(prompt, 'assistant')
            if not answers:
                break
            turns += [('user', prompt['text']), ('assistant', answers[0]['text'])]
            prompt = next((p for p in replies(answers[0], 'prompter') if replies(p, 'assistant')), None)
        if turns:
            threads.append(turns)
    return threads


def load_oasst(hub: Hub, stats: dict, max_chars: int) -> list[dict]:
    cols = ['message_id', 'parent_id', 'text', 'role', 'review_result', 'deleted', 'rank']
    messages = list(hub.train_parquet_rows('alka3tras/oasst1_CZ', cols))
    out = []
    for turns in oasst_threads(messages):
        row = accept_conversation(turns, 'oasst_cz', stats, max_chars)
        if row:
            out.append(row)
    return out


def load_gsm8k(hub: Hub, stats: dict, max_chars: int) -> list[dict]:
    out = []
    # train split only: the test split stays untouched for evaluation
    for r in hub.train_parquet_rows('CIIRC-NLP/gsm8k-cs', ['question', 'answer', 'thoughts']):
        answer = f'{(r.get("thoughts") or "").strip()}\n\nOdpověď: {r.get("answer")}'
        row = accept_conversation(qa_turns(r.get('question'), answer), 'gsm8k_cs', stats, max_chars)
        if row:
            out.append(row)
    return out


def load_squad(hub: Hub, stats: dict, max_chars: int, limit: int = 6000, seed: int = 42) -> list[dict]:
    path = hub.download('fewshot-goes-multilingual/cs_squad-3.0', 'train.json')
    text = path.read_text(encoding='utf-8')
    rows = json.loads(text) if text.lstrip().startswith('[') else [json.loads(x) for x in text.splitlines() if x.strip()]
    random.Random(seed).shuffle(rows)
    out: list[dict] = []
    used_contexts: set[str] = set()
    for x in rows:
        context = re.sub(r'==+\s*(.*?)\s*==+', r'\1.', (x.get('context') or '')).strip()
        answers = x.get('answers') or []
        if not answers or len(context) > 4000 or context in used_contexts:
            continue
        prompt = f'Přečti si text a odpověz na otázku.\n\nText: {context}\n\nOtázka: {x.get("question", "")}'
        row = accept_conversation(qa_turns(prompt, answers[0]), 'squad_cs', stats, max_chars)
        if row:
            used_contexts.add(context)
            out.append(row)
        if len(out) >= limit:
            break
    return out


def load_cognia(hub: Hub, stats: dict, max_chars: int) -> list[dict]:
    from huggingface_hub import snapshot_download

    repo = 'havelm3/cognia-czech-dialogues'
    root = Path(snapshot_download(repo, repo_type='dataset', token=hub.token, allow_patterns=['data/*.jsonl'],
                                  local_dir=str(hub.tmp_dir / repo.replace('/', '__'))))
    out = []
    for path in sorted((root / 'data').glob('*.jsonl')):
        with open(path, encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = accept_conversation(extract_turns(json.loads(line)), 'cognia', stats, max_chars)
                if row:
                    out.append(row)
    return out


def load_but_instruct(hub: Hub, stats: dict, max_chars: int, limit: int) -> list[dict]:
    """Up to `limit` unique multi-turn dialogues from the gated BUT-LCC-Instruct dataset."""
    repo = 'BUT-FIT/BUT-LCC-Instruct'
    if limit <= 0 or not can_access_hf_file(repo, 'data/part1-00000.parquet', hub.token):
        return []
    out: list[dict] = []
    seen: set[bytes] = set()
    for f in hub.files(repo):
        if not (f.startswith('data/part1-') and f.endswith('.parquet')):
            continue
        parsed = 0
        path = hub.download(repo, f)
        for r in hub.read_parquet(path):
            turns = extract_turns(r)
            parsed += bool(turns)
            row = accept_conversation(turns, 'but_instruct', stats, max_chars, min_pairs=2)
            if row is None:
                continue
            k = conversation_key(row)
            if k not in seen:
                seen.add(k)
                out.append(row)
            if len(out) >= limit:
                break
        path.unlink(missing_ok=True)
        log(f'  BUT-LCC-Instruct {f}: {len(out):,} dialogues')
        if not parsed:
            log(f'  [warn] {repo}: unrecognized schema, no conversations parsed')
            break
        if len(out) >= limit:
            break
    return out


def split_and_augment(rows: list[dict], val_frac: float, max_chars: int, rng: random.Random):
    """Split unique conversations first, then augment the train part only (no val leakage)."""
    rows = list(rows)
    rng.shuffle(rows)
    n_val = min(len(rows) // 2, max(1, int(len(rows) * val_frac))) if rows else 0
    val, base = rows[:n_val], rows[n_val:]

    train = list(base)
    # Native Czech sources and dialogues are upsampled 2x.
    train += [r for r in base if r['source'] in NATIVE_SOURCES]

    # Stitched 2-turn chats teach topic switching.
    singles = [r for r in base if len(r['messages']) == 2 and r['source'] in STITCH_SOURCES]
    rng.shuffle(singles)
    for i in range(0, min(30000, len(singles) - 1), 2):
        messages = singles[i]['messages'] + singles[i + 1]['messages']
        pairs = tuple(
            (messages[j]['content'], messages[j + 1]['content']) for j in range(0, len(messages), 2)
        )
        if len(render_chat(pairs)) <= max_chars:
            train.append({'messages': messages, 'source': 'stitched_2turn'})
    rng.shuffle(train)
    return train, val, base


def make_wiki_corruption(chosen: str, rng: random.Random) -> str:
    """A correct answer (whole or cut off) that runs on into a Wikipedia footer."""
    born = rng.randint(1840, 1970)
    footer = rng.choice(WIKI_FOOTERS).format(born=born, died=born + rng.randint(35, 90))
    head = chosen
    if rng.random() < 0.5 and len(chosen) > 200:
        head = chosen[:200].rsplit(' ', 1)[0]
    return head + footer


def make_loop_corruption(chosen: str, rng: random.Random) -> str:
    """A realistic repetition loop built from the answer itself."""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', chosen) if len(s.strip()) > 15]
    base = (sentences[0] if sentences else chosen)[:300]
    repeats = rng.randint(4, 6)
    if sentences and rng.random() < 0.5:
        return chosen + ' ' + ' '.join([sentences[-1][:300]] * repeats)
    return ' '.join([base] * repeats)


def build_dpo_pairs(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    """About 60% anti-Wiki-footer and 40% anti-repetition preference pairs."""
    pool = []
    for r in rows:
        m = r['messages']
        if len(m) == 2 and len(m[0]['content']) <= 2500 and 60 <= len(m[1]['content']) <= 1800:
            pool.append((m[0]['content'], m[1]['content']))
    rng.shuffle(pool)
    if not pool:
        return []
    n_wiki = int(count * 0.6)
    pairs = []
    # With a pool smaller than `count`, prompts are reused with the other corruption type.
    for i in range(min(count, 2 * len(pool))):
        prompt, chosen = pool[i % len(pool)]
        if i < min(n_wiki, len(pool)):
            pairs.append({'prompt': prompt, 'chosen': chosen,
                          'rejected': make_wiki_corruption(chosen, rng), 'kind': 'anti_wiki'})
        else:
            pairs.append({'prompt': prompt, 'chosen': chosen,
                          'rejected': make_loop_corruption(chosen, rng), 'kind': 'anti_loop'})
    rng.shuffle(pairs)
    return pairs


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Build the cloud SFT + DPO dataset')
    ap.add_argument('--out', type=str, default='data/sft_cloud')
    ap.add_argument('--max-chars', type=int, default=6500, help='Max characters per conversation (kontext 2048)')
    ap.add_argument('--but-instruct-limit', type=int, default=150_000)
    ap.add_argument('--dpo-pairs', type=int, default=3000)
    ap.add_argument('--squad-limit', type=int, default=6000)
    ap.add_argument('--val-frac', type=float, default=0.03)
    ap.add_argument('--seed', type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (CLOUD_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / '_tmp_sft'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    hub = Hub(tmp_dir, os.environ.get('HF_TOKEN'))
    stats: dict[str, collections.Counter] = {}
    n = args.max_chars
    loaders = [
        ('dfm12', lambda: load_dfm12(hub, stats, n)),
        ('bactrian', lambda: load_bactrian(hub, stats, n)),
        ('ask_library', lambda: load_ask_library(hub, stats, n)),
        ('ujc', lambda: load_ujc(hub, stats, n)),
        ('oasst_cz', lambda: load_oasst(hub, stats, n)),
        ('gsm8k_cs', lambda: load_gsm8k(hub, stats, n)),
        ('squad_cs', lambda: load_squad(hub, stats, n, args.squad_limit, args.seed)),
        ('cognia', lambda: load_cognia(hub, stats, n)),
        ('but_instruct', lambda: load_but_instruct(hub, stats, n, args.but_instruct_limit)),
    ]
    rows: list[dict] = []
    failed: list[str] = []
    for name, loader in loaders:
        log(f'Loading {name}...')
        try:
            got = loader()
        except Exception as exc:  # noqa: BLE001
            log(f'  [warn] {name} failed: {type(exc).__name__}: {exc}')
            failed.append(name)
            continue
        log(f'  + {name}: {len(got):,} conversations')
        rows += got

    rows = dedup_rows(rows, stats)
    if not rows:
        raise SystemExit('No conversations loaded; nothing written.')

    rng = random.Random(args.seed)
    train, val, base = split_and_augment(rows, args.val_frac, n, rng)
    dpo = build_dpo_pairs(base, args.dpo_pairs, rng)

    write_jsonl(out_dir / 'train_sft_cloud.jsonl', train)
    write_jsonl(out_dir / 'val_sft_cloud.jsonl', val)
    write_jsonl(out_dir / 'dpo_cloud.jsonl', dpo)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print('\nFilter counts per source:')
    for name, counter in stats.items():
        print(f'  {name}: ' + ', '.join(f'{k}={v:,}' for k, v in counter.most_common()))
    print('Train rows per source: ' + ', '.join(
        f'{k}={v:,}' for k, v in collections.Counter(r['source'] for r in train).most_common()))
    multi = sum(len(r['messages']) > 2 for r in train)
    log(f'Saved train_sft_cloud.jsonl ({len(train):,}, multi-turn {multi:,}), val_sft_cloud.jsonl '
        f'({len(val):,}), dpo_cloud.jsonl ({len(dpo):,}) to {out_dir}')
    if failed:
        # Files are written, but a non-zero exit keeps a pipeline from training on a partial set unnoticed.
        raise SystemExit(f'[warn] sources that failed and are MISSING from the output: {", ".join(failed)}')


if __name__ == '__main__':
    main()
