#!/usr/bin/env python3
"""Czech evaluation harness for MiniGPT checkpoints (base and SFT).

One run measures:
  1. val_velryba BPC on the exact 10% tail split used by vanilla and gpu
     (rozdel_velrybu from gpu/src/nastaveni.py), so numbers compare 1:1
     with vanilla (2.320) and v5_anneal (1.467).
  2. A fixed suite of 16 Czech prompts: facts, grammar, rewriting, creative
     writing, and one multi-turn case that is only used in --mode sft.
  3. Pure-Python quality metrics per response: diacritics ratio, repetition
     score, Wikipedia-leak flag, and a crude keyword hit.

torch and tokenizers are imported lazily inside runtime functions, so the
suite and the metrics import and unit-test on plain Python 3.12 (ThinkServer).

Examples:
  python3 eval_czech.py --checkpoint vystup/cloud_500m_cz/model.pt --mode sft --out-json eval_500m_sft.json
  python3 eval_czech.py --checkpoint vystup/cloud_500m_cz/model.pt --mode base --compare eval_v5.json
  python3 eval_czech.py --from-json eval_500m_sft.json --compare eval_v5.json   # compare saved runs, no model
  python3 eval_czech.py --selftest                                              # unit tests, no torch needed
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import time
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
GPU_SRC = REPO_ROOT / 'gpu' / 'src'
DEFAULT_VELRYBA = '../vanilla/data/bila_velryba.txt'
VELRYBA_VAL_SHARE = 0.1
REFERENCE_BPC = {'vanilla': 2.320, 'v5_anneal': 1.467}
LOOP_THRESHOLD = 0.3   # responses at or above this repetition score count as looping
NGRAM_N = 4            # word n-gram size for the repetition score
TOP_K = 50             # sampling constants, same defaults as gpu/src/nastaveni.py [ukazka]
TOP_P = 0.9
SAMPLE_CHARS = 300     # characters of each response shown in the report

# Czech diacritic letters only. Slovak-only letters (ľ, ĺ, ŕ, ä, ô) are deliberately excluded.
CZECH_DIACRITICS = frozenset('áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ')

# Markers of Wikipedia footers and stubs seen in SFT v3 (see SFT/scripts/priprav_sft_v4.py).
WIKI_LEAK_SUBSTRINGS = (
    'Externí odkazy',
    'Narození v roce',
    'Úmrtí v roce',
    'Kategorie:',
    'Čeští politici',
    'Českoslovenští politici',
)
WIKI_LEAK_LINES = frozenset({'Odkazy', 'Reference', 'Muži', 'Související články'})
RE_BIO_STUB = re.compile(r'\(\*\s*\d{1,2}\.\s*[^\W\d_]+\s+\d{4}')
RE_POLITICIAN = re.compile(r'politik|poslanec', re.IGNORECASE)
RE_WORD = re.compile(r'\w+')


def _load_module(name, path):
    """Load a single file as a module without touching sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# gpu/src/nastaveni.py is pure Python (tomllib only), so loading it here is cheap and safe.
_GPU_NASTAVENI = _load_module('gpu_nastaveni', GPU_SRC / 'nastaveni.py')
rozdel_velrybu = _GPU_NASTAVENI.rozdel_velrybu


# ---------------------------------------------------------------------------
# Prompt suite (16 prompts, Czech on purpose)
# ---------------------------------------------------------------------------

PROMPT_SUITE = (
    # Factual Czech knowledge
    {'id': 'f01', 'category': 'fact', 'topic': 'Karel Čapek',
     'prompt': 'Kdo byl Karel Čapek a jaká díla napsal? Odpověz stručně.',
     'expect_any': ['spisovatel', 'r.u.r', 'válka s mloky', 'bílá nemoc']},
    {'id': 'f02', 'category': 'fact', 'topic': 'Vánoce 24.12.',
     'prompt': 'Kdy se v Česku slaví Vánoce? Uveď datum Štědrého dne.',
     'expect_any': ['24. prosin', '24.12', '24. 12.']},
    {'id': 'f03', 'category': 'fact', 'topic': 'Praha, Vltava',
     'prompt': 'Přes které české město protéká řeka Vltava?',
     'expect_any': ['praha', 'praze', 'prah']},
    {'id': 'f04', 'category': 'fact', 'topic': '28. října 1918',
     'prompt': 'Co se stalo 28. října 1918?',
     'expect_any': ['republik', 'samostat', 'vznik', 'vyhlá']},
    {'id': 'f05', 'category': 'fact', 'topic': 'Karlův most',
     'prompt': 'Kdo nechal postavit Karlův most v Praze a kdy to bylo?',
     'expect_any': ['karel', '1357']},
    {'id': 'f06', 'category': 'fact', 'topic': 'Jan Hus',
     'prompt': 'Kdo byl Jan Hus a jak skončil?',
     'expect_any': ['kazatel', 'reformát', 'upál', '1415', 'kostnic']},
    # Grammar, spelling, inflection
    {'id': 'g01', 'category': 'grammar', 'topic': 'declension',
     'prompt': 'Vyskloňuj slovo „město“ v jednotném čísle.',
     'expect_any': ['města', 'městu', 'městem']},
    {'id': 'g02', 'category': 'grammar', 'topic': 'spelling correction',
     'prompt': 'Oprav pravopisné chyby a napiš opravenou větu: '
               'Včera jsme šli do kina a viděli jsme velmi zajimavy film.',
     'expect_any': ['zajímav']},
    {'id': 'g03', 'category': 'grammar', 'topic': 'conjugation',
     'prompt': 'Napiš tvar slovesa „psát“ v minulém čase pro ženský rod, 3. osobu singuláru („ona“).',
     'expect_any': ['psala']},
    {'id': 'g04', 'category': 'grammar', 'topic': 'genitive plural',
     'prompt': 'Jaký je genitiv plurálu slova „kniha“? Odpověz jednou větou.',
     'expect_any': ['knih']},
    # Summarization, rewriting, style adaptation
    {'id': 's01', 'category': 'rewrite', 'topic': 'one-sentence summary',
     'prompt': 'Shrň do jedné věty: Karlův most, který dal postavit Karel IV. v roce 1357, '
               'spojuje Staré Město s Malou Stranou. Dlouho byl jediným pražským mostem přes Vltavu. '
               'Dnes je z větší části pěší zónou a patří k nejnavštěvovanějším místům v Praze.',
     'expect_any': ['most']},
    {'id': 's02', 'category': 'rewrite', 'topic': 'formal to informal',
     'prompt': 'Přepiš tuto větu do neformální češtiny: '
               '„Žádáme vás, abyste fakturu uhradili nejpozději do konce měsíce.“',
     'expect_any': ['zaplat', 'uhraď', 'uhrad', 'faktur']},
    {'id': 's03', 'category': 'rewrite', 'topic': 'style adaptation',
     'prompt': 'Napiš krátké formální oznámení rodičům, že se školní výlet přesouvá na příští týden.',
     'expect_any': ['výlet']},
    # Creative narrative and dialogue
    {'id': 'c01', 'category': 'creative', 'topic': 'short narrative',
     'prompt': 'Napiš krátký příběh (nejvýše pět vět) o pejskovi, který hledá cestu domů.',
     'expect_any': ['pejsk', 'pes', 'psa', 'psík']},
    {'id': 'c02', 'category': 'creative', 'topic': 'dialogue',
     'prompt': 'Napiš krátký dialog mezi dvěma kamarády, kteří se domlouvají na výlet do hor. '
               'Každou repliku uveď jménem mluvčího a dvojtečkou.',
     'expect_any': [':']},
    {'id': 'c03', 'category': 'creative', 'topic': 'multi-turn (sft only)',
     'history': (
         {'role': 'user', 'content': 'Ahoj, můžeš mi pomoct s nápadem na blog?'},
         {'role': 'assistant', 'content': 'Ano, rád pomohu. O čem bude blog?'},
         {'role': 'user', 'content': 'O vaření levných jídel pro studenty.'},
     ),
     'prompt': 'Navrhni tři názvy pro tento blog.',
     'expect_any': ['vař', 'jídl', 'studen', 'kuchy']},
)


# ---------------------------------------------------------------------------
# Pure metrics (no torch)
# ---------------------------------------------------------------------------

def diacritics_ratio(text: str) -> float:
    """Share of alphabetic characters that are Czech diacritic letters (0.0 if no letters)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c in CZECH_DIACRITICS) / len(letters)


def repetition_score(text: str, n: int = NGRAM_N) -> float:
    """Fraction of word n-grams that repeat an earlier n-gram.

    0.0 means every n-gram is new. The score rises toward 1.0 as a loop gets
    longer; an endless loop of one phrase approaches 1.0 but never reaches it
    on a finite text. A phrase that occurs exactly twice in a row scores low.
    """
    if n < 1:
        raise ValueError('n must be >= 1')
    words = [w.lower() for w in RE_WORD.findall(text)]
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    repeated = len(grams) - len(set(grams))
    return repeated / len(grams)


def has_wiki_leak(text: str) -> bool:
    """True if the text carries Wikipedia footer, category or politician-stub markup."""
    if any(marker in text for marker in WIKI_LEAK_SUBSTRINGS):
        return True
    if any(line.strip() in WIKI_LEAK_LINES for line in text.splitlines()):
        return True
    # Stub pattern "(* 12. března 1950 ...)" together with a politician term.
    if RE_BIO_STUB.search(text) and RE_POLITICIAN.search(text):
        return True
    return False


def keyword_hit(text: str, keywords) -> bool:
    """Crude check: does the response contain any expected keyword (case-insensitive)?"""
    lowered = text.lower()
    return any(k.lower() in lowered for k in keywords)


# ---------------------------------------------------------------------------
# BPC math and prompt formatting (no torch)
# ---------------------------------------------------------------------------

def bpc_from_mean_loss(mean_loss_nats: float, n_tokens: int, n_chars: int) -> float:
    """Convert mean cross-entropy (nats per token) to bits per character.

    Same formula as gpu/src/trenuj.py and cloud/src/train_ddp.py:
    bpc = loss / ln(2) * (tokens / chars).
    """
    if n_chars <= 0:
        raise ValueError('n_chars must be positive')
    return mean_loss_nats / math.log(2.0) * (n_tokens / n_chars)


def window_starts(n_tokens: int, ctx: int) -> list[int]:
    """Non-overlapping window starts used for the sequential val_velryba pass."""
    n_windows = (n_tokens - 1) // ctx
    return [j * ctx for j in range(n_windows)]


def build_prompt_ids(tok, case: dict, mode: str, eos_id: int) -> list[int]:
    """Token ids for one suite case, formatted exactly like SFT training.

    sft: 'Uživatel: ...\\nAsistent: ' per user turn, assistant turns followed by EOS,
         the same layout as SFT/src/sft.py encode_dataset().
    base: raw prompt text, history ignored.
    """
    if mode == 'base':
        return tok.encode(case['prompt'])
    ids: list[int] = []
    for i, turn in enumerate(case.get('history', ())):
        content = turn['content'].strip()
        if turn['role'] == 'user':
            prefix = '\n' if i > 0 else ''
            ids.extend(tok.encode(f'{prefix}Uživatel: {content}\nAsistent: '))
        else:
            ids.extend(tok.encode(content) + [eos_id])
    prefix = '\n' if ids else ''
    ids.extend(tok.encode(f'{prefix}Uživatel: {case["prompt"].strip()}\nAsistent: '))
    return ids


def score_response(case: dict, text: str, history_used: bool) -> dict:
    """Attach all automated metrics to one generated response."""
    return {
        'id': case['id'],
        'category': case['category'],
        'topic': case['topic'],
        'prompt': case['prompt'],
        'history_used': history_used,
        'response': text,
        'chars': len(text),
        'diacritics_ratio': round(diacritics_ratio(text), 4),
        'repetition_score': round(repetition_score(text, NGRAM_N), 4),
        'wiki_leak': has_wiki_leak(text),
        'keyword_hit': keyword_hit(text, case['expect_any']),
    }


def summarize(results: list[dict], velryba: dict) -> dict:
    """Aggregate per-prompt metrics and the velryba benchmark into one summary dict."""
    n = len(results)

    def rate(flag_fn) -> float:
        return sum(1 for r in results if flag_fn(r)) / n if n else 0.0

    reps = [r['repetition_score'] for r in results]
    dias = [r['diacritics_ratio'] for r in results]
    return {
        'val_velryba_bpc': velryba['bpc'],
        'val_velryba_tokens': velryba['tokens'],
        'val_velryba_chars': velryba['chars'],
        'n_prompts': n,
        'repetition_mean': round(sum(reps) / n, 4) if n else 0.0,
        'looping_rate': round(rate(lambda r: r['repetition_score'] >= LOOP_THRESHOLD), 4),
        'wiki_leak_rate': round(rate(lambda r: r['wiki_leak']), 4),
        'keyword_hit_rate': round(rate(lambda r: r['keyword_hit']), 4),
        'diacritics_mean': round(sum(dias) / n, 4) if n else 0.0,
    }


COMPARE_ROWS = (
    ('val_velryba BPC', 'val_velryba_bpc'),
    ('repetition mean', 'repetition_mean'),
    ('looping rate (>=0.3)', 'looping_rate'),
    ('wiki-leak rate', 'wiki_leak_rate'),
    ('keyword hit rate', 'keyword_hit_rate'),
    ('diacritics mean', 'diacritics_mean'),
)


def compare_summaries(current: dict, other: dict) -> list[tuple]:
    """Rows of (label, other value, current value, current minus other)."""
    rows = []
    for label, key in COMPARE_ROWS:
        a = other.get(key)
        b = current.get(key)
        numeric = isinstance(a, (int, float)) and isinstance(b, (int, float))
        rows.append((label, a, b, (b - a) if numeric else None))
    return rows


# ---------------------------------------------------------------------------
# Runtime (torch and tokenizers imported lazily here)
# ---------------------------------------------------------------------------

def resolve_device(choice: str):
    import torch

    if choice == 'cpu':
        return torch.device('cpu')
    if choice == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('--device cuda requested but CUDA is not available')
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def resolve_velryba(path: str) -> Path:
    """Find the benchmark text relative to cwd, then to this script, then the repo default."""
    candidates = [Path(path), SCRIPT_DIR / path]
    if path == DEFAULT_VELRYBA:
        candidates.append(REPO_ROOT / 'vanilla' / 'data' / 'bila_velryba.txt')
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'val_velryba source not found; tried: {", ".join(map(str, candidates))}')


def load_model(checkpoint: str, device):
    """Load MiniGPTPro weights and the tokenizer that sits next to model.pt."""
    import torch

    model_mod = _load_module('gpu_model', GPU_SRC / 'model.py')
    tok_mod = _load_module('gpu_tokenizer', GPU_SRC / 'tokenizer.py')

    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = model_mod.MiniGPTPro(state['velikost_slovniku'], **state['model'])
    model.load_state_dict({k: v.float() for k, v in state['stav'].items()})
    model = model.to(device).eval()  # float32 on purpose: evaluation should not add bf16 noise

    tok_path = Path(checkpoint).parent / 'tokenizer.json'
    if not tok_path.is_file():
        raise FileNotFoundError(f'tokenizer.json not found next to the checkpoint: {tok_path}')
    tok = tok_mod.FastBPETokenizer.nacti(tok_path)
    return model, tok, state


def score_velryba(model, tok, val_text: str, ctx: int, device, batch_size: int = 8) -> dict:
    """Sequential non-overlapping pass over val_velryba, same scheme as the training scripts."""
    import torch

    ids = tok.encode(val_text)
    starts = window_starts(len(ids), ctx)
    if not starts:
        raise ValueError('val_velryba is shorter than one context window')

    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            chunk = starts[i:i + batch_size]
            x = torch.tensor([ids[s:s + ctx] for s in chunk], dtype=torch.long, device=device)
            y = torch.tensor([ids[s + 1:s + 1 + ctx] for s in chunk], dtype=torch.long, device=device)
            _, loss = model(x, y)
            count = y.numel()
            total_loss += float(loss.item()) * count
            total_count += count

    mean_loss = total_loss / total_count
    return {
        'bpc': bpc_from_mean_loss(mean_loss, len(ids), len(val_text)),
        'mean_loss_nats': mean_loss,
        'tokens': len(ids),
        'chars': len(val_text),
        'windows': len(starts),
    }


def generate_response(model, tok, ids: list[int], mode: str, eos_id: int, *, max_tokens: int,
                      temperature: float, repetition_penalty: float, seed: int, device) -> str:
    """Sample one reply. In sft mode, stop at EOS or when the model starts a new user turn."""
    import torch

    generator = torch.Generator(device=str(device)).manual_seed(seed)
    prompt_len = len(ids)

    def stop(all_ids: list[int]) -> bool:
        if all_ids[-1] == eos_id:
            return True
        return mode == 'sft' and 'Uživatel:' in tok.decode(all_ids[prompt_len:])

    out = model.generuj(
        list(ids), max_tokens,
        teplota=temperature, top_k=TOP_K, top_p=TOP_P,
        penale_opakovani=repetition_penalty, generator=generator, stop=stop,
    )
    continuation = out[prompt_len:]
    if eos_id in continuation:
        continuation = continuation[:continuation.index(eos_id)]
    text = tok.decode(continuation)
    if mode == 'sft':
        text = text.split('Uživatel:')[0]
    return text.strip()


def run_eval(args) -> dict:
    device = resolve_device(args.device)
    print(f'Loading {args.checkpoint} on {device} ...', flush=True)
    model, tok, state = load_model(args.checkpoint, device)
    eos_id = tok.eos_id()
    ctx = int(model.kontext)

    velryba_path = resolve_velryba(args.velryba)
    _, val_text = rozdel_velrybu(velryba_path, VELRYBA_VAL_SHARE)
    print(f'val_velryba: {len(val_text):,} chars from {velryba_path}', flush=True)
    velryba = score_velryba(model, tok, val_text, ctx, device)
    print(f'val_velryba BPC: {velryba["bpc"]:.3f} ({velryba["windows"]} windows of {ctx})', flush=True)

    results = []
    for idx, case in enumerate(PROMPT_SUITE):
        history_used = args.mode == 'sft' and bool(case.get('history'))
        ids = build_prompt_ids(tok, case, args.mode, eos_id)
        text = generate_response(
            model, tok, ids, args.mode, eos_id,
            max_tokens=args.max_tokens, temperature=args.temperature,
            repetition_penalty=args.repetition_penalty, seed=args.seed + idx, device=device,
        )
        results.append(score_response(case, text, history_used))
        print(f'  [{case["id"]}] done ({len(text)} chars)', flush=True)

    ckpt = Path(args.checkpoint)
    return {
        'schema': 1,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'checkpoint': f'{ckpt.parent.name}/{ckpt.name}',
        'label': ckpt.parent.name,
        'mode': args.mode,
        'settings': {
            'device': str(device),
            'max_tokens': args.max_tokens,
            'temperature': args.temperature,
            'repetition_penalty': args.repetition_penalty,
            'top_k': TOP_K,
            'top_p': TOP_P,
            'seed': args.seed,
            'velryba_source': velryba_path.name,
            'velryba_val_share': VELRYBA_VAL_SHARE,
        },
        'checkpoint_meta': {
            'krok': state.get('krok'),
            'val_bpc_stored': state.get('val_bpc'),
            'velryba_bpc_stored': state.get('velryba_bpc'),
            'vocab': state.get('velikost_slovniku'),
        },
        'velryba': velryba,
        'summary': summarize(results, velryba),
        'results': results,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt(value, digits: int = 3) -> str:
    return 'n/a' if value is None else f'{value:.{digits}f}'


def print_report(run: dict) -> None:
    s = run['summary']
    print(f'\n=== Czech eval: {run.get("label", "?")} [{run.get("mode", "?")}] ===')
    print(f'val_velryba BPC   {_fmt(s.get("val_velryba_bpc"))}'
          f'   (reference: vanilla {REFERENCE_BPC["vanilla"]:.3f}, v5_anneal {REFERENCE_BPC["v5_anneal"]:.3f})')
    print(f'repetition mean   {_fmt(s.get("repetition_mean"), 3)}   '
          f'looping (>= {LOOP_THRESHOLD}): {_fmt(s.get("looping_rate"), 2)}')
    print(f'wiki-leak rate    {_fmt(s.get("wiki_leak_rate"), 2)}')
    print(f'keyword hit rate  {_fmt(s.get("keyword_hit_rate"), 2)}   (crude, not a score)')
    print(f'diacritics mean   {_fmt(s.get("diacritics_mean"), 3)}')
    print()
    for r in run.get('results', []):
        flags = []
        if r['wiki_leak']:
            flags.append('WIKI-LEAK')
        if r['repetition_score'] >= LOOP_THRESHOLD:
            flags.append('LOOP')
        print(f'[{r["id"]}] {r["topic"]} | rep {r["repetition_score"]:.2f} | '
              f'dia {r["diacritics_ratio"]:.2f} | kw {"yes" if r["keyword_hit"] else "no"}'
              + (f' | {" ".join(flags)}' if flags else ''))
        print(f'    {r["response"][:SAMPLE_CHARS]!r}')


def print_compare(current: dict, other: dict) -> None:
    cur_label = f'{current.get("label", "current")} [{current.get("mode", "?")}]'
    oth_label = f'{other.get("label", "other")} [{other.get("mode", "?")}]'
    print(f'\n=== Compare: current {cur_label}  vs  other {oth_label} ===')
    print('delta = current - other (for BPC, rates and repetition, lower is better)')
    print(f'{"metric":<22}{"other":>10}{"current":>10}{"delta":>10}')
    for label, a, b, delta in compare_summaries(current['summary'], other.get('summary', {})):
        print(f'{label:<22}{_fmt(a):>10}{_fmt(b):>10}{_fmt(delta):>10}')

    other_by_id = {r['id']: r for r in other.get('results', [])}
    print('\nSample responses (other | current):')
    for r in current.get('results', []):
        o = other_by_id.get(r['id'])
        print(f'\n[{r["id"]}] {r["topic"]}')
        print(f'  other:   {(o["response"][:SAMPLE_CHARS] if o else "(missing)")!r}')
        print(f'  current: {r["response"][:SAMPLE_CHARS]!r}')


# ---------------------------------------------------------------------------
# Unit tests (run with --selftest; no torch required)
# ---------------------------------------------------------------------------

class _CharTokenizer:
    """Deterministic stand-in for FastBPETokenizer: one id per character."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 997 for c in text]


class TestMetrics(unittest.TestCase):
    def test_diacritics_empty_and_no_letters(self):
        self.assertEqual(diacritics_ratio(''), 0.0)
        self.assertEqual(diacritics_ratio('123 !?'), 0.0)

    def test_diacritics_plain_ascii(self):
        self.assertEqual(diacritics_ratio('abc'), 0.0)

    def test_diacritics_all_czech(self):
        self.assertEqual(diacritics_ratio('áčž'), 1.0)
        self.assertEqual(diacritics_ratio('ŘŮŽ'), 1.0)

    def test_diacritics_mixed_counts_letters_only(self):
        # "Čaj 123!" -> letters Č, a, j; only Č is Czech diacritic.
        self.assertAlmostEqual(diacritics_ratio('Čaj 123!'), 1 / 3)

    def test_diacritics_excludes_slovak_only_letters(self):
        self.assertEqual(diacritics_ratio('ľäô'), 0.0)

    def test_repetition_no_loop(self):
        self.assertEqual(repetition_score('a b c d e f g h'), 0.0)

    def test_repetition_short_text_is_zero(self):
        self.assertEqual(repetition_score('a b c'), 0.0)
        self.assertEqual(repetition_score(''), 0.0)

    def test_repetition_phrase_repeated_once(self):
        # 5 four-grams, 4 distinct -> one repeat out of five.
        self.assertAlmostEqual(repetition_score('a b c d a b c d'), 0.2)

    def test_repetition_long_loop_approaches_one(self):
        score = repetition_score('ahoj světe ' * 50)
        self.assertGreater(score, 0.95)
        self.assertLess(score, 1.0)

    def test_repetition_is_case_insensitive(self):
        self.assertAlmostEqual(repetition_score('A b c d a B C D'), 0.2)

    def test_repetition_rejects_bad_n(self):
        with self.assertRaises(ValueError):
            repetition_score('a b c', n=0)

    def test_wiki_leak_positive_cases(self):
        positives = [
            'Karel je spisovatel.\n\nOdkazy\n\nReference',
            'Text o městě.\nExterní odkazy',
            'Narození v roce 1890 v Praze.',
            'Úmrtí v roce 1938.',
            'Kategorie: Čeští spisovatelé',
            'Muži\nŽeny',
            'Jan Novák (* 12. března 1950) je český politik.',
        ]
        for text in positives:
            with self.subTest(text=text):
                self.assertTrue(has_wiki_leak(text))

    def test_wiki_leak_negative_cases(self):
        negatives = [
            '',
            'Karel Čapek byl český spisovatel.',
            'Muži v zelených uniformách pochodovali.',
            'Odkazy na zdroje jsou v tabulce.',
            'Karel Čapek (9. ledna 1890 – 25. prosince 1938) byl spisovatel.',
        ]
        for text in negatives:
            with self.subTest(text=text):
                self.assertFalse(has_wiki_leak(text))

    def test_keyword_hit_case_insensitive(self):
        self.assertTrue(keyword_hit('Vznikla Republika.', ['republik']))
        self.assertFalse(keyword_hit('Nic.', ['republik']))


class TestPromptSuite(unittest.TestCase):
    def test_exactly_sixteen_prompts(self):
        self.assertEqual(len(PROMPT_SUITE), 16)

    def test_ids_unique_and_fields_present(self):
        ids = [c['id'] for c in PROMPT_SUITE]
        self.assertEqual(len(ids), len(set(ids)))
        for case in PROMPT_SUITE:
            with self.subTest(case=case['id']):
                self.assertTrue(case['prompt'].strip())
                self.assertTrue(case['expect_any'])
                self.assertIn(case['category'], {'fact', 'grammar', 'rewrite', 'creative'})

    def test_category_split(self):
        counts = {}
        for case in PROMPT_SUITE:
            counts[case['category']] = counts.get(case['category'], 0) + 1
        self.assertEqual(counts, {'fact': 6, 'grammar': 4, 'rewrite': 3, 'creative': 3})

    def test_required_factual_topics_present(self):
        prompts = ' '.join(c['prompt'] for c in PROMPT_SUITE)
        # Each topic may appear in any inflected form ("Praha" / "Praze").
        topics = {
            'Karel Čapek': ('Čapek',),
            'Vánoce 24.12.': ('Vánoc', 'Štědrý'),
            'Praha/Vltava': ('Praz', 'Praha', 'Vltav'),
            '28. října 1918': ('28. října 1918',),
            'Karlův most': ('Karlův most',),
            'Jan Hus': ('Jan Hus',),
        }
        for topic, forms in topics.items():
            with self.subTest(topic=topic):
                self.assertTrue(any(f in prompts for f in forms))

    def test_exactly_one_multi_turn_case(self):
        multi = [c for c in PROMPT_SUITE if c.get('history')]
        self.assertEqual(len(multi), 1)
        roles = [t['role'] for t in multi[0]['history']]
        self.assertIn('user', roles)
        self.assertIn('assistant', roles)


class TestFormatting(unittest.TestCase):
    def test_sft_single_turn_layout(self):
        case = {'prompt': ' Ahoj ', 'history': ()}
        ids = build_prompt_ids(_CharTokenizer(), case, 'sft', eos_id=1)
        expected = _CharTokenizer().encode('Uživatel: Ahoj\nAsistent: ')
        self.assertEqual(ids, expected)

    def test_sft_multi_turn_inserts_eos_after_assistant(self):
        tok = _CharTokenizer()
        case = {
            'prompt': 'Dál?',
            'history': (
                {'role': 'user', 'content': 'A'},
                {'role': 'assistant', 'content': 'B'},
            ),
        }
        ids = build_prompt_ids(tok, case, 'sft', eos_id=999)
        expected = (
            tok.encode('Uživatel: A\nAsistent: ')
            + tok.encode('B') + [999]
            + tok.encode('\nUživatel: Dál?\nAsistent: ')
        )
        self.assertEqual(ids, expected)

    def test_base_mode_is_raw_prompt_without_history(self):
        tok = _CharTokenizer()
        case = {'prompt': 'Text', 'history': ({'role': 'user', 'content': 'X'},)}
        self.assertEqual(build_prompt_ids(tok, case, 'base', eos_id=1), tok.encode('Text'))


class TestMathAndSummaries(unittest.TestCase):
    def test_bpc_from_mean_loss(self):
        # loss = ln 2 nats per token, one token per char -> exactly 1 bit per char.
        self.assertAlmostEqual(bpc_from_mean_loss(math.log(2.0), 100, 100), 1.0)
        self.assertAlmostEqual(bpc_from_mean_loss(math.log(2.0), 50, 100), 0.5)

    def test_bpc_rejects_zero_chars(self):
        with self.assertRaises(ValueError):
            bpc_from_mean_loss(1.0, 10, 0)

    def test_window_starts_non_overlapping_with_shifted_target(self):
        # 9 tokens, ctx 4: inputs need 4 and targets need 5 -> windows at 0 and 4.
        self.assertEqual(window_starts(9, 4), [0, 4])
        self.assertEqual(window_starts(4, 4), [])

    def test_summarize_and_compare(self):
        results = [
            {'repetition_score': 0.0, 'diacritics_ratio': 0.2, 'wiki_leak': False, 'keyword_hit': True},
            {'repetition_score': 0.5, 'diacritics_ratio': 0.1, 'wiki_leak': True, 'keyword_hit': False},
        ]
        s = summarize(results, {'bpc': 1.5, 'tokens': 10, 'chars': 20})
        self.assertEqual(s['n_prompts'], 2)
        self.assertAlmostEqual(s['repetition_mean'], 0.25)
        self.assertAlmostEqual(s['looping_rate'], 0.5)
        self.assertAlmostEqual(s['wiki_leak_rate'], 0.5)
        self.assertAlmostEqual(s['keyword_hit_rate'], 0.5)
        self.assertAlmostEqual(s['diacritics_mean'], 0.15)

        other = {'val_velryba_bpc': 2.0, 'repetition_mean': 0.5}
        rows = {label: (a, b, d) for label, a, b, d in compare_summaries(s, other)}
        bpc_a, bpc_b, bpc_d = rows['val_velryba BPC']
        self.assertEqual((bpc_a, bpc_b), (2.0, 1.5))
        self.assertAlmostEqual(bpc_d, -0.5)
        # Metrics missing from the other run yield None delta instead of crashing.
        self.assertIsNone(rows['wiki-leak rate'][2])


class TestVelrybaSplit(unittest.TestCase):
    @unittest.skipUnless(
        (REPO_ROOT / 'vanilla' / 'data' / 'bila_velryba.txt').is_file(),
        'bila_velryba.txt not present',
    )
    def test_split_is_exact_and_about_ten_percent(self):
        path = REPO_ROOT / 'vanilla' / 'data' / 'bila_velryba.txt'
        train, val = rozdel_velrybu(path, VELRYBA_VAL_SHARE)
        full = path.read_text(encoding='utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')
        self.assertEqual(train + val, full)
        self.assertAlmostEqual(len(val) / len(full), VELRYBA_VAL_SHARE, delta=0.01)


def run_selftest() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Czech evaluation for MiniGPT checkpoints.')
    ap.add_argument('--checkpoint', type=str, help='Path to model.pt (tokenizer.json must sit next to it).')
    ap.add_argument('--from-json', type=str, help='Re-report a saved run without loading a model.')
    ap.add_argument('--mode', choices=['base', 'sft'], default='sft',
                    help='base: raw prompt text. sft: "Uživatel:/Asistent:" template (default).')
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    ap.add_argument('--max-tokens', type=int, default=200)
    ap.add_argument('--temperature', type=float, default=0.3)
    ap.add_argument('--repetition-penalty', type=float, default=1.0,
                    help='1.0 disables the penalty so loops are measured as the model produces them.')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--velryba', type=str, default=DEFAULT_VELRYBA)
    ap.add_argument('--out-json', type=str, help='Write the full run (summary, results) to this file.')
    ap.add_argument('--compare', type=str, help='Earlier run JSON to compare against.')
    ap.add_argument('--selftest', action='store_true', help='Run unit tests and exit.')
    return ap.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    args = parse_args(argv)

    if args.selftest:
        return run_selftest()

    if args.from_json:
        run = json.loads(Path(args.from_json).read_text(encoding='utf-8'))
    elif args.checkpoint:
        run = run_eval(args)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'Wrote {args.out_json}')
    else:
        print('Give --checkpoint, --from-json, or --selftest.', file=sys.stderr)
        return 2

    print_report(run)
    if args.compare:
        other = json.loads(Path(args.compare).read_text(encoding='utf-8'))
        print_compare(run, other)
    return 0


if __name__ == '__main__':
    sys.exit(main())
