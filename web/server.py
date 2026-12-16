"""Lightweight FastAPI streaming web UI for MiniGPTPro (SFT Chat + Base Completion)."""

import asyncio
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

WEB_ROOT = Path(__file__).resolve().parent
REPO_ROOT = WEB_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / 'gpu' / 'src'))

from model import MiniGPTPro, pocet_parametru
from tokenizer import FastBPETokenizer

def newest_sft_model() -> Path:
    candidates = sorted((REPO_ROOT / 'SFT/vystup').glob('*/model.pt'))
    if candidates:
        return candidates[-1]
    return REPO_ROOT / 'SFT/vystup/2026-12-11_124515_sft_173m_hq_v3/model.pt'


SFT_MODEL_PATH = Path(os.environ.get('MINIGPT_SFT_MODEL', str(newest_sft_model())))
BASE_MODEL_PATH = Path(
    os.environ.get(
        'MINIGPT_BASE_MODEL',
        str(REPO_ROOT / 'gpu/vystup/2026-12-11_080015_gpu_173m_cz_v5_anneal/model.pt'),
    )
)

# Druhý chat model (nepovinný): SFT jen na syntetických datech
SYNT_MODEL_PATH = os.environ.get('MINIGPT_SYNT_MODEL')
BASE_500M_MODEL_PATH = os.environ.get(
    'MINIGPT_BASE_500M_MODEL',
    str(REPO_ROOT / 'cloud/vystup/final_500m/model.pt'),
)
SFT_500M_MODEL_PATH = os.environ.get(
    'MINIGPT_SFT_500M_MODEL',
    str(REPO_ROOT / 'SFT/vystup/2026-12-16_174401_sft_500m_mix_v1/model.pt'),
)
SYNT_500M_MODEL_PATH = os.environ.get(
    'MINIGPT_SYNT_500M_MODEL',
    str(REPO_ROOT / 'SFT/vystup/2026-12-16_172237_sft_500m_synt_v1/model.pt'),
)

DEVICE_OPT = os.environ.get('MINIGPT_DEVICE', 'auto').strip().lower()
DEVICE = torch.device('cpu' if DEVICE_OPT == 'cpu' else ('cuda' if torch.cuda.is_available() else 'cpu'))


def load_bundle(path: Path):
    if not path.exists():
        return None
    stav = torch.load(path, map_location=DEVICE, weights_only=False)
    model = MiniGPTPro(stav['velikost_slovniku'], **stav['model']).to(DEVICE)
    model.load_state_dict({k: v.float() for k, v in stav['stav'].items()})
    if DEVICE.type == 'cuda':
        model = model.to(torch.bfloat16)
    model.eval()
    tok = FastBPETokenizer.nacti(path.parent / 'tokenizer.json')
    return {
        'model': model,
        'tok': tok,
        'eos_id': tok.eos_id(),
        'params': pocet_parametru(model),
        'name': path.parent.name,
        'kontext': stav['model']['kontext'],
    }


MODELS = {}
GEN_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
LOGS_DIR = WEB_ROOT / 'logs'
APP = FastAPI(title='MiniGPT-CZ Web Demo')


def append_jsonl(filename: str, record: dict):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + '\n'
    with LOG_LOCK:
        with open(LOGS_DIR / filename, 'a', encoding='utf-8') as f:
            f.write(line)


@APP.on_event('startup')
def startup():
    sft500m = load_bundle(Path(SFT_500M_MODEL_PATH)) if SFT_500M_MODEL_PATH else None
    if sft500m:
        MODELS['sft500m'] = sft500m
        print(f'Loaded SFT 500M model: {sft500m["name"]} on {DEVICE}', flush=True)
    synt500m = load_bundle(Path(SYNT_500M_MODEL_PATH)) if SYNT_500M_MODEL_PATH else None
    if synt500m:
        MODELS['synt500m'] = synt500m
        print(f'Loaded synthetic SFT 500M model: {synt500m["name"]} on {DEVICE}', flush=True)
    sft = load_bundle(SFT_MODEL_PATH)
    if sft:
        MODELS['sft'] = sft
        print(f'Loaded SFT model: {sft["name"]} on {DEVICE}', flush=True)
    synt = load_bundle(Path(SYNT_MODEL_PATH)) if SYNT_MODEL_PATH else None
    if synt:
        MODELS['synt'] = synt
        print(f'Loaded synthetic SFT model: {synt["name"]} on {DEVICE}', flush=True)
    base = load_bundle(BASE_MODEL_PATH)
    if base:
        MODELS['base'] = base
        print(f'Loaded Base model: {base["name"]} on {DEVICE}', flush=True)
    base500m = load_bundle(Path(BASE_500M_MODEL_PATH)) if BASE_500M_MODEL_PATH else None
    if base500m:
        MODELS['base500m'] = base500m
        print(f'Loaded Base 500M model: {base500m["name"]} on {DEVICE}', flush=True)
    if not MODELS:
        raise RuntimeError(f'No models found at {SFT_MODEL_PATH} or {BASE_MODEL_PATH}')


class ChatMsg(BaseModel):
    role: str = Field(..., pattern='^(user|assistant)$')
    content: str = Field(..., min_length=1, max_length=1600)


class GenRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1200)
    history: list[ChatMsg] = Field(default_factory=list, max_length=12)
    mode: str = Field('sft500m', pattern='^(sft500m|synt500m|base500m|sft|synt|base)$')
    temperature: float = Field(0.7, ge=0.1, le=2.0)
    top_p: float = Field(0.9, ge=0.1, le=1.0)
    top_k: int = Field(40, ge=0, le=200)
    repetition_penalty: float = Field(1.15, ge=1.0, le=1.6)
    max_tokens: int = Field(260, ge=16, le=400)


class FeedbackRequest(BaseModel):
    id: str = Field(..., min_length=4, max_length=64)
    rating: str = Field(..., pattern='^(up|down)$')


@torch.no_grad()
def stream_tokens(req: GenRequest):
    bundle = MODELS.get(req.mode) or next(iter(MODELS.values()))
    model: MiniGPTPro = bundle['model']
    tok: FastBPETokenizer = bundle['tok']
    eos_id: int = bundle['eos_id']
    req_id = uuid.uuid4().hex[:12]

    is_base = req.mode in ('base', 'base500m')
    if not is_base:
        parts = []
        for h in req.history[-6:]:
            label = 'Uživatel' if h.role == 'user' else 'Asistent'
            parts.append(f'{label}: {h.content.strip()}')
        parts.append(f'Uživatel: {req.prompt.strip()}\nAsistent: ')
        formatted = '\n'.join(parts)
    else:
        formatted = req.prompt
    prompt_ids = tok.encode(formatted)
    if len(prompt_ids) > model.kontext - 64:
        prompt_ids = prompt_ids[-(model.kontext - 64):]
    if not prompt_ids:
        prompt_ids = [0]

    t0 = time.time()
    generated: list[int] = []
    emitted_len = 0
    final_text = ''

    with GEN_LOCK:
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
        for _ in range(req.max_tokens):
            logity, _ = model(idx[:, -model.kontext:])
            l = logity[0, -1].float()

            if req.repetition_penalty > 1.0:
                nedavne = torch.unique(idx[0, -128:])
                vals = l[nedavne]
                l[nedavne] = torch.where(
                    vals < 0,
                    vals * req.repetition_penalty,
                    vals / req.repetition_penalty,
                )

            l = l / max(req.temperature, 1e-3)

            if req.top_k and 0 < req.top_k < l.size(-1):
                k_val = torch.topk(l, req.top_k).values[-1]
                l = torch.where(l < k_val, torch.full_like(l, float('-inf')), l)

            if req.top_p and 0.0 < req.top_p < 1.0:
                sorted_l, sorted_idx = torch.sort(l, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                remove = cum_probs > req.top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                l[sorted_idx[remove]] = float('-inf')

            pst = F.softmax(l, dim=-1)
            dalsi = torch.multinomial(pst, 1)
            tok_id = int(dalsi.item())
            if tok_id == eos_id:
                break

            idx = torch.cat([idx, dalsi.view(1, 1)], dim=1)
            generated.append(tok_id)

            decoded = tok.decode(generated)
            if not is_base and 'Uživatel:' in decoded:
                decoded = decoded.split('Uživatel:')[0]
                delta = decoded[emitted_len:]
                if delta:
                    yield f'data: {json.dumps({"token": delta}, ensure_ascii=False)}\n\n'
                final_text = decoded
                break

            safe = decoded[:-1] if decoded.endswith('\ufffd') else decoded
            final_text = safe
            delta = safe[emitted_len:]
            if delta:
                emitted_len = len(safe)
                yield f'data: {json.dumps({"token": delta}, ensure_ascii=False)}\n\n'

    dt = max(time.time() - t0, 1e-3)
    tok_s = round(len(generated) / dt, 1)
    append_jsonl('chats.jsonl', {
        'id': req_id,
        'ts': datetime.now(timezone.utc).isoformat(),
        'mode': req.mode,
        'model': bundle['name'],
        'temperature': req.temperature,
        'prompt': req.prompt,
        'response': final_text.strip(),
        'tokens': len(generated),
        'tok_s': tok_s,
    })
    stats = {'done': True, 'id': req_id, 'tokens': len(generated), 'tok_s': tok_s}
    yield f'data: {json.dumps(stats)}\n\n'


@APP.get('/')
def index():
    return FileResponse(WEB_ROOT / 'index.html')


@APP.get('/info')
def info_page():
    return FileResponse(WEB_ROOT / 'info.html')


@APP.get('/api/info')
def info():
    return {
        'device': torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU',
        'modes': {k: {'name': v['name'], 'params': v['params'], 'kontext': v['kontext']} for k, v in MODELS.items()},
    }


@APP.post('/api/feedback')
def feedback(req: FeedbackRequest):
    append_jsonl('feedback.jsonl', {
        'id': req.id,
        'ts': datetime.now(timezone.utc).isoformat(),
        'rating': req.rating,
    })
    return {'ok': True}


@APP.post('/api/generate')
async def generate(req: GenRequest):
    if req.mode not in MODELS:
        raise HTTPException(status_code=400, detail=f'Mode {req.mode} not loaded')

    async def async_gen():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def producer():
            try:
                for chunk in stream_tokens(req):
                    loop.call_soon_threadsafe(q.put_nowait, chunk)
            except Exception as e:
                loop.call_soon_threadsafe(q.put_nowait, f'data: {json.dumps({"error": str(e)})}\n\n')
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=producer, daemon=True).start()
        while True:
            item = await q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(async_gen(), media_type='text/event-stream')
