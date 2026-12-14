"""Modern LLaMA-style Transformer (RMSNorm, RoPE, GQA, SwiGLU, Flash/SDPA)."""

import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _sdpa_supports_gqa() -> bool:
    """True if scaled_dot_product_attention accepts enable_gqa (native grouped-query attention)."""
    try:
        if 'enable_gqa' in inspect.signature(F.scaled_dot_product_attention).parameters:
            return True
    except (TypeError, ValueError):
        pass
    # SDPA is a C builtin and may expose no usable signature, so probe it with tiny tensors.
    try:
        q = torch.zeros(1, 2, 2, 4)
        kv = torch.zeros(1, 1, 2, 4)
        F.scaled_dot_product_attention(q, kv, kv, is_causal=True, enable_gqa=True)
    except Exception:  # noqa: BLE001
        return False
    return True


SDPA_GQA = _sdpa_supports_gqa()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.shape[2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, sirka: int, hlavy: int, kv_hlavy: int, dropout: float):
        super().__init__()
        self.hlavy = hlavy
        self.kv_hlavy = kv_hlavy
        self.head_dim = sirka // hlavy
        self.rep = hlavy // kv_hlavy
        self.dropout = dropout

        self.wq = nn.Linear(sirka, hlavy * self.head_dim, bias=False)
        self.wk = nn.Linear(sirka, kv_hlavy * self.head_dim, bias=False)
        self.wv = nn.Linear(sirka, kv_hlavy * self.head_dim, bias=False)
        self.wo = nn.Linear(hlavy * self.head_dim, sirka, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.hlavy, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.kv_hlavy, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.kv_hlavy, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        dropout_p = self.dropout if self.training else 0.0
        if self.rep > 1 and SDPA_GQA:
            # Native GQA: no materialized copies of K/V per query head.
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=dropout_p, enable_gqa=True
            )
        else:
            if self.rep > 1:
                k = k.repeat_interleave(self.rep, dim=1)
                v = v.repeat_interleave(self.rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.wo(y))


class SwiGLU(nn.Module):
    def __init__(self, sirka: int, ffn_sirka: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(sirka, ffn_sirka, bias=False)
        self.w_up = nn.Linear(sirka, ffn_sirka, bias=False)
        self.w_down = nn.Linear(ffn_sirka, sirka, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Blok(nn.Module):
    def __init__(self, sirka: int, hlavy: int, kv_hlavy: int, ffn_sirka: int, dropout: float):
        super().__init__()
        self.norm1 = RMSNorm(sirka)
        self.attn = Attention(sirka, hlavy, kv_hlavy, dropout)
        self.norm2 = RMSNorm(sirka)
        self.ffn = SwiGLU(sirka, ffn_sirka, dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class MiniGPTPro(nn.Module):
    def __init__(
        self,
        velikost_slovniku: int,
        vrstvy: int,
        hlavy: int,
        kv_hlavy: int,
        sirka: int,
        ffn_sirka: int,
        kontext: int,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.kontext = kontext
        self.grad_checkpointing = False
        self.tokeny = nn.Embedding(velikost_slovniku, sirka)
        self.drop = nn.Dropout(dropout)
        self.bloky = nn.ModuleList(
            [Blok(sirka, hlavy, kv_hlavy, ffn_sirka, dropout) for _ in range(vrstvy)]
        )
        self.norm = RMSNorm(sirka)
        self.hlava = nn.Linear(sirka, velikost_slovniku, bias=False)
        self.hlava.weight = self.tokeny.weight  # weight tying

        cos, sin = precompute_rope(sirka // hlavy, kontext)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith('wo.weight') or name.endswith('w_down.weight'):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * vrstvy))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(
        self,
        idx: torch.Tensor,
        cile: torch.Tensor | None = None,
        z_loss_weight: float = 0.0,
        return_logits: bool = True,
    ):
        x = self.drop(self.tokeny(idx))
        for blok in self.bloky:
            if self.grad_checkpointing and self.training:
                x = checkpoint(blok, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = blok(x, self.rope_cos, self.rope_sin)
        logity = self.hlava(self.norm(x))
        if cile is None:
            return logity, None
        flat_logits = logity.reshape(-1, logity.size(-1))
        ce_loss = F.cross_entropy(flat_logits, cile.reshape(-1))
        if z_loss_weight > 0.0:
            lse = torch.logsumexp(flat_logits.float(), dim=-1)
            total_loss = ce_loss + z_loss_weight * lse.pow(2).mean()
            if return_logits:
                return logity, total_loss
            return ce_loss.detach(), total_loss
        if return_logits:
            return logity, ce_loss
        return ce_loss.detach(), ce_loss

    @torch.no_grad()
    def generuj(
        self,
        ids: list[int],
        max_tokenu: int,
        teplota: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        penale_opakovani: float = 1.12,
        generator: torch.Generator | None = None,
        stop=None,
    ) -> list[int]:
        byl_trenink = self.training
        self.eval()
        zarizeni = self.tokeny.weight.device
        idx = torch.tensor([ids or [0]], dtype=torch.long, device=zarizeni)

        for _ in range(max_tokenu):
            logity, _ = self(idx[:, -self.kontext:])
            l = logity[0, -1].float()

            # Repetition penalty over recent 128 tokens
            if penale_opakovani > 1.0:
                nedavne = torch.unique(idx[0, -128:])
                vals = l[nedavne]
                l[nedavne] = torch.where(vals < 0, vals * penale_opakovani, vals / penale_opakovani)

            l = l / max(teplota, 1e-3)

            if top_k and 0 < top_k < l.size(-1):
                k_val = torch.topk(l, top_k).values[-1]
                l = torch.where(l < k_val, torch.full_like(l, float('-inf')), l)

            if top_p and 0.0 < top_p < 1.0:
                sorted_l, sorted_idx = torch.sort(l, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                l[sorted_idx[remove]] = float('-inf')

            pst = F.softmax(l, dim=-1)
            dalsi = torch.multinomial(pst, 1, generator=generator)
            idx = torch.cat([idx, dalsi.view(1, 1)], dim=1)
            if stop and stop(idx[0].tolist()):
                break

        self.train(byl_trenink)
        return idx[0].tolist()


def pocet_parametru(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
