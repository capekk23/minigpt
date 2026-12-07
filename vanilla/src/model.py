"""Model: malý GPT (dekodérový Transformer), stejný princip jako velké jazykové modely.

Vstup: posloupnost tokenů. Výstup: pro každou pozici pravděpodobnosti, jaký token přijde dál.

  token -> embedding (vektor délky "sirka") + pozice
        -> "vrstvy" × Blok:  attention (tokeny se dívají na předchozí tokeny)
                              + dopředná síť (zpracování každého tokenu zvlášť)
        -> výstupní vrstva: skóre pro každý token slovníku
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Blok(nn.Module):
    def __init__(self, sirka, hlavy, dropout):
        super().__init__()
        self.hlavy = hlavy
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(sirka)
        self.qkv = nn.Linear(sirka, 3 * sirka)       # query, key, value naráz
        self.proj = nn.Linear(sirka, sirka)
        self.norm2 = nn.LayerNorm(sirka)
        self.mlp = nn.Sequential(nn.Linear(sirka, 4 * sirka), nn.GELU(), nn.Linear(4 * sirka, sirka))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(C, dim=2)
        # rozdělení na hlavy: (B, hlavy, T, C/hlavy)
        q, k, v = (t.view(B, T, self.hlavy, C // self.hlavy).transpose(1, 2) for t in (q, k, v))
        # is_causal=True: token vidí jen sebe a tokeny před sebou, ne budoucnost
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(y))                 # reziduální spoj
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class MiniGPT(nn.Module):
    def __init__(self, velikost_slovniku, vrstvy, hlavy, sirka, kontext, dropout):
        super().__init__()
        self.kontext = kontext
        self.tokeny = nn.Embedding(velikost_slovniku, sirka)
        self.pozice = nn.Embedding(kontext, sirka)
        self.drop = nn.Dropout(dropout)
        self.bloky = nn.ModuleList([Blok(sirka, hlavy, dropout) for _ in range(vrstvy)])
        self.norm = nn.LayerNorm(sirka)
        self.hlava = nn.Linear(sirka, velikost_slovniku, bias=False)
        self.hlava.weight = self.tokeny.weight          # sdílené váhy (weight tying, jako GPT-2)
        self.apply(self._init)
        for n, p in self.named_parameters():            # menší start reziduálních projekcí (GPT-2)
            if n.endswith('proj.weight') or n.endswith('mlp.2.weight'):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * vrstvy))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, cile=None):
        T = idx.shape[1]
        x = self.drop(self.tokeny(idx) + self.pozice(torch.arange(T, device=idx.device)))
        for blok in self.bloky:
            x = blok(x)
        logity = self.hlava(self.norm(x))
        if cile is None:
            return logity, None
        return logity, F.cross_entropy(logity.reshape(-1, logity.size(-1)), cile.reshape(-1))

    @torch.no_grad()
    def generuj(self, ids, max_tokenu, teplota=0.8, generator=None, stop=None):
        """Přidává tokeny jeden po druhém. stop(ids) -> True ukončí generování dřív."""
        byl_trenink = self.training
        self.eval()
        zarizeni = self.tokeny.weight.device
        idx = torch.tensor([ids or [0]], dtype=torch.long, device=zarizeni)
        for _ in range(max_tokenu):
            logity, _ = self(idx[:, -self.kontext:])
            pst = F.softmax(logity[0, -1] / max(teplota, 1e-3), dim=-1)
            dalsi = torch.multinomial(pst, 1, generator=generator)
            idx = torch.cat([idx, dalsi.view(1, 1)], dim=1)
            if stop and stop(idx[0].tolist()):
                break
        self.train(byl_trenink)
        return idx[0].tolist()


def pocet_parametru(model):
    return sum(p.numel() for p in model.parameters())
