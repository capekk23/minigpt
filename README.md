# MiniGPT – trénink vlastního jazykového modelu

Projekt rozdělený do dvou větví:

1. **`vanilla/`** – systematické ladění výchozího modelu podle původního zadání (úpravy `nastaveni.toml` po jednom parametru na korpusu *Bílá velryba*).
2. **`gpu/`** – vlastní vylepšený jazykový model trénovaný na GPU (AMD Radeon RX 9070 XT, ROCm) s moderní architekturou (RoPE, RMSNorm, SwiGLU, `bf16`, top-p/top-k sampling) a větším českým korpusem (české knihy z MLP + česká Wikipedie), se společným validačním benchmarkem na *Bílé velrybě* pro přímé srovnání BPC.

## Výchozí stav (Baseline)

| Track | Pokus | Model | Parametry | Čas | Val BPC (*Bílá velryba*) | Poznámka |
|---|---|---|---|---|---|---|
| vanilla | `zaklad` | 4×128, k64, BPE 3000 | 1,19 mil. | 2,9 min (CPU) | **2,320** | výchozí `nastaveni.toml` |
