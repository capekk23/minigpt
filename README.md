# MiniGPT – trénink vlastního českého jazykového modelu

Projekt rozdělený do čtyř navazujících částí s verzovaným postupem experimentů, skripty, konfiguracemi, logy a webovým rozhraním:

1. **`vanilla/`** – systematické ladění původního 1,19M MiniGPT (úpravy `nastaveni.toml` po jednom parametru na *Bílé velrybě* podle zadání + Linux/GPU spouštěče).
2. **`gpu/`** – vlastní moderní Transformer (`MiniGPTPro`: RoPE, RMSNorm, GQA, SwiGLU, FlashAttention, `torch.compile`, `fused` AdamW, `bf16`, plný `--resume`) natrénovaný na **AMD Radeon RX 9070 XT (ROCm 7.17)** od 38M až po **172,5M parametrů / 4,30 mld. českých tokenů** (FineWeb-2 `ces_Latn` + česká Wikipedie + MLP e-knihy + FinePDFs-edu + Wikizdroje + další HQ zdroje).
3. **`SFT/`** – české instrukční doladění (Supervised Fine-Tuning s assistant-only loss maskingem) + připravená čistá multi-turn `SFT v4` a `DPO` pipeline.
4. **`web/`** – FastAPI SSE streaming chat UI se světlým/tmavým režimem, anonymním logováním dotazů a zpětnou vazbou (`Dobrá` / `Špatná`). Živé demo běží na **[gpt.kacapek.dev](https://gpt.kacapek.dev)**.

Pro férové srovnání napříč všemi základními modely se modely hodnotí metrikou **BPC (bity na znak, nižší je lepší)** na přesně stejném validačním úseku (posledních 10 % *Bílé velryby*, `val_velryba BPC`, vyloučené ze všech trénovacích korpusů).

---

## Souhrn výsledků

### Track 1: `vanilla/` (*Bílá velryba*, původní architektura)

| Pokus | Tokenizer | Model | Parametry | Dropout | Epochy | Val BPC (*Bílá velryba*) | Poznámka |
|---|---|---|---|---|---|---|---|
| `zaklad` | BPE 3000 | 4×128, k64 | 1,19 mil. | 0,10 | 10 | **2,320** | výchozí baseline (CPU 2,9 min) |
| `01_slovnik_1000` | BPE 1000 | 4×128, k64 | 930 tis. | 0,10 | 10 | 2,369 | menší slovník zhoršil BPC |
| `02_kontext_128` | BPE 3000 | 4×128, k128 | 1,19 mil. | 0,10 | 10 | 2,670 | delší kontext snížil počet kroků/epochu na polovinu |
| `03_dropout_02_20ep` | BPE 3000 | 4×128, k64 | 1,19 mil. | 0,20 | 20 | 2,252 | vyšší dropout + víc epoch výrazně pomohlo |
| `04_kombinace_final` | BPE 1000 | 6×192, k128 | 2,89 mil. | 0,25 | 25 | 2,278 | menší slovník brzdil větší model |
| **`05_drop025_40ep`** | **BPE 3000** | **4×128, k64** | **1,19 mil.** | **0,25** | **40** | **2,224** | **nejlepší vanilla** (-0,096 BPC proti základu) |
| `06_vanilla_best` | BPE 3000 | 6×192, k128 | 3,27 mil. | 0,30 | 60 | 2,241 | větší model se na 1 knize přeučil (ep. 53) |
| `07_vanilla_optimal` | BPE 3000 | 4×128, k64 | 1,19 mil. | 0,30 | 60 | 2,229 | dropout 0,30 už byl lehce moc |

**Závěr z vanilly:** Na jediném 1,2 MB textu naráží větší model rychle na přeučení. Nejlépe fungovalo nechat kompaktní 1,19M model s BPE 3000, zvednout regularizaci (`dropout = 0.25`) a trénovat 40 epoch.

---

### Track 2: `gpu/` (`MiniGPTPro` – RX 9070 XT, ROCm, `bf16`)

| Pokus | Architektura | Korpus | Trénováno | Čas (RX 9070 XT) | Val corpus BPC | Val *Bílá velryba* BPC | Poznámka |
|---|---|---|---|---|---|---|---|
| `gpu_38m_cz` (`v1`) | 10L×512d, 8H/4KV, k512, BPE 16k (**37,9M**) | Česká Wikipedie (250 MB) | 2 499 kroků (81,9M tok) | 25,1 min | 1,460 | 2,038 | -0,282 BPC oproti vanilla základu |
| `gpu_38m_fineweb_v2` (`v2`) | 10L×512d, 8H/4KV, k512, BPE 16k (**37,9M**) | FineWeb-2 (1,2 GB) + čistá Wiki (354M tok) | 1 196 kroků (39,2M tok) | 12,1 min | 1,735 | 2,135 | pestrá moderní čeština; `model.pt` (88 MB) v repu |
| `gpu_72m_fineweb_v3` (`v3`) | 12L×640d, 10H/5KV, k512, BPE 24k (**71,8M**) | FineWeb-2 (10 GB) + čistá Wiki | 15 000 kroků (553,0M tok) | 3 h 59 min | 1,331 | 1,800 | první plynulý český text v delších odstavcích |
| `gpu_72m_literatura_v4` (`v4`) | 12L×640d, 10H/5KV, k512, BPE 24k (**71,8M**) | Continual pretraining z `v3` na české literatuře + Wikizdrojích | 5 087 kroků (+187,5M tok) | 31,7 min | 1,457 | 1,670 | 2,75× zrychlení (nativní ROCm FlashAttention + `torch.compile`, ~103k tok/s) |
| `gpu_173m_cz_v5` (`v5`) | 16L×896d, 14H/7KV, k1024, BPE 32k (**172,5M**) | Mega český korpus (FineWeb-2 + zprávy + literatura, 2,79 mld. unik. tok) | 47 500 kroků (3,50 mld. tok) | 20 h 33 min | 1,144 | 1,565 | trénink ve 5 blocích s `--resume`, ~48–50k tok/s |
| **`gpu_173m_cz_v5_anneal`** | **16L×896d, 14H/7KV, k1024, BPE 32k (172,5M)** | **HQ annealing z `v5`: Wikipedie + MLP e-knihy + FinePDFs-edu + Czech-PD + titulky + 10 % replay** | **10 850 kroků (+800M tok; celkem 4,30 mld. tok)** | **4 h 44 min** | **1,148** | **1,467** | **nejlepší base model (-0,853 BPC proti vanilla základu)** |

Podrobný popis kurátorovaného HQ korpusu (zdroje, filtry, deduplikace, benchmark leak-check) je v [`gpu/data/PREHLED_HQ.md`](gpu/data/PREHLED_HQ.md).

---

### Track 3: `SFT/` (Supervised Fine-Tuning – chat modely)

| Pokus | Base model | Dataset | Epochy | Čas (RX 9070 XT) | Val loss | Poznámka |
|---|---|---|---|---|---|---|
| `sft_72m_cz_v1` | `gpu_72m_fineweb_v3` | 67 682 Q&A (`alpaca-cleaned-cs`, `ask_library`, `ujc`) | 3 | 35,4 min | 2,682 | první funkční český chat model |
| **`sft_173m_hq_v3`** | **`gpu_173m_cz_v5_anneal`** | **156 523 HQ Q&A** (`bactrian`, `dfm12`, `ujc`, `ask_library`, `oasst_cz`, `gsm8k_cs`, `squad_cs`, `muri`, `cognia`) | **2** | **1 h 39 min** | **2,068** | **aktuálně nasazený model na `gpt.kacapek.dev`** (~75 tok/s) |
| `sft_173m_v4` + `DPO` *(připraveno)* | `gpu_173m_cz_v5_anneal` | 193 676 čistých single+multi-turn konverzací (bez Wiki-stub šumu z `muri`) + 2 800 DPO párů | 2 + 1 | ~2,5 h | – | skripty hotové (`priprav_sft_v4.py`, `sft.py`, `dpo.py`), čeká na trénink |

**Celková cena finálního nasazeného modelu (`v5` + `v5_anneal` + `sft_v3`):**
26 hodin 55 minut na jedné RX 9070 XT (~12,1 kWh elektřiny ≈ **~80 Kč**).

---

### Track 4: `web/` (Živé demo)

- Běží na **`https://gpt.kacapek.dev`** přes FastAPI (`web/server.py`) + SSE streaming + Cloudflare Tunnel na `cachyPC`.
- Podporuje přepínání mezi chat modelem (`sft_173m_hq_v3`) a base modelem (`gpu_173m_cz_v5_anneal`), světlý/tmavý režim, info modal, anonymní logování dotazů (`web/logs/chats.jsonl`) a hodnocení odpovědí (`web/logs/feedback.jsonl`).
- Aktuálně odesílá `history: []` (každá zpráva zvlášť), protože `sft_173m_hq_v3` byl trénovaný čistě jako single-turn. Multi-turn historii v `web/index.html` znovu zapnout až po natrénování `SFT v4`.

---

## Struktura repozitáře

```text
minigpt/
├── README.md
├── vanilla/                                  # Track 1: původní MiniGPT + 8 experimentů
│   ├── nastaveni.toml                        # vítězná vanilla konfigurace (05_drop025_40ep)
│   ├── experimenty/                          # všech 7 experimentálních konfigurací
│   ├── src/                                  # původní kód + podpora GPU/ROCm
│   ├── data/bila_velryba.txt                 # výchozí trénovací + benchmark korpus
│   └── vystup/                               # vysledky.csv + baseline a nejlepší model.pt
├── gpu/                                      # Track 2: MiniGPTPro pretraining (38M → 173M)
│   ├── nastaveni*.toml                       # konfigurace v1 až v5_anneal
│   ├── src/                                  # MiniGPTPro (RoPE, RMSNorm, GQA, SwiGLU, FlashAttn)
│   ├── scripts/
│   │   ├── stahni_data.py                    # česká Wikipedie
│   │   ├── stahni_fineweb.py                 # FineWeb-2 (ces_Latn)
│   │   ├── priprav_literaturu.py             # česká literatura + Wikizdroje (v4)
│   │   ├── priprav_v5_mega.py                # 2,79 mld. tok korpus (v5)
│   │   ├── priprav_hq_cz.py                  # kurátorovaný 3,4 GB HQ český korpus
│   │   ├── stahni_mlp_eknihy.py              # downloader 2 826 EPUB z MLP
│   │   ├── hq_cz_utils.py                    # společné čištění, kvalita češtiny, deduplikace
│   │   └── priprav_v5_anneal.py              # 800M HQ annealing mix + 10 % replay
│   ├── data/
│   │   ├── README.md
│   │   └── PREHLED_HQ.md                     # kompletní audit HQ dat a SFT v3 zdrojů
│   └── vystup/                               # vysledky.csv, prubeh.txt, tokenizer.json (v1–v5_anneal)
├── SFT/                                      # Track 3: SFT + DPO doladění
│   ├── nastaveni*.toml                       # konfigurace v1 až v4 (multi-turn)
│   ├── src/
│   │   ├── sft.py                            # single-turn i multi-turn SFT (assistant-only loss)
│   │   ├── dpo.py                            # Direct Preference Optimization (čistý PyTorch)
│   │   └── chat.py                           # interaktivní CLI chat
│   ├── scripts/
│   │   ├── stahni_sft_data.py                # v1 SFT data
│   │   ├── rozsir_sft_v2.py                  # v2 rozšíření
│   │   ├── priprav_sft_v3_hq.py              # 156k HQ SFT v3 pipeline
│   │   └── priprav_sft_v4.py                 # 193k čistý multi-turn SFT v4 + 2,8k DPO párů
│   └── vystup/                               # vysledky.csv, prubeh.txt, tokenizer.json (v1, v3)
└── web/                                      # Track 4: FastAPI SSE chat UI (gpt.kacapek.dev)
    ├── server.py
    ├── index.html
    └── run.sh
```

*(Velké váhy `model.pt` pro 72M/173M modely a surové datové korpusy nejsou v gitu — leží na `cachyPC` v `~/minigpt/` a jsou reprodukovatelné skripty v `gpu/scripts/` a `SFT/scripts/`.)*

---

## Spuštění

### Webové rozhraní
```bash
cd web
./run.sh setup          # instaluje fastapi + uvicorn do gpu/.venv
./run.sh start          # spustí server na 127.0.0.1:8088 (tmux minigpt-web)
```

### CLI chat (SFT model)
```bash
cd SFT
./run.sh chat --posledni
```

### Generování ze základního GPU modelu (`v2` je přímo v repu)
```bash
cd gpu
./run.sh setup
./run.sh gen --posledni
```
*(Bez GPU lze vynutit CPU: `MINIGPT_DEVICE=cpu ./run.sh gen --posledni`.)*

---

## Pokračování a stav infrastruktury (handoff poznámky)

### Co aktuálně běží na tréninkovém stroji (`cachyPC`, RX 9070 XT)
- `tmux` session **`minigpt-web`**: FastAPI server (`127.0.0.1:8088`) servující `sft_173m_hq_v3` a `gpu_173m_cz_v5_anneal` na GPU.
- `tmux` session **`minigpt-tunnel`**: `cloudflared` tunel `minigpt-gpt` (`~/.cloudflared/minigpt-gpt.yml`) vystavující **`https://gpt.kacapek.dev`**.
- `~/minigpt/web/logs/{chats,feedback}.jsonl`: sbírá anonymní dotazy a hodnocení z webu.
- `~/minigpt/SFT/data/{train_v4,val_v4,dpo_v4}.jsonl` + `~/minigpt/SFT/run_sft_v4_dpo.sh`: připraveno na disku (193 676 čistých příkladů bez Wiki-stub leaků z `muri`, `davka=4, akumulace=8`), zatím nespouštěno, aby GPU zůstala volná pro web.

### Další plánované kroky
1. **Rychlý lokální upgrade (`SFT v4 + DPO` na `cachyPC`, ~2,5 h):**
   - Natrénovat čistý multi-turn `SFT v4` + `DPO` nad `v5_anneal` (opraví halucinování Wiki-pahýlů / politiků způsobené 3 750 Wiki-stub záznamy v `muri` ve v3 a přidá multi-turn konverzace).
   - Po nasazení znovu zapnout posílání `history` v `web/index.html`.
2. **Větší cloudový model (500M–1B parametrů, např. 8× H100 / 8× RTX 5090):**
   - Využít nově nalezený vysoce kvalitní korpus **`epfml/FineWeb2-HQ`** (`ces_Latn`, `gated=False`, 90 shardů, ~7,6M nejlepších českých dokumentů bez e-shop spamu — číst jen sloupce `text`, `quality_score`, `language_score` a přeskočit `embeddings`) + náš lokální `hq_cz` korpus (Wikipedie, MLP e-knihy, FinePDFs-edu).
   - Pro SFT přidat **`BUT-FIT/BUT-LCC-Instruct`** (1,5M českých konverzací, `gated=auto` – 1 klik na HuggingFace).
   - Přidat `DDP` (multi-GPU) podporu do `gpu/src/trenuj.py`, udělat nejdřív 10minutový smoke test a až pak plný běh.
