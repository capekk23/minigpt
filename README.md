# MiniGPT – trénink vlastního českého jazykového modelu

Projekt rozdělený do dvou větví s verzovaným postupem experimentů, skripty, konfiguracemi a natrénovanými modely:

1. **`vanilla/`** – systematické ladění původního MiniGPT (úpravy `nastaveni.toml` po jednom parametru na *Bílé velrybě* podle zadání + Linux/GPU spouštěče).
2. **`gpu/`** – vlastní vylepšený 38M Transformer (`MiniGPTPro`) natrénovaný na **AMD Radeon RX 9070 XT (ROCm 7.15, `bf16`)** s moderní architekturou (RoPE, RMSNorm, GQA, SwiGLU), vlastním Rust Byte-Level BPE tokenizerem (16 384 tokenů), vylepšeným samplováním (top-p, top-k, repetition penalty) a velkým českým korpusem (**česká Wikipedie + FineWeb-2 `ces_Latn`**, celkem 354 mil. tokenů).

Pro férové srovnání napříč oběma větvemi se všechny modely hodnotí metrikou **BPC (bity na znak, nižší je lepší)** na přesně stejném validačním úseku (posledních 10 % *Bílé velryby*, `val_velryba BPC`).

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

Architektura: 10 vrstev × šířka 512, SwiGLU FFN 1408, 8 query / 4 KV hlavy (GQA), RoPE, RMSNorm, kontext 512, custom Byte-Level BPE (16 384 tokenů), 37,89 mil. parametrů (~56,5k tokenů/s v `bf16`).

| Pokus | Korpus | Trénováno | Čas (RX 9070 XT) | Val corpus BPC | Val *Bílá velryba* BPC | Poznámka |
|---|---|---|---|---|---|---|
| `gpu_38m_cz` (`v1`, 37,9M) | Česká Wikipedie (250 MB, 60,4M tok) | 2 499 kroků (81,9M tok) | 25,1 min | 1,460 | 2,038 | -0,282 BPC oproti vanilla základu; encyklopedický styl |
| `gpu_38m_fineweb_v2` (`v2`, 37,9M) | FineWeb-2 `ces_Latn` (1,2 GB) + čistá Wiki (354M tok) | 1 196 kroků (39,2M tok) | 12,1 min | 1,735 | 2,135 | pestrá moderní čeština bez HTML entit (`&nbsp;`), `model.pt` (88,3 MB) přímo v repu |
| **`gpu_72m_fineweb_v3`** (`v3`, **71,8M**) | **FineWeb-2 `ces_Latn` (10 GB) + čistá Wiki (~2,7 mld. tok)** | **15 000 kroků (553,0M tok)** | **239,0 min (3:59)** | **1,331** | **1,800** | **12L×640d, 10H/5KV, BPE 24 576; -0,520 BPC oproti základu** (`model.pt` 175 MB lokálně) |

---

## Ukázky posunu kvality

- **Vanilla baseline (`zaklad`, BPC 2,320):**
  > Kapitán Achab, pozoroval se tím, že se tak napspírají jako to, protože ji bouř, že je to jistě naposled. V sobě, že má nahlédnout a když se říkám, ho mám – zkoule sem; tam, větve, veslochní...
- **Nejlepší vanilla (`05_drop025_40ep`, BPC 2,224):**
  > Kapitán Achab již plula po větru a díval se, a nemohl být zapsazeno na samém moři. Ostatně, že vorvaň, který by to být ještě z tohoto pohybu lodi.
- **GPU `v1` (Wiki 250 MB, BPC 2,038 / 1,460):**
  > Česká republika je členem Evropské unie, a to s jejím vedením... V roce 2002 byl zvolen do Senátu Parlamentu ČR za obvod č. 3 – Praha 6.
- **GPU `v2` (FineWeb-2 + čistá Wiki, 354M tokenů):**
  > „Je to pro nás v plánu,“ vzpomíná ředitel nemocnice Jana Machara z Českého náměstí. „V sobotu dopoledne jsme se našly a připravujeme na další místo...“ řekla mluvčí hasičů Lenka Koláčková.
- **GPU `v3` (71,8M parametrů, 10 GB FineWeb-2, 553M trénovaných tokenů, BPC 1,331 / 1,800):**
  Umí plynulé české odstavce, strukturované seznamy i rozhovorový styl (prompt `Karel Čapek`, `T=0.8, top_p=0.9, top_k=50`):
  > Karel Čapek.
  > Prý je to v době, kdy byl Karel Gott, tedy na počátku 20. století. Byl to vlastně jeho první syn a byl to jeho otec.
  > Zase tak starý, jako je to dnes?
  > To byl ten nejtěžší moment, který měřil. Je to můj sen, co se stalo?
  > Kdo to udělal, byl ten jediný člověk v dějinách. Jeho život nebyl špatný. Už jenom pro to, aby ho mohl za každou cenu milovat. Ale já už to nikdy neudělal. V tom roce se narodil syn a to bylo ten den.
  > Pochopitelně jste se v tomto ohledu dostal do situace, která byla ve vašem životě zcela opačná. Nevíte, co vám bylo k srdci?
  > Nemám pocit, že by něco bylo špatně. Když jsem začal psát o něm, tak jsem si myslel, že je to takový malý, ale ne moc velký člověk, který to dokázal. Že to tak je. To je moje rodina, mám radost, že to byl ten, kdo mi řekl, že je to v podstatě náš život.
  > Slyšel jste někdy, jak je to za války?
  > Ano. A tak jsem se snažil mluvit. Slyšel jsem o válce v zahraničí. V té době jsem žil v Německu a byl to ten druhý svět. Z těch velkých, zlých, to byl svět. Ale v té době už byly tyto věci jako válka a pak se to odehrálo na Ukrajině. A když jsem měl možnost vyjádřit svůj

---

## Struktura repozitáře

```text
minigpt/
├── README.md
├── vanilla/
│   ├── nastaveni.toml              # vítězná vanilla konfigurace (05_drop025_40ep)
│   ├── experimenty/                # všech 7 experimentálních konfigurací
│   ├── src/                        # původní kód + podpora GPU/ROCm
│   ├── data/bila_velryba.txt       # výchozí trénovací korpus
│   ├── run.sh / deploy.sh          # Linux (tmux) a rsync skripty
│   └── vystup/
│       ├── vysledky.csv            # kompletní tabulka všech 8 pokusů
│       ├── 2026-12-07_134104_zaklad/model.pt          # baseline model
│       └── 2026-12-07_140849_05_drop025_40ep/model.pt # nejlepší vanilla model
└── gpu/
    ├── nastaveni.toml              # konfigurace v1 (Wiki)
    ├── nastaveni_v2.toml           # konfigurace v2 (FineWeb-2 + čistá Wiki)
    ├── src/                        # MiniGPTPro (RoPE, RMSNorm, GQA, SwiGLU, bf16, top-p/k)
    ├── scripts/
    │   ├── stahni_data.py          # stažení a tokenizace české Wikipedie
    │   └── stahni_fineweb.py       # stažení a tokenizace FineWeb-2 (ces_Latn)
    ├── run.sh                      # Linux/ROCm + tmux wrapper
    └── vystup/
        ├── vysledky.csv
        ├── 2026-12-07_141430_gpu_38m_cz/              # logy a tokenizer v1
        └── 2026-12-07_144012_gpu_38m_fineweb_v2/      # finální model.pt (92,6 MB, bf16)
```

---

## Spuštění (generování i další trénink)

### Vyzkoušet natrénovaný GPU model (`v2`)
```bash
cd gpu
./run.sh setup          # vytvoří .venv s PyTorch + tokenizers + numpy
./run.sh gen --posledni
```
*(Bez GPU lze vynutit CPU: `MINIGPT_DEVICE=cpu ./run.sh gen --posledni`.)*

### Vyzkoušet vanilla model
```bash
cd vanilla
./run.sh setup          # CPU PyTorch (nebo --system pro ROCm na CachyOS/Arch)
./run.sh gen
```

### Další škálování korpusu (FineWeb-2 `ces_Latn` až na desítky GB)
```bash
cd gpu
./.venv/bin/python scripts/stahni_fineweb.py --shards 5 --max-fineweb-mb 10000 --vocab 16384
./run.sh train nastaveni_v2.toml
```
