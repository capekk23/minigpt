# HQ český korpus + SFT v3 – přehled (8. 12. 2026)

Vše bylo staženo a zpracováno **čistě na CPU** (GPU a trénink `minigpt-v5` zůstaly nedotčené).
Odhady tokenů počítají s 4,02 znaku na token (poměr z `pripravene_v5/meta.json`, slovník 32768).

## 1. Korpus pro annealing / mid-training: `gpu/data/hq_cz/`

| Soubor | Zdroj | Dokumentů | Znaků | Velikost | ≈ Tokenů |
|---|---|---:|---:|---:|---:|
| `wikipedie_cs.txt` | česká Wikipedie (HF `wikimedia/wikipedia` 20231101.cs) | 182 949 | 822,5 M | 909 MB | 205 M |
| `mlp_eknihy.txt` | e-knihy Městské knihovny v Praze (2 826 EPUB) | 3 175 | 735,5 M | 824 MB | 183 M |
| `finepdfs_edu_cs.txt` | HF `HuggingFaceFW/finepdfs-edu` ces_Latn (vzdělávací PDF) | 69 262 | 737,0 M | 826 MB | 183 M |
| `czech_pd.txt` | HF `PleIAs/Czech-PD` (volná díla do 1884) | 391 | 356,9 M | 399 MB | 89 M |
| `titulky_cs.txt` | OPUS OpenSubtitles v2018 mono cs | 306 683 bloků | 500,0 M | 550 MB | 124 M |
| `wikiverzita_cs.txt` | dump cswikiversity (12/2026) | 2 530 | 10,6 M | 12 MB | 3 M |
| `wikiknihy_cs.txt` | dump cswikibooks (12/2026) | 1 617 | 8,9 M | 10 MB | 2 M |
| `wikizpravy_cs.txt` | dump cswikinews (12/2026) | 2 260 | 2,8 M | 3 MB | 1 M |
| `gutenberg_cs.txt` | Project Gutenberg, česky (gutendex) | 11 | 2,3 M | 3 MB | 0,6 M |
| **Celkem** | | | **3,18 G** | **3,4 GB** | **≈ 790 M** |

**Formát:** UTF-8 (NFC), dokumenty oddělené **dvěma prázdnými řádky** (`\n\n\n`), uvnitř dokumentu
jsou odstavce na samostatných řádcích a před nadpisem sekce je prázdný řádek. Na začátku dokumentu je u Wiki a Czech-PD název (a autor).

### Co bylo s daty uděláno
* **Společné čištění** (`gpu/scripts/hq_cz_utils.py`): `html.unescape`, NFC, odstranění řídicích a neviditelných znaků (soft hyphen, ZWSP, BOM), sjednocení mezer, oprava nebo vyřazení mojibake (UTF-8 čtené jako cp1252).
* **Filtr kvality češtiny:** podíl české diakritiky, podíl českých spojek a předložek, podíl anglických stop-slov, podíl písmen a číslic, podíl slov VERZÁLKAMI a průměrná délka slova.
* **Deduplikace:** dokumenty podle hashe normalizovaného začátku, odstavce (≥ 150 znaků) napříč zdroji v pořadí priority knihy > Wikipedie > PDF > OCR. Bylo odstraněno ~129 tisíc duplicitních odstavců v hlavním běhu a ~47 tisíc v běhu knih.
* **Benchmark:** *Bílá velryba* (MLP 4430883) je z MLP **vyřazená**, protože její 10% konec tvoří `val_velryba.bin`. Kontrola: 0 ze 40 náhodných úryvků validačního textu se v korpusu nevyskytuje.

### Poznámky k jednotlivým zdrojům
* **MLP e-knihy:** katalogové API `https://www.mlp.cz/katalog/api/titul/search?query=elektronické knihy Městská knihovna v Praze&source=full` vrací 3077 titulů. Z nich 2827 je v češtině a má EPUB, ten se stahuje z `web2.mlp.cz/koweb/AA/BB/CC/DD/EE/<soubor>.epub` (ID doplněné na 10 číslic). Selhal 1 titul (404). EPUB se převádí na text podle pořadí v OPF spine, bez obálky, tiráže a licenčních stránek, a tvrdě zalomené odstavce se spojují. Původní skript `stahni_data.py` hledal odkazy na `.txt`, které MLP už nenabízí, proto nic nestáhl. Seznam titulů je v `_stats/mlp_eknihy_meta.jsonl`.
  *Licence:* většina titulů jsou volná díla, část jsou novější díla, která MLP distribuuje zdarma se svolením autorů. Pro soukromý výzkum v pořádku, ale korpus **neredistribuovat**.
* **Wikipedie:** odříznuté sekce od Reference, Poznámky, Externí odkazy, Literatura apod. dál. Vyřazené jsou seznamy, rozcestníky, kalendářní stránky a pahýly kratší než 1500 znaků (327 tisíc článků). v5 Wikipedii vůbec neobsahoval, takže jde o **nový zdroj**. Licence CC BY-SA.
* **FinePDFs-edu:** zpracováno všech 8 shardů ces_Latn (~10 GB parquetu, po zpracování smazáno). Ponechány dokumenty s průměrným edu skóre ≥ 2,5 a jazykovou jistotou ≥ 0,9. Opravuje se dělení slov na konci řádku, odstraňují se čísla stránek, URL a e-maily a vyřazují se dokumenty, kde je ≥ 45 % krátkých řádků (tabulky, formuláře). Obsah tvoří metodiky, učební texty, odborné práce a olympiády. Licence ODC-BY.
* **Czech-PD:** OCR knih a periodik vydaných před rokem 1884. Ponechány jen dokumenty, kde ≥ 90 % slov je ve slovníku české Wikipedie (391 z 1631). Tím odpadne většina OCR šumu i předreformní pravopis (w, au). Zbývají drobné OCR chyby a archaismy („jest“, „alebrž“), proto doporučuji **nízkou váhu**.
* **Titulky:** proud z OPUS. Bere se každý 3. blok o 60 řádcích, aby byla data rozprostřená přes mnoho filmů, a odstraňují se řádky s kredity, URL a ♪. Ponechány jsou bloky s dobrou diakritikou a bez angličtiny, s limitem 500 M znaků. Je to přirozený mluvený dialog, **ale** amatérské překlady obsahují gramatické chyby (např. „co si udělal“) a vulgarismy. Doporučuji váhu nejvýš ~5 %. Licence nejasná (OPUS / opensubtitles.org).
* **Gutenberg:** má jen 12 českých knih, z toho 11 prošlo filtrem. Hlavičky a patičky PG jsou odstraněné.

### Doporučený mix pro annealing (návrh)
Zhruba 790 M tokenů. Například 1 epocha s váhami: Wikipedie 25 %, MLP 25 %, FinePDFs-edu 25 %, Wiki projekty a Gutenberg 2 %, Czech-PD 8 %, titulky 5 % a **10 % replay** původních v5 dat (FineWeb-2, zprávy), aby model nezapomínal. Data je potřeba tokenizovat **v5 tokenizerem** (`pripravene_v5/tokenizer.json`).

## 2. SFT v3 HQ: `SFT/data/train_v3_hq.jsonl` (158 014) a `val_v3_hq.jsonl` (8 316)

Formát `{"prompt", "response", "source"}`, náhodný split 95/5 (seed 42). Délka prompt + odpověď je nejvýš **3500 znaků** (medián 652, p95 2831), což se vejde do kontextu 1024 tokenů.

| source | počet | původ | poznámka |
|---|---:|---|---|
| `bactrian` | 58 321 | `ctu-aic/cs_instruction_tuning_collection` (Bactrian-X alpaca + dolly) | instrukce strojově přeložené, odpovědi GPT-3.5 psané **přímo česky**; CC BY-NC 4.0 |
| `dfm12` | 57 800 | `schneiderkamplab/dfm12-eu-instruct-cs` | nativně česky generované, LLM audit ≥ 4/5; bez překladových, JSON, tabulkových a „IFEval“ úloh |
| `ujc` | 9 972 | jazyková poradna ÚJČ AV ČR (přes ctu-aic) | lidské odpovědi |
| `ask_library` | 9 926 | Ptejte se knihovny (přes ctu-aic) | lidské odpovědi |
| `oasst_cz` | 8 438 | `alka3tras/oasst1_CZ` | OASST1 v češtině, nejlépe hodnocená odpověď na úvodní dotaz |
| `gsm8k_cs` | 7 296 | `CIIRC-NLP/gsm8k-cs` (**jen train**) | postup + „Odpověď: N“ |
| `squad_cs` | 5 484 | `fewshot-goes-multilingual/cs_squad-3.0` (train) | čtení s porozuměním, kontext ≤ 2200 znaků, 1 otázka na text |
| `muri` | 5 118 | ctu-aic (MURI-IT, jen Wikipedie a WikiHow) | reverse-instructions nad lidskými texty; varianty z mC4/OSCAR vyřazeny jako web |
| `cognia` | 3 975 | `havelm3/cognia-czech-dialogues` | první výměna dialogu; licence PolyForm **Noncommercial** |

**Filtry** (`SFT/scripts/priprav_sft_v3_hq.py`, statistiky v `SFT/data/_raw_v3/sft_v3_stats.json`):
prázdné záznamy, délka > 3500 znaků, mojibake, cizí diakritika (ł ą ę ľ ô ä…, azbuka, CJK; zachytí polské a slovenské „prosáknutí“ i slovenštinu v OASST), kód, JSON a HTML, odmítnutí typu „jako jazykový model…“ a zmínky o OpenAI/ChatGPT, artefakty strojového překladu (input/output/N/A), neanglická čeština podle statistik (s výjimkou pro výpočty s čísly), 4-gramové opakování, odpovědi Každým Slovem Velkým Písmenem, umělá formální omezení v promptu a deduplikace podle promptu.

## 3. Prověřené, ale nepoužité zdroje
| Zdroj | Proč ne |
|---|---|
| `CohereLabs/aya_dataset` | neobsahuje žádné české záznamy |
| `OpenAssistant/oasst1/2` (lang=cs) | jen 12 nativních českých zpráv, místo toho použit `oasst1_CZ` |
| `CohereLabs/aya_collection_language_split` czech | šablonovitý strojový překlad, nízká kvalita |
| `BUT-FIT/BUT-LCC-Instruct` (1,5 M konverzací) | **gated**: vyžaduje vyplnit formulář (jméno, e-mail, účel) na HF a přihlášení tokenem. Za uživatele jsem to nevyplňoval |
| `BUT-FIT/BUT-LCC`, `epfml/FineWeb2-HQ` | webová data a v5 už má FineWeb-2 |
| `CZLC/CNC_*`, `cermat_*`, `umimeto-qa`, `CIIRC-NLP/*` test splity | jde o **testovací sady benchmarků** (BenCzechMark), byla by kontaminace |
| `MU-NLPC/czech_corpus_authorship_recognition` | publicistika z webových portálů (Echo24, Deník…) |
| `opendatalab/K12textbook` | čínsky a anglicky |
| `Thomcles/YodaLingua-Czech` | gated (manuální schválení) |
| `roslein/*` (právní QA), `udold/czech-legal` | právo už silně zastoupené v SFT v2 |
| e-knihovna.cz | doména nedostupná (timeout), obsah je stejný jako katalog MLP |

## 4. Reprodukce
```bash
cd ~/minigpt/gpu/scripts
PY=~/minigpt/gpu/.venv/bin/python
$PY -I stahni_mlp_eknihy.py --out ../data/hq_cz/_raw/mlp        # ~50 min, 0,7 s pauza mezi požadavky
# (Wikipedie, Czech-PD, Wikimedia dumpy a FinePDFs si skript stáhne sám, titulky streamuje)
$PY -I priprav_hq_cz.py --only wiki,wikimedia,finepdfs,czpd,titulky
$PY -I priprav_hq_cz.py --only mlp,gutenberg
$PY -I ../../SFT/scripts/priprav_sft_v3_hq.py
```
Surová data (`_raw/`, ~13 GB průběžně) byla po zpracování smazána. V `_stats/` zůstaly statistiky, seznam titulů MLP (`mlp_eknihy_meta.jsonl`, `_mlp_katalog.json.gz`) a slovník z Wikipedie použitý pro filtr OCR.
