# Cloud pretraining data audit (500M preset, ~15B tokens)

Date: 2026-12-14. Scope: what `cloud/scripts/prepare_corpus.py --preset 500m` actually pulls, what is excluded and why, and the recommended mix. Code is the source of truth. Token and size figures for the local HQ corpus come from `gpu/data/PREHLED_HQ.md`; those local files are not in this checkout, so those figures were not re-verified here.

## 1. Pretraining sources (500M preset)

Loaders are in `cloud/scripts/prepare_corpus.py`. "HQ" means the document goes into the HQ pool used during the WSD decay phase. "Main" means the main pool only.

| Source | Preset 500m shards | Pool | Filtering and cleaning | Licence (verify on the HF card) |
|---|---:|---|---|---|
| `epfml/FineWeb2-HQ`, `ces_Latn` | 90 | Main; HQ if `quality_score >= 0.70` | Reads only `text`, `quality_score`, `language_score`. Drops `language_score < 0.85`, texts under 250 chars, and val_velryba overlaps. Mojibake fix and normalisation. | Check HF card |
| `hynky/czech_news_dataset_v2` | 11 parquet files | Main | Texts of at least 250 chars, val_velryba overlap check | Check HF card |
| `wikimedia/wikipedia`, `20231101.cs` | 4 | HQ | Footer sections removed (Reference, Externí odkazy, Literatura, Galerie, and similar). Category lines removed. Date pages, list pages and disambiguation pages dropped. | CC BY-SA |
| `HuggingFaceFW/finepdfs-edu`, `ces_Latn` | 8 | HQ | Educational PDF text, cleaned | ODC-BY (per PREHLED) |
| Czech Wikisource (`cswikisource-latest` dump) | full dump | HQ (enabled for 500m) | Wikitext markup cleaned to prose | CC BY-SA |
| `HuggingFaceFW/fineweb-2`, `ces_Latn` (extra) | 2 | Main | `language_score` filter, length filter, val_velryba overlap check | ODC-BY (check card) |
| Bílá velryba, first 90% (`velryba_train`) | 1 file | HQ | Written before any other source | Unverified: the Czech translation's licence is not checked here. Melville's original (1851) is public domain. |
| Optional: private local HQ `.txt` files (`--extra-hq-dir`) | none by default | HQ | Each document checked for val_velryba overlap | See note below |

**Optional, private MLP e-books.** Use `--extra-hq-dir` with `mlp_eknihy.txt` from `gpu/data/hq_cz/`. PREHLED records 2,826 EPUB titles from Městská knihovna v Praze, about 183M tokens. Most titles are free works. Some are newer works that MLP distributes with author permission. Use is for private research only. Do not redistribute the text, including in the HF backup repo, even though that repo is private.

**Not wired into the cloud pipeline.** `BUT-FIT/BUT-LCC` and `BUT-FIT/BUT-LCC-Instruct` have no loader in `prepare_corpus.py`. They are gated (see section 3). The 500M run does not need them.

**Local-only sources (PREHLED), not in the cloud pipeline.** `titulky_cs` (OpenSubtitles, 500M characters), `czech_pd` (PleIAs, pre-1884 works), Gutenberg, and the Wikiversity, Wikibooks and Wikinews dumps. Do not pass the titulky file via `--extra-hq-dir` at full size. PREHLED recommends at most about 5% weight for it. In the HQ pool it would be a much larger share, and the amateur translations contain grammar errors and profanity.

**Tokenizer.** `prepare_corpus.py` trains a new 32768 BPE on a FineWeb2-HQ sample unless `--tokenizer` is given. `val_velryba` BPC is normalised per character, so it compares across tokenizers. Passing the v5 `tokenizer.json` keeps the SFT, DPO and web stacks unchanged. Choose one and record it in the run folder.

## 2. Excluded datasets and reasons

| Dataset | Reason |
|---|---|
| BenCzechMark test splits (`CZLC/CNC_*`, `cermat_*`, `umimeto-qa`, `CIIRC-NLP/*` test splits) | Benchmark contamination. They are not in any loader. This is by construction only. There is no automated n-gram decontamination check (see section 4). |
| `ctu-aic/MURI-IT` (`muri`) | Raw Wikipedia stubs with footers (Odkazy, Reference, Muži). In SFT v3, 3,750 of 4,873 examples were leaks. `priprav_sft_v4.py` drops `muri` entirely. |
| `CohereLabs/aya_collection` (Czech split) | Templated machine translation, low quality |
| Web spam and low-quality web text | Only FineWeb-2 documents with `quality_score >= 0.70` go to the HQ pool. Everything else stays in the main pool, behind the `language_score` filter. |
| `MU-NLPC/czech_corpus_authorship_recognition` | News portal articles (Echo24, Deník and similar). Not used. |
| `opendatalab/K12textbook` | Chinese and English text |
| `Thomcles/YodaLingua-Czech` | Gated (manual approval) |
| `roslein/*`, `udold/czech-legal` | Legal QA, already heavily represented in SFT v2 |
| `aya_dataset`, `oasst1`/`oasst2` (cs) | No usable Czech records. `oasst1_CZ` is used in SFT instead. |

Also excluded: any 100-character snippet from the 10% validation tail of Bílá velryba. Every source is checked against these fingerprints, so `val_velryba` stays clean.

## 3. Gating: BUT-FIT/BUT-LCC and BUT-FIT/BUT-LCC-Instruct

- Both are **gated**. Before `load_dataset` or `hf_hub_download` can read them, the HF account must accept the dataset agreement on each dataset page. The access form asks for name, email and purpose.
- The HF token used by `prepare_corpus.py` (`HF_TOKEN`) must belong to an account that has accepted. Acceptance is per account, not per machine.
- The agreement may restrict redistribution and use. Read it before adding a loader. Do not commit the agreement text or any downloaded data to the repo.
- PREHLED records that the BUT-LCC-Instruct form was not filled in on the user's behalf. Nothing in this repo has accepted these agreements.

## 4. Risks and gaps found in this audit

1. **HQ pool size versus decay budget.** The 500m config sets `decay_frac = 0.15` of 28,600 steps at 524,288 tokens per step. That is about 2.25B tokens in decay, with `hq_ratio = 0.90`, so about 2.0B tokens are drawn from the HQ pool. If the HQ pool is smaller than that, the same documents repeat during decay. Check `hq_tokens` in `corpus_cz/meta.json` after preparation. If it is under about 2.0B, lower `hq_ratio` or accept multiple HQ epochs knowingly.
2. **No automated decontamination.** Benchmark test sets are excluded by omission. Before the run, run an n-gram overlap check of the corpus against the BenCzechMark test splits. This is not implemented.
3. **Wikipedia snapshot is from 2023-11.** It is stale for current-events prompts. The eval suite contains no such prompts, so it will not reveal this.
4. **`val_velryba` is in-book.** The 90% training part of Bílá velryba is in the pretraining mix. The 10% tail measures held-out text from the same book, not general Czech generalisation.
5. **Eval suite size.** `cloud/scripts/eval_czech.py` has 16 hand-written prompts. Use it to detect regressions and trends, not to rank models precisely. Keyword hits are a crude signal.
6. **Non-commercial SFT sources.** `ctu-aic/cs_instruction_tuning_collection` (Bactrian-X) is CC BY-NC 4.0. `havelm3/cognia-czech-dialogues` is PolyForm Noncommercial. Any model trained on them inherits those limits. That is fine for a school project, but it blocks commercial release.

## 5. Recommended 500M run

**Pretraining (WSD).** Use `cloud/configs/500m.toml` as it stands:
- 28,600 steps × 524,288 tokens ≈ 14.99B tokens, `schedule = "wsd"`.
- Warmup 600 steps, peak LR 3e-4, floor 1e-5.
- Stable plateau, then a linear decay over the final 15% of steps with `hq_ratio = 0.90`.
- Corpus: `python3 scripts/prepare_corpus.py --preset 500m --out data/corpus_cz`. Add `--tokenizer <v5 tokenizer.json>` if the v5 tokenizer is to be kept. Add `--extra-hq-dir` only for the private MLP text.

**HQ annealing.** The decay phase is the annealing. It uses the HQ pool: Wikipedia, FinePDFs-edu, Wikisource, high-score FineWeb2-HQ, the velryba training part, and optional MLP text. The main pool supplies the remaining 10% for replay. Do not add titulky or Czech-PD unless their weights are capped as described above.

**Checkpoint evaluation.** After each eval step, run `eval_czech.py` on the best checkpoint:
- `--mode base` for the pretrained model.
- `--mode sft` for the SFT model.
- `--compare` against the v5 run JSON to see the delta in `val_velryba` BPC (reference: vanilla 2.320, v5_anneal 1.467).

**SFT.** Use the v4 builder, `SFT/scripts/priprav_sft_v4.py`. It drops `muri`, filters wiki stubs across all sources, and adds `cognia` multi-turn dialogues. Use `SFT/src/sft.py` with the same `Uživatel:` / `Asistent:` template as `eval_czech.py`.

**DPO.** Use the `dpo_v4` pairs from the same script. The rejected side contains wiki stubs and looping text, the chosen side is clean Czech. Run `SFT/src/dpo.py` on top of the SFT checkpoint.

**Before the run starts.** Confirm the gated-dataset decision (BUT-LCC is optional and not needed), check the HQ pool size (risk 1), and run the decontamination check (risk 2).
