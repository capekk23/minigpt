# MiniGPT SFT (Supervised Fine-Tuning)

Doladění base modelu `gpu_72m_fineweb_v3` na českých Q&A a instrukčních datech s **assistant-only loss maskingem** (loss se počítá jen na odpovědi asistenta, ne na zadání uživatele).

## Datasety
- `pinzhenchen/alpaca-cleaned-cs` (~52 tis. českých instrukcí)
- `ctu-aic/ask_library_cs` (Ptejte se knihovny)
- `ctu-aic/questions_ujc_cas_cs` (jazykové dotazy ÚJČ AV ČR)

## Spuštění
```bash
cd SFT
./run.sh data
./run.sh train
./run.sh chat --posledni
```
