# MiniGPT – natrénuj si vlastní jazykový model

Malý jazykový model se stejnou stavbou jako ChatGPT (Transformer, typ GPT), jen asi
milionkrát menší. Učí se z jedné knihy (*Bílá velryba*) hádat, jaký kousek textu přijde dál,
a pak umí psát text „ve stylu knihy“. Trénuje se na procesoru tvého počítače, bez internetu
a bez cizích předtrénovaných vah.

## Spuštění

1. Dvakrát klikni na **`START.bat`**.
2. Poprvé na počítači se nainstaluje PyTorch (stahuje se ~200 MB, pár minut). Příště se to přeskočí.
3. Model se natrénuje. Na obrazovce uvidíš průběh, **kolik ještě zbývá a kdy bude hotovo**,
   a po každé epoše ukázku, co model zrovna umí.
4. Na konci se model otestuje a můžeš s ním psát: zadáš začátek věty, model pokračuje.

Psát s už natrénovaným modelem jde kdykoli přes **`generuj.bat`** (vybereš si, který model).

## Jak číst výstup

- **Epocha** = model jednou prošel celý trénovací text.
- **loss** = jak moc se model plete při hádání dalšího tokenu (nižší = lepší).
  *Trénink loss* se měří na textu, ze kterého se učí, *validace loss* na kousku knihy, který
  při učení nikdy neviděl. Ta druhá je poctivá známka.
- **BPC** (bity na znak) = tatáž známka přepočtená na jeden znak textu. Jde srovnat i mezi
  modely s jiným tokenizerem. **Nižší je lepší.** Nenaučený model má kolem 3,8, výchozí
  nastavení po 10 epochách kolem 2,3.
- **★ nejlepší, uloženo** = zatím nejlepší validace; tenhle model se uloží.
- **„Validace se zhoršila → přeučení“** = model se začíná učit knihu nazpaměť místo jazyka:
  trénink se zlepšuje, ale na neznámém textu je horší.
- **Teplota** při psaní: nízká (0,3) = opatrný, opakuje častá slova; vysoká (1,5) = odvážný až chaotický.

Model nerozumí obsahu, jen napodobuje, jak text vypadá. Proto píše česká slova a věty
ve stylu knihy, které ale nedávají smysl. To je u modelu s jedním milionem parametrů a jednou knihou normální.

## Experimentuj

Všechno se nastavuje v **`nastaveni.toml`** (otevři ho v Poznámkovém bloku nebo VS Code).
Změň hodnotu, ulož, spusť znovu `START.bat`. Každý pokus si pojmenuj (`nazev_pokusu`).
Výsledky se zapisují do **`vystup\vysledky.csv`** (otevřeš v Excelu) a na konci tréninku
se vypíše tabulka tvých pokusů, takže hned vidíš, co pomohlo.

Měň vždy **jen jednu věc**, jinak nepoznáš, co způsobilo rozdíl.

Výchozí nastavení (`zaklad`) trvá asi **6 minut** (10 epoch po ~35 s). Časy v tabulce jsou
orientační, změřené na školním počítači.

| co zkusit | co změnit | čas | na co se dívat |
|---|---|---|---|
| maličký model | `vrstvy = 1`, `sirka = 32`, `hlavy = 2` | ~1 min | o kolik je horší? stojí ušetřený čas za to? |
| po písmenech | `druh = "znaky"` | ~15 min | jak se v ukázkách z písmen postupně skládají slova |
| menší slovník | `slovnik = 500` | ~7 min | kolik znaků připadá na token, jak se změní BPC |
| větší model | `vrstvy = 6`, `sirka = 192`, `hlavy = 6`, `kontext = 128` | ~13 min | je větší model po 10 epochách opravdu lepší? proč? |
| bez ochrany proti přeučení | `dropout = 0`, `epochy = 30` | ~10 min | od které epochy se validace zhoršuje, i když trénink se zlepšuje |
| velký learning rate | `uceni = 0.02` | ~6 min | jak se změní křivka BPC |
| malý learning rate | `uceni = 0.0002` | ~6 min | jak rychle se model učí |
| jiná náhoda | `seed = 7` | ~6 min | jak moc výsledek závisí na náhodě (a je rozdíl mezi pokusy větší?) |
| vlastní text | viz níže | podle délky | píše model jako tvůj text? |

Trénink se sám zkrátí, aby skončil do `max_minut` (výchozí 20). Když by epocha trvala déle
než 5 minut, program tě upozorní: zmenši model (vrstvy, sirka, kontext), dávku nebo data.

## Vlastní trénovací data

Dej do složky `data` libovolný textový soubor (`.txt`, nejlépe v kódování UTF-8) a v
`nastaveni.toml` přepiš `soubor = "data/tvuj_soubor.txt"`. Může to být i celá složka:
`soubor = "data/moje_texty"` vezme všechny `.txt` v ní. Text by měl mít aspoň pár set
tisíc znaků (jedna kniha má asi milion); z krátkého textu se model naučí hlavně nazpaměť.
Změň i `zacatek` v sekci `[ukazka]`, ať ukázky začínají něčím, co se k textu hodí.

## Co je ve složce

- `START.bat` – příprava, trénink, test a psaní jedním klikem
- `generuj.bat` – psaní s kterýmkoli natrénovaným modelem
- `nastaveni.toml` – nastavení pokusu (data, tokenizer, model, trénink, ukázka)
- `data\` – trénovací texty
- `src\` – zdrojový kód v Pythonu (`trenuj.py`, `model.py`, `tokenizer.py`, `generuj.py`);
  klidně se do něj podívej, je komentovaný
- `vystup\` – vzniká tréninkem: složka pro každý pokus (`model.pt`, `tokenizer.json`,
  `nastaveni.toml`, `prubeh.txt` s ukázkami po epochách) a tabulka `vysledky.csv`

## Když něco nejde

- **„Nenašel jsem Python“**: nainstaluj Python 3.11–3.14 z python.org (nebo
  `winget install Python.Python.3.13`) a spusť `START.bat` znovu.
- **Instalace knihoven selhala**: počítač potřebuje při prvním spuštění internet.
- **Rozbité prostředí**: smaž složku `%LOCALAPPDATA%\MiniGPT-trenink` a spusť `START.bat` znovu.
- **Chyba v `nastaveni.toml`**: program napíše, který řádek je špatně. Text patří do
  uvozovek, desetinná čísla se píšou s tečkou (`0.1`).
- **Trénink chceš ukončit dřív**: Ctrl+C. Nejlepší dosavadní model zůstane uložený.

## Zdroj textu

Trénovací text je kniha **Bílá velryba** Hermana Melvilla, jak ji vydala Městská knihovna
v Praze: https://www.mlp.cz/katalog/titul/bila-velryba/4430883/ – jen pro výukové účely.
