# Trénovací data (GPU track)

Surová data (české knihy z Městské knihovny v Praze + česká Wikipedie) nejsou verzovaná v gitu kvůli velikosti (~250+ MB).

Pro reprodukovatelné stažení, vyčištění a tokenizaci do `data/pripravene/`:

```bash
cd gpu
./run.sh data --max-wiki-mb 250 --vocab 16384
```

Validační benchmark `val_velryba.bin` používá přesně stejných posledních 10 % souboru `../vanilla/data/bila_velryba.txt` jako `vanilla/`, takže hodnoty `val_velryba_bpc` jsou přímo srovnatelné s výchozím modelem (`2,320`).
