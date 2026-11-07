# Week 7 - Task F1 bonus: the same pipeline on real data

Did Ansett's network recover from the 1989 pilots' dispute, and can its by-class numbers be trusted? Audit, clean, decisions table and one screen, on a real file with a date column and two categorical keys.

**Source.** Ansett Airlines weekly passenger numbers, 10 Australian routes x 3 cabin classes, 22 June 1987 - 16 November 1992, from the R package `tsibbledata` (dataset `ansett`, `data/ansett.rda`) by the tidyverts team, https://github.com/tidyverts/tsibbledata. **Downloaded 7 November 2026.** The SHA-256 of the file is in `data/SOURCE.txt`.

## Run it

```bash
cd week7/partF_bonus
pip install pyreadr          # only get_data.py needs it
python get_data.py           # re-downloads and writes data/ansett_raw.csv (as published, untouched)
python partF_real_data.py    # audit -> clean/ -> partF_decisions.md -> partF_screen.png
```

Or open `partF_real_data.ipynb` and Run All.

| File | What it is |
|---|---|
| `get_data.py` | Downloads the `.rda`, saves it as CSV; no cleaning |
| `data/ansett_raw.csv` · `data/SOURCE.txt` | The raw extract and where it came from |
| `partF_real_data.py` / `.ipynb` | Audit, cleaning, decisions table, screen |
| `partF_decisions.md` | Five decisions: what, how detected, rule, rows affected |
| `clean/ansett_clean.csv` · `clean/ansett_network_weekly.csv` | Written by the script |
| `partF_screen.png` | The screen (300 dpi) |

## The named defect

**From 16 March 1992, Economy passengers were filed as Business, on 8 of the 10 routes at once.** In one week network Business goes from 5,096 a week (Jan - early Mar average) to about 20,500 (x4.0) while Economy falls 23% and the all-class total moves only 3%. That week alone: Business +17,657, Economy -16,282. People don't upgrade overnight on eight routes together, and it fades back by late June. A by-class chart reads it as a Business boom, so those 450 rows are flagged and the screen uses all-class totals. Two other things the audit found: Business doesn't exist before 10 July 1989 (it was carved out of Economy; the total is continuous), so its 1,070 empty slots are "not offered", not missing; and the 297 zeros are all inside the Aug - Dec 1989 pilots' dispute, true zeros that are kept but never averaged.

## What the screen shows

Weekly passengers fell to nothing during the dispute and the 4-week average was back above the early-1989 level (68,426 a week) by 2 April 1990. 1991 averaged 86,635 a week, 15.5% more than 1988; 8 of the 10 routes grew, the two Gold Coast routes fell 4-14%.
