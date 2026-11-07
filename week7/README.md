# Week 7 — The dashboard: one screen, six weeks

Four unchecked files for the Federal Transit Authority, made trustworthy and turned into one screen a stranger can filter without being misled: a four-file audit with a 16-row decisions table, four charts answering four kinds of question, an interactive weekly view with its contract, the six-panel board screen with the reversal beside the headline, the note, and a real-data bonus on Ansett Airlines.

**CLO1 + CLO2 — everything from Weeks 1-6 at once.**

← [Back to the course index](../README.md)

## Run it

```bash
cd week7
python selfcheck.py                    # course self-check: toolkits + data load
python dashlib.py                      # self-test of this week's toolkit
jupyter notebook                       # Run All in partA, then partB, partC, partD
```

**Run order matters:** Task A writes `submission/clean/` (and the channel plan in `partA_audit.txt`), and Tasks B, C and D read from it.

Or run the hand-in scripts directly. They work from any folder:

```bash
python submission/partA_process.py       # audit -> submission/clean/, partA_audit.txt, partA_decisions.md
python submission/partB_charts.py        # partB_1.png .. partB_4.png
python submission/partC_interactive.py   # partC_interactive.html + partC_default.png
python submission/partD_screen.py        # partD_screen.png
```

Requires `pandas`, `numpy`, `matplotlib`, `plotly` (Task C), `jupyter`, `ipykernel`; `kaleido` only to re-export `partC_default.png`. Versions in `submission/requirements.txt`. `vizlib.py`, `tslib.py`, `geolib.py` and `dashlib.py` are the course toolkits, unchanged. The raw files in `data/` are never written to; Task A re-reads them at the end and checks they're unchanged.

## Contents

| Path | What it is |
|---|---|
| `TASKS.md` | The brief and marking guide |
| `vizlib.py` · `tslib.py` · `geolib.py` · `dashlib.py` · `selfcheck.py` | Course toolkits and self-check, unchanged |
| `data/` | `district_transit.csv`, `routes.csv`, `ridership_daily.csv`, `fare_revenue.csv`, `regions.geojson`, `DATA_DICTIONARY.md` (raw, untouched) |
| `partA_process.ipynb` | Task A: audit of all five files, the fixes, the decisions table, the channel plan, the clean files |
| `partB_charts.ipynb` | Task B: trend (on-time by mode), composition (fare shares), map (boardings per 1,000 residents), distribution (route punctuality) |
| `partC_interactive.ipynb` · `partC_contract.md` | Task C: the Plotly weekly view, tests of its controls, and the contract |
| `partD_screen.ipynb` | Task D: the six-panel screen |
| `partE_note.md` | Task E: parameters, the counterfactual, the ethics clause |
| `charts/` | Every chart (300 dpi PNG) |
| `submission/` | The hand-in, exactly the list in TASKS.md |
| `partF_bonus/` | **Bonus, kept separate:** Task F1 on real Ansett Airlines passenger data |

### `submission/` — the hand-in

| File | Task |
|---|---|
| `README.md` · `requirements.txt` | Setup: what to run, in what order, and the library versions |
| `partA_process.py` · `partA_audit.txt` · `partA_decisions.md` · `clean/` | A: script, its printed audit (with `channel_conflicts()` and `cvd_report()`), the decisions table, six cleaned CSVs written by the script |
| `partB_charts.py` · `partB_1.png` … `partB_4.png` | B: script and the four charts |
| `partC_interactive.py` · `partC_interactive.html` · `partC_default.png` · `partC_contract.md` | C: script, the interactive view, its default state, the contract |
| `partD_screen.py` · `partD_screen.png` | D: script and the 300 dpi screen |
| `partE_note.md` | E: the note |

## Self-checks

Every number in the brief is an `assert`, so a notebook stops if the cleaning is off.

| Check | Target | Mine |
|---|---|---|
| Register rows in / out | 25 / 24 | yes (D00 Capital Territory dropped: no polygon, its point is inside D17) |
| GeoJSON matched as filed / after repair | 22 / 24 | yes (`d13`, `D 20`) |
| Population / households | 57,857,000 / 8,908,512 | yes (60,747,000 with D00) |
| Register boardings | 873,564,130; 4,683 - 30,655 per 1,000; pooled 15,099 | yes (D05, D15, D23 were in thousands) |
| Concession share / road_km usable | 20.9 - 42.6, 4 repaired / 22 | yes |
| Route modes / per mode | 6 → 4; Bus 22, BRT 6, Metro 4, Ferry 4 | yes |
| Route punctuality / cost-recovery codes | 33 usable, 62.9 - 98.8 / 2 | yes |
| Routes vs register | 873,564,820, within 700 | yes (690 apart) |
| Attributed to every district | 2,704,739,571 = 3.096×; 28 multi, mean 2.56, max 4 | yes |
| Daily rows / non-ISO / fail / silent | 2,159 / 385 / 230 / 155 | yes |
| Re-submissions / rows after | 30 (Bus, May 2026) / 2,129 | yes (only 23 match on the raw text) |
| Impossible rows | 7 | yes (on time > operated; kept for boardings, out of the rate) |
| Slots / unfiled / by mode | 2,192 / 63 / Ferry 22, Bus 19, Metro 18, BRT 4 | yes |
| Longest gap / filed from 22 Sep | 14 days, Metro 9-22 Feb 2026 / 18 of 36 | yes |
| Boardings 12 months / with copies / cover | 845,531,940 / 864,127,819 (+2.20%, 2.00×) / 96.8% | yes |
| Fare rows / all rows / reconcile | 216 + 72 / 200.0% / exact | yes |
| Journeys / revenue / mean fare | 934,051,014 / 36,669,953,119 PKR / 39.3 | yes |
| Boardings ÷ journeys | 1.30 | 1.305 (rows kept), 1.301 (dropped) |
| Journeys / revenue, Apr 2025 → Aug 2026 | +12.1% / +26.9% | yes |
| Metro / Bus / BRT / Ferry journeys | +99.5% / −39.1% / +8.3% / −23.4% | yes |
| Shares Aug 2026, journeys / revenue | 49.4, 24.9, 23.5, 2.2 / 58.8, 22.9, 14.8, 3.4 | yes |
| Network on-time 2025 Q2 → 2026 Q2 | 78.87% → 80.60%, +1.73 | yes |
| Per mode | −0.85 to −1.31, all four down | yes |
| Within / mix | −1.10 / +2.82 | yes |
| First/last 3 and 6 months | +2.02 / +1.52 | yes, all modes down in both |
| r(count, pop) / r(rate, pop) | +0.945 / +0.249 | yes |
| Top 3 by count / by rate | D17, D09, D13 / D12, D21, D09 | yes, D09 on both |
| 5 most populous | 12.6% of land, 59.9% of people | yes |
| `channel_conflicts()` | no conflicts | yes (hue = mode only; mode also on shape and direct labels) |

**One choice that isn't in the brief.** Revenue per journey by mode hardly moved (Metro 49.2 PKR in both months, Bus 25.4 → 26.1), so holding each mode's April 2025 fare gives +26.3% of the +26.9% revenue growth: it's the shift to Metro, not fare rises.

## Chart analysis

**Task A — the fourteen defects.** Register: two mistyped codes (`d13`, `D 20`), the extra D00 row (a sub-area of D17), boardings in thousands for D05/D15/D23, concession share as a fraction in 4 rows, `road_km = -1` twice. Routes: `mode` typed six ways, `punctuality_pct = 999` three times, `cost_recovery_pct = 0` on two routes. Daily file: 385 day-first dates (155 of which a month-first parse would silently misread), 30 re-submitted Bus rows for May 2026, 7 rows with more on-time departures than operated, 63 unfiled mode-days (a 14-day Metro block), and Bus and Ferry stopping on 22 Sep 2026. Fare table: the "All tickets" total filed as a product, so every row sums to 200%. Each one has a rule and a count in `partA_decisions.md`; nothing missing became a zero.

**Task B — four charts.**

1. **Trend:** every mode lost about a point of punctuality between 2025 Q2 and 2026 Q2 while the network line rose 1.73 points. Don't report "improving"; report per mode.
2. **Composition:** Metro went from 27.8% to 49.4% of journeys and earns 58.8% of revenue. Revenue grew 26.9% against 12.1% for journeys because riders moved to the dearer mode, not because fares rose.
3. **Map:** boardings per 1,000 residents, Jenks 5 classes. Lashkar (D12), Ushkan (D21) and Ilyaspur (D09) lead; Qilabad, the biggest by count, is near the national 15,099.
4. **Distribution:** all 21 rated bus routes run 63-77% on time; no Metro route is under 91.5%. Real punctuality gains are in the bus network.

**Task C — the interactive view.** Chart 1 at weekly resolution in Plotly, one self-contained HTML. The wrong conclusion it makes easy is "punctuality is improving" (double-click Network in the legend and the mode lines vanish), so the reversal sits in a note outside the plot that no click or zoom removes. The 14-day Metro gap and the partial September are grey bands that can't be switched off, a mode-week needs 5 of 7 days, and there's a visible reset button.

**Task D — the screen.** Headline: *Punctuality only looks better: every mode ran less on time, and the Authority ran fewer buses.* The top-left tile gives 80.60% (+1.73 pts) with a grey arrow and the sentence that it isn't real; the panel beside it shows all four mode bars below zero and the split into −1.10 within and +2.82 mix. Then the monthly trend and the departure mix (Metro 11% → 22%, Bus 72% → 58%), then the corridor map and the fare box. Hue means mode everywhere; `channel_conflicts()` is clean.

**Task E — the note.** The count map would send the corridor to Qilabad (D17) and Mehrabad (D13), 7th and 8th per resident, and take it away from Lashkar (D12) and Ushkan (D21), the top two per resident. Ilyaspur (D09) is on both lists because it is big *and* heavily used. The rate tracks stops per resident (r = +0.98), so it shows intensive use of existing service, not unmet demand. Nothing suppressed.

**Bonus (Task F1, separate folder).** Ansett Airlines weekly passengers, 1987-1992: back above the pre-dispute level by April 1990 and 15.5% bigger in 1991 than 1988. Named defect: from 16 March 1992 Economy passengers were filed as Business on 8 of 10 routes at once (Business ×4.0 in one week, total flat).
