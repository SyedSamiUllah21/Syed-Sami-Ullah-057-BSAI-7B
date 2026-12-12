# Week 8 — The wide file: preprocessing, EDA & dimensionality reduction

Three unchecked files from the Federal Ministry of Health's screening drive (9,300 rows × 48 columns, plus two registers), made trustworthy and then used to refute the departed analyst's four-claim memo: a three-file audit with a 34-row decisions table, a statistics table with the HbA1c imputation priced, four EDA figures with the activity-cholesterol reversal drawn, PCA by hand and on the panel, the after-the-outcome column and the leak measured, and a bonus on the leak as a curve.

**CLO1 + CLO2.**

← [Back to the course index](../README.md)

## Run it

```bash
cd week8
python selfcheck.py                    # course self-check: toolkits + data load
python edalib.py                       # self-test of this week's toolkit
jupyter notebook                       # Run All in partA, then partB, partC, partD_pca_byhand, partD_pca, partE
```

**Run order matters:** Task A writes `submission/clean/`, and every other part (and the bonus) reads from it.

Or run the hand-in scripts directly. They work from any folder:

```bash
python submission/partA_process.py       # audit -> submission/clean/, partA_audit.txt, partA_decisions.md
python submission/partB_stats.py         # partB_stats.csv, partB_imputation.md (+ png)
python submission/partC_figures.py       # partC_1.png .. partC_4.png
python submission/partD_pca_byhand.py    # the ten steps, checked three ways
python submission/partD_pca.py           # partD_scree.png, partD_scores.png, partD_loadings.md
python submission/partE_reduce.py        # partE_scores.png, partE_note.md
```

Requires `pandas`, `numpy`, `matplotlib`, `scipy`, `scikit-learn` (Task E; also the D1 cross-check), `jupyter`, `ipykernel`. Versions in `submission/requirements.txt`. `vizlib.py`, `geolib.py`, `dashlib.py` and `edalib.py` are the course toolkits, unchanged. The raw files in `data/` are never written to; Task A hashes them before and after.

## Contents

| Path | What it is |
|---|---|
| `TASKS.md` | The brief and marking guide |
| `vizlib.py` · `geolib.py` · `dashlib.py` · `edalib.py` · `selfcheck.py` | Course toolkits and self-check, unchanged |
| `data/` | `screening_panel.csv`, `lab_batches.csv`, `district_health.csv`, `pca_five.csv`, `regions.geojson`, `DATA_DICTIONARY.md` (raw, untouched) |
| `partA_process.ipynb` | Task A: audit of all three files, every fix with its rule, the decisions table, the clean files |
| `partB_stats.ipynb` | Task B: statistics table, codes left in vs out, the missingness mechanism, the HbA1c fills priced |
| `partC_figures.ipynb` | Task C: distribution (CRP), relationship + reversal (activity vs cholesterol), heatmap (24 columns), map (positive rate) |
| `partD_pca_byhand.ipynb` | Task D1: the ten steps on five patients, with the arithmetic |
| `partD_pca.ipynb` | Task D2 + D3: the memo's unscaled PCA, then the 24-column PCA, scree, loadings, scores |
| `partE_reduce.ipynb` | Task E: `meds_dispensed`, selection vs extraction, the leak |
| `charts/` | Every chart (300 dpi PNG) |
| `submission/` | The hand-in, exactly the list in TASKS.md |
| `partF_bonus/` | **Bonus, kept separate:** Task F3, the leak as a curve |

### `submission/` — the hand-in

| File | Task |
|---|---|
| `README.md` · `requirements.txt` | Setup: what to run, in what order, and the library versions |
| `partA_process.py` · `partA_audit.txt` · `partA_decisions.md` · `clean/` | A: script, its printed audit, 34 decisions, four CSVs written by the script |
| `partB_stats.py` · `partB_stats.csv` · `partB_imputation.md` | B: script, the 25-column table with my call per column, the imputation priced (+ `partB_imputation.png`) |
| `partC_figures.py` · `partC_1.png` … `partC_4.png` | C: script and the four figures |
| `partD_pca_byhand.ipynb` (+ `.py`) | D1: the ten steps |
| `partD_pca.py` · `partD_scree.png` · `partD_scores.png` · `partD_loadings.md` | D2 + D3 |
| `partE_reduce.py` · `partE_note.md` | E: script and the note to the Ministry (+ `partE_scores.png`) |

## Self-checks

Every number in the brief is an `assert`, so a notebook stops if the cleaning is off.

| Check | Target | Mine |
|---|---|---|
| Panel rows / distinct `patient_id` | 9,300 / 9,000 | yes |
| Exact duplicates / repeated-key rows / conflicting keys | 240 / 600 (300 surplus) / 60 | yes; latest `visit_date` kept (file order would pick the wrong visit for 30 of the 60) |
| Text / numeric columns | 14 / 34 | yes (`assay_counts_raw` is the one with commas) |
| Spellings: sex / smoking / diet / code / name | 8 / 12 / 6 / 26 / 62 | yes |
| `insurance` NaN = literal "N/A" | 338 = 338, 0 empty | yes, kept as a category |
| Blanks: hba1c / activity / insurance / bmi / albumin | 2,381 / 444 / 338 / 218 / 154 | yes |
| Codes: hba1c −1 / vitd 9999 / ferritin −9 / age 999 / age 0 / sbp 0 | 265 / 100 / 74 / 42 / 15 / 12 | yes |
| HbA1c unusable | 2,646 = 28.5% | yes |
| dbp ≥ sbp / bmi outside 12–70 / age band wrong | 62 / 44 / 159 of 9,243 | yes (50 BP rows were swapped columns) |
| Dates ISO / dd/mm / fail month-first / silently accepted | 8,767 / 533 / 339 / 194 | yes (179 land on a different day, 15 have day = month) |
| Unknown batches / panel↔register as filed / repaired | 135 rows, 7 ids / 8,600 / 9,300 | yes |
| Lab rows / ids / late calibration / machines | 39 / 38 / 1 / 6 → 4 | yes (B008 twice, B005 calibrated 2027) |
| Register rows / population | 25 → 24 / 57,857,000 (60,747,000 with D00) | yes |
| Constant / near-constant / pairs > 0.95 / > 0.80 / dependent | 1 / 1 (6 rows) / 2 / 5 / 6 in 2 sets | yes |
| After clean: rows, F/M, smoking, prevalence | 9,000; 4,604/4,396; 5,221/2,062/1,717; 0.2590 (0.2584 as filed) | yes |
| Skewed top 5 / median+IQR columns | crp 3.36 … tsh 1.55 / 7 of 25 | yes |
| Means with code in / out: hba1c, vitd, age | 6.358/6.650, 128.23/20.94, 48.48/44.24 | yes (vitd 20.98 once 15 negatives go too) |
| HbA1c blank % by glucose | 46.2 / 12.7 / 3.1 | yes |
| HbA1c complete / mean / median / regression | 6.650 / 6.650 / 6.653 / 6.485; sd 0.796 / 0.674 / 0.674 / 0.786 | yes |
| r(activity, cholesterol) pooled / within | +0.2518 / −0.7264 to −0.7510 (−0.7397 weighted) | yes |
| CRP fences IQR / z / both | 520 / 161 / 161 | yes |
| r(diag, meds) / r(diag, arm) | +0.9204 / −0.0008 | yes |
| Map: pooled rate, r(count, pop), r(rate, pop) | 25.93%; +0.9766; −0.0592 | yes |
| Top 3 by count / by rate / overlap | D17, D09, D24 / D04, D07, D01 / 0 | yes |
| D1: λ, w, scores, EVR | 1.9 / 0.1, (0.707, 0.707), 0.95 / 0.05 | yes, three ways |
| D2 unscaled PC1 / income share / standardised PC1 | 99.997% / 99.9968% / 17.15% | yes (17.155%) |
| D3 scree PC1–PC5 | 17.9, 14.0, 12.2, 8.6, 4.9 | 17.95, 14.0, 12.2, 8.6, 4.9 |
| k for 80 / 90 / 95% / elbow | 12 / 17 / 19 / 4 | yes |
| Baseline / meds alone / 24 cols / + meds | 0.741 / 0.9686 / 0.8707 / 0.9753 (AUC 0.9938) | yes (24 cols 0.8704: fold seed) |
| KBest / LDA / PCA 4 / PCA 19 | 0.8708 / 0.8701 / 0.8537 / 0.8686 | within 0.001 |
| Leak, pilot: chance / honest / leaked / gap | 0.5250 / 0.5275 / 0.6610 / +0.1335 | exact |
| Leak, no products k = 8 | 0.4845 / 0.5580 / +0.0735 | exact |

**Small differences I didn't hide.** My complete-row count before filling is 5,694 against the brief's 5,679 (my cleaning rules leave a slightly different set of rows complete), so the complete-rows PC1 is 17.61% against 17.59%. `r(sbp, dbp)` is 0.9231 against 0.9232. PCA 2-D distance fidelity is +0.687 against +0.695. Model scores differ by up to 0.001 because of the fold assignment.

**Choices that aren't in the brief.** I set 16 negative vitamin-D values and one negative HDL to missing (a negative concentration is impossible; `code_scan()` can't see them). I swap the 50 diastolic-above-systolic rows back instead of blanking them, because in those rows the two readings average exactly like the other column. And I checked `missingness_report()`'s verdicts with a permutation test, because taking the biggest `d` out of 25 columns flags small columns by chance.

## Chart analysis

**Task A — the audit.** Register: `d13` / `D 20` typed wrong and the D00 Capital Territory row (inside D17). Lab register: B008 filed twice, six spellings of four analysers, B005 calibrated in 2027. Panel: 533 day-first dates (194 a month-first parse would accept silently), 240 re-submitted rows and 60 earlier visits, `assay_counts_raw` as text, eight spellings of sex and twelve of smoking, 62 of district names, operator codes in five columns, 50 swapped BP rows, impossible BMIs and negative concentrations, 159 wrong age bands, 7 unknown batches, `insurance` "N/A" as a form answer, a constant `panel_version`, a 6-row `consent_flag`, six columns in two exactly dependent sets, three instrument columns, a rupee column, and an after-the-outcome column. Each has a rule and a count in `partA_decisions.md`.

**Task B — the statistics.** Seven of the 25 columns are past |skew| = 1 and get a median beside the mean. The one place I overrule `stat_table()` is HbA1c: no skew, but its 6.65 is the mean of the patients the clinics chose to test. Its blanks depend on fasting glucose (46.2% blank at 100 mg/dL or under, 3.1% over 126). Mean-filling leaves 6.65 and cuts the sd 15% and r with glucose from +0.909 to +0.758; regression on glucose gives 6.485 against the audited 6.48. My choice: the regression fill, for the mean only.

**Task C — four figures.**

1. **Distribution:** CRP's long tail. The IQR fence flags 520 patients, the z rule 161; the box plot hides the shape. CRP is reported as a median and the tail is kept.
2. **Relationship:** activity vs cholesterol is −0.73 to −0.75 in every area and +0.25 pooled. The pooled line is the gap between urban and rural; the leaflet stays.
3. **Heatmap:** 24 measured columns, lower triangle, clustered; four blocks and 65% of pairs under 0.1. Derived columns left out, HbA1c not imputed.
4. **Map:** positive screens per 100 screened. Dirgah, Gulrez and Ashkan lead; the count map's top three (Qilabad, Ilyaspur, Zhobara) are mid-scale, and the two lists share no district.

**Task D — PCA.** By hand: λ = 1.9 and 0.1, EVR 0.95 / 0.05, matching `edalib` and `sklearn`. The memo's 95% is an unscaled PCA where household income in rupees is 99.997% of the variance. On the 24 standardised measured columns the elbow is at k = 4 (52.7%), and the four components are metabolic load (with HDL opposite), blood and nutrition, kidney and liver, and blood pressure. My k = 4; the 95% rule would need 19.

**Task E — the honest number.** `meds_dispensed` alone scores 0.969 against a 0.741 baseline because the pharmacy fills it after the diagnosis; it's out. Ten real columns (0.871) beat PCA at k = 19 (0.869); one LDA axis (0.870) matches all 24; k = 4 keeps 98%. The memo's 66% on the questionnaire arm reproduces exactly as a leak (0.661); done honestly it's 0.5275 against a chance of 0.5250.

**Bonus (Task F3, separate folder).** The leak as a curve: on the random arm the gap is +0.184 at 100 patients and +0.022 at 9,000; on the real diagnosis it is +0.026 at 100 and nothing after 400. A small study's accuracy is most inflated when the real signal is weakest.
