# Week 8 - Task F3 bonus: the leak, as a curve

How much accuracy does leaking the feature selection invent, and how does that change with the size of the study? `edalib.honest_vs_leaked()` at n = 100, 200, 400, 800, 1,600, 3,200 and 9,000, on a label with no signal (`questionnaire_arm`, randomised) and on the real one (`diagnosis`), both curves on one figure.

## Run it

```bash
cd week8
python submission/partA_process.py      # the bonus reads submission/clean/
cd partF_bonus
python partF_leak_curve.py              # ~2 minutes: 122 runs of honest_vs_leaked()
```

Or open `partF_leak_curve.ipynb` and Run All.

| File | What it is |
|---|---|
| `partF_leak_curve.py` / `.ipynb` | The runs, the figure and the paragraph |
| `partF_results.csv` | Every run: label, n, draw, chance, honest, leaked, gap |
| `partF_leak_curve.png` | Both curves, gap shaded (300 dpi) |

**Configuration** (same as Task E3): 31 numeric columns median-filled, 496 pairwise products, `SelectKBest(f_classif, k=10)`, logistic regression, `StratifiedKFold(5)` averaged over seeds 0-9. Each n below 9,000 is 10 random draws of patients (seed 8), so a single unlucky sample of 100 can't make the curve.

## What came out

| n | Random arm: honest | leaked | **gap** | Diagnosis: honest | leaked | **gap** |
|---|---|---|---|---|---|---|
| 100 | 0.516 | 0.700 | **+0.184** | 0.840 | 0.865 | **+0.026** |
| 200 | 0.506 | 0.636 | **+0.130** | 0.850 | 0.860 | **+0.009** |
| 800 | 0.498 | 0.578 | **+0.080** | 0.861 | 0.862 | **+0.001** |
| 3,200 | 0.498 | 0.535 | **+0.036** | 0.859 | 0.860 | **+0.001** |
| 9,000 | 0.495 | 0.517 | **+0.022** | 0.860 | 0.861 | **+0.001** |

(Means over the 10 draws; the full table, with 400 and 1,600, is `partF_results.csv`.)

**Why the gap collapses in one case and was never large in the other.** On the random arm all 496 columns are noise, so the ten picked are whichever lined up with these labels by luck; at 100 patients luck lines them up well, and the leaked score is that luck, tested on the rows it was found on. More patients make luck weaker, so the invented accuracy falls with n, though not to zero. On the diagnosis the strong columns (glucose, HbA1c, BMI and their products) are strong in any sample, so the selector picks almost the same ten with or without the test rows, and leaking gives it nearly nothing. Together: **a published accuracy from a small study is most inflated exactly when the true signal is weakest**, which is the memo's 66% on 200 patients.
