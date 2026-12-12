# Task E - the note to the Ministry

Written by `partE_reduce.py`; every number is computed there. Data: the 9,000 cleaned patients from Task A
(synthetic course data, CDB601220 Week 8).

## What the Ministry may and may not claim

| The memo said | What the file supports |
|---|---|
| Mean HbA1c is 6.65%, so the population is pre-diabetic on average | **No.** 6.65 is the mean of the 6,445 patients the clinics chose to test; the blanks are the healthy ones (blank in 46.2% of patients with glucose of 100 or under, 3.1% over 126). Filled from glucose: **6.49%**; the Ministry's own audit: 6.48%. |
| Activity correlates positively with cholesterol (r = +0.25); review the exercise advice | **No.** Inside every area the correlation is **-0.73 to -0.75**. The +0.25 is urban patients being both more active and higher in cholesterol. Keep the leaflet. |
| 95% of the panel's variation is a single factor | **No.** That PCA was unscaled, and one column (household income in rupees) is 99.997% of the raw variance. Standardised, PC1 is 17.2% and the measured panel has four nameable components (metabolic load, blood and nutrition, kidney and liver, blood pressure). |
| The questionnaire version can be predicted at 66%, so randomisation was uneven | **No.** That number comes from choosing features on all 200 pilot rows before testing. Done properly it is **0.5275 against a chance rate of 0.5250**. The randomisation is fine. |

## E1 - the column that must not be there

`meds_dispensed` is recorded by the pharmacy after the clinician's decision. On its own it scores
0.9686 accuracy against a baseline of 0.7410; the whole 24-test lab panel scores
0.8704 (AUC 0.9260); adding `meds_dispensed` gives
0.9753 (AUC 0.9938). A screening model has to
work at the visit, before anyone has decided, and at that point this column doesn't exist. It would pass every
validation check and be useless in a clinic, which is why it's the most dangerous column in the file. It is out of every model.

## E2 - selection against extraction (5-fold CV, everything inside the pipeline, baseline 0.741)

| Model | Inputs | Accuracy | AUC |
|---|---|---|---|
| all 24 columns | 24 | 0.8704 | 0.9260 |
| SelectKBest(k=10) | 10 | 0.8707 | 0.9264 |
| LDA, 1 component | 1 | 0.8703 | 0.9242 |
| PCA, k = 2 | 2 | 0.8366 | 0.8856 |
| PCA, k = 4 (the elbow) | 4 | 0.8541 | 0.9054 |
| PCA, k = 6 | 6 | 0.8620 | 0.9179 |
| PCA, k = 10 | 10 | 0.8656 | 0.9184 |
| PCA, k = 19 (the 95% rule) | 19 | 0.8686 | 0.9226 |
| PCA, k = 24 | 24 | 0.8704 | 0.9260 |

- `VarianceThreshold(0.01)` drops nothing on standardised data and only `consent_flag` on raw data: it measures units.
- `SelectKBest` keeps both `glucose_mgdl` and `glucose_mmol` (identical scores): a filter can't see a copy.
- The 95% rule (k = 19, 0.8686) is below ten real columns; the elbow (k = 4, 0.8541) keeps
  98% of the full model from four numbers; one LDA axis (0.8703) matches all 24.

**Recommendation:** a logistic model on the measured columns, or the ten `SelectKBest` picks from the 24 (with the
derived columns removed first; on the 31-column file it would also keep `glucose_mmol`). The Ministry can act on named tests; the structure is nearly linear and there are only 24 columns for 9,000 patients.
Extraction would win with hundreds of noisy, correlated columns and few patients.

## E3 - the memo's fourth claim

Pilot cohort, 200 patients (arms 105 / 95, chance 0.5250), 31 columns expanded to 496
pairwise products, best 10 by `SelectKBest`, logistic regression, 5-fold CV over 10 seeds:

| | Honest (everything inside the pipeline) | Leaked (scaled and selected on all rows first) | Gap |
|---|---|---|---|
| 496 products, k = 10 | 0.5275 (sd 0.0372) | 0.6610 (sd 0.0195) | **+0.1335** |
| 31 columns, k = 8 | 0.4845 | 0.5580 | +0.0735 |
| all 9,000 rows, 496 products, k = 10 | 0.4951 | 0.5168 | +0.0217 |

1. **Where the 13 points came from.** With 496 noise columns, some line up with 200 random labels by luck. Shown all
   200 labels, `SelectKBest` picked the 10 that lined up best on exactly those rows, and the cross-validation then
   tested on rows the selector had already seen. Picking the best of 496 by their fit to the answers guarantees a fit
   above chance on the same answers.
2. **Why the gap shrinks with more data.** On 9,000 rows luck can't make a column line up with thousands of labels, so
   the gap falls from +0.134 to +0.022 (about 6x smaller). Leakage is largest when the sample is smallest,
   which is when a surprising number is most tempting to believe. It does not reach zero.
3. **How to catch it.** Look for any `fit` / `fit_transform` on the whole `X` before `cross_val_score`. The leaked code
   is shorter and tidier. The habit that makes it impossible: every step that learns anything goes inside one
   `Pipeline`, and only that pipeline and the raw `X` are ever passed to the cross-validation.

**Duplicates, measured.** With the 240 exact duplicate rows left in, a random forest "predicts" the random arm at
0.5366 (chance 0.5006); removed, 0.5024. The same patient in the training and the test fold is a leak too.

## My own Tasks A-D

Every fill, scale, drop, selection and PCA in Tasks A-D was fitted on all 9,000 rows. For description (the HbA1c mean,
the heatmap, the loadings) that's correct: nothing is predicted, so nothing can leak. To predict `diagnosis` for new
patients, the median and regression fills, the standardising, any selection and the PCA/LDA must move inside the
pipeline. The de-duplication, the date parsing, the code-to-missing rules and the column drops stay outside: they are
fixed rules from the dictionary and from what a living patient can have, and none of them looks at the labels.

## Parameters I chose

| Parameter | Choice | Why |
|---|---|---|
| Duplicate rule | keep the latest `visit_date` | a re-test replaces the first reading; file order is shuffled |
| HbA1c fill (for its mean) | regression on glucose | the blanks depend on glucose; matches the audit (6.485 vs 6.48) |
| Fill for PCA (D) | median, all 31 columns | the brief's reference frame, so the numbers can be checked |
| Heatmap | 24 measured columns, HbA1c not imputed | no derived twins; r with glucose stays +0.909 |
| `k` | 4, by the elbow | four nameable components; the 95% rule needs 19 |
| Map denominator | people screened | positive screens per 100 screened; the count map is a population map (r = +0.977) |
| Folds / seeds | StratifiedKFold(5, shuffle, random_state=0); seeds 0-9 in E3; permutation seed 8 | stated so every number reruns |
