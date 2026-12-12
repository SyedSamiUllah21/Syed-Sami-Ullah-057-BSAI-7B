# Task B - the HbA1c imputation, priced

Written by `partB_stats.py`. HbA1c is blank or coded in 2,555 of the 9,000 clean rows, and the blanks depend on fasting glucose (mean glucose 110.10 where HbA1c is present, 90.26 where it is blank or coded; blank in 46.2% of patients at 100 mg/dL or under and 3.1% of those over 126).

| Strategy | n | mean | sd | r with glucose | mean - audit |
|---|---|---|---|---|---|
| complete-case | 6,445 | 6.650 | 0.796 | +0.9085 | +0.170 |
| mean | 9,000 | 6.650 | 0.674 | +0.7576 | +0.170 |
| median | 9,000 | 6.653 | 0.674 | +0.7552 | +0.173 |
| regression | 9,000 | 6.485 | 0.786 | +0.9337 | +0.005 |
| regression + noise | 9,000 | 6.484 | 0.805 | +0.9102 | +0.004 |
| Ministry audit |  | 6.480 | 0.810 |  | +0.000 |

**My choice: regression on `glucose_mgdl`, for the mean only.**

- Mean-imputation does not fix the bias (it fills 2,555 rows with the biased 6.65) and cuts the sd by 15% and r with glucose from +0.909 to +0.758.
- Regression on glucose (hba1c = 3.432 + 0.02923 x glucose) gives 6.485 / 0.786 against the audited 6.48 / 0.81. Assumption: the blanks are missing at random *given glucose*, and the line fitted on the tested patients holds for the untested (residual mean among tested patients under 100 mg/dL: +0.002).
- Its r of +0.934 is an artefact of putting the filled points on the line, so it is never used for a correlation. Task C's heatmap uses the un-imputed pairwise r (+0.9085).
- The 6.65 in the memo is the mean of the patients the clinics chose to test, not of the drive.
