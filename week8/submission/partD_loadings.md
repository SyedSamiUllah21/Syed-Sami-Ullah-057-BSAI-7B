# Task D3 - what the four components are made of

Written by `partD_pca.py`. PCA on 9,000 patients x 24 measured columns, blanks median-filled, every column standardised. Signs are arbitrary in any PCA; here each component's largest loading is made positive. **My k = 4, by the elbow rule** (the 95% rule would need 19).

| Component | % of variance | Five largest loadings | My name |
|---|---|---|---|
| **PC1** | 18.0 | glucose_mgdl +0.41, bmi +0.38, trig_mgdl +0.36, hdl_mgdl -0.35, hba1c_pct +0.35 | Metabolic load, HDL running opposite |
| **PC2** | 14.0 | vitd_ngml +0.43, hb_gdl +0.43, platelets_k +0.42, ferritin_ngml +0.42, albumin_gdl +0.37 | Blood and nutrition reserve |
| **PC3** | 12.2 | creatinine_mgdl +0.47, ast_u +0.46, alt_u +0.38, potassium_mmol +0.27, wbc_k +0.27 | Kidney and liver strain |
| **PC4** | 8.6 | dbp_mmhg +0.58, sbp_mmhg +0.56, pulse_bpm +0.40, age_years +0.24, trig_mgdl -0.15 | Blood pressure and resting pulse |

Reading them:

- **PC1** is glucose, BMI, triglycerides and HbA1c rising together while **HDL falls** (-0.35). A negative loading is not a small one: PC1 is the metabolic-syndrome pattern, and HDL is in it the other way round.
- **PC2** is vitamin D, haemoglobin, platelets, ferritin and albumin: how well-nourished and well-stocked the blood is.
- **PC3** is creatinine with the two liver enzymes, plus potassium and white cells: organ strain.
- **PC4** is systolic, diastolic and pulse, with age: blood pressure.

PCA was never told which columns belong together. It found four clinically coherent groups from the correlations alone.

## All 24 loadings

| column | PC1 | PC2 | PC3 | PC4 |
|---|---|---|---|---|
| `age_years` | +0.074 | -0.012 | -0.065 | +0.243 |
| `activity_score` | +0.019 | -0.002 | +0.000 | -0.000 |
| `bmi` | +0.384 | +0.005 | -0.143 | -0.137 |
| `sbp_mmhg` | +0.205 | -0.005 | -0.148 | +0.564 |
| `dbp_mmhg` | +0.166 | -0.004 | -0.130 | +0.585 |
| `pulse_bpm` | +0.052 | +0.007 | -0.060 | +0.401 |
| `glucose_mgdl` | +0.410 | +0.003 | -0.161 | -0.124 |
| `hba1c_pct` | +0.346 | -0.002 | -0.148 | -0.126 |
| `chol_total_mgdl` | +0.197 | -0.003 | +0.054 | -0.042 |
| `hdl_mgdl` | -0.351 | -0.008 | +0.125 | +0.144 |
| `trig_mgdl` | +0.364 | +0.008 | -0.133 | -0.151 |
| `creatinine_mgdl` | +0.126 | -0.017 | +0.474 | +0.059 |
| `hb_gdl` | +0.004 | +0.433 | +0.027 | -0.003 |
| `wbc_k` | +0.074 | +0.294 | +0.274 | +0.055 |
| `platelets_k` | +0.004 | +0.422 | +0.008 | -0.001 |
| `alt_u` | +0.253 | -0.021 | +0.383 | +0.011 |
| `ast_u` | +0.126 | -0.025 | +0.465 | +0.071 |
| `tsh_miu` | +0.009 | +0.224 | -0.006 | -0.002 |
| `crp_mgl` | +0.281 | -0.011 | +0.124 | -0.079 |
| `vitd_ngml` | +0.002 | +0.434 | +0.017 | +0.004 |
| `ferritin_ngml` | +0.000 | +0.416 | +0.024 | +0.021 |
| `albumin_gdl` | -0.050 | +0.368 | -0.207 | -0.035 |
| `sodium_mmol` | +0.065 | -0.009 | +0.226 | +0.056 |
| `potassium_mmol` | +0.065 | -0.011 | +0.275 | +0.051 |
