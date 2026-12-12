# Week 8 - the wide file - Syed Sami Ullah (BSAI-7B)

Put this folder next to the course's `data/` and toolkits (inside `week8/` or `week8/assignments/`). No absolute paths; libraries and versions in `requirements.txt`. Seeds: CV folds `random_state=0`, leak runs seeds 0-9, permutation checks and draws seed 8.

Run in this order, from any folder:

1. `python partA_process.py` - reads the 3 raw CSVs + GeoJSON, prints the audit, writes `clean/` (4 CSVs), `partA_audit.txt` and `partA_decisions.md` (34 decisions). Raw files are hashed before and after: never written to.
2. `python partB_stats.py` - writes `partB_stats.csv` (25 columns, which average to quote and why), `partB_imputation.md` (HbA1c fills priced) and `partB_imputation.png`.
3. `python partC_figures.py` - writes `partC_1.png` (distribution), `partC_2.png` (the reversal), `partC_3.png` (heatmap), `partC_4.png` (map).
4. `python partD_pca_byhand.py` - the ten-step derivation (also as `partD_pca_byhand.ipynb` with the arithmetic); `python partD_pca.py` - writes `partD_scree.png`, `partD_scores.png`, `partD_loadings.md`.
5. `python partE_reduce.py` - writes `partE_scores.png` and `partE_note.md` (needs scikit-learn).

Every self-check number in TASKS.md is an `assert`, so a script stops if a number is off. Bonus (Task F3) is in `../partF_bonus/`.
