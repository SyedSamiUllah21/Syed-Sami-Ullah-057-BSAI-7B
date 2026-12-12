# %% [markdown]
# # Week 8 - Task E: reduce, select, and report an honest number
#
# 1. **E1** - the column that must not be there (`meds_dispensed`).
# 2. **E2** - selection against extraction on the same columns and the same folds, and a recommendation.
# 3. **E3** - the memo's fourth claim ("66% accuracy predicting the questionnaire version"), refuted with `honest_vs_leaked()`.
#
# Every model score here comes from a pipeline where the imputer, the scaler, the selector and the PCA are **inside** the cross-validation, and every score has its baseline beside it. Folds: `StratifiedKFold(5, shuffle=True, random_state=0)`. Reads `submission/clean/`. Writes `partE_scores.png` and `partE_note.md`.

# %%
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

warnings.filterwarnings("ignore")

try:
    HERE = Path(__file__).resolve().parent      # running as submission/partE_reduce.py
    IN_NOTEBOOK = False
except NameError:
    HERE = Path.cwd() / "submission"            # running the notebook from week8/
    IN_NOTEBOOK = True
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_root(start):
    for cand in (start.parent, start, start.parent / "assignments", start / "assignments"):
        if (cand / "data" / "screening_panel.csv").exists() and (cand / "edalib.py").exists():
            return cand
    raise SystemExit("Can't find data/ and the toolkits. Put this folder next to them (see README).")


ROOT = find_root(HERE)
sys.path.insert(0, str(ROOT))
import edalib as el
import vizlib as vl

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA, OUT, CLEAN = ROOT / "data", HERE, HERE / "clean"
CHARTS = HERE.parent / "charts" if (HERE.parent / "charts").exists() else None
if not (CLEAN / "screening_clean.csv").exists():
    raise SystemExit("Run partA_process.py first: it writes clean/.")
assert el.has_sklearn()
vl.style_defaults()
P = vl.PALETTE
pd.set_option("display.width", 170)
SEED = 0


def show():
    plt.show() if IN_NOTEBOOK else plt.close("all")


def export(fig, name, note):
    note = "\n".join(textwrap.wrap(note, width=int(fig.get_figwidth() * 17)))
    vl.save_fig(fig, OUT / name, note=note)
    if CHARTS is not None:
        fig.savefig(CHARTS / name, dpi=300, bbox_inches="tight", facecolor="white")


panel = pd.read_csv(CLEAN / "screening_clean.csv", parse_dates=["visit_date"])
kinds = pd.read_csv(CLEAN / "column_kinds.csv")
NUM31 = kinds.column[kinds.numeric_31].tolist()
CORE24 = kinds.column[kinds.core_24].tolist()
y = panel.diagnosis.to_numpy()
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def score(model, X, yy=y):
    r = cross_validate(model, X, yy, cv=CV, scoring=["accuracy", "roc_auc"])
    return round(float(r["test_accuracy"].mean()), 4), round(float(r["test_roc_auc"].mean()), 4)


def pipe(*steps):
    """median imputer and scaler always INSIDE the pipeline, so each fold learns them from its own training rows"""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *steps, LogisticRegression(max_iter=5000))


baseline = round(max(y.mean(), 1 - y.mean()), 4)
print(f"label: diagnosis, prevalence {y.mean():.4f}; majority-class baseline accuracy {baseline:.4f}")
assert baseline == 0.7410

# %% [markdown]
# ## E1 · The column that must not be there

# %%
e1 = pd.DataFrame({
    "majority class (always 'negative')": (baseline, 0.5),
    "meds_dispensed alone": score(make_pipeline(LogisticRegression()), panel[["meds_dispensed"]]),
    "24 core columns": score(pipe(), panel[CORE24]),
    "24 core columns + meds_dispensed": score(pipe(), panel[CORE24 + ["meds_dispensed"]]),
}, index=["accuracy", "AUC"]).T
assert abs(e1.loc["meds_dispensed alone", "accuracy"] - 0.9686) < 1e-4
assert abs(e1.loc["24 core columns", "accuracy"] - 0.8707) < 0.001 and abs(e1.loc["24 core columns", "AUC"] - 0.9260) < 0.001
assert abs(e1.loc["24 core columns + meds_dispensed", "accuracy"] - 0.9753) < 0.001 and abs(e1.loc["24 core columns + meds_dispensed", "AUC"] - 0.9938) < 0.001
e1

# %% [markdown]
# A single 0/1 column (0.969) beats the whole 24-test lab panel (0.870). No blood test is that good; a column is that good only when it was *caused by* the thing being predicted. `meds_dispensed` is filled in by the pharmacy at the end of the visit, after the clinician has decided, so it is the decision written down a second time. The two disagree on only 283 of 9,000 patients.
#
# The model's job is to say, **at the screening visit, before anyone has decided**, which patients are likely to screen positive. At that moment `meds_dispensed` doesn't exist. A model with it scores 0.975 (AUC 0.994) in testing and is useless in a clinic, because the input it leans on arrives after the answer. That makes it the most dangerous column in the file, not the best one: it would pass every validation check while predicting the past. **It is removed from every model below.**
#
# ## E2 · Selection against extraction
#
# First the four selection tools on the 31 numeric columns (median-filled, as in D2), to see what each one actually does.

# %%
X31 = panel[NUM31].fillna(panel[NUM31].median())
vt_std = VarianceThreshold(0.01).fit(StandardScaler().fit_transform(X31))
with_consent = X31.assign(consent_flag=panel.consent_flag)
vt_raw = VarianceThreshold(0.01).fit(with_consent)
dropped_raw = [c for c, k in zip(with_consent.columns, vt_raw.get_support()) if not k]
print(f"VarianceThreshold(0.01) on standardised data: drops {int((~vt_std.get_support()).sum())} of 31 (every variance is 1)")
print(f"VarianceThreshold(0.01) on raw data (+ consent_flag): drops {dropped_raw}, variance {panel.consent_flag.var():.6f}")
assert int((~vt_std.get_support()).sum()) == 0 and dropped_raw == ["consent_flag"]
cc = el.constant_columns(panel, NUM31 + ["consent_flag"])
print("constant_columns() (scale-free):", cc.loc[cc.near_constant, "column"].tolist())

tw = el.twin_columns(panel, NUM31)
partners = sorted({c for a, b, _ in tw["pairs"] for c in (a, b)})
print(f"correlation filter |r| > 0.95, columns with a partner: {partners}")
assert set(partners) == {"glucose_mgdl", "glucose_mmol", "chol_total_mgdl", "ldl_calc_mgdl"}

kb = SelectKBest(f_classif, k=10).fit(X31, y)
kept = [c for c, k in zip(NUM31, kb.get_support()) if k]
print(f"SelectKBest(f_classif, k=10) keeps: {kept}")
assert set(kept) == {"bmi", "sbp_mmhg", "dbp_mmhg", "glucose_mgdl", "glucose_mmol", "hba1c_pct", "hdl_mgdl", "trig_mgdl", "crp_mgl", "age_years"}
f = pd.Series(kb.scores_, index=NUM31)
print(f"   F for glucose_mgdl {f.glucose_mgdl:,.1f} and glucose_mmol {f.glucose_mmol:,.1f}: scored one at a time, the twins tie")

# %% [markdown]
# Two findings:
#
# - **`VarianceThreshold` is a unit trap.** On standardised data it can never drop anything (every variance is 1). On raw data it drops `consent_flag` only because a 0/1 column has a small variance in its own units. `constant_columns()` (coefficient of variation and the share of the top value) finds the same column without depending on units.
# - **`SelectKBest` keeps both glucose columns**: it scores each column on its own, and a column and its copy get the same score. A filter cannot see redundancy. That's the one job selection can't do and extraction (PCA, LDA) can, because extraction works on the correlations *between* columns.
#
# Now the scores: same 24 core columns, same five folds, every step inside the pipeline.

# %%
rows = {"all 24 columns": score(pipe(), panel[CORE24]),
        "SelectKBest(k=10)": score(pipe(SelectKBest(f_classif, k=10)), panel[CORE24]),
        "LDA, 1 component": score(pipe(LDA(n_components=1)), panel[CORE24])}
for k in (2, 4, 6, 10, 19, 24):
    tag = {4: " (the elbow)", 19: " (the 95% rule)"}.get(k, "")
    rows[f"PCA, k = {k}{tag}"] = score(pipe(PCA(n_components=k)), panel[CORE24])
e2 = pd.DataFrame(rows, index=["accuracy", "AUC"]).T
e2["share of all-24 accuracy"] = (e2.accuracy / e2.loc["all 24 columns", "accuracy"]).round(3)
e2["inputs to the model"] = [24, 10, 1, 2, 4, 6, 10, 19, 24]
brief = {"all 24 columns": (0.8707, 0.9260), "SelectKBest(k=10)": (0.8708, 0.9264), "LDA, 1 component": (0.8701, 0.9242),
         "PCA, k = 2": (0.8360, 0.8854), "PCA, k = 4 (the elbow)": (0.8537, 0.9053), "PCA, k = 6": (0.8613, 0.9178),
         "PCA, k = 10": (0.8656, 0.9183), "PCA, k = 19 (the 95% rule)": (0.8686, 0.9226), "PCA, k = 24": (0.8708, 0.9260)}
for k_, (a, b) in brief.items():
    assert abs(e2.loc[k_, "accuracy"] - a) < 0.0012 and abs(e2.loc[k_, "AUC"] - b) < 0.001, (k_, e2.loc[k_].tolist())
print(f"baseline {baseline}")
e2

# %% [markdown]
# My scores agree with the brief's to within 0.001 (fold assignment differs slightly); the order of every row is the same.

# %%
pca_k = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 19, 24]
curve = [score(pipe(PCA(n_components=k)), panel[CORE24])[0] for k in pca_k]
fig, ax = plt.subplots(figsize=(8.4, 4.6))
ax.plot(pca_k, curve, color=P["series"][0], marker="o", ms=4.5, label="PCA, k components")
full24 = e2.loc["all 24 columns", "accuracy"]
ax.axhline(full24, color=P["ink"], lw=1.1, ls="--")
ax.annotate(f"all 24 columns {full24:.3f}", (24.4, full24), xytext=(4, 6), textcoords="offset points", fontsize=8.3, color=P["ink"])
ax.axhline(baseline, color=P["ink_soft"], lw=1.1)
ax.annotate(f"baseline: always 'negative' {baseline:.3f}", (24.4, baseline), xytext=(4, 6), textcoords="offset points",
            fontsize=8.3, color=P["ink_soft"])
kb_acc, lda_acc = e2.loc["SelectKBest(k=10)", "accuracy"], e2.loc["LDA, 1 component", "accuracy"]
ax.plot(10, kb_acc, marker="s", ms=8, color=P["series"][2], ls="", label="SelectKBest, 10 real columns", zorder=5)
ax.plot(1, lda_acc, marker="D", ms=8, color=P["series"][1], ls="", label="LDA, 1 component", zorder=5)
ax.annotate(f"SelectKBest, 10 columns\n{kb_acc:.3f}", (10, kb_acc), xytext=(0, 10), textcoords="offset points",
            ha="center", fontsize=8.3, color=P["series"][2])
ax.annotate(f"LDA, 1 axis\n{lda_acc:.3f}", (1, lda_acc), xytext=(10, 2), textcoords="offset points",
            ha="left", va="center", fontsize=8.3, color=P["series"][1])
for k, tag in [(4, "elbow"), (19, "95% rule")]:
    v_ = curve[pca_k.index(k)]
    ax.annotate(f"k = {k} ({tag})\n{v_:.3f}", (k, v_), xytext=(14, -30), textcoords="offset points", ha="left",
                fontsize=8.3, color=P["series"][0], arrowprops=dict(arrowstyle="-", lw=0.6, color=P["series"][0]))
ax.set_xlim(0, 34)
ax.set_ylim(0.70, 0.90)
ax.set_xticks([1, 4, 6, 10, 15, 19, 24])
ax.set_xlabel("number of inputs the model sees")
ax.set_ylabel("5-fold CV accuracy (mean)")
ax.set_title("Four PCA components get 98% of the full model; one LDA axis gets all of it", fontsize=11.5)
ax.legend(loc="lower right", fontsize=8.5)
export(fig, "partE_scores.png", "Source: synthetic course data, CDB601220 Week 8, cleaned panel, 9,000 patients, label = diagnosis (prevalence 0.259). "
       "Logistic regression; median imputer, scaler, selector and PCA all fitted inside each training fold; "
       "StratifiedKFold(5, shuffle=True, random_state=0). Line chart, so the y axis does not start at 0; the baseline is drawn. Chart: Syed Sami Ullah.")
show()

# %% [markdown]
# **What this chart shows.** PCA climbs fast to k = 4 (0.854) and then crawls; the 95% rule's 19 components (0.869) still sit below ten real columns picked by `SelectKBest` (0.871). One LDA axis (0.870) is level with all 24 columns. Everything is far above the 0.741 baseline.
#
# **My recommendation for the Ministry: selection, a logistic model on the measured columns (or the 10 that `SelectKBest` picks from the 24 inside the pipeline). On the 31-column file it would also have kept `glucose_mmol`, which is `glucose_mgdl` again, so the derived columns have to be gone before any filter runs.**
#
# - **The 95% rule is neither free nor best.** k = 19 scores 0.869, below ten real columns, and throws away the ability to say which test drove a prediction.
# - **The elbow was a better buy.** k = 4 keeps 98% of the full model's accuracy from 4 numbers, and Task D gave each a name. If the Ministry wants a short risk *summary*, that's the one.
# - **LDA does it in one number.** With two classes, LDA has exactly one axis, and it scores 0.870, within 0.001 of all 24. PCA asks where the patients are most spread out; LDA asks where positives and negatives are most separated, and here that was the right question.
# - **Why selection wins here, and when it wouldn't:** a clinician can act on "glucose and BMI are high", not on "component 3 is +1.2", and the structure is nearly linear with only 24 columns for 9,000 patients. Extraction would win if there were hundreds of noisy, strongly correlated columns (a gene panel, a spectrum) with few patients, where averaging many weak columns into a component cancels their noise and a filter would keep near-copies.
#
# *(t-SNE: I didn't run it. Nothing here needed a picture of clusters, and the brief's own check shows t-SNE draws tidy blobs from pure noise.)*
#
# ### Where the duplicates matter
#
# Task A said de-duplicating moves the prevalence by only 0.06 points. Here's a place it matters: with the 240 byte-identical rows left in, a patient can sit in both the training and the test fold, and a flexible model just remembers them. Tested on the random questionnaire arm (true accuracy: chance):

# %%
raw = pd.read_csv(DATA / "screening_panel.csv")
for c, code in [("hba1c_pct", -1), ("vitd_ngml", 9999), ("ferritin_ngml", -9), ("age_years", 999), ("age_years", 0), ("sbp_mmhg", 0)]:
    raw.loc[raw[c] == code, c] = np.nan
dup_rows = []
for name, d in [("as filed, duplicates in (9,300)", raw), ("exact duplicates removed (9,060)", raw.drop_duplicates())]:
    for mname, m in [("random forest", RandomForestClassifier(200, random_state=SEED, n_jobs=-1))]:
        p_ = make_pipeline(SimpleImputer(strategy="median"), m)
        acc = cross_val_score(p_, d[CORE24], d.questionnaire_arm, cv=CV).mean()
        dup_rows.append({"rows": name, "model": mname, "accuracy on a coin flip": round(float(acc), 4),
                         "chance": round(float(max(d.questionnaire_arm.mean(), 1 - d.questionnaire_arm.mean())), 4)})
dup = pd.DataFrame(dup_rows)
assert dup.loc[0, "accuracy on a coin flip"] > dup.loc[1, "accuracy on a coin flip"] + 0.02
dup

# %% [markdown]
# With the duplicates in, the forest "predicts" a coin flip about 3 points above chance, from 240 rows out of 9,300. Remove them and it's at chance. So the de-duplication matters exactly where rows are split into train and test.
#
# ## E3 · The memo's fourth claim
#
# The specified configuration: the pilot cohort (200 rows after cleaning), the 31 numeric columns median-filled (medians from the 9,000 cleaned rows, as in D2; a median doesn't look at the label, so it can't leak the arm), all 496 pairwise products, `SelectKBest(f_classif, k=10)`, logistic regression, `StratifiedKFold(5, shuffle=True)` averaged over `random_state` 0-9.

# %%
pilot = panel.cohort == "pilot"
Xp = X31[pilot].to_numpy()
yp = panel.questionnaire_arm[pilot].to_numpy()
print(f"pilot rows {pilot.sum()}, arm balance {np.bincount(yp).tolist()}, chance {max(yp.mean(), 1 - yp.mean()):.4f}")
hl = el.honest_vs_leaked(Xp, yp, k=10)
hl8 = el.honest_vs_leaked(Xp, yp, k=8, interactions=False)
e3 = pd.DataFrame([hl, hl8], index=["496 products, k = 10", "31 columns, no products, k = 8"])[
    ["n", "p_in", "p_expanded", "k", "chance", "honest_mean", "honest_sd", "leaked_mean", "leaked_sd", "gap"]]
assert pilot.sum() == 200 and np.bincount(yp).tolist() == [105, 95] and hl["p_expanded"] == 496
assert (hl["chance"], hl["honest_mean"], hl["honest_sd"], hl["leaked_mean"], hl["leaked_sd"], hl["gap"]) == (0.525, 0.5275, 0.0372, 0.661, 0.0195, 0.1335)
assert (hl8["honest_mean"], hl8["leaked_mean"], hl8["gap"]) == (0.4845, 0.558, 0.0735)
e3

# %%
full = el.honest_vs_leaked(X31.to_numpy(), panel.questionnaire_arm.to_numpy(), k=10)
print(f"same configuration on all 9,000 rows: chance {full['chance']:.4f}, honest {full['honest_mean']:.4f}, "
      f"leaked {full['leaked_mean']:.4f}, gap {full['gap']:+.4f}  ({hl['gap'] / full['gap']:.1f}x smaller than at n = 200)")
assert full["gap"] < hl["gap"] / 4

# %% [markdown]
# **The leaked version reproduces the memo's 66% (0.661). The honest version gives 0.5275 against a chance rate of 0.5250: chance, to three decimals.** The randomisation was fine.
#
# 1. **Where the 13 points came from.** Nothing in those 200 patients predicts the arm, but with 496 noise columns some will line up with the 200 labels by luck. In the leaked version `SelectKBest` was shown all 200 labels and picked the 10 columns that happened to line up best *on those exact rows*; the cross-validation then tested on rows the selector had already seen. Choosing the best 10 of 496 by their fit to the answers guarantees a fit above chance on those same answers, so the 0.661 measures the selection, not the patients.
# 2. **Why the gap shrinks as the data grows.** With 9,000 rows a column has to line up with the labels across thousands of patients to look good, and luck can't do that as well, so the best-of-496 by chance is much weaker: the gap falls from +0.134 to +0.022, about a sixth (the brief says roughly a fifth). The uncomfortable part is that leakage is largest exactly when the sample is smallest (a 200-patient pilot), which is when a surprising number is most tempting to believe. It doesn't reach zero, though: even at 9,000 the leaked score sits 2 points above the honest one.
# 3. **How to catch it by reading the code.** Look for any `fit` or `fit_transform` (a scaler, an imputer, `SelectKBest`, `PCA`, `PolynomialFeatures` with a scaler after it) that runs on the whole `X` *before* `cross_val_score` or `train_test_split`. The leaked version is three lines shorter and reads tidier, which is why it survives review. The habit that makes it impossible rather than unlikely: **every step that learns anything goes inside one `Pipeline`, and the only thing ever passed to `cross_val_score` is that pipeline and the raw `X`.**
#
# ### My own Tasks A-D, honestly
#
# Every fill, scale, drop, selection and PCA in Tasks A-D was fitted on all 9,000 rows. That's fine for what they were: **descriptive** statistics of this drive (the HbA1c mean, the heatmap, the PCA loadings and their names) are about these 9,000 patients and nothing is being predicted, so there's no test set to leak into. If the Ministry asked me to predict `diagnosis` for tomorrow's patients, four things would have to move **inside** the pipeline: the median fills (and the HbA1c regression fill, whose line was fitted on all rows), the standardising, any `SelectKBest`, and the PCA or LDA. Three would stay outside because they don't learn anything from the data's values: the de-duplication and the date parsing (fixed rules applied row by row), setting operator codes and impossible values to missing (fixed rules about what a living patient can have), and dropping `meds_dispensed`, the derived and the instrument columns (decided from the data dictionary, not from the labels). Every score in E1-E3 already follows that split.

# %%
md = f"""# Task E - the note to the Ministry

Written by `partE_reduce.py`; every number is computed there. Data: the 9,000 cleaned patients from Task A
(synthetic course data, CDB601220 Week 8).

## What the Ministry may and may not claim

| The memo said | What the file supports |
|---|---|
| Mean HbA1c is 6.65%, so the population is pre-diabetic on average | **No.** 6.65 is the mean of the 6,445 patients the clinics chose to test; the blanks are the healthy ones (blank in 46.2% of patients with glucose of 100 or under, 3.1% over 126). Filled from glucose: **6.49%**; the Ministry's own audit: 6.48%. |
| Activity correlates positively with cholesterol (r = +0.25); review the exercise advice | **No.** Inside every area the correlation is **-0.73 to -0.75**. The +0.25 is urban patients being both more active and higher in cholesterol. Keep the leaflet. |
| 95% of the panel's variation is a single factor | **No.** That PCA was unscaled, and one column (household income in rupees) is 99.997% of the raw variance. Standardised, PC1 is 17.2% and the measured panel has four nameable components (metabolic load, blood and nutrition, kidney and liver, blood pressure). |
| The questionnaire version can be predicted at 66%, so randomisation was uneven | **No.** That number comes from choosing features on all 200 pilot rows before testing. Done properly it is **{hl['honest_mean']:.4f} against a chance rate of {hl['chance']:.4f}**. The randomisation is fine. |

## E1 - the column that must not be there

`meds_dispensed` is recorded by the pharmacy after the clinician's decision. On its own it scores
{e1.loc['meds_dispensed alone', 'accuracy']:.4f} accuracy against a baseline of {baseline:.4f}; the whole 24-test lab panel scores
{e1.loc['24 core columns', 'accuracy']:.4f} (AUC {e1.loc['24 core columns', 'AUC']:.4f}); adding `meds_dispensed` gives
{e1.loc['24 core columns + meds_dispensed', 'accuracy']:.4f} (AUC {e1.loc['24 core columns + meds_dispensed', 'AUC']:.4f}). A screening model has to
work at the visit, before anyone has decided, and at that point this column doesn't exist. It would pass every
validation check and be useless in a clinic, which is why it's the most dangerous column in the file. It is out of every model.

## E2 - selection against extraction (5-fold CV, everything inside the pipeline, baseline {baseline:.3f})

| Model | Inputs | Accuracy | AUC |
|---|---|---|---|
""" + "\n".join(f"| {k_} | {int(r_['inputs to the model'])} | {r_.accuracy:.4f} | {r_.AUC:.4f} |" for k_, r_ in e2.iterrows()) + f"""

- `VarianceThreshold(0.01)` drops nothing on standardised data and only `consent_flag` on raw data: it measures units.
- `SelectKBest` keeps both `glucose_mgdl` and `glucose_mmol` (identical scores): a filter can't see a copy.
- The 95% rule (k = 19, {e2.loc['PCA, k = 19 (the 95% rule)', 'accuracy']:.4f}) is below ten real columns; the elbow (k = 4, {e2.loc['PCA, k = 4 (the elbow)', 'accuracy']:.4f}) keeps
  98% of the full model from four numbers; one LDA axis ({e2.loc['LDA, 1 component', 'accuracy']:.4f}) matches all 24.

**Recommendation:** a logistic model on the measured columns, or the ten `SelectKBest` picks from the 24 (with the
derived columns removed first; on the 31-column file it would also keep `glucose_mmol`). The Ministry can act on named tests; the structure is nearly linear and there are only 24 columns for 9,000 patients.
Extraction would win with hundreds of noisy, correlated columns and few patients.

## E3 - the memo's fourth claim

Pilot cohort, {hl['n']} patients (arms 105 / 95, chance {hl['chance']:.4f}), 31 columns expanded to {hl['p_expanded']}
pairwise products, best {hl['k']} by `SelectKBest`, logistic regression, 5-fold CV over 10 seeds:

| | Honest (everything inside the pipeline) | Leaked (scaled and selected on all rows first) | Gap |
|---|---|---|---|
| 496 products, k = 10 | {hl['honest_mean']:.4f} (sd {hl['honest_sd']:.4f}) | {hl['leaked_mean']:.4f} (sd {hl['leaked_sd']:.4f}) | **{hl['gap']:+.4f}** |
| 31 columns, k = 8 | {hl8['honest_mean']:.4f} | {hl8['leaked_mean']:.4f} | {hl8['gap']:+.4f} |
| all 9,000 rows, 496 products, k = 10 | {full['honest_mean']:.4f} | {full['leaked_mean']:.4f} | {full['gap']:+.4f} |

1. **Where the 13 points came from.** With 496 noise columns, some line up with 200 random labels by luck. Shown all
   200 labels, `SelectKBest` picked the 10 that lined up best on exactly those rows, and the cross-validation then
   tested on rows the selector had already seen. Picking the best of 496 by their fit to the answers guarantees a fit
   above chance on the same answers.
2. **Why the gap shrinks with more data.** On 9,000 rows luck can't make a column line up with thousands of labels, so
   the gap falls from {hl['gap']:+.3f} to {full['gap']:+.3f} (about {hl['gap'] / full['gap']:.0f}x smaller). Leakage is largest when the sample is smallest,
   which is when a surprising number is most tempting to believe. It does not reach zero.
3. **How to catch it.** Look for any `fit` / `fit_transform` on the whole `X` before `cross_val_score`. The leaked code
   is shorter and tidier. The habit that makes it impossible: every step that learns anything goes inside one
   `Pipeline`, and only that pipeline and the raw `X` are ever passed to the cross-validation.

**Duplicates, measured.** With the 240 exact duplicate rows left in, a random forest "predicts" the random arm at
{dup.loc[0, 'accuracy on a coin flip']:.4f} (chance {dup.loc[0, 'chance']:.4f}); removed, {dup.loc[1, 'accuracy on a coin flip']:.4f}. The same patient in the training and the test fold is a leak too.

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
"""
(OUT / "partE_note.md").write_text(md, encoding="utf-8")
print("wrote partE_note.md")
