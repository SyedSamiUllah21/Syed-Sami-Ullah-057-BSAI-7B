# %% [markdown]
# # Week 8 - Task B: the statistics table, and the hole you filled
#
# Three things: a statistics table over every usable numeric column with one line per column saying which average I'd quote; the missingness mechanism for every column with blanks; and the HbA1c imputation priced against the Ministry's audit (mean 6.48%, sd 0.81).
#
# Reads `submission/clean/` (run Task A first). Writes `partB_stats.csv`, `partB_imputation.md` and one figure.

# %%
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    HERE = Path(__file__).resolve().parent      # running as submission/partB_stats.py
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

DATA, OUT, CLEAN = ROOT / "data", HERE, HERE / "clean"
CHARTS = HERE.parent / "charts" if (HERE.parent / "charts").exists() else None
if not (CLEAN / "screening_clean.csv").exists():
    raise SystemExit("Run partA_process.py first: it writes clean/.")
vl.style_defaults()
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 20)


def show():
    plt.show() if IN_NOTEBOOK else plt.close("all")


def export(fig, name, note):
    """save at 300 dpi with the source note wrapped to the figure's width, and copy to charts/"""
    import textwrap
    note = "\n".join(textwrap.wrap(note, width=int(fig.get_figwidth() * 17)))
    vl.save_fig(fig, OUT / name, note=note)
    if CHARTS is not None:
        fig.savefig(CHARTS / name, dpi=300, bbox_inches="tight", facecolor="white")


SOURCE = "Source: synthetic course data, CDB601220 Week 8, screening_panel.csv (cleaned in Task A). Chart: Syed Sami Ullah."

panel = pd.read_csv(CLEAN / "screening_clean.csv", parse_dates=["visit_date"])
kinds = pd.read_csv(CLEAN / "column_kinds.csv")
NUM31 = kinds.column[kinds.numeric_31].tolist()
CORE24 = kinds.column[kinds.core_24].tolist()
USABLE = CORE24 + ["income_household_pkr"]          # 25: the 31 minus 3 derived and 3 instrument columns
print(f"{len(panel):,} rows; {len(USABLE)} usable numeric columns "
      f"(31 numeric minus glucose_mmol, ldl_calc_mgdl, egfr [derived] and the 3 instrument columns)")
assert len(panel) == 9000 and len(USABLE) == 25

# %% [markdown]
# ## 1 · The statistics table
#
# `stat_table()` gives n, mean, median, mode, sd, IQR, min, max, skew and kurtosis, and its `quote` column applies one rule: past |skew| = 1, quote the median with the IQR. `centre_advice()` writes that as a sentence. Then a `my_call` column, which is where I disagree with the rule.

# %%
st = el.stat_table(panel, USABLE)
st["advice"] = [el.centre_advice(panel[c], c) for c in USABLE]
st["my_call"] = st["quote"]
st["why"] = ""
st.loc["hba1c_pct", ["my_call", "why"]] = [
    "neither: quote the audit-matched 6.49 (regression fill)",
    "Skew is 0, so the rule says mean. But the 6,445 values are only the patients the clinic chose to test, so their "
    "mean (6.65) is biased upward by 0.17. The shape is fine; the sample isn't (Section 3)."]
st.loc["income_household_pkr", "why"] = "Self-reported and heavy-tailed (mean = 1.33 x median). Quote the median, rounded to the thousand."
st.loc["crp_mgl", "why"] = "The most skewed column (3.36): the mean is 0.28 sd above the median and describes nobody."
st.loc["glucose_mgdl", "why"] = "Agree with the rule. Ignore the mode (55.0): in a column measured to 0.1 the mode is whichever value happened to repeat."
st.loc["age_years", "why"] = "Agree. The mode is 18 because the drive starts at 18: it's the floor, not a typical age."
st.loc["wbc_k", "why"] = "Agree (skew 0.79, under the cut). Mean and median are 0.12 sd apart, so either describes the column."
st.loc["sbp_mmhg", "why"] = "Agree. n = 8,988: 12 `sbp = 0` codes are missing, and 48 swapped rows were put right in Task A."

show_cols = ["n", "mean", "median", "mode", "sd", "IQR", "min", "max", "skew", "kurtosis", "quote", "my_call"]
st[show_cols].round(3)

# %%
st.to_csv(OUT / "partB_stats.csv")
skewed = st.sort_values("skew", ascending=False)
print("five most right-skewed:", ", ".join(f"{c} {s:.2f}" for c, s in skewed["skew"].head(5).items()))
print(f"marked median + IQR by the |skew| > 1 rule: {int((st["quote"] == 'median + IQR').sum())} of {len(st)}: "
      f"{st.index[st["quote"] == 'median + IQR'].tolist()}")
inc = panel.income_household_pkr
print(f"income: mean {inc.mean():,.0f} / median {inc.median():,.0f} = {inc.mean() / inc.median():.2f}x;  "
      f"crp: mean {panel.crp_mgl.mean():.2f} / median {panel.crp_mgl.median():.2f} / skew {panel.crp_mgl.skew():.2f}")
assert skewed.index[:5].tolist() == ["crp_mgl", "income_household_pkr", "ferritin_ngml", "alt_u", "tsh_miu"]
assert [round(x, 2) for x in skewed["skew"].head(5)] == [3.36, 2.83, 2.23, 1.56, 1.55]
assert set(st.index[st["quote"] == "median + IQR"]) == {"trig_mgdl", "alt_u", "ast_u", "tsh_miu", "crp_mgl", "ferritin_ngml", "income_household_pkr"}
assert round(inc.mean()) == 828022 and inc.median() == 622250

# %% [markdown]
# Where the rule and I disagree, and why:
#
# - **`hba1c_pct`** is the one that matters. Its skew is -0.02, so the rule says "quote the mean". The mean is 6.65, which is the number in the memo, and it's wrong, not because of the shape but because of *which rows have a value*. Section 3 is about that.
# - **The mode** is in the table because the brief asks for it, but for a continuous lab value it means nothing (glucose's mode is 55.0, age's is 18 because that's the floor). I never quote it.
# - Everywhere else I agree with the rule. For the seven skewed columns the table has both the mean and the median side by side, so no mean is quoted alone.
#
# ## 2 · What leaving the codes in does
#
# Computed on the raw file, codes left in, against the clean file with them removed.

# %%
raw = pd.read_csv(DATA / "screening_panel.csv")
codes = pd.DataFrame({
    "column": ["hba1c_pct", "vitd_ngml", "age_years"],
    "code(s)": ["-1", "9999", "999 and 0"],
    "rows (raw)": [int((raw.hba1c_pct == -1).sum()), int((raw.vitd_ngml == 9999).sum()), int(raw.age_years.isin([0, 999]).sum())],
    "mean, code left in": [raw.hba1c_pct.mean(), raw.vitd_ngml.mean(), raw.age_years.mean()],
    "mean, code removed": [raw.hba1c_pct[raw.hba1c_pct != -1].mean(), raw.vitd_ngml[raw.vitd_ngml != 9999].mean(),
                           raw.age_years[~raw.age_years.isin([0, 999])].mean()],
}).set_index("column")
codes["ratio"] = codes["mean, code left in"] / codes["mean, code removed"]
assert [round(x, 3) for x in codes["mean, code left in"]] == [6.358, 128.234, 48.482]
assert round(panel.hba1c_pct.mean(), 3) == 6.650 and round(panel.age_years.mean(), 2) == 44.24
codes.round(3)

# %% [markdown]
# One hundred rows of `9999` out of 9,300 make the vitamin-D mean **6.1 times** too big. That's the whole case for Task A. (The table uses the raw 9,300 rows on both sides so only the code changes; on the clean 9,000 rows the removed-code means are the brief's 6.650 / 20.94 / 44.24.)
#
# ## 3 · The missingness mechanism
#
# For every column with blanks in the clean file: how many, and does the blank pattern depend on another column? `missingness_report()` gives the biggest standardised difference `d`. Because it picks the biggest of ~25, I add the permutation check from Task A: how big does that maximum get when the blank pattern is shuffled at random?

# %%
CAND = CORE24 + ["income_household_pkr"]
V = panel[CAND].to_numpy(float)


def max_d(mask, skip):
    best, col = 0.0, ""
    for j, c in enumerate(CAND):
        if c == skip:
            continue
        a, b = V[mask, j], V[~mask, j]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        if len(a) < 20 or len(b) < 20:
            continue
        d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        if abs(d) > abs(best):
            best, col = d, c
    return best, col


mr = el.missingness_report(panel, cols=[c for c in USABLE if panel[c].isna().any()], against=CAND)
rng = np.random.default_rng(8)            # seed for the permutation check
perm = []
for c in mr.column:
    m = panel[c].isna().to_numpy()
    null = np.array([abs(max_d(rng.permutation(m), c)[0]) for _ in range(200)])
    d, _ = max_d(m, c)
    perm.append({"chance 95%": round(float(np.quantile(null, .95)), 3), "p (200 shuffles)": round(float((null >= abs(d)).mean()), 3)})
mr = pd.concat([mr, pd.DataFrame(perm)], axis=1)
mr["my verdict"] = np.where(mr["p (200 shuffles)"] < 0.01, "NOT at random", "no evidence of a mechanism")
mr["what it implies"] = mr.column.map({
    "hba1c_pct": "Mean-filling biases it; fill from glucose or report the audit",
    "activity_score": "Complete-case is fine; Task C says n = 8,570",
    "bmi": "The 210 original blanks are random (Task A, p = 0.19); the dependence is the 43 out-of-range values I blanked (lean patients, high HDL)",
    "albumin_gdl": "Complete-case is fine",
    "vitd_ngml": "These are the 9999 codes and negatives: random, so dropping them is fine",
    "ferritin_ngml": "The -9 codes: random",
    "age_years": "The 999 / 0 codes: random",
    "sbp_mmhg": "The 0 codes: too few to test (12)",
    "hdl_mgdl": "1 row",
}).fillna("")
assert mr.set_index("column").loc["hba1c_pct", "depends_most_on"] == "glucose_mgdl"
mr

# %% [markdown]
# Read the `d` column and the `chance 95%` column together. `missingness_report()` calls everything above 0.20 "not MCAR", which would flag albumin, vitamin D, ferritin and age too. But with 50-150 blanks, the biggest of 25 random differences is routinely 0.25-0.4, so those flags are the function picking its own maximum. Two columns are outside chance:

- **`hba1c_pct`**, by a mile (d = -0.88 against a chance ceiling of 0.07). This is the one that matters.
- **`bmi`**, just (d = +0.24 on HDL, p = 0.005). But that's my own doing: its missing values are the 210 blanks in the file *plus* the 43 out-of-range values I set missing in Task A, and those 43 include 21 very lean patients with high HDL. The 210 original blanks on their own show no dependence (Task A, p = 0.19). So BMI's blanks are fine to leave out, and the 43 are listed in the decisions table for the clinics to re-measure.
#
# The HbA1c blanks by fasting glucose, on the raw 9,300 rows (blanks only; the 265 `-1` codes are separate and, by the check above, random). Bands are closed on the right, as in the brief:

# %%
gb = pd.cut(raw.glucose_mgdl, [0, 100, 126, np.inf], right=True, labels=["100 or under", "100.1 - 126", "over 126"])
by_glu = raw.groupby(gb, observed=True).hba1c_pct.agg(rows="size", blank=lambda s: int(s.isna().sum()))
by_glu["blank %"] = (by_glu.blank / by_glu.rows * 100).round(1)
assert by_glu.rows.tolist() == [4108, 3375, 1817] and by_glu.blank.tolist() == [1897, 427, 57]
m_glu = panel.groupby(panel.hba1c_pct.isna()).glucose_mgdl.mean()       # clean 9,000, blank or coded
print(f"clean 9,000 rows, mean glucose where hba1c is present / blank or coded: {m_glu[False]:.2f} / {m_glu[True]:.2f}")
assert abs(m_glu[False] - 110.1) < 0.05 and abs(m_glu[True] - 90.2) < 0.06       # brief: 110.1 / 90.2
by_glu

# %% [markdown]
# A patient with a fasting glucose of 100 or under had no HbA1c almost half the time (46.2%); one over 126 almost never (3.1%). The clinic ordered the test when the glucose gave it a reason to. So the blanks are the healthy patients, and the mean of the rows that *have* an HbA1c is the mean of the less healthy ones. That's the 0.17 points.
#
# In Little and Rubin's terms the blanks are **missing at random given glucose** (MAR): they depend on a column I can see, not on the HbA1c value itself once glucose is known. That's the good news, because it means glucose can be used to fill them.
#
# ## 4 · The imputation, priced
#
# `imputation_effect()` for mean, median and regression on glucose, plus one more row of my own: regression *with* a random residual added back (seed 8), which is the textbook fix for the spread a deterministic regression loses.

# %%
ie = el.imputation_effect(panel, "hba1c_pct", on="glucose_mgdl")
s, g = panel.hba1c_pct, panel.glucose_mgdl
ok = s.notna()
beta = np.polyfit(g[ok], s[ok], 1)
resid_sd = float(np.std(s[ok] - np.polyval(beta, g[ok]), ddof=2))
stoch = s.where(ok, np.polyval(beta, g) + np.random.default_rng(8).normal(0, resid_sd, len(s)))
ie.loc["regression + noise"] = {"n_used": len(stoch), "mean": round(stoch.mean(), 4), "sd": round(stoch.std(ddof=1), 4),
                                "r": round(stoch.corr(g), 4), "sd_vs_complete": round(stoch.std() / ie.loc["complete-case", "sd"], 4),
                                "r_vs_complete": round(stoch.corr(g) / ie.loc["complete-case", "r"], 4)}
ie.loc["Ministry audit"] = {"n_used": np.nan, "mean": 6.48, "sd": 0.81, "r": np.nan, "sd_vs_complete": np.nan, "r_vs_complete": np.nan}
ie["mean - audit"] = (ie["mean"] - 6.48).round(3)
print(f"fill line: hba1c = {beta[1]:.3f} + {beta[0]:.5f} x glucose; residual sd {resid_sd:.3f}; {int((~ok).sum()):,} rows filled")
assert int((~ok).sum()) == 2555 and ie.loc["complete-case", "n_used"] == 6445
assert [round(x, 3) for x in ie.loc[["complete-case", "mean", "median", "regression"], "mean"]] == [6.650, 6.650, 6.653, 6.485]
assert [round(x, 3) for x in ie.loc[["complete-case", "mean", "median", "regression"], "sd"]] == [0.796, 0.674, 0.674, 0.786]
assert [round(x, 4) for x in ie.loc[["complete-case", "mean", "median", "regression"], "r"]] == [0.9085, 0.7576, 0.7552, 0.9337]
ie

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
bins = np.arange(3.6, 9.6, 0.1)
fills = {"complete-case (6,445 tested)": s.dropna(), "mean-filled (9,000)": s.fillna(s.mean()),
         "regression-filled on glucose (9,000)": s.where(ok, np.polyval(beta, g))}
for ax, (lab_, v), col in zip(axes, fills.items(), [vl.PALETTE["muted"], vl.PALETTE["series"][1], vl.PALETTE["series"][0]]):
    ax.hist(v, bins=bins, color=col, edgecolor="white", linewidth=0.3)
    ax.axvline(6.48, color=vl.PALETTE["ink"], lw=1.2, ls="--")
    ax.axvline(v.mean(), color=col if col != vl.PALETTE["muted"] else vl.PALETTE["ink_soft"], lw=1.6)
    ax.set_title(lab_, fontsize=9.5, loc="left")
    ax.text(0.03, 0.95, f"mean {v.mean():.2f}\nsd {v.std():.2f}", transform=ax.transAxes, va="top", fontsize=8.5)
    ax.set_xlabel("HbA1c (%)")
axes[0].set_ylabel("patients per 0.1-point bin")
axes[0].annotate("audit 6.48", (6.48, axes[0].get_ylim()[1] * 0.86), xytext=(-62, 0), textcoords="offset points",
                 fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6, color=vl.PALETTE["ink"]))
axes[1].annotate(f"{int((~ok).sum()):,} identical\nvalues of {s.mean():.2f}", (s.mean(), axes[1].get_ylim()[1] * 0.97),
                 xytext=(18, -12), textcoords="offset points", fontsize=8, color=vl.PALETTE["series"][1], va="top")
fig.suptitle("Mean-filling leaves HbA1c at 6.65 and piles 2,555 rows on one value; filling from glucose lands on the audit's 6.48",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold", y=1.04)
fig.tight_layout()
export(fig, "partB_imputation.png",
       SOURCE + " Dashed line: the Ministry's audited mean (6.48%). Solid line: the mean under each fill. y axis starts at 0.")
show()

# %% [markdown]
# **What this chart shows.** The left panel is the 6,445 patients who were tested. Mean-filling (middle) adds a 2,555-patient spike at 6.65, so the mean doesn't move and the spread collapses. Filling from glucose (right) moves the mean onto the audited 6.48.
#
# ### My choice: regression on glucose, for the mean
#
# - **Mean-filling fixes nothing and breaks two things.** The mean stays at 6.650 because the 2,555 filled rows all carry the biased mean. The sd drops from 0.796 to 0.674 (**15%**), and `r` with glucose drops from +0.909 to +0.758: a sixth of the relationship gone. Median-filling is the same story.
# - **Regression on glucose** uses the column the blanks depend on, so it fills the healthy patients with healthy values. It gives **6.485 / 0.786** against the audit's **6.48 / 0.81**: 0.005 off on the mean.
# - **What I assumed:** the line fitted on tested patients holds for untested ones (MAR given glucose), and it's straight. The untested are mostly at low glucose, where the line is an extrapolation from fewer points, so I checked the residuals there (below).
# - **What it costs:** `r` comes out at **+0.934**, higher than the honest +0.909. That's an artefact: 2,555 points were placed exactly on the line. So I use the regression fill for the **mean** and never for a correlation. Adding the residual back (`regression + noise`) gets the sd to 0.80 and `r` back to about +0.91, but it puts random numbers in a patient file, so it's for a simulation, not the clean data.
# - **What I report to the Ministry:** "mean HbA1c 6.49% (6,445 measured + 2,555 estimated from fasting glucose); the Ministry's audit says 6.48%". The 6.65 is the mean of the patients the clinics chose to test.

# %%
low = ok & (g < 100)
res = s[low] - np.polyval(beta, g[low])
print(f"residuals of the fill line among tested patients with glucose < 100: mean {res.mean():+.3f}, n = {int(low.sum()):,} "
      f"(a straight line is fine where most of the filling happens)")

md = ["# Task B - the HbA1c imputation, priced", "",
      "Written by `partB_stats.py`. HbA1c is blank or coded in 2,555 of the 9,000 clean rows, and the blanks depend on "
      f"fasting glucose (mean glucose {m_glu[False]:.2f} where HbA1c is present, {m_glu[True]:.2f} where it is blank or coded; "
      "blank in 46.2% of patients at 100 mg/dL or under and 3.1% of those over 126).", "",
      "| Strategy | n | mean | sd | r with glucose | mean - audit |", "|---|---|---|---|---|---|"]
for k_, r_ in ie.iterrows():
    md.append(f"| {k_} | {'' if pd.isna(r_.n_used) else f'{int(r_.n_used):,}'} | {r_['mean']:.3f} | {r_['sd']:.3f} | "
              f"{'' if pd.isna(r_.r) else f'{r_.r:+.4f}'} | {r_['mean - audit']:+.3f} |")
md += ["", "**My choice: regression on `glucose_mgdl`, for the mean only.**", "",
       "- Mean-imputation does not fix the bias (it fills 2,555 rows with the biased 6.65) and cuts the sd by 15% "
       "and r with glucose from +0.909 to +0.758.",
       f"- Regression on glucose (hba1c = {beta[1]:.3f} + {beta[0]:.5f} x glucose) gives 6.485 / 0.786 against the "
       "audited 6.48 / 0.81. Assumption: the blanks are missing at random *given glucose*, and the line fitted on the "
       f"tested patients holds for the untested (residual mean among tested patients under 100 mg/dL: {res.mean():+.3f}).",
       "- Its r of +0.934 is an artefact of putting the filled points on the line, so it is never used for a "
       "correlation. Task C's heatmap uses the un-imputed pairwise r (+0.9085).",
       "- The 6.65 in the memo is the mean of the patients the clinics chose to test, not of the drive.", ""]
(OUT / "partB_imputation.md").write_text("\n".join(md), encoding="utf-8")
print("wrote partB_stats.csv, partB_imputation.md")
