# %% [markdown]
# # Week 8 - Task D2 and D3: the memo's PCA, then PCA done properly
#
# **D2.** The memo says "a principal-component analysis shows that 95% of the variation in the panel is a single factor". I reproduce it, then say what it is a fact about.
#
# **D3.** Drop the derived twins and the nuisance columns, standardise the 24 measured columns, and run it: scree with both candidate `k`s and my choice on the figure, a loading table with a name for each of PC1-PC4, and a PC1-PC2 score plot.
#
# Reference frame, as in the brief: the **9,000 cleaned rows with every blank median-filled** (medians from those 9,000), so no row is dropped. Uses `edalib.pca_fit()` (plain numpy). Reads `submission/clean/`. Writes `partD_scree.png`, `partD_scores.png`, `partD_loadings.md`.

# %%
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    HERE = Path(__file__).resolve().parent      # running as submission/partD_pca.py
    IN_NOTEBOOK = False
except NameError:
    HERE = Path.cwd() / "submission"            # running the notebook from week8/
    IN_NOTEBOOK = True
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def find_root(start):
    for cand in (start.parent, start, start.parent / "assignments", start / "assignments"):
        if (cand / "data" / "screening_panel.csv").exists() and (cand / "edalib.py").exists():
            return cand
    raise SystemExit("Can't find data/ and the toolkits. Put this folder next to them (see README).")


ROOT = find_root(HERE)
sys.path.insert(0, str(ROOT))
import edalib as el
import vizlib as vl

OUT, CLEAN = HERE, HERE / "clean"
CHARTS = HERE.parent / "charts" if (HERE.parent / "charts").exists() else None
if not (CLEAN / "screening_clean.csv").exists():
    raise SystemExit("Run partA_process.py first: it writes clean/.")
vl.style_defaults()
P = vl.PALETTE
pd.set_option("display.width", 170)
pd.set_option("display.max_colwidth", 120)


def show():
    plt.show() if IN_NOTEBOOK else plt.close("all")


def export(fig, name, note):
    note = "\n".join(textwrap.wrap(note, width=int(fig.get_figwidth() * 17)))
    vl.save_fig(fig, OUT / name, note=note)
    if CHARTS is not None:
        fig.savefig(CHARTS / name, dpi=300, bbox_inches="tight", facecolor="white")


SOURCE = "Source: synthetic course data, CDB601220 Week 8, cleaned screening panel"
BY = "Chart: Syed Sami Ullah."

panel = pd.read_csv(CLEAN / "screening_clean.csv", parse_dates=["visit_date"])
kinds = pd.read_csv(CLEAN / "column_kinds.csv")
NUM31 = kinds.column[kinds.numeric_31].tolist()
CORE24 = kinds.column[kinds.core_24].tolist()
X31 = panel[NUM31].fillna(panel[NUM31].median())
print(f"{len(X31):,} rows x {len(NUM31)} numeric columns, {int(panel[NUM31].isna().sum().sum()):,} blanks median-filled "
      f"(complete rows before filling: {int(panel[NUM31].notna().all(axis=1).sum()):,})")

# %% [markdown]
# ## D2 · The memo's third claim
#
# `scale_sensitivity()` runs PCA on all 31 numeric columns twice: mean-centred only (what the memo did), and standardised.

# %%
ss = el.scale_sensitivity(X31, NUM31)
v = X31.var(ddof=1)
two = pd.DataFrame({"mean-centred only (the memo)": ss["raw"], "standardised": ss["standardised"]})
print(ss["note"])
print(f"income_household_pkr: sd {X31.income_household_pkr.std():,.0f} PKR, {v.income_household_pkr / v.sum():.4%} of the raw total variance")
print(f"largest / smallest raw variance: {v.idxmax()} / {v.idxmin()} = {v.max() / v.min():.3g}  (sd of creatinine {X31.creatinine_mgdl.std():.2f} mg/dL)")
assert ss["raw"]["pc1_pct"] == 99.997 and ss["raw"]["k_for_95pct"] == 1 and ss["raw"]["pc1_top_column"] == "income_household_pkr"
assert abs(ss["raw"]["pc1_top_loading"]) > 0.9999 and round(v.income_household_pkr / v.sum() * 100, 4) == 99.9968
assert v.idxmin() == "creatinine_mgdl" and 1.05e13 < v.max() / v.min() < 1.15e13
two

# %%
_, comp31, evr31, _, _ = el.pca_fit(X31.to_numpy(), standardise=True)
cum31 = np.cumsum(evr31)
k31 = {t: int(np.searchsorted(cum31, t) + 1) for t in (0.80, 0.90, 0.95)}
top3 = np.argsort(-np.abs(comp31[0]))[:3]
sgn = np.sign(comp31[0][top3[0]])
print(f"standardised, 31 columns: PC1 {evr31[0]:.3%}, PC2 {evr31[1]:.2%}, PC3 {evr31[2]:.2%}; k for 80/90/95%: {list(k31.values())}")
print("PC1's three largest loadings:", ", ".join(f"{NUM31[j]} {sgn * comp31[0][j]:+.3f}" for j in top3))
assert abs(evr31[0] * 100 - 17.15) < 0.01 and abs(evr31[1] * 100 - 11.43) < 0.01 and abs(evr31[2] * 100 - 10.80) < 0.03
assert list(k31.values()) == [15, 20, 23]
assert {NUM31[j] for j in top3} == {"glucose_mgdl", "glucose_mmol", "bmi"}
vs = el.variance_vs_signal(X31.assign(diagnosis=panel.diagnosis), NUM31, "diagnosis")
vs.head(6)[["raw_variance_share", "abs_r_with_target", "rank_by_variance", "rank_by_signal"]]

# %% [markdown]
# **What the memo's number is a fact about.** Income is written in rupees with an sd of 716,722, creatinine in mg/dL with an sd of 0.22. Variance has units, so the rupee column holds 99.9968% of the raw total variance, and an unscaled PCA reports PC1 = 99.997% with a loading of ±1.000 on income alone. The memo is right that "95% is one factor". The factor is the income column, and the finding is about the spreadsheet's units, not the patients. Income is also the column with almost no link to the diagnosis (`variance_vs_signal()`: rank 1 of 31 by variance, near the bottom by association).
#
# Standardised, the same 31 columns give PC1 = 17.15% and need 23 of 31 components for 95%: there is no single dominant factor. And PC1's top two loadings are `glucose_mgdl` and `glucose_mmol` at +0.381 each, the same measurement voting twice because it's in the file twice. That's why D3 drops the derived columns.
#
# One more check from the brief: on complete rows only (5,679 of 9,000, no filling at all) the standardised PC1 should come out at 17.59% instead of 17.15%.

# %%
cc = panel[NUM31].dropna()
_, _, evr_cc, _, _ = el.pca_fit(cc.to_numpy(), standardise=True)
print(f"complete rows only ({len(cc):,} of 9,000; brief 5,679): standardised PC1 = {evr_cc[0]:.2%} (brief 17.59%; median-filled {evr31[0]:.3%})")
assert abs(len(cc) - 5679) <= 20 and abs(evr_cc[0] * 100 - 17.59) < 0.05

# %% [markdown]
# Complete rows only moves PC1 by under half a point, so nothing that matters here depends on the fill. My complete-row count is 15 higher than the brief's (5,694 against 5,679, 0.2% of the file): my cleaning rules leave a slightly different set of rows complete. PC1 still comes out at 17.61% against the brief's 17.59%.
#
# ## D3 · PCA on the panel, done properly
#
# **What goes in (24):** the measured patient columns. **What stays out (7):** `glucose_mmol`, `ldl_calc_mgdl` and `egfr` (derived from columns already in), `plate_well_noise`, `machine_drift_units`, `assay_counts_raw` (the analyser, not the patient) and `income_household_pkr` (not a lab value, and the column that ate D2). Also never in: `meds_dispensed`, `diagnosis`, `questionnaire_arm`, `consent_flag`. Standardised, because the 24 are in nine different units.

# %%
X24 = X31[CORE24]
scores, comp, evr, centre, scale = el.pca_fit(X24.to_numpy(), standardise=True)
# make each component's largest loading positive, so the table reads the same way every run (the sign is arbitrary)
flip = np.sign(comp[np.arange(len(comp)), np.argmax(np.abs(comp), axis=1)])
comp, scores = comp * flip[:, None], scores * flip[None, :]
cum = np.cumsum(evr)
k_t = {t: int(np.searchsorted(cum, t) + 1) for t in (0.80, 0.90, 0.95)}
drops = -np.diff(evr * 100)
print(f"columns in / out: 31 -> {len(CORE24)}")
print("scree PC1..PC10 (%):", (evr[:10] * 100).round(1).tolist())
print("cumulative PC1..PC5 (%):", (cum[:5] * 100).round(1).tolist())
print("k for 80 / 90 / 95%:", list(k_t.values()))
print("first differences of the first six:", drops[:6].round(1).tolist())
assert (evr[:10] * 100).round(1).tolist()[1:] == [14.0, 12.2, 8.6, 4.9, 4.3, 3.7, 3.6, 3.3, 2.9] and abs(evr[0] * 100 - 17.9) < 0.06
assert (cum[1:5] * 100).round(1).tolist() == [31.9, 44.1, 52.7, 57.7]
assert list(k_t.values()) == [12, 17, 19]
assert drops[:6].round(1).tolist() == [4.0, 1.8, 3.6, 3.7, 0.6, 0.6]

# %% [markdown]
# PC1 comes out at 17.95%, which the brief rounds to 17.9 and Python to 18.0; the rest match to the decimal.
#
# **Choosing k.** The two rules from the lecture disagree:
#
# - **The elbow** (where the drops stop being large: 3.7 points between PC4 and PC5, then 0.6, 0.6...) says **k = 4**, which keeps 52.7%.
# - **The 95% rule** says **k = 19** of 24. That throws away five columns' worth of axes and keeps nineteen that nobody can name. It isn't a reduction.
#
# **My choice: k = 4, by the elbow.** This PCA is for *describing* the panel, and four components are four things I can name from the loadings (below). After PC4 every component adds under 5%, about what a single column contributes on its own (1/24 = 4.2%), so components 5-24 are mostly one test each. Task E then measures what a model wants: k = 4 keeps 98% of the full model's accuracy.

# %%
fig, ax = plt.subplots(figsize=(8.6, 4.6))
k_e, k_95 = el.scree(ax, evr, target=0.95)
assert (k_e, k_95) == (4, 19)
ax.axvspan(0.5, 4.5, color=P["highlight"], alpha=0.07, lw=0)
ax.text(5.3, 47, "MY CHOICE: k = 4, by the elbow rule\n4 components keep 52.7% of the variance,\n"
        "and each one has a clinical name.\nThe 95% rule would need k = 19 of 24.", fontsize=9, va="top",
        color=P["ink"], bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=P["highlight"], lw=1))
ax.legend(loc="center right", fontsize=8.5)
ax.set_title("Four components before the drops flatten out; 95% of the variance would take 19 of 24", fontsize=11.5)
export(fig, "partD_scree.png", f"{SOURCE}, 9,000 patients x 24 measured columns, blanks median-filled, each column standardised "
       f"(mean 0, sd 1). Left out: 3 derived, 3 instrument columns and income. edalib.pca_fit() and edalib.scree(). {BY}")
show()

# %% [markdown]
# **What this chart shows.** The bars fall fast for four components and then flatten to 3-5% each, so the elbow is at 4. The cumulative line only reaches 95% at component 19. My choice, k = 4, is written on the figure with its rule.
#
# ### What the four components are made of

# %%
lt = el.loading_table(comp, CORE24, k=4, top=5)
NAMES = {"PC1": "Metabolic load, HDL running opposite",
         "PC2": "Blood and nutrition reserve",
         "PC3": "Kidney and liver strain",
         "PC4": "Blood pressure and resting pulse"}
lt.insert(0, "% of variance", (evr[:4] * 100).round(1))
lt["name (five words)"] = pd.Series(NAMES)
expect = {"PC1": {"glucose_mgdl", "bmi", "trig_mgdl", "hdl_mgdl", "hba1c_pct"},
          "PC2": {"vitd_ngml", "hb_gdl", "platelets_k", "ferritin_ngml", "albumin_gdl"},
          "PC3": {"creatinine_mgdl", "ast_u", "alt_u", "potassium_mmol", "wbc_k"},
          "PC4": {"dbp_mmhg", "sbp_mmhg", "pulse_bpm", "age_years", "trig_mgdl"}}
for i, pc in enumerate(lt.index):
    top5 = {CORE24[j] for j in np.argsort(-np.abs(comp[i]))[:5]}
    assert top5 == expect[pc], (pc, top5)
hdl = comp[0][CORE24.index("hdl_mgdl")]
print(f"PC1's hdl_mgdl loading: {hdl:+.2f} (the others in its top five are positive)")
assert hdl < -0.3
lt

# %%
full = pd.DataFrame(comp[:4].T, index=CORE24, columns=[f"PC{i + 1}" for i in range(4)]).round(3)
md = ["# Task D3 - what the four components are made of", "",
      "Written by `partD_pca.py`. PCA on 9,000 patients x 24 measured columns, blanks median-filled, every column "
      "standardised. Signs are arbitrary in any PCA; here each component's largest loading is made positive. "
      "**My k = 4, by the elbow rule** (the 95% rule would need 19).", "",
      "| Component | % of variance | Five largest loadings | My name |", "|---|---|---|---|"]
for pc, r in lt.iterrows():
    md.append(f"| **{pc}** | {r['% of variance']:.1f} | {r['top_columns']} | {NAMES[pc]} |")
md += ["", "Reading them:", "",
       "- **PC1** is glucose, BMI, triglycerides and HbA1c rising together while **HDL falls** (-0.35). A negative loading is "
       "not a small one: PC1 is the metabolic-syndrome pattern, and HDL is in it the other way round.",
       "- **PC2** is vitamin D, haemoglobin, platelets, ferritin and albumin: how well-nourished and well-stocked the blood is.",
       "- **PC3** is creatinine with the two liver enzymes, plus potassium and white cells: organ strain.",
       "- **PC4** is systolic, diastolic and pulse, with age: blood pressure.",
       "", "PCA was never told which columns belong together. It found four clinically coherent groups from the "
       "correlations alone.", "", "## All 24 loadings", "",
       "| column | PC1 | PC2 | PC3 | PC4 |", "|---|---|---|---|---|"]
for c, r in full.iterrows():
    md.append(f"| `{c}` | " + " | ".join(f"{x:+.3f}" for x in r) + " |")
(OUT / "partD_loadings.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("wrote partD_loadings.md")

# %% [markdown]
# Four components, four groups a clinician would recognise, and PCA was never told any of the columns were related. The one to read carefully is PC1: `hdl_mgdl` loads at **-0.35**, as strongly as HbA1c loads positively. So PC1 isn't "everything metabolic going up"; it's sugar, weight and triglycerides up *with good cholesterol down*, which is the metabolic-syndrome pattern.
#
# ### The PC1-PC2 score plot

# %%
y = panel.diagnosis.to_numpy()
Zs = (X24 - X24.mean()) / X24.std(ddof=1)
fid = el.distance_fidelity(Zs.to_numpy(), scores[:, :2], sample=1500, seed=0)
r_pc1 = np.corrcoef(scores[:, 0], y)[0, 1]
r_pc2 = np.corrcoef(scores[:, 1], y)[0, 1]
print(f"distance_fidelity(24-D, PC1-PC2): Spearman {fid['spearman_r']:+.3f} -> {fid['verdict']}")
print(f"r(PC1 score, diagnosis) = {r_pc1:+.3f};  r(PC2 score, diagnosis) = {r_pc2:+.3f}")
assert abs(fid["spearman_r"] - 0.695) < 0.01

fig, ax = plt.subplots(figsize=(8.2, 5.8))
order = np.random.default_rng(8).permutation(len(y))          # draw order shuffled so neither group sits on top
for lab, col, mk, name in [(0, P["series"][0], "o", "screen negative"), (1, P["series"][1], "s", "screen positive")]:
    idx = order[y[order] == lab]
    ax.scatter(scores[idx, 0], scores[idx, 1], s=5, marker=mk, color=col, alpha=0.25, linewidths=0)
for lab, col in [(0, P["series"][0]), (1, P["series"][1])]:
    ax.plot(scores[y == lab, 0].mean(), scores[y == lab, 1].mean(), marker="X", ms=12, color="white", mec=col, mew=2.2, zorder=5)
ax.axhline(0, color=P["muted"], lw=0.8)
ax.axvline(0, color=P["muted"], lw=0.8)
ax.set_xlabel(f"PC1 score: metabolic load ({evr[0]:.1%} of variance)")
ax.set_ylabel(f"PC2 score: blood and nutrition ({evr[1]:.1%})")
ax.legend(handles=[Line2D([], [], color=P["series"][0], marker="o", ls="", ms=6, label=f"screen negative (n = {int((y == 0).sum()):,})"),
                   Line2D([], [], color=P["series"][1], marker="s", ls="", ms=6, label=f"screen positive (n = {int((y == 1).sum()):,})"),
                   Line2D([], [], color="white", marker="X", ls="", ms=10, mec=P["ink"], mew=1.8, label="group mean")],
          loc="upper right", fontsize=8.5)
ax.text(0.01, 0.02, f"One cloud, no clusters. These two axes hold {cum[1]:.1%} of the variance;\n"
        f"pairwise distances here match the 24-D ones only partly (Spearman {fid['spearman_r']:+.2f}).",
        transform=ax.transAxes, fontsize=8.5, color=P["ink_soft"], va="bottom")
ax.set_title("Positive screens sit to the right on PC1 (metabolic load); PC2 doesn't separate them", fontsize=11.5)
export(fig, "partD_scores.png", f"{SOURCE}, 9,000 patients; scores from the 24-column standardised PCA (k = 4 kept, first two shown). "
       f"Diagnosis is NOT an input to the PCA; it only colours the points. r(PC1, diagnosis) = {r_pc1:+.2f}, r(PC2, diagnosis) = {r_pc2:+.2f}. {BY}")
show()

# %% [markdown]
# **What this chart shows.** One round cloud, no groups. Positive screens drift to the right along PC1 (r = +0.59 with the diagnosis) and not at all along PC2 (r = 0.00). That's all it shows: two axes are 31.9% of the variance, distances between points only partly survive the squash to 2-D (Spearman +0.69; the brief's reference run gets +0.695), and the overlap means PC1 alone is not a diagnostic test.
#
# ### One sensitivity check: does my Task B fill change the PCA?
#
# The reference run median-fills HbA1c. My Task B choice for HbA1c was the regression fill on glucose.

# %%
X24r = X24.copy()
ok = panel.hba1c_pct.notna()
b = np.polyfit(panel.glucose_mgdl[ok], panel.hba1c_pct[ok], 1)
X24r["hba1c_pct"] = panel.hba1c_pct.where(ok, np.polyval(b, panel.glucose_mgdl))
_, comp_r, evr_r, _, _ = el.pca_fit(X24r.to_numpy(), standardise=True)
print(f"HbA1c median-filled:     PC1 {evr[0]:.2%}, k95 = {int(np.searchsorted(np.cumsum(evr), .95) + 1)}, hba1c loading on PC1 {abs(comp[0][CORE24.index('hba1c_pct')]):.2f}")
print(f"HbA1c regression-filled: PC1 {evr_r[0]:.2%}, k95 = {int(np.searchsorted(np.cumsum(evr_r), .95) + 1)}, hba1c loading on PC1 {abs(comp_r[0][CORE24.index('hba1c_pct')]):.2f}")

# %% [markdown]
# The regression fill puts 2,555 HbA1c values exactly on the glucose line, which makes HbA1c and glucose look more alike than they are, so PC1 grows by about a point and HbA1c's loading rises. The four components and their names don't change. I keep the brief's median-filled reference run so my numbers can be checked against it, and note that the regression fill would nudge PC1 up.
