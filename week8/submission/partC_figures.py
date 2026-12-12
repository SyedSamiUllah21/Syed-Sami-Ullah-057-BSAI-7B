# %% [markdown]
# # Week 8 - Task C: the EDA figure set, and the reversal
#
# Four figures, four kinds of question, each with a caption naming the decision it supports:
#
# 1. **Distribution** - how is CRP spread, and what does my chart hide?
# 2. **Relationship** - activity against cholesterol, with the memo's reversal drawn on the figure.
# 3. **Correlation structure** - the heatmap of the 24 core columns.
# 4. **Map** - positive screens per 100 people screened, by district.
#
# Reads `submission/clean/` (run Task A first). Every figure is 300 dpi, has a source note, uses `ax` methods only, and uses the course palette (checked with `cvd_report()` below).

# %%
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    HERE = Path(__file__).resolve().parent      # running as submission/partC_figures.py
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
import geolib as gl
import vizlib as vl

DATA, OUT, CLEAN = ROOT / "data", HERE, HERE / "clean"
CHARTS = HERE.parent / "charts" if (HERE.parent / "charts").exists() else None
if not (CLEAN / "screening_clean.csv").exists():
    raise SystemExit("Run partA_process.py first: it writes clean/.")
vl.style_defaults()
P = vl.PALETTE
pd.set_option("display.width", 170)


def show():
    plt.show() if IN_NOTEBOOK else plt.close("all")


def export(fig, name, note):
    """save at 300 dpi with the source note wrapped to the figure's width, and copy to charts/"""
    import textwrap
    note = "\n".join(textwrap.wrap(note, width=int(fig.get_figwidth() * 17)))
    vl.save_fig(fig, OUT / name, note=note)
    if CHARTS is not None:
        fig.savefig(CHARTS / name, dpi=300, bbox_inches="tight", facecolor="white")


SOURCE = "Source: synthetic course data, CDB601220 Week 8"
BY = "Chart: Syed Sami Ullah."

panel = pd.read_csv(CLEAN / "screening_clean.csv", parse_dates=["visit_date"])
reg = pd.read_csv(CLEAN / "district_health_clean.csv")
kinds = pd.read_csv(CLEAN / "column_kinds.csv")
CORE24 = kinds.column[kinds.core_24].tolist()

print("palette check (all three series colours, deuteranopia and protanopia):")
vl.cvd_report(P["series"], "deutan")
vl.cvd_report(P["series"], "protan")
for kind in ("deutan", "protan", "tritan"):
    i, j, a, b, d = vl.worst_pair(P["series"], kind)
    print(f"   worst {kind} pair {a} / {b}: dE {d:.1f} -> {vl.verdict(d)}")
    assert d >= 8

# %% [markdown]
# Every pair of the three series colours stays at least 8 ΔE apart under all three simulations, so the course palette passes. Group identity is also carried by marker shape and a direct label, never colour alone. The heatmap uses the diverging `RdBu_r` (a signed quantity) and the map the sequential `Blues` (one hue, light to dark). No rainbow anywhere.
#
# ## Calibration first: what 1 and 0 look like in this file
#
# Before believing any correlation in the middle, the brief's free gift: one `after` column and one randomised column.

# %%
r_meds = panel.diagnosis.corr(panel.meds_dispensed)
r_arm = panel.diagnosis.corr(panel.questionnaire_arm)
print(f"r(diagnosis, meds_dispensed)    = {r_meds:+.4f}   (disagree on {int((panel.diagnosis != panel.meds_dispensed).sum())} of 9,000 rows)")
print(f"r(diagnosis, questionnaire_arm) = {r_arm:+.4f}")
assert round(r_meds, 4) == 0.9204 and round(r_arm, 4) == -0.0008
print("\nprevalence by age band:")
ab = panel.groupby("age_band_filed").diagnosis.agg(["size", "mean"]).rename(columns={"size": "n (filed band)", "mean": "prevalence (filed)"})
ab2 = panel.groupby("age_band").diagnosis.agg(["size", "mean"]).rename(columns={"size": "n (recomputed)", "mean": "prevalence (recomputed)"})
ab = ab.join(ab2).round(4)
assert ab["n (filed band)"].tolist() == [1530, 3135, 2954, 1381]
assert [round(x, 4) for x in ab["prevalence (filed)"]] == [0.1275, 0.1997, 0.3077, 0.4352]
ab

# %% [markdown]
# A pharmacy column that was *caused* by the diagnosis sits at +0.92, and a coin flip at 0.00. Everything in the heatmap below sits between those two, and nothing measured before the visit gets near +0.92. (The age table: the brief's numbers are on the bands as filed; my recomputed bands from Task A move 157 patients by one band; the biggest change is the 60+ band, 0.435 -> 0.441.)
#
# ## Figure 1 · Distribution: CRP, and what the histogram hides
#
# CRP is the most skewed column (3.36). A histogram hides its bin width; a box plot hides everything but five numbers and turns the tail into dots. So the figure shows the histogram at my bin width with both outlier rules on it, and next to it the same column as a box plot, so the reader sees what each choice throws away.

# %%
crp = panel.crp_mgl.dropna()
of = el.outlier_fences(crp)
print(of)
assert (of["iqr_flagged"], of["z_flagged"], of["both"], of["iqr_only"], of["z_only"]) == (520, 161, 161, 359, 0)
assert round(of["skew"], 2) == 3.36

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [3.1, 1]})
bw = 0.5
a1.hist(crp, bins=np.arange(0, crp.max() + bw, bw), color=P["series"][0], edgecolor="white", linewidth=0.3)
a1.set_xlim(0, 25)
top = a1.get_ylim()[1]
for x, lab_, col, n, h in [(of["iqr_fence"][1], "IQR fence", P["series"][1], of["iqr_flagged"], 0.95),
                           (of["z_fence"][1], "z = 3 rule", P["ink"], of["z_flagged"], 0.62)]:
    a1.axvline(x, color=col, lw=1.3, ls="--")
    a1.text(x + 0.3, top * h, f"{lab_}: {x:.1f} mg/L\n{n} patients beyond", color=col, fontsize=8.5, va="top")
a1.axvline(crp.median(), color=P["ink_soft"], lw=1.2)
a1.axvline(crp.mean(), color=P["ink_soft"], lw=1.2, ls=":")
a1.legend(handles=[Line2D([], [], color=P["ink_soft"], lw=1.2, label=f"median {crp.median():.2f}"),
                   Line2D([], [], color=P["ink_soft"], lw=1.2, ls=":", label=f"mean {crp.mean():.2f}")],
          loc="center right", fontsize=8.5)
a1.set_xlabel("C-reactive protein (mg/L), bins of 0.5 mg/L")
a1.set_ylabel("patients per bin")
a1.set_title("Histogram: shows the shape, hides the bin width", fontsize=10)
a1.text(24.7, top * 0.05, f"{int((crp > 25).sum())} patients above 25,\nup to {crp.max():.1f} (axis cut)",
        ha="right", fontsize=8, color=P["ink_soft"])

a2.boxplot(crp, orientation="vertical", widths=0.5, patch_artist=True,
           boxprops=dict(facecolor=P["grid"], edgecolor=P["ink_soft"]), medianprops=dict(color=P["ink"], lw=1.5),
           whiskerprops=dict(color=P["ink_soft"]), capprops=dict(color=P["ink_soft"]),
           flierprops=dict(marker="o", ms=2.2, mfc=P["series"][1], mec="none", alpha=0.45))
a2.set_ylim(0, 25)
a2.set_xticks([])
a2.set_ylabel("C-reactive protein (mg/L)")
a2.set_title("Box plot: 5 numbers\n+ 520 dots", fontsize=10)
fig.suptitle(f"CRP has a long right tail: the IQR fence flags {of['iqr_flagged']} patients, the z rule only {of['z_flagged']}",
             x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout()
export(fig, "partC_1.png", f"{SOURCE}, cleaned panel, n = {len(crp):,} patients (all have CRP). Both panels cut at 25 mg/L; "
       f"{int((crp > 25).sum())} patients lie above it. Outlier rules from edalib.outlier_fences(). {BY}")
show()

# %% [markdown]
# **What this chart shows.** CRP is piled up at 1-3 mg/L with a tail out past 40. The two outlier rules disagree by 359 patients, and every one of the z rule's 161 is also flagged by the IQR fence. The box plot tells you none of that shape.
#
# **Decision it supports:** CRP is reported as a median (2.28) with its IQR, and the 520 patients past the IQR fence are **kept**: a raised CRP is the inflammation the screen is looking for, not a data error.
#
# ## Figure 2 · Relationship: activity and cholesterol, and the memo's reversal
#
# The memo: "activity is positively correlated with cholesterol (r = +0.25)". `pooled_vs_within()` first, then the figure.

# %%
pw = el.pooled_vs_within(panel, "activity_score", "chol_total_mgdl", "urban_rural")
print(pw["note"], " reversal =", pw["reversal"])
grp = pw["groups"].set_index("urban_rural")
assert pw["n"] == 8570 and pw["pooled_r"] == 0.2518 and pw["within_r_weighted"] == -0.7397 and pw["reversal"]
assert grp.r.round(4).to_dict() == {"Peri-urban": -0.7510, "Rural": -0.7419, "Urban": -0.7264}
grp

# %%
d = panel[["activity_score", "chol_total_mgdl", "urban_rural"]].dropna()
order = ["Urban", "Peri-urban", "Rural"]
fig, ax = plt.subplots(figsize=(8.6, 5.6))
xs = np.linspace(0, 100, 50)
for g_, col, mk in zip(order, P["series"], vl.MARKERS):
    s = d[d.urban_rural == g_]
    ax.scatter(s.activity_score, s.chol_total_mgdl, s=6, marker=mk, color=col, alpha=0.18, linewidths=0)
    b = np.polyfit(s.activity_score, s.chol_total_mgdl, 1)
    lo, hi = s.activity_score.quantile([.02, .98])
    xx = np.linspace(lo, hi, 20)
    ax.plot(xx, np.polyval(b, xx), color=col, lw=2.4)
    ax.annotate(f"{g_}\nr = {grp.loc[g_, 'r']:+.2f}", (hi, np.polyval(b, hi)), xytext=(6, -4), textcoords="offset points",
                color=col, fontsize=9, fontweight="bold", va="center")
b = np.polyfit(d.activity_score, d.chol_total_mgdl, 1)
ax.plot(xs, np.polyval(b, xs), color=P["ink"], lw=2.2, ls=(0, (6, 3)))
ax.annotate(f"all {len(d):,} pooled\nr = {pw['pooled_r']:+.2f}", (100, np.polyval(b, 100)), xytext=(6, 0),
            textcoords="offset points", color=P["ink"], fontsize=9, fontweight="bold", va="center")
for g_, col in zip(order, P["series"]):
    ax.plot(grp.loc[g_, "mean_activity_score"], grp.loc[g_, "mean_chol_total_mgdl"], marker="X", ms=10,
            color="white", mec=P["ink"], mew=1.4, zorder=5)
ax.annotate("X = each area's mean: urban patients are\nboth more active and higher in cholesterol",
            (grp.loc["Urban", "mean_activity_score"], grp.loc["Urban", "mean_chol_total_mgdl"]), xytext=(-150, 62),
            textcoords="offset points", fontsize=8.5, color=P["ink_soft"],
            arrowprops=dict(arrowstyle="-", color=P["ink_soft"], lw=0.7))
ax.set_xlim(0, 118)
ax.set_xlabel("physical-activity score (0-100, self-reported)")
ax.set_ylabel("total cholesterol (mg/dL)")
ax.set_title("More activity, lower cholesterol in every area: the pooled +0.25 is the gap between areas",
             fontsize=11.5)
leg = [Line2D([], [], color=c, marker=m, ls="", ms=6, label=g_) for g_, c, m in zip(order, P["series"], vl.MARKERS)]
leg.append(Line2D([], [], color=P["ink"], lw=2.2, ls=(0, (6, 3)), label="pooled fit"))
ax.legend(handles=leg, loc="upper left", fontsize=8.5)
export(fig, "partC_2.png", f"{SOURCE}, cleaned panel. n = {len(d):,} of 9,000: the {9000 - len(d)} patients with a blank activity score "
       f"are left out (blanks show no dependence, Task A). Lines: least-squares fits, drawn over each area's middle 96%. "
       f"n-weighted within-area r = {pw['within_r_weighted']:+.2f}. {BY}")
show()

# %% [markdown]
# **What this chart shows.** Each area's own line slopes down (r = -0.73 to -0.75). The dashed pooled line slopes up only because urban patients sit up and to the right of rural ones on *both* axes. The pooled +0.25 measures where people live, not what exercise does.
#
# **Decision it supports:** the leaflet's exercise advice stays. If it were rewritten on the pooled number, the Ministry would be telling 57 million people to exercise less. Any activity analysis is reported within area.
#
# ## Figure 3 · Correlation structure: the heatmap
#
# 24 columns is 576 cells. What I did about that:
#
# - **The derived three are out** (`glucose_mmol`, `ldl_calc_mgdl`, `egfr`). Left in, they'd show as two instruments agreeing at r = 0.999999 when one is the other divided by 18.0182. Same for the instrument columns and income: they're not lab measurements.
# - **Lower triangle only**: the upper half repeats it and the diagonal is always 1. That's 276 cells.
# - **Ordered by clustering** (average linkage on 1 - |r|), so related tests sit together and the blocks are visible.
# - **Only |r| >= 0.40 gets a number.** The colour still shows everything; the numbers point at the few pairs worth reading.
# - **`hba1c_pct` un-imputed**, pairwise complete (r with glucose +0.9085). The median-filled version would show 0.7552 and drop the pairs above 0.80 from 5 to 3.

# %%
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform

C = panel[CORE24].corr()
full31 = kinds.column[kinds.numeric_31].tolist()
C31 = panel[full31].corr()
pairs = {("glucose_mgdl", "glucose_mmol"): 0.999999, ("chol_total_mgdl", "ldl_calc_mgdl"): 0.9655,
         ("sbp_mmhg", "dbp_mmhg"): 0.9232, ("glucose_mgdl", "hba1c_pct"): 0.9085, ("creatinine_mgdl", "egfr"): -0.7683}
for (a, b), v in pairs.items():
    print(f"r({a}, {b}) = {C31.loc[a, b]:+.6f}   (brief {v:+})")
    assert abs(C31.loc[a, b] - v) < 2e-4
med = panel[CORE24].assign(hba1c_pct=panel.hba1c_pct.fillna(panel.hba1c_pct.median()))
print(f"same pair with hba1c median-filled: {med.glucose_mgdl.corr(med.hba1c_pct):.4f}")
cnt = lambda M: int((M.abs().where(np.triu(np.ones(M.shape, bool), 1)) > 0.8).sum().sum())
print(f"pairs |r| > 0.80 on the 31 numeric columns: un-imputed {cnt(C31)}, hba1c median-filled "
      f"{cnt(panel[full31].assign(hba1c_pct=med.hba1c_pct).corr())}; on my 24: {cnt(C)}")

Dm = 1 - C.abs().to_numpy()
np.fill_diagonal(Dm, 0)
Lk = linkage(squareform(Dm, checks=False), "average")
order_ = [CORE24[i] for i in leaves_list(optimal_leaf_ordering(Lk, squareform(Dm, checks=False)))]
Co = C.loc[order_, order_]
mask = np.triu(np.ones(Co.shape, bool), 0)
M = np.ma.array(Co.to_numpy(), mask=mask)

fig, ax = plt.subplots(figsize=(9.6, 8.4))
im = ax.imshow(M, cmap=P["diverging"], vmin=-1, vmax=1)
n = len(order_)
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(order_, rotation=90, fontsize=8)
ax.set_yticklabels(order_, fontsize=8)
ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
for i in range(n):
    for j in range(i):
        v = Co.iat[i, j]
        if abs(v) >= 0.4:
            ax.text(j, i, f"{v:+.2f}".replace("+", ""), ha="center", va="center", fontsize=6.6,
                    color="white" if abs(v) > 0.6 else P["ink"])
cb = fig.colorbar(im, ax=ax, shrink=0.55, pad=0.02)
cb.set_label("Pearson r (pairwise complete rows)", fontsize=9)
weak = (Co.abs().to_numpy()[np.tril_indices(n, -1)] < 0.1).mean()
ax.set_title(f"Four tight blocks (sugar and weight, blood and nutrition, liver and kidney, BP);\n{weak:.0%} of the 276 pairs are under 0.1",
             fontsize=11)
ax.text(n - 0.5, 1.5, "Left out: glucose_mmol, ldl_calc_mgdl, egfr\n(computed from columns already here),\n"
        "3 instrument columns and income.\nNumbers only where |r| >= 0.40.\nhba1c_pct is NOT imputed.",
        ha="right", va="top", fontsize=8.5, color=P["ink_soft"])
export(fig, "partC_3.png", f"{SOURCE}, cleaned panel, 24 measured columns, 9,000 patients; each r uses the rows where both values exist "
       f"(hba1c_pct: 6,445). Order: average-linkage clustering on 1 - |r|. {BY}")
show()

# %% [markdown]
# **What this chart shows.** Most of the triangle is pale: the panel is mostly unrelated tests. The dark cells form four blocks: glucose with HbA1c (0.91), BMI and triglycerides; ferritin, haemoglobin, vitamin D, platelets and albumin (0.43-0.56); creatinine with the liver enzymes (0.61-0.68); systolic with diastolic (0.92). HDL is the blue (negative) row inside the sugar-and-weight block.
#
# **Decision it supports:** PCA in Task D runs on these 24 columns, without the derived three, so no measurement votes twice. And since 0.92 is the highest r between two different measurements, nothing here is a twin that should be dropped.
#
# ## Figure 4 · Map: positive screens per 100 screened
#
# The denominator is the people **screened** in each district (the register's programme totals), not the residents: the question is where a screen most often finds disease. First the counterfactual numbers.

# %%
reg["rate"] = reg.diagnosed / reg.screened * 100
pooled = reg.diagnosed.sum() / reg.screened.sum() * 100
r_cnt, r_rate = reg.diagnosed.corr(reg.population), reg.rate.corr(reg.population)
top_cnt = reg.nlargest(3, "diagnosed")
top_rate = reg.nlargest(3, "rate")
print(f"pooled positive rate {pooled:.2f}%; district range {reg.rate.min():.2f} - {reg.rate.max():.2f}%; "
      f"mean of the 24 district rates {reg.rate.mean():.2f}% (not the pooled rate: Week 4's rule)")
print(f"r(diagnosed, population) = {r_cnt:+.4f};  r(positive rate, population) = {r_rate:+.4f}")
print("top 3 by count:", [(r.code, r.district, int(r.diagnosed), round(r.rate, 1)) for r in top_cnt.itertuples()])
print("top 3 by rate: ", [(r.code, r.district, round(r.rate, 2), int(r.screened)) for r in top_rate.itertuples()])
print(f"on both lists: {sorted(set(top_cnt.code) & set(top_rate.code))}")
assert (round(pooled, 2), round(reg.rate.min(), 2), round(reg.rate.max(), 2)) == (25.93, 18.40, 35.16)
assert (round(r_cnt, 4), round(r_rate, 4)) == (0.9766, -0.0592)
assert top_cnt.code.tolist() == ["D17", "D09", "D24"] and top_rate.code.tolist() == ["D04", "D07", "D01"]

# is D04's 35% real or small-number noise? 95% binomial limits around the pooled rate
for r in top_rate.itertuples():
    se = np.sqrt(pooled / 100 * (1 - pooled / 100) / r.screened) * 100
    print(f"   {r.code}: {r.rate:.2f}% on {r.screened:,} screened; 95% limits around the pooled rate "
          f"{pooled - 1.96 * se:.2f} - {pooled + 1.96 * se:.2f}%")

# %%
feats = gl.read_geojson(DATA / "regions.geojson")
lat_ts = gl._collection_lat_ts(feats)
fig, ax = plt.subplots(figsize=(6.6, 6.9))
edges = gl.choropleth(ax, feats, dict(zip(reg.code, reg.rate)), scheme="natural", k=5,
                      legend_title="Positive screens\nper 100 people screened\n(Jenks natural breaks)",
                      fmt="{:.1f}", legend_loc="upper left", legend_anchor=(1.0, 0.98))
print("class breaks:", [round(e, 2) for e in edges])
allx, ally = zip(*[gl.equal_area_xy(*zip(*f["ring"]), lat_ts=lat_ts) for f in feats])
allx, ally = np.concatenate(allx), np.concatenate(ally)
ax.set_xlim(allx.min() - 20, allx.max() + 20)
ax.set_ylim(ally.min() - 20, ally.max() + 20)
pts = {f["code"]: gl.equal_area_xy(*gl.representative_point(f["ring"]), lat_ts=lat_ts) for f in feats}
name = dict(zip(reg.code, reg.district))
box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)
for r in top_rate.itertuples():
    x, y = pts[r.code]
    ax.annotate(f"{name[r.code]}\n{r.rate:.1f}", (x, y), ha="center", va="center", fontsize=8.5,
                fontweight="bold", color=P["ink"], bbox=box)
for r in top_cnt.itertuples():
    x, y = pts[r.code]
    ax.plot(x, y, marker="o", ms=17, mfc="none", mec=P["series"][1], mew=2.2)
    ax.annotate(f"{name[r.code]} {r.rate:.1f}", (x, y), xytext=(0, -15), textcoords="offset points",
                ha="center", va="top", fontsize=8, color=P["ink"], bbox=box)
ax.legend_.set_frame_on(False)
ax.add_artist(ax.legend_)
ax.legend(handles=[Line2D([], [], marker="o", ms=11, mfc="none", mec=P["series"][1], mew=2.0, ls="",
                          label="top 3 by COUNT of positive\nscreens (D17, D09, D24):\nwhere a count map points")],
          loc="upper left", bbox_to_anchor=(1.0, 0.62), fontsize=8, frameon=False)
ax.set_title("Dirgah, Gulrez and Ashkan find the most disease per screen;\nthe three biggest counts sit in the middle of the scale",
             fontsize=11.5, loc="left", x=-0.02)
export(fig, "partC_4.png", f"{SOURCE}, district_health.csv (programme totals, 24 districts; the D00 row is inside D17 and left out). "
       f"Rate = diagnosed / screened x 100; pooled {pooled:.2f}%. Equal-area projection. {BY}")
show()

# %% [markdown]
# **What this chart shows.** The darkest districts are Dirgah (35.2), Gulrez (30.4) and Ashkan (29.9): the places where a screen most often comes back positive. The three circled districts, the biggest by count, are mid-scale (25.1-27.7%). Their counts are big because their populations are big.
#
# **The counterfactual.** Mapped as a raw count of positive screens, the figure would be a population map (r = +0.977 with population) and would send the six clinics towards **Qilabad (D17), Ilyaspur (D09) and Zhobara (D24)**. Per 100 screened, it points at **Dirgah (D04), Gulrez (D07) and Ashkan (D01)**. The two top-3 lists share **zero** districts. The rate is almost uncorrelated with population (r = -0.06), so it isn't just tracking size.
#
# **Decision it supports:** I recommend siting by the positive rate per 100 screened. D04's 35.2% comes from 24,284 screens, far outside the 25.4-26.5% band chance would give a district that size, so it's not a small-number artefact. One caveat for the Ministry: the rate is among people *screened*, and coverage runs from 2.6 to 6.1 screened per 100 residents, so the next step is to check that the high-rate districts aren't simply screening only the sickest. And the national figure is the pooled 25.93%, not the 26.18% mean of the 24 district rates.
