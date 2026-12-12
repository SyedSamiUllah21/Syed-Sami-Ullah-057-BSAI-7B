# %% [markdown]
# # Week 8 - Task F3 (bonus): the leak, as a curve
#
# Task E measured the leak at two sample sizes. Here it is at seven: `honest_vs_leaked()` at n = 100, 200, 400, 800, 1,600, 3,200 and 9,000, for two labels:
#
# - **`questionnaire_arm`**: randomised at check-in, so it has **no** signal. The honest score should sit at chance at every n; anything above it is the procedure measuring itself.
# - **`diagnosis`**: the real label, with **real** signal in the lab panel.
#
# Same configuration as Task E3: the 31 numeric columns median-filled (medians from the 9,000 cleaned rows), all 496 pairwise products, `SelectKBest(f_classif, k=10)`, logistic regression, 5-fold stratified CV averaged over 10 seeds. Because one random subsample of 100 patients is noisy, each n below 9,000 is drawn **10 times** (sampling seed 8) and I report the mean and the spread across draws.
#
# Reads `../submission/clean/` (run Task A first). Writes `partF_leak_curve.png` and `partF_results.csv`.

# %%
import sys
import textwrap
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

warnings.filterwarnings("ignore")

try:
    HERE = Path(__file__).resolve().parent      # running as partF_bonus/partF_leak_curve.py
    IN_NOTEBOOK = False
except NameError:
    HERE = Path.cwd()                           # running the notebook from partF_bonus/
    IN_NOTEBOOK = True
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def find_root(start):
    for cand in (start.parent, start, start.parent / "assignments"):
        if (cand / "data" / "screening_panel.csv").exists() and (cand / "edalib.py").exists():
            return cand
    raise SystemExit("Can't find data/ and the toolkits: keep partF_bonus/ inside week8/.")


ROOT = find_root(HERE)
sys.path.insert(0, str(ROOT))
import edalib as el
import vizlib as vl

CLEAN = ROOT / "submission" / "clean"
if not (CLEAN / "screening_clean.csv").exists():
    raise SystemExit("Run submission/partA_process.py first: it writes submission/clean/.")
vl.style_defaults()
P = vl.PALETTE


def show():
    plt.show() if IN_NOTEBOOK else plt.close("all")


panel = pd.read_csv(CLEAN / "screening_clean.csv")
kinds = pd.read_csv(CLEAN / "column_kinds.csv")
NUM31 = kinds.column[kinds.numeric_31].tolist()
X = panel[NUM31].fillna(panel[NUM31].median()).to_numpy()
LABELS = {"questionnaire_arm": "questionnaire arm (random: no signal)", "diagnosis": "diagnosis (real signal)"}
SIZES = [100, 200, 400, 800, 1600, 3200, 9000]
DRAWS, SAMPLE_SEED = 10, 8
print(f"{len(X):,} rows x {X.shape[1]} columns; sizes {SIZES}; {DRAWS} random draws per size below 9,000")

# %%
t0 = time.time()
rng = np.random.default_rng(SAMPLE_SEED)
rows = []
for n in SIZES:
    draws = [np.arange(len(X))] if n == len(X) else [rng.choice(len(X), n, replace=False) for _ in range(DRAWS)]
    for d, idx in enumerate(draws):
        for lab in LABELS:
            yy = panel[lab].to_numpy()[idx]
            r = el.honest_vs_leaked(X[idx], yy, k=10, seeds=range(10))
            rows.append({"label": lab, "n": n, "draw": d, "chance": r["chance"], "honest": r["honest_mean"],
                         "leaked": r["leaked_mean"], "gap": r["gap"]})
res = pd.DataFrame(rows)
print(f"{len(res)} runs in {time.time() - t0:.0f} s")
res.to_csv(HERE / "partF_results.csv", index=False)
summ = (res.groupby(["label", "n"])[["chance", "honest", "leaked", "gap"]].agg(["mean", "std"]).round(4))
summ

# %%
s = res.groupby(["label", "n"])[["chance", "honest", "leaked", "gap"]].mean()
arm, dia = s.loc["questionnaire_arm"], s.loc["diagnosis"]
print("questionnaire arm, mean gap by n:", arm.gap.round(3).to_dict())
print("diagnosis,         mean gap by n:", dia.gap.round(3).to_dict())
print(f"arm: honest minus chance, worst over n: {(arm.honest - arm.chance).abs().max():.3f}")
assert 0.175 < arm.gap.loc[100] < 0.195 and arm.gap.loc[9000] < 0.04          # big at small n, small at full size
assert (arm.gap.loc[100] > arm.gap.loc[800] > arm.gap.loc[9000])
assert dia.gap.abs().max() < 0.05 and dia.honest.loc[9000] > 0.85

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
for ax, lab in zip(axes, LABELS):
    g = res[res.label == lab].groupby("n")
    m, sd = g[["honest", "leaked", "chance"]].mean(), g[["honest", "leaked"]].std().fillna(0)
    xs = m.index.to_numpy()
    ax.fill_between(xs, m.honest, m.leaked, color=P["highlight"], alpha=0.16, lw=0)
    for col, c, mk, ls in [("leaked", P["series"][1], "s", "-"), ("honest", P["series"][0], "o", "-")]:
        ax.errorbar(xs, m[col], yerr=sd[col], color=c, marker=mk, ms=5, lw=2, capsize=2.5, elinewidth=0.9, ls=ls)
    ax.plot(xs, m.chance, color=P["ink_soft"], lw=1.1, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(SIZES)
    ax.set_xticklabels([f"{v:,}" for v in SIZES], fontsize=8.5)
    ax.minorticks_off()
    ax.set_xlabel("patients in the sample (log scale)")
    ax.set_title(LABELS[lab], fontsize=10.5)
    g100 = m.leaked.loc[100] - m.honest.loc[100]
    g9k = m.leaked.loc[9000] - m.honest.loc[9000]
    ax.annotate(f"gap {g100:+.3f}", (100, (m.leaked.loc[100] + m.honest.loc[100]) / 2), xytext=(10, -16 if lab == "diagnosis" else 0),
                textcoords="offset points", fontsize=8.5, color=P["highlight"], va="center", fontweight="bold")
    ax.annotate(f"gap {g9k:+.3f}", (9000, m.leaked.loc[9000]), xytext=(-4, 12), textcoords="offset points",
                fontsize=8.5, color=P["highlight"], ha="right", fontweight="bold")
axes[0].set_ylim(0.40, 0.85)
axes[1].set_ylim(0.70, 0.95)
axes[0].set_ylabel("5-fold CV accuracy (mean of 10 seeds)")
axes[0].annotate("chance", (9000, s.loc["questionnaire_arm"].chance.loc[9000]), xytext=(-4, -12),
                 textcoords="offset points", ha="right", fontsize=8.5, color=P["ink_soft"])
axes[1].annotate("baseline (always 'negative'), per sample", (1600, s.loc["diagnosis"].chance.loc[1600]), xytext=(0, -12),
                 textcoords="offset points", ha="center", fontsize=8.5, color=P["ink_soft"])
axes[0].legend(handles=[Line2D([], [], color=P["series"][1], marker="s", lw=2, label="leaked: scaled + selected on all rows first"),
                        Line2D([], [], color=P["series"][0], marker="o", lw=2, label="honest: every step inside the CV"),
                        Patch(color=P["highlight"], alpha=0.16, label="the gap = accuracy the leak invented"),
                        Line2D([], [], color=P["ink_soft"], ls=":", label="chance / baseline")],
               loc="upper right", fontsize=8.2)
fig.suptitle("On a random label the leak invents 18 points at n = 100 and shrinks with n; on a real label it was never large",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold", y=1.02)
fig.tight_layout()
note = ("Source: synthetic course data, CDB601220 Week 8, cleaned screening panel (9,000 patients). 31 numeric columns, median-filled, "
        "expanded to 496 pairwise products, SelectKBest(k=10), logistic regression, StratifiedKFold(5) over seeds 0-9 (edalib.honest_vs_leaked). "
        f"Each n below 9,000 is {DRAWS} random draws (seed {SAMPLE_SEED}); bars = 1 sd across draws. Line chart: y axes do not start at 0, "
        "and chance is drawn. Chart: Syed Sami Ullah.")
vl.save_fig(fig, HERE / "partF_leak_curve.png", note="\n".join(textwrap.wrap(note, width=int(fig.get_figwidth() * 17))))
show()

# %% [markdown]
# **What this chart shows.** Left: on a label that is pure chance, the leaked score starts 18 points above the honest one at 100 patients and slides down as n grows (+0.022 at 9,000), while the honest score stays at chance the whole way (at or a little under the majority-class rate, which is what a model with nothing to learn does). Right: on the real diagnosis the two lines almost sit on top of each other at every n.
#
# ### Why the gap collapses in one case and was never large in the other
#
# On the random arm, every one of the 496 columns is noise, so the ten `SelectKBest` picks are just the columns that happened to line up with *these* labels; at 100 patients luck can line ten of them up very well, and the leaked score is that luck, tested on the same rows it was found on. More patients make luck weaker (a column has to line up with thousands of coin flips), so the invented accuracy shrinks with n, though it hasn't reached zero even at 9,000. On the diagnosis the strongest columns (glucose, HbA1c, BMI and their products) are strong in *any* sample, so the selector picks nearly the same ten whether or not it sees the test rows; leaking hands it almost nothing it wouldn't have found anyway. Together the curves say: **a published accuracy from a small study is most inflated exactly when the true signal is weakest**, so a small study reporting a modest score on a hard problem (like the memo's 66% on 200 patients) is the case to distrust most, and the only fix is to see that the selection was done inside the cross-validation.
