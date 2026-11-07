# %% [markdown]
# # Week 7 - Task F1 (bonus): the same pipeline on real data
#
# **Did Ansett's network recover from the 1989 pilots' dispute, and can the by-class numbers be trusted?** Audit, clean, decisions table and one screen, on a real file with a date column and two categorical keys (route, cabin class).
#
# **Source.** Ansett Airlines weekly passenger numbers, 10 Australian routes × 3 cabin classes, 22 June 1987 - 16 November 1992, as published in the R package `tsibbledata` (dataset `ansett`) by the tidyverts team, https://github.com/tidyverts/tsibbledata . **Downloaded 7 November 2026** with `get_data.py`; the SHA-256 is in `data/SOURCE.txt`.
#
# Run `python get_data.py` once (it needs `pyreadr`), then this notebook or `python partF_real_data.py`.

# %%
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

try:
    HERE = Path(__file__).resolve().parent
    IN_NOTEBOOK = False
    matplotlib.use("Agg")
except NameError:
    HERE = Path.cwd()
    IN_NOTEBOOK = True
import matplotlib.pyplot as plt

for cand in (HERE.parent, HERE.parent / "assignments", HERE):
    if (cand / "dashlib.py").exists():
        sys.path.insert(0, str(cand))
        break
import dashlib as dl
import vizlib as vl

RAW = HERE / "data" / "ansett_raw.csv"
if not RAW.exists():
    raise SystemExit("Run get_data.py first: it downloads data/ansett_raw.csv.")
CLEAN = HERE / "clean"
CLEAN.mkdir(exist_ok=True)
vl.style_defaults()


def show():
    plt.show() if IN_NOTEBOOK else plt.close("all")


DECISIONS = []


def decide(what, detected, rule, rows):
    DECISIONS.append((what, detected, rule, rows))


raw = pd.read_csv(RAW)
print((HERE / "data" / "SOURCE.txt").read_text(encoding="utf-8"))

# %% [markdown]
# ## 1 · Audit

# %%
print(f"rows {len(raw)}, columns {list(raw.columns)}")
print("dtypes:", raw.dtypes.astype(str).to_dict())
d = raw.copy()
d["week"] = pd.to_datetime(d.week_start, format="%Y-%m-%d")
assert (d.week == pd.Timestamp("1970-01-01") + pd.to_timedelta(d.week_r_day, unit="D")).all()
print(f"weeks {d.week.min().date()} -> {d.week.max().date()}, weekday of every row: {d.week.dt.day_name().unique().tolist()}")
print(f"routes {d.Airports.nunique()}: {sorted(d.Airports.unique())}")
print(f"classes: {d.Class.value_counts().to_dict()}")
print(f"key (week, route, class) duplicated: {int(d.duplicated(['week', 'Airports', 'Class']).sum())}; "
      f"blank passengers {int(d.Passengers.isna().sum())}; negative {int((d.Passengers < 0).sum())}; zero {int((d.Passengers == 0).sum())}; "
      f"non-integer {int((d.Passengers % 1 != 0).sum())}")
decide("`Week` stored as R's day number (days since 1970-01-01), not a date",
       "dtype float; 7130 etc.; every value lands on a Monday",
       "Convert with an explicit origin (`get_data.py` keeps both); never sort or plot the number", f"{len(d):,} converted")

cal = pd.date_range(d.week.min(), d.week.max(), freq="7D")
grid = pd.MultiIndex.from_product([cal, sorted(d.Airports.unique()), ["Economy", "Business", "First"]], names=["week", "Airports", "Class"])
full = d.set_index(["week", "Airports", "Class"]).Passengers.reindex(grid)
miss = full[full.isna()].reset_index()
print(f"\ncalendar {len(cal)} weeks x 10 routes x 3 classes = {len(grid):,} slots; rows {len(d):,}; empty slots {len(miss):,}")
print(miss.groupby("Class").size().to_dict())
bus_first = d[d.Class == "Business"].groupby("Airports").week.min()
print(f"Business first appears: {bus_first.unique()}")
print("non-Business empty slots:")
print(miss[miss.Class != "Business"].groupby("week").agg(routes=("Airports", lambda s: sorted(set(s))), slots=("Class", "size")).to_string())

# %% [markdown]
# Two kinds of empty slot, and they mean different things:
#
# - **Business is empty for every route before 10 July 1989.** That's not missing data; the class didn't exist yet. The network total doesn't jump when it appears (73,831 the week before, 69,279 that week) while Economy drops by about the same, so Business was carved out of Economy. Class shares before and after July 1989 are therefore not comparable.
# - **14 September 1987 is missing for Economy and First on 5 routes**, and one more slot (SYD-PER First, 1 January 1990). Real gaps. A network total for those weeks would be short, so it isn't computed and the line breaks.

# %%
t = d.pivot_table(index="week", columns="Class", values="Passengers", aggfunc="sum").reindex(cal)
print(t.loc["1989-06-26":"1989-07-17"].to_string())
n_bus_pre = int(((miss.Class == "Business") & (miss.week < "1989-07-10")).sum())
gap_week = miss[(miss.Class != "Business")].week.unique()
decide("Business class empty for every route before 1989-07-10",
       "Reindex to the full weekly calendar; the empty slots stop on the same Monday on all 10 routes; network total continuous across it",
       "Class not offered yet, not missing: left empty, never zero. No class-share comparison across July 1989", f"{n_bus_pre:,} slots")
other_missing = int((miss.Class != "Business").sum()) - 0
decide("Gaps: 1987-09-14 (Economy and First, 5 routes), 1990-01-01 (SYD-PER First) and 2 single Business weeks",
       "Same calendar reindex",
       "Not filled. The network total is only computed for weeks where every route that flies has filed; that week is a break in the line",
       f"{len(miss) - n_bus_pre} slots")

# %% [markdown]
# ### The zeros: the 1989 pilots' dispute

# %%
z = d[d.Passengers == 0]
print(f"zero rows: {len(z)}, first {z.week.min().date()}, last {z.week.max().date()}; zero weeks outside Aug-Dec 1989: {int((~z.week.between('1989-08-01', '1989-12-31')).sum())}")
net_all = t.sum(axis=1, min_count=1)
print(net_all.loc["1989-08-07":"1990-01-08"].astype(int).to_string())

# %% [markdown]
# All 297 zeros fall between 21 August and 25 December 1989: the Australian domestic pilots' dispute, when the airline flew almost nothing. These zeros are **true** (no flights, no passengers), unlike a missing week. But they aren't demand either, so they stay in the clean file, flagged, and are left out of any average and shaded on every chart.

# %%
dispute = (d.week >= "1989-08-14") & (d.week <= "1990-01-01")
d["dispute"] = dispute
decide("297 zero rows, 21 Aug - 25 Dec 1989 (the pilots' dispute)",
       "Value scan; every zero falls in those 19 weeks, and the network total collapses from 61,589 to 0",
       "True zeros, kept and flagged `dispute = True`. Excluded from yearly averages (1989 is not compared) and shaded on charts",
       f"{len(z)} zeros, {int(dispute.sum())} rows flagged")

# %% [markdown]
# ### The named defect: Economy passengers filed as Business from 16 March 1992

# %%
cls = d.pivot_table(index="week", columns="Class", values="Passengers", aggfunc="sum")
cls["All"] = cls.sum(axis=1)
print(cls.loc["1992-02-24":"1992-07-06"].astype(int).to_string())
pre = cls.loc["1992-01-06":"1992-03-09"]
win = cls.loc["1992-03-16":"1992-06-08"]
print(f"\nnetwork Jan - 9 Mar 1992: Business {pre.Business.mean():,.0f}/week, Economy {pre.Economy.mean():,.0f}, all {pre.All.mean():,.0f}")
print(f"network 16 Mar - 8 Jun 1992: Business {win.Business.mean():,.0f}/week ({win.Business.mean() / pre.Business.mean():.1f}x), "
      f"Economy {win.Economy.mean():,.0f} ({win.Economy.mean() / pre.Economy.mean() - 1:+.0%}), all {win.All.mean():,.0f} ({win.All.mean() / pre.All.mean() - 1:+.0%})")
bus = d[d.Class == "Business"].pivot(index="week", columns="Airports", values="Passengers")
jump = (bus.loc["1992-03-16"] / bus.loc["1992-03-09"]).sort_values()
print("Business, 9 -> 16 Mar 1992, by route:", jump.round(1).to_dict())
one_week = cls.loc["1992-03-16"] - cls.loc["1992-03-09"]
print(f"that one week: Business {one_week.Business:+,.0f}, Economy {one_week.Economy:+,.0f}, all classes {one_week.All:+,.0f}")
assert win.Business.mean() / pre.Business.mean() > 3 and abs(win.All.mean() / pre.All.mean() - 1) < 0.10
assert (jump > 2).sum() == 8

# %% [markdown]
# On **16 March 1992** network Business goes up about fourfold in one week, on 8 of the 10 routes at once, while Economy drops by roughly the same number and the all-class total barely moves. Passengers don't upgrade overnight on eight routes together; Economy passengers were being sold or counted as Business for about three months (it fades back through June). A by-class chart reads it as a Business boom; the all-class total is fine.
#
# **Rule:** every class figure from 16 Mar to 22 Jun 1992 is flagged `class_reliable = False`. Nothing is moved between classes (I can't say how many were really Economy), and the screen uses all-class totals except the panel that shows the defect.

# %%
first_bad, last_bad = pd.Timestamp("1992-03-16"), pd.Timestamp("1992-06-29")
d["class_reliable"] = ~d.week.between(first_bad, last_bad - pd.Timedelta(days=1))
n_bad = int((~d.class_reliable).sum())
decide("Economy passengers filed as Business, network-wide, 16 Mar - 22 Jun 1992",
       f"Business x{win.Business.mean() / pre.Business.mean():.1f} in one week on 8 of 10 routes at once, Economy down by about the same, all-class total within 10%",
       "Not repaired (the true split is unknown). Flagged `class_reliable = False`; the screen uses all-class totals; the defect panel labels it",
       f"{n_bad} rows flagged")

# %% [markdown]
# ## 2 · Clean file and decisions table

# %%
d.drop(columns=["week_r_day", "week_start"]).assign(week=lambda x: x.week.dt.strftime("%Y-%m-%d")).to_csv(CLEAN / "ansett_clean.csv", index=False)
complete = full.unstack(["Airports", "Class"])
econ_first = [c for c in complete.columns if c[1] != "Business"]
ok_week = complete[econ_first].notna().all(axis=1)
net = net_all.where(ok_week)
net.rename("passengers_all_classes").to_frame().assign(dispute=lambda x: (x.index >= "1989-08-14") & (x.index <= "1990-01-01")) \
   .rename_axis("week").reset_index().assign(week=lambda x: x.week.dt.strftime("%Y-%m-%d")).to_csv(CLEAN / "ansett_network_weekly.csv", index=False)
print(f"network weeks with a total: {int(net.notna().sum())} of {len(cal)} (dropped: {[str(w.date()) for w in net.index[net.isna()]]})")
lines = ["# Task F1 - decisions table (Ansett, real data)", "", "| # | What | How I detected it | Rule applied | Rows affected |", "|---|---|---|---|---|"]
for i, (w, h, r, n) in enumerate(DECISIONS, 1):
    lines.append(f"| {i} | {w} | {h} | {r} | {n} |")
(HERE / "partF_decisions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
if IN_NOTEBOOK:
    from IPython.display import Markdown, display
    display(Markdown("\n".join(lines)))

# %% [markdown]
# ## 3 · The numbers for the screen
#
# Windows fixed before plotting: **1988** (the last full year before the dispute) against **1991** (the first full year after it). 1989 and 1990 are not compared, and 1992 is partial (data end 16 Nov).

# %%
yr = net.groupby(net.index.year).agg(["mean", "count"])
print(yr.round(0).to_string())
m88, m91 = net.loc["1988"].mean(), net.loc["1991"].mean()
pre_level = net.loc["1989-01-02":"1989-08-07"].mean()
after = net.loc["1990-01-01":]
rec = after[after.rolling(4).mean() >= pre_level].index.min()
print(f"1988 {m88:,.0f}/week -> 1991 {m91:,.0f}/week = {m91 / m88 - 1:+.1%}")
print(f"pre-dispute 1989 level {pre_level:,.0f}/week; first week the 4-week mean is back above it: {rec.date()}")
r = d[~d.dispute].assign(year=d.week.dt.year)
by_route = r[r.year.isin([1988, 1991])].groupby(["Airports", "year", "week"]).Passengers.sum().groupby(["Airports", "year"]).mean().unstack()
by_route["chg"] = (by_route[1991] / by_route[1988] - 1) * 100
by_route = by_route.sort_values(1991)
print(by_route.round(1).to_string())
ov_check = d[~d.dispute].groupby("week").Passengers.sum().loc["1991"].mean()
print(f"check: sum over the 10 routes = network ({ov_check:,.0f} vs {m91:,.0f}); routes and classes are exclusive, nothing double counts")
assert abs(ov_check - m91) < 1

# %% [markdown]
# ## 4 · The screen

# %%
INK, SOFT, MUTED, GRID = vl.PALETTE["ink"], vl.PALETTE["ink_soft"], vl.PALETTE["muted"], vl.PALETTE["grid"]
CC = {"Economy": vl.PALETTE["series"][0], "Business": vl.PALETTE["series"][1], "First": vl.PALETTE["series"][2]}
print(dl.channel_conflicts([{"panel": "kpi"}, {"panel": "network", "x": "week", "y": "passengers"},
                            {"panel": "melsyd", "x": "week", "y": "passengers", "hue": "class"},
                            {"panel": "routes", "x": "passengers", "y": "route", "shape": "year"}]))
fig = plt.figure(figsize=(15, 10))
axd = dl.dashboard_grid(fig, [["kpi", "network", "network"], ["routes", "melsyd", "melsyd"]],
                        headline=f"Ansett came back bigger after the 1989 pilots' dispute: {m91 / m88 - 1:+.0%} passengers a week in 1991 than in 1988",
                        standfirst="Weekly passengers, all cabin classes, 10 routes, 22 Jun 1987 - 16 Nov 1992. 1988 vs 1991 = the full years either side of the dispute "
                                   "(Aug-Dec 1989, shaded). Real data: tsibbledata `ansett`.",
                        height_ratios=[1, 1.15], width_ratios=[0.95, 1, 1], hspace=0.5, wspace=0.42, top=0.88)
dl.kpi_tile(axd["kpi"], "Mean weekly passengers, 1991", m91, delta=f"{m91 / m88 - 1:+.1%} vs 1988 ({m88:,.0f})", good="neutral",
            note=f"Back above the pre-dispute level\n({pre_level:,.0f}/week) from {rec:%d %b %Y}.")

ax = axd["network"]
ax.plot(net.index, net.values / 1000, color=INK, lw=1.2)
ax.axvspan(pd.Timestamp("1989-08-14"), pd.Timestamp("1990-01-01"), color=GRID, lw=0, zorder=0)
ax.text(pd.Timestamp("1989-10-20"), 108, "pilots'\ndispute", ha="center", fontsize=8.5, color=SOFT, va="top")
for yv, (lo, hi), lab in [(m88, ("1988-01-01", "1988-12-31"), "1988 mean"), (m91, ("1991-01-01", "1991-12-31"), "1991 mean")]:
    ax.plot([pd.Timestamp(lo), pd.Timestamp(hi)], [yv / 1000] * 2, color=vl.PALETTE["series"][0], lw=2.4)
    ax.text(pd.Timestamp(lo) + pd.Timedelta(days=180), 32, f"{lab}\n{yv / 1000:.1f}k a week", fontsize=8.5, color=vl.PALETTE["series"][0], ha="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.annotate("14 Sep 1987: 5 routes\nnot filed (gap)", xy=(pd.Timestamp("1987-09-14"), 70), xytext=(pd.Timestamp("1987-10-20"), 18),
            fontsize=8, color=SOFT, arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8))
ax.set_ylim(0, 115)
ax.set_ylabel("Passengers per week, thousands\n(all classes, 10 routes)")
ax.set_title("The network fell to zero for most of the dispute and was above its old level within months", loc="left", fontsize=11)

ax = axd["routes"]
yy = np.arange(len(by_route))
ax.hlines(yy, by_route[1988] / 1000, by_route[1991] / 1000, color=GRID, lw=3, zorder=1)
ax.scatter(by_route[1988] / 1000, yy, color=MUTED, marker="o", s=34, zorder=2, label="1988")
ax.scatter(by_route[1991] / 1000, yy, color=INK, marker="D", s=34, zorder=3, label="1991")
ax.set_yticks(yy, by_route.index)
ax.set_xlim(0, None)
ax.set_xlabel("Mean passengers per week, thousands (all classes)")
ax.legend(frameon=False, loc="lower right", fontsize=8.5)
ax.set_title("8 of 10 routes grew; the two Gold Coast\n(OOL) routes did not", loc="left", fontsize=11)
for yi, (rt, row) in zip(yy, by_route.iterrows()):
    ax.text(max(row[1988], row[1991]) / 1000 + 0.6, yi, f"{row.chg:+.0f}%", va="center", fontsize=7.5, color=SOFT)

ax = axd["melsyd"]
w = cls.loc["1991-07-01":"1992-11-16"]
for c in ["Economy", "Business", "First"]:
    ax.plot(w.index, w[c] / 1000, color=CC[c], lw=1.6)
    ax.text(w.index[-1] + pd.Timedelta(days=8), w[c].iloc[-1] / 1000, c, color=CC[c], fontsize=9, fontweight="bold", va="center")
ax.axvspan(first_bad, last_bad, color=GRID, lw=0, zorder=0)
ax.text(first_bad + pd.Timedelta(days=4), 50, "16 Mar - 22 Jun 1992: Economy\nfiled as Business on 8 routes\n(all-class total flat)", fontsize=8.5, color=INK, va="top")
ax.set_ylim(0, 110)
ax.set_xlim(w.index[0], w.index[-1] + pd.Timedelta(days=70))
ax.set_ylabel("Passengers per week, thousands,\nby class (10 routes)")
ax.set_title(f"The named defect: Business 'jumped' x{win.Business.mean() / pre.Business.mean():.1f} in one week while Economy fell by the same", loc="left", fontsize=11)

vl.save_fig(fig, HERE / "partF_screen.png",
            note="Source: Ansett Airlines weekly passengers via the R package tsibbledata (dataset ansett), github.com/tidyverts/tsibbledata, downloaded 7 Nov 2026. "
                 "2 gap weeks not filled; 297 dispute zeros shaded; class split flagged Mar-Jun 1992. Chart: Syed Sami Ullah.")
show()

# %% [markdown]
# **What the screen shows.** Weekly passengers dropped to nothing during the dispute and were back above the early-1989 level within about four months; 1991 averaged 15.5% more a week than 1988, and 8 of the 10 routes grew (the two Gold Coast routes fell 4-14%). The bottom-right panel is the named defect: a fourfold one-week "Business boom" in March 1992, on 8 routes at once, that is really Economy passengers counted as Business, which is why the top panels only use all-class totals.
