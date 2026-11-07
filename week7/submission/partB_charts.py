# %% [markdown]
# # Week 7 - Task B: the static spine
#
# Four charts, four kinds of question, all read from `submission/clean/` (written by Task A):
#
# | # | Question type | Data | Decision it supports |
# |---|---|---|---|
# | 1 | **Trend** | `ridership_daily` | Is service getting better or worse? |
# | 2 | **Composition** (part-to-whole) | `fare_revenue` | Is the fare box recovering because of ridership or fares? |
# | 3 | **Map** (comparison across places), normalized | register + GeoJSON | Where should the next corridor go? |
# | 4 | **Distribution** | `routes` | Which routes should a punctuality programme start with? |
#
# Run Task A first.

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
    HERE = Path.cwd() / "submission"
    IN_NOTEBOOK = True
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def find_root(start):
    for cand in (start.parent, start, start.parent / "assignments", start / "assignments"):
        if (cand / "data" / "district_transit.csv").exists() and (cand / "dashlib.py").exists():
            return cand
    raise SystemExit("Can't find data/ and the toolkits. Put this folder next to them (see README).")


ROOT = find_root(HERE)
sys.path.insert(0, str(ROOT))
import dashlib as dl
import geolib as gl
import vizlib as vl

CLEAN = HERE / "clean"
if not (CLEAN / "ridership_daily_clean.csv").exists():
    raise SystemExit("Run partA_process.py first: it writes clean/.")
CHARTS = ROOT / "charts" if (ROOT / "charts").exists() or IN_NOTEBOOK else HERE
CHARTS.mkdir(exist_ok=True)
vl.style_defaults()


def show():
    plt.show() if IN_NOTEBOOK else plt.close("all")


def save(fig, name, note):
    """Save to submission/ (the hand-in) and to charts/, 300 dpi, with the source line."""
    vl.save_fig(fig, HERE / name, note=note)
    if CHARTS != HERE:
        fig.savefig(CHARTS / name, dpi=300, bbox_inches="tight", facecolor=vl.PALETTE["surface"])


MODES = ["Metro", "BRT", "Bus", "Ferry"]
COL = {"Metro": vl.PALETTE["series"][0], "BRT": vl.PALETTE["series"][2],
       "Bus": vl.PALETTE["series"][1], "Ferry": vl.PALETTE["series_4th"]}
MK = dict(zip(MODES, vl.MARKERS))
INK, SOFT, MUTED = vl.PALETTE["ink"], vl.PALETTE["ink_soft"], vl.PALETTE["muted"]
SRC = "Source: synthetic course data, CDB601220 Week 7 ({}), cleaned by partA_process.py. Chart: Syed Sami Ullah."

daily = pd.read_csv(CLEAN / "ridership_daily_clean.csv", parse_dates=["date"])
fare = pd.read_csv(CLEAN / "fare_parts.csv")
reg = pd.read_csv(CLEAN / "district_transit_clean.csv")
rt = pd.read_csv(CLEAN / "routes_clean.csv")
feats = gl.read_geojson(ROOT / "data" / "regions.geojson")
assert daily.filed.sum() == 2_129 and len(fare) == 216 and len(reg) == 24 and len(rt) == 36

# %% [markdown]
# ## Chart 1 · Trend: on-time rate by month, per mode and for the network
#
# Punctuality is a ratio of two counts, so a month's rate is `sum(trips_on_time) / sum(trips_operated)` over the days that were filed (never a mean of daily percentages). The 7 impossible days are out of both sums. A month is drawn only from the days that exist, and the number of filed days is kept so a thin month can be flagged.

# %%
p = daily[daily.filed & daily.punct_ok].copy()
p["month"] = p.date.dt.to_period("M")
m = p.groupby(["month", "mode"])[["trips_on_time", "trips_operated"]].sum()
m["rate"] = m.trips_on_time / m.trips_operated * 100
rate = m.rate.unstack()[MODES]
net = p.groupby("month")[["trips_on_time", "trips_operated"]].sum()
net = net.trips_on_time / net.trips_operated * 100
filed_days = daily[daily.filed].assign(month=lambda d: d.date.dt.to_period("M")).groupby(["month", "mode"]).size().unstack()[MODES]
dim = pd.Series(rate.index.days_in_month, index=rate.index)
thin = filed_days.lt(dim * 0.75, axis=0)
print("months where a mode filed under 75% of its days:")
print(filed_days[thin.any(axis=1)].to_string())
mean_of_pcts = (p.assign(r=p.trips_on_time / p.trips_operated * 100).groupby("month").r.mean())
print(f"\nnetwork, 2025-04: sum/sum {net.iloc[0]:.2f}% vs a mean of daily percentages {mean_of_pcts.iloc[0]:.2f}% (wrong, weights a ferry day like a bus day)")

q = p.assign(q=p.date.dt.to_period("Q"))
dec = dl.rate_decomposition(q[q.q == "2025Q2"], q[q.q == "2026Q2"], "mode", "trips_on_time", "trips_operated")
print(f"2025Q2 -> 2026Q2: network {dec['rate_before']:.2f}% -> {dec['rate_after']:.2f}% ({dec['change']:+.2f} pts); "
      f"within {dec['within']:+.2f}, mix {dec['mix']:+.2f}, reversal={dec['reversal']}")
print(dec["groups"].round(2).to_string())
assert round(dec["rate_before"], 2) == 78.87 and round(dec["rate_after"], 2) == 80.60 and round(dec["change"], 2) == 1.73
assert round(dec["within"], 2) == -1.10 and round(dec["mix"], 2) == 2.82 and dec["reversal"]
g = dec["groups"]
assert (g.delta < 0).all() and round(g.delta.min(), 2) == -1.31 and round(g.delta.max(), 2) == -0.85
assert round(g.loc["Metro", "share_before"], 1) == 10.9 and round(g.loc["Metro", "share_after"], 1) == 21.8
assert round(g.loc["Bus", "share_before"], 1) == 71.6 and round(g.loc["Bus", "share_after"], 1) == 57.6

# %%
x = rate.index.to_timestamp() + pd.Timedelta(days=14)
complete = rate.index < pd.Period("2026-09", "M")
fig, ax = plt.subplots(figsize=(10, 5.6))
for md in MODES:
    ax.plot(x[complete], rate[md][complete], color=COL[md], marker=MK[md], ms=4.5, lw=1.8)
    ax.plot(x[-2:], rate[md].iloc[-2:], color=COL[md], lw=1.2, ls=":", alpha=0.7)
    ax.plot(x[-1:], rate[md].iloc[-1:], marker=MK[md], ms=5, mfc="white", mec=COL[md], ls="none")
    ax.text(x[-1] + pd.Timedelta(days=12), rate[md].iloc[-2], md, color=COL[md], fontsize=10, fontweight="bold", va="center")
ax.plot(x[complete], net[complete], color=INK, lw=2.6, ls="--")
ax.plot(x[-2:], net.iloc[-2:], color=INK, lw=1.2, ls=":")
ax.text(x[-1] + pd.Timedelta(days=12), net.iloc[-2] + 2.2, "Network\n(all modes)", color=INK, fontsize=10, fontweight="bold", va="center")
for qs, label in [("2025-04-01", "2025 Q2"), ("2026-04-01", "2026 Q2")]:
    ax.axvspan(pd.Timestamp(qs), pd.Timestamp(qs) + pd.offsets.QuarterEnd(0) + pd.Timedelta(days=1), color=vl.PALETTE["grid"], alpha=0.6, lw=0, zorder=0)
    ax.text(pd.Timestamp(qs) + pd.Timedelta(days=45), 61.2, label, ha="center", fontsize=8.5, color=SOFT)
ax.annotate("Metro Feb 2026: 14 of 28 days filed\n(9-22 Feb missing): also why\nthe network line dips that month", xy=(x[10], rate.Metro.iloc[10]),
            xytext=(x[7], 99.3), fontsize=8, color=SOFT, va="top", arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8))
ax.text(x[-1], 66.2, "Sep 2026 partial:\nBus and Ferry\nstopped filing\non the 22nd", fontsize=7.5, color=SOFT, ha="center")
ax.set_ylim(60, 100)
ax.set_xlim(pd.Timestamp("2025-03-20"), pd.Timestamp("2026-11-25"))
ax.set_ylabel("Departures on time, % of departures operated\n(monthly, sum of on-time ÷ sum of operated)")
ax.set_xlabel("Month (data 1 Apr 2025 - 30 Sep 2026)")
ax.set_title(f"Every mode ran slightly less on time from 2025 Q2 to 2026 Q2 ({g.delta.max():+.2f} to {g.delta.min():+.2f} pts),\n"
             f"yet the network line rose {dec['change']:+.2f} pts because Metro's share of departures doubled", loc="left", fontsize=12)
fig.text(0.125, -0.01, "Decision: don't report 'punctuality is improving'. Report per mode, and say the network figure moves with the mix of departures.",
         fontsize=8.5, color=INK, style="italic")
save(fig, "partB_1.png", SRC.format("ridership_daily.csv; filed days only, 7 impossible days left out of the rate; Sep 2026 dotted and hollow = partial month"))
show()

# %% [markdown]
# **What this chart shows.** All four modes slip by about a point between the two shaded quarters, while the dashed network line climbs from 78.9% to 80.6%. The network is a weighted average, and the weights moved: Metro went from 10.9% to 21.8% of departures and Bus from 71.6% to 57.6%. The network got better at nothing; it ran fewer buses.

# %% [markdown]
# ## Chart 2 · Composition: who carries the journeys, and who brings in the money
#
# The fare table counts **journeys**, not boardings. Shares are over the three fare products (the published "All tickets" total is out, Task A). I compare the first and last complete months, April 2025 and August 2026. A share means nothing without the direction of its total, so the totals go on the chart too.
#
# First the question the finance director asked: revenue grew faster than journeys. Either fares went up or riders moved to dearer modes. Holding each mode's own fare at its April 2025 level tells them apart.

# %%
fm = fare.groupby(["month", "mode"])[["trips", "revenue_pkr"]].sum()
J = fm.trips.unstack()[MODES]
R = fm.revenue_pkr.unstack()[MODES]
a, b = "2025-04", "2026-08"
fare_pj = R / J
print("revenue per journey by mode (PKR):")
print(fare_pj.loc[[a, b]].round(1).to_string())
j_chg = J.loc[b].sum() / J.loc[a].sum() - 1
r_chg = R.loc[b].sum() / R.loc[a].sum() - 1
r_at_old_fares = (J.loc[b] * fare_pj.loc[a]).sum()
mix_part = r_at_old_fares / R.loc[a].sum() - 1
print(f"\njourneys {j_chg:+.1%}, revenue {r_chg:+.1%}")
print(f"Aug 2026 revenue at April 2025 fares per mode: {r_at_old_fares / 1e6:,.0f}M vs actual {R.loc[b].sum() / 1e6:,.0f}M -> "
      f"{mix_part:+.1%} of the {r_chg:+.1%} comes from journeys and their mode mix, {(R.loc[b].sum() / r_at_old_fares - 1):+.1%} from fares")
js_a, js_b = J.loc[a] / J.loc[a].sum() * 100, J.loc[b] / J.loc[b].sum() * 100
rs_b = R.loc[b] / R.loc[b].sum() * 100
rs_a = R.loc[a] / R.loc[a].sum() * 100
growth = (J.loc[b] / J.loc[a] - 1) * 100
print(pd.DataFrame({"journeys %chg": growth, "share Apr25": js_a, "share Aug26": js_b, "rev share Aug26": rs_b}).round(1).to_string())
assert round(j_chg * 100, 1) == 12.1 and round(r_chg * 100, 1) == 26.9
assert round(growth.Metro, 1) == 99.5 and round(growth.Bus, 1) == -39.1 and round(growth.BRT, 1) == 8.3 and round(growth.Ferry, 1) == -23.4
assert [round(js_b[k], 1) for k in MODES] == [49.4, 24.9, 23.5, 2.2] and [round(rs_b[k], 1) for k in MODES] == [58.8, 22.9, 14.8, 3.4]
assert round(js_a.Metro, 1) == 27.8 and round(js_a.Bus, 1) == 43.3

# %%
rows = [("Journeys, Apr 2025", js_a, J.loc[a].sum() / 1e6, "M journeys"),
        ("Journeys, Aug 2026", js_b, J.loc[b].sum() / 1e6, "M journeys"),
        ("Revenue, Apr 2025", rs_a, R.loc[a].sum() / 1e9, "bn PKR"),
        ("Revenue, Aug 2026", rs_b, R.loc[b].sum() / 1e9, "bn PKR")]
fig, ax = plt.subplots(figsize=(10, 4.8))
ypos = [3.6, 2.6, 1.0, 0.0]
for (lab, s, tot, unit), y in zip(rows, ypos):
    left = 0
    for md in MODES:
        ax.barh(y, s[md], left=left, color=COL[md], height=0.72, edgecolor="white", lw=1)
        if s[md] >= 6:
            ax.text(left + s[md] / 2, y, f"{md}\n{s[md]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        left += s[md]
    ax.text(101.5, y, f"total {tot:,.1f}{unit}", va="center", fontsize=8.5, color=SOFT)
ax.text(101.5, 3.1, f"journeys {j_chg:+.1%}", fontsize=9, color=INK, fontweight="bold", va="center")
ax.text(101.5, 0.5, f"revenue {r_chg:+.1%}", fontsize=9, color=INK, fontweight="bold", va="center")
ax.annotate(f"Ferry {js_b.Ferry:.1f}%", xy=(99, 2.6), xytext=(96, 2.05), fontsize=8, color=COL["Ferry"], ha="right", arrowprops=dict(arrowstyle="-", color=COL["Ferry"], lw=0.8))
ax.annotate(f"Ferry {rs_b.Ferry:.1f}%", xy=(98.5, 0.0), xytext=(96, -0.6), fontsize=8, color=COL["Ferry"], ha="right", arrowprops=dict(arrowstyle="-", color=COL["Ferry"], lw=0.8))
ax.set_yticks(ypos, [r[0] for r in rows])
ax.set_xlim(0, 100)
ax.set_ylim(-0.9, 4.2)
ax.set_xlabel("Share of the month's total, % (journeys sold, or fare revenue; 3 fare products, the published total excluded)")
ax.spines[["left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title(f"Metro now sells half of all journeys and earns {rs_b.Metro:.0f}% of fare revenue; revenue grew {r_chg:.0%}\n"
             f"against {j_chg:.0%} for journeys because riders moved to the dearer mode, not because fares rose", loc="left", fontsize=12)
fig.text(0.125, 0.0, f"Decision: the fare box is recovering through Metro ridership. Each mode's own fare per journey barely moved "
         f"(Metro {fare_pj.loc[a, 'Metro']:.1f} -> {fare_pj.loc[b, 'Metro']:.1f} PKR, Bus {fare_pj.loc[a, 'Bus']:.1f} -> {fare_pj.loc[b, 'Bus']:.1f}).\n"
         f"I lead with journeys (top pair) because that is ridership; the revenue pair shows what the finance director will quote.",
         fontsize=8.5, color=INK, style="italic")
fig.subplots_adjust(bottom=0.24)
save(fig, "partB_2.png", SRC.format("fare_revenue.csv; journeys, not boardings; first and last complete months, Apr 2025 and Aug 2026"))
show()

# %% [markdown]
# **What this chart shows.** Metro went from 27.8% to 49.4% of journeys while Bus fell from 43.3% to 23.5%, and the total grew 12.1%, so Metro's gain is real growth, not a shrinking pie. In the same month Metro earns 58.8% of revenue because a Metro journey earns about 49 PKR and a Bus journey 26. Fares per mode were flat, so the extra revenue is the mode shift.

# %% [markdown]
# ## Chart 3 · Map: boardings per 1,000 residents
#
# The register's `boardings_annual` is a count, and a count over an area is a population map (r = +0.945 with population, Task E). So the map shows **boardings attributed to the district per 1,000 residents, 12 months to 31 Aug 2026**. Jenks natural breaks, 5 classes, equal-area projection, one blue hue.

# %%
reg["rate"] = reg.boardings_annual / reg.population * 1000
vals = dict(zip(reg.code, reg.rate))
edges = gl.breaks(reg.rate.values, "natural", 5)
print("class breaks (boardings per 1,000 residents):", [round(e) for e in edges])
print(f"GVF = {gl.gvf(reg.rate.values, edges):.3f}")
top3 = reg.nlargest(3, "rate")
fig, ax = plt.subplots(figsize=(8.0, 7.0))
gl.choropleth(ax, feats, vals, scheme="natural", k=5, legend_title="Boardings per 1,000 residents\n(12 months to 31 Aug 2026)\nJenks, 5 classes",
              legend_anchor=(1.0, 0.98))
for _, r in top3.iterrows():
    f = next(f for f in feats if f["code"] == r.code)
    px, py = gl.representative_point(f["ring"])
    X, Y = gl.equal_area_xy(np.array([px]), np.array([py]), lat_ts=gl._collection_lat_ts(feats))
    dl.callout(ax, (X[0], Y[0]), f"{r.district} ({r.code})\n{r.rate:,.0f}", fontsize=8.5)
ax.set_title(f"{top3.district.iloc[0]}, {top3.district.iloc[1]} and {top3.district.iloc[2]} make the most transit use per resident;\n"
             f"the federation pools {reg.boardings_annual.sum() / reg.population.sum() * 1000:,.0f} boardings per 1,000 residents a year", loc="left", fontsize=12)
fig.text(0.13, 0.09, "Decision: the corridor shortlist starts from use per resident, not from the biggest districts.\n"
         "A boarding is attributed to the district it happens in, so this is not where riders live.", fontsize=8.5, color=INK, style="italic")
save(fig, "partB_3.png", SRC.format("district_transit.csv + regions.geojson; 24 districts, D00 excluded (inside D17); equal-area projection"))
show()

# %% [markdown]
# **What this chart shows.** The darkest districts are small and mid-sized ones: Lashkar (D12) at 30,655 boardings per 1,000 residents and Ushkan (D21) at 28,101, with Ilyaspur (D09) third. Qilabad (D17), the biggest by count, is only mid-blue at 16,179, close to the 15,099 national figure.

# %% [markdown]
# ## Chart 4 · Distribution: route punctuality by mode
#
# 33 routes with a usable AVL figure (3 were `999`). Each dot is one route; the tick is the mode's median. This is the route feed, not the daily returns, so I don't compare its levels with Chart 1.

# %%
r4 = rt.dropna(subset=["punctuality_pct"])
med = r4.groupby("mode").punctuality_pct.median()
n_by = r4["mode"].value_counts()
print(r4.groupby("mode").punctuality_pct.describe().round(1).to_string())
bus_max = r4.loc[r4["mode"] == "Bus", "punctuality_pct"].max()
metro_min = r4.loc[r4["mode"] == "Metro", "punctuality_pct"].min()
fig, ax = plt.subplots(figsize=(9.5, 4.6))
rng = np.random.default_rng(7)
order = ["Bus", "Ferry", "BRT", "Metro"]
for i, md in enumerate(order):
    v = r4.loc[r4["mode"] == md, "punctuality_pct"].values
    ax.scatter(v, i + rng.uniform(-0.13, 0.13, len(v)), s=46, color=COL[md], marker=MK[md], edgecolor="white", lw=0.6, zorder=3)
    ax.plot([med[md]] * 2, [i - 0.3, i + 0.3], color=INK, lw=2, zorder=4)
    ax.text(med[md], i + 0.36, f"median {med[md]:.1f}", ha="center", fontsize=8, color=SOFT)
ax.axvline(bus_max, color=MUTED, lw=0.8, ls="--", zorder=1)
ax.text(bus_max + 0.4, 3.45, f"best bus route {bus_max:.1f}%", fontsize=8, color=SOFT)
ax.set_yticks(range(4), [f"{md}  (n = {n_by[md]})" for md in order])
ax.set_ylim(-0.6, 3.75)
ax.set_xlim(60, 100)
ax.set_xlabel("Departures on time, % (one dot per route, AVL feed, 12 months to 31 Aug 2026)")
ax.set_title(f"All {n_by['Bus']} rated bus routes run between {r4.loc[r4['mode'] == 'Bus', 'punctuality_pct'].min():.0f}% and {bus_max:.0f}% on time;\n"
             f"no Metro route is below {metro_min:.1f}%", loc="left", fontsize=12)
fig.subplots_adjust(bottom=0.24)
fig.text(0.125, 0.0, "Decision: a punctuality programme starts with the bus network, where every route sits in the bottom group.", fontsize=8.5, color=INK, style="italic")
save(fig, "partB_4.png", SRC.format("routes.csv; 33 of 36 routes, 3 with code 999 excluded; points jittered vertically only"))
show()

# %% [markdown]
# **What this chart shows.** The bus routes form one tight low cluster (62.9-77.4%), Ferry sits just above, and BRT and Metro are well clear. Because the bus network is also the biggest share of departures, this is where real punctuality gains would come from, rather than from the mix.

# %% [markdown]
# ## Parameters declared on each figure
#
# | Chart | Aggregation | Window / period | Excluded or flagged |
# |---|---|---|---|
# | 1 | sum of on-time ÷ sum of operated, by month | 1 Apr 2025 - 30 Sep 2026; quarters 2025 Q2 and 2026 Q2 shaded | 7 impossible days; unfiled days not filled; Sep 2026 dotted and hollow |
# | 2 | sum per mode, share of month total | Apr 2025 vs Aug 2026 (complete months) | the 72 "All tickets" total rows |
# | 3 | boardings ÷ population × 1,000 | 12 months to 31 Aug 2026 | D00 (sub-area of D17); Jenks 5 classes, breaks in the legend |
# | 4 | one value per route, median per mode | 12 months to 31 Aug 2026 | 3 routes coded 999 |
