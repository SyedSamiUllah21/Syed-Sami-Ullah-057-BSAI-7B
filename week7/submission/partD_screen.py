# %% [markdown]
# # Week 7 - Task D: the one screen
#
# One 300 dpi figure, six panels, for the three readers in the case:
#
# - the **Secretary** reads the top-left tile and nothing else, so the tile itself has to say the number isn't what it looks like;
# - the **finance director** wants the fare box (bottom right), and every bar there is per mode, so a one-mode screenshot is still true;
# - the **journalist** reads the headline and then checks it, so the panel beside the headline number shows whether it's real.
#
# **Reading order (one sentence):** the headline number, then whether it's real, then why it moved, then the two other board questions (where the corridor goes, whether the fare box is recovering), left to right and top to bottom.
#
# Run Task A first.

# %%
import contextlib
import io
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
CHARTS = ROOT / "charts" if (ROOT / "charts").exists() else HERE
vl.style_defaults()


def show():
    plt.show() if IN_NOTEBOOK else plt.close("all")


MODES = ["Metro", "BRT", "Bus", "Ferry"]
COL = {"Metro": vl.PALETTE["series"][0], "BRT": vl.PALETTE["series"][2],
       "Bus": vl.PALETTE["series"][1], "Ferry": vl.PALETTE["series_4th"]}
MK = dict(zip(MODES, vl.MARKERS))
INK, SOFT, MUTED, GRID = vl.PALETTE["ink"], vl.PALETTE["ink_soft"], vl.PALETTE["muted"], vl.PALETTE["grid"]

daily = pd.read_csv(CLEAN / "ridership_daily_clean.csv", parse_dates=["date"])
fare = pd.read_csv(CLEAN / "fare_parts.csv")
reg = pd.read_csv(CLEAN / "district_transit_clean.csv")
feats = gl.read_geojson(ROOT / "data" / "regions.geojson")

# %% [markdown]
# ## The numbers on the screen
#
# Window: the two complete quarters **2025 Q2 vs 2026 Q2** for punctuality (the brief's window; Task C shows the reversal also holds for first/last 3 and 6 months). Every rate is sum ÷ sum over filed days.

# %%
ok = daily[daily.filed & daily.punct_ok].copy()
ok["q"] = ok.date.dt.to_period("Q")
dec = dl.rate_decomposition(ok[ok.q == "2025Q2"], ok[ok.q == "2026Q2"], "mode", "trips_on_time", "trips_operated")
G = dec["groups"].reindex(MODES)
print(f"network {dec['rate_before']:.2f}% -> {dec['rate_after']:.2f}% = {dec['change']:+.2f} pts | within {dec['within']:+.2f} + mix {dec['mix']:+.2f} | reversal {dec['reversal']}")
print(G.round(2).to_string())
assert round(dec["rate_before"], 2) == 78.87 and round(dec["rate_after"], 2) == 80.60 and round(dec["change"], 2) == 1.73
assert round(dec["within"], 2) == -1.10 and round(dec["mix"], 2) == 2.82 and dec["reversal"]
assert abs(dec["within"] + dec["mix"] - dec["change"]) < 1e-9

ok["month"] = ok.date.dt.to_period("M")
mm = ok.groupby(["month", "mode"])[["trips_on_time", "trips_operated"]].sum()
mrate = (mm.trips_on_time / mm.trips_operated * 100).unstack()[MODES]
mn = ok.groupby("month")[["trips_on_time", "trips_operated"]].sum()
mnet = mn.trips_on_time / mn.trips_operated * 100

fm = fare.groupby(["month", "mode"])[["trips", "revenue_pkr"]].sum()
J, R = fm.trips.unstack()[MODES], fm.revenue_pkr.unstack()[MODES]
a, b = "2025-04", "2026-08"
jg = (J.loc[b] / J.loc[a] - 1) * 100
j_tot, r_tot = (J.loc[b].sum() / J.loc[a].sum() - 1) * 100, (R.loc[b].sum() / R.loc[a].sum() - 1) * 100
fpj = R / J
assert round(j_tot, 1) == 12.1 and round(r_tot, 1) == 26.9 and round(jg.Metro, 1) == 99.5 and round(jg.Bus, 1) == -39.1

reg["rate"] = reg.boardings_annual / reg.population * 1000
pooled = reg.boardings_annual.sum() / reg.population.sum() * 1000

# %% [markdown]
# ## The channel plan, checked before drawing
#
# Same dict as in Task A's audit. Hue means **mode** in every panel that uses hue, and mode is also carried by marker shape and a direct label (redundant on purpose, Week 2). The map is the only panel with lightness, and lightness there means boardings per 1,000 residents. The decomposition bars and the KPI arrow are grey/ink, so they don't borrow a mode's colour. That's why the KPI tile uses `good="neutral"`: a green "improving" arrow would put a fifth hue on the screen, and it would also be the wrong message.

# %%
PANELS = [
    {"panel": "kpi", "y": "network on-time %"},
    {"panel": "split", "x": "change in on-time, pts", "y": "mode", "hue": "mode"},
    {"panel": "trend", "x": "month", "y": "on-time % (sum/sum)", "hue": "mode", "shape": "mode"},
    {"panel": "mix", "x": "share of departures %", "y": "quarter", "hue": "mode"},
    {"panel": "map", "lightness": "boardings per 1,000 residents"},
    {"panel": "fare", "x": "change since Apr 2025 %", "y": "mode", "hue": "mode"},
]
cc = dl.channel_conflicts(PANELS)
print("conflicts:", cc["conflicts"], "| ok:", cc["ok"])
print("redundant (deliberate):", cc["redundant"])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    vl.cvd_report([COL[m] for m in MODES], "deutan")
print(buf.getvalue())
assert cc["ok"]
audit_text = (HERE / "partA_audit.txt").read_text(encoding="utf-8")
assert "conflicts: {}  ok=True" in audit_text, "Task A's audit has a different channel plan"

# %% [markdown]
# ## The screen

# %%
fig = plt.figure(figsize=(16, 12.0))
axd = dl.dashboard_grid(
    fig, [["kpi", "split", "split"], ["trend", "trend", "mix"], ["map", "fare", "fare"]],
    headline="Punctuality only looks better: every mode ran less on time, and the Authority ran fewer buses",
    standfirst=(f"On-time = departures on time ÷ departures operated, filed days only, 2025 Q2 vs 2026 Q2. "
                f"Map: boardings per 1,000 residents, 12 months to 31 Aug 2026. Fares: journeys (not boardings; 1,000 journeys ≈ 1,300 boardings), "
                f"Apr 2025 vs Aug 2026."),
    height_ratios=[0.8, 1.05, 1.25], width_ratios=[1.05, 1, 1], hspace=0.62, wspace=0.42, top=0.885)

# 1. KPI
ax = axd["kpi"]
dl.kpi_tile(ax, "Network on-time rate, 2026 Q2", f"{dec['rate_after']:.2f}%", delta=f"{dec['change']:+.2f} pts vs 2025 Q2",
            good="neutral")
ax.text(0.0, 0.24, "Not a real improvement: all four modes fell.\nThe rise is the mix of departures (right).", fontsize=9.5,
        color=INK, fontweight="bold", va="top")

# 2. is it real? per-mode change + decomposition
ax = axd["split"]
labels = MODES + ["", "Within modes", "Mix of departures", "Network (sum)"]
vals = list(G.delta.values) + [np.nan, dec["within"], dec["mix"], dec["change"]]
cols = [COL[m] for m in MODES] + ["none", MUTED, MUTED, INK]
y = np.arange(len(labels))[::-1]
ax.barh(y, np.nan_to_num(vals), color=cols, height=0.66)
for yi, v, lab in zip(y, vals, labels):
    if v == v:
        ax.text(v + (0.06 if v >= 0 else -0.06), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9.5, color=INK)
ax.axvline(0, color=INK, lw=1)
ax.axhline(y[4], color=GRID, lw=1)
ax.set_yticks(y, labels)
for t, lab in zip(ax.get_yticklabels(), labels):
    if lab in COL:
        t.set_color(COL[lab]); t.set_fontweight("bold")
ax.set_xlim(-2.2, 3.6)
ax.set_xlabel("Change in on-time rate, 2025 Q2 → 2026 Q2, percentage points")
ax.set_title(f"Is the +{dec['change']:.2f} real? No: every mode fell {G.delta.max():.2f} to {G.delta.min():.2f} pts.\n"
             f"Within-mode change {dec['within']:+.2f} pts, mix {dec['mix']:+.2f} pts (they sum to the network change)", loc="left", fontsize=11)
ax.grid(axis="y", visible=False)

# 3. trend
ax = axd["trend"]
xm = mrate.index.to_timestamp() + pd.Timedelta(days=14)
full = mrate.index < pd.Period("2026-09", "M")
for md in MODES:
    ax.plot(xm[full], mrate[md][full], color=COL[md], marker=MK[md], ms=3.5, lw=1.6)
    ax.plot(xm[-2:], mrate[md].iloc[-2:], color=COL[md], lw=1, ls=":")
    ax.plot(xm[-1:], mrate[md].iloc[-1:], marker=MK[md], ms=4, mfc="white", mec=COL[md], ls="none")
    ax.text(xm[-1] + pd.Timedelta(days=10), mrate[md].iloc[-2], md, color=COL[md], fontsize=9, fontweight="bold", va="center")
ax.plot(xm[full], mnet[full], color=INK, lw=2.4, ls="--")
ax.text(xm[-1] + pd.Timedelta(days=10), mnet.iloc[-2] + 2.0, "Network", color=INK, fontsize=9, fontweight="bold", va="center")
for qs in ["2025-04-01", "2026-04-01"]:
    ax.axvspan(pd.Timestamp(qs), pd.Timestamp(qs) + pd.offsets.QuarterEnd(0) + pd.Timedelta(days=1), color=GRID, alpha=0.7, lw=0, zorder=0)
ax.text(xm[10], 64, "Feb 2026: Metro filed 14 of 28 days", fontsize=7.5, color=SOFT, ha="center")
ax.text(xm[-1], 61.5, "Sep partial", fontsize=7.5, color=SOFT, ha="center")
ax.set_ylim(60, 100)
ax.set_xlim(pd.Timestamp("2025-03-20"), pd.Timestamp("2026-11-05"))
ax.set_ylabel("On time, % of departures\n(monthly, sum ÷ sum)")
ax.set_title("Every mode drifts down; only the dashed network line rises (shaded = quarters compared)", loc="left", fontsize=11)

# 4. why: the mix of departures
ax = axd["mix"]
for yi, (qn, col) in zip([1, 0], [("2025 Q2", "share_before"), ("2026 Q2", "share_after")]):
    left = 0
    for md in MODES:
        v = G.loc[md, col]
        ax.barh(yi, v, left=left, color=COL[md], height=0.62, edgecolor="white")
        if v > 8:
            ax.text(left + v / 2, yi, f"{md}\n{v:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        left += v
ax.set_yticks([1, 0], ["2025 Q2", "2026 Q2"])
ax.set_xlim(0, 100)
ax.set_xlabel("Share of departures operated, %")
ax.set_title(f"Why: Metro (≈95% on time) doubled its share of\ndepartures; Bus (≈74%) fell from {G.loc['Bus', 'share_before']:.0f}% to {G.loc['Bus', 'share_after']:.0f}%", loc="left", fontsize=11)
ax.grid(axis="y", visible=False)
ax.text(100, 0.5, f"Ferry {G.loc['Ferry', 'share_before']:.1f}% → {G.loc['Ferry', 'share_after']:.1f}%", ha="right", fontsize=7.5, color=COL["Ferry"])

# 5. map
ax = axd["map"]
edges = gl.choropleth(ax, feats, dict(zip(reg.code, reg.rate)), scheme="natural", k=5,
                      legend_title="Boardings per 1,000\nresidents (Jenks)", legend_anchor=(1.0, 1.0))
lat_ts = gl._collection_lat_ts(feats)
for _, r in reg.nlargest(3, "rate").iterrows():
    f = next(f for f in feats if f["code"] == r.code)
    px, py = gl.representative_point(f["ring"])
    X, Y = gl.equal_area_xy(np.array([px]), np.array([py]), lat_ts=lat_ts)
    ax.text(X[0], Y[0], r.code, ha="center", va="center", fontsize=8, color="white", fontweight="bold")
ax.set_title(f"Corridor: most use per resident\nin D12, D21, D09 (all: {pooled:,.0f})", loc="left", fontsize=11)

# 6. fare box
ax = axd["fare"]
yy = np.arange(4)[::-1]
ax.barh(yy, jg[MODES].values, color=[COL[m] for m in MODES], height=0.6)
for yi, md in zip(yy, MODES):
    v = jg[md]
    ax.text(v + (2 if v >= 0 else -2), yi, f"{v:+.1f}%   ({fpj.loc[b, md]:.0f} PKR/journey)", va="center", ha="left" if v >= 0 else "right", fontsize=9, color=INK)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(yy, MODES)
for t, md in zip(ax.get_yticklabels(), MODES):
    t.set_color(COL[md]); t.set_fontweight("bold")
ax.set_xlim(-125, 160)
ax.set_xlabel("Change in journeys sold, Apr 2025 → Aug 2026, % (each mode on its own)")
ax.set_title(f"Fare box: revenue {r_tot:+.1f}% vs journeys {j_tot:+.1f}% because riders moved to Metro,\nthe dearer mode; each mode's fare per journey barely changed", loc="left", fontsize=11)
ax.grid(axis="y", visible=False)

note = ("Source: synthetic course data, CDB601220 Week 7 (ridership_daily, fare_revenue, district_transit, regions.geojson), cleaned by partA_process.py: "
        "7 impossible days out of the rate, 63 unfiled mode-days not filled, D00 excluded (inside D17), 'All tickets' totals removed. "
        "Equal-area projection. Chart: Syed Sami Ullah.")
vl.save_fig(fig, HERE / "partD_screen.png", note=note)
if CHARTS != HERE:
    fig.savefig(CHARTS / "partD_screen.png", dpi=300, bbox_inches="tight", facecolor=vl.PALETTE["surface"])
print("class breaks:", [round(e) for e in edges])
show()

# %% [markdown]
# **What the screen shows.** The tile gives the Authority's number, 80.60%, +1.73 points, but says straight under it that it isn't real, and the panel next to it proves it: four mode bars all below zero, and the network change split into −1.10 within modes and +2.82 from the mix. The middle row shows the monthly picture and the cause (Metro's share of departures doubled). The bottom row answers the other two questions: the corridor shortlist by use per resident, and a fare box that is up because riders moved to Metro, not because fares rose.
