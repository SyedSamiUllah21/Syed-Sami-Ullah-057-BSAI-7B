# %% [markdown]
# # Week 7 - Task C: make Chart 1 interactive, and write the contract
#
# Chart 1 (on-time rate by mode) becomes a Plotly view at **weekly** resolution, so a reader can hover a week, switch modes on and off in the legend, and zoom to a date range. It is written as one self-contained HTML file, `partC_interactive.html`, that opens in any browser with no server and no Python.
#
# The contract is in `partC_contract.md`. This notebook builds the view and checks the three things the contract promises: the default state, the way back, and what happens in the windows I didn't want a reader to trust (the 14-day Metro gap and the partial September).
#
# Needs `plotly` (and `kaleido` only for the PNG of the default state; if kaleido is missing the HTML is still written). Run Task A first.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    HERE = Path(__file__).resolve().parent
    IN_NOTEBOOK = False
except NameError:
    HERE = Path.cwd() / "submission"
    IN_NOTEBOOK = True


def find_root(start):
    for cand in (start.parent, start, start.parent / "assignments", start / "assignments"):
        if (cand / "data" / "district_transit.csv").exists() and (cand / "dashlib.py").exists():
            return cand
    raise SystemExit("Can't find data/ and the toolkits. Put this folder next to them (see README).")


ROOT = find_root(HERE)
sys.path.insert(0, str(ROOT))
import dashlib as dl
import vizlib as vl

if not dl.has_plotly():
    raise SystemExit("This view needs plotly:  pip install plotly")
import plotly.graph_objects as go

CLEAN = HERE / "clean"
if not (CLEAN / "ridership_daily_clean.csv").exists():
    raise SystemExit("Run partA_process.py first: it writes clean/.")
CHARTS = ROOT / "charts" if (ROOT / "charts").exists() else HERE

MODES = ["Metro", "BRT", "Bus", "Ferry"]
COL = {"Metro": vl.PALETTE["series"][0], "BRT": vl.PALETTE["series"][2],
       "Bus": vl.PALETTE["series"][1], "Ferry": vl.PALETTE["series_4th"]}
SYMBOL = {"Metro": "circle", "BRT": "square", "Bus": "triangle-up", "Ferry": "diamond"}
MIN_DAYS = 5        # a mode-week is drawn only if at least 5 of its 7 days were filed

daily = pd.read_csv(CLEAN / "ridership_daily_clean.csv", parse_dates=["date"])
assert daily.filed.sum() == 2_129

# %% [markdown]
# ## Weekly rates, built the same way as Chart 1
#
# Weeks run Monday to Sunday. A mode-week's rate is `sum(on time) / sum(operated)` over its filed days (the 7 impossible days out). **Parameter:** a mode-week with fewer than 5 filed days is not drawn, so the line breaks instead of showing a rate built from one or two days. The **network** rate is only drawn in weeks where *all four* modes have at least 5 filed days, because a week with Metro missing drops Metro's punctual departures out of the mix and the network looks worse for no real reason (that's the dip in Chart 1's February).

# %%
d = daily.copy()
d["week"] = d.date.dt.to_period("W-SUN").dt.start_time
ok = d[d.filed & d.punct_ok]
wk = ok.groupby(["week", "mode"])[["trips_on_time", "trips_operated"]].sum()
wk["rate"] = wk.trips_on_time / wk.trips_operated * 100
wk["days"] = d[d.filed].groupby(["week", "mode"]).size()
wk = wk.reset_index()
all_weeks = pd.Index(sorted(d.week.unique()), name="week")
first_full, last_full = pd.Timestamp("2025-03-31"), pd.Timestamp("2026-09-28")   # weeks cut by the calendar edges
wk = wk[(wk.week > first_full) & (wk.week < last_full)]

rate = wk.pivot(index="week", columns="mode", values="rate").reindex(all_weeks)[MODES]
days = wk.pivot(index="week", columns="mode", values="days").reindex(all_weeks)[MODES]
drawn = rate.where(days >= MIN_DAYS)
both = wk[wk.days >= MIN_DAYS].groupby("week").filter(lambda g: len(g) == 4)
net = both.groupby("week")[["trips_on_time", "trips_operated"]].sum()
net = (net.trips_on_time / net.trips_operated * 100).reindex(all_weeks)
print(f"weeks in the calendar {len(all_weeks)}; first and last weeks cut by the calendar edge: {first_full.date()}, {last_full.date()}")
print(f"mode-weeks hidden for having < {MIN_DAYS} filed days:")
hid = days.where((days < MIN_DAYS) & rate.notna()).stack().dropna()
print(hid.astype(int).to_string() if len(hid) else "  none")
print(f"network weeks drawn: {int(net.notna().sum())} of {len(all_weeks) - 2}")

q = ok.assign(q=ok.date.dt.to_period("Q"))
dec = dl.rate_decomposition(q[q.q == "2025Q2"], q[q.q == "2026Q2"], "mode", "trips_on_time", "trips_operated")
assert round(dec["change"], 2) == 1.73 and round(dec["within"], 2) == -1.10 and round(dec["mix"], 2) == 2.82 and dec["reversal"]
share = ok.groupby(["week", "mode"]).trips_operated.sum().unstack()[MODES]
share = (share.div(share.sum(axis=1), axis=0) * 100).reindex(all_weeks)

# %% [markdown]
# ## The view
#
# - One line per mode, coloured **and** marked by shape, with the mode's name at the right end (not only in the legend).
# - The network as a thick dashed dark line. Its hover says the share of departures each mode had that week, so the mix is visible wherever the reader points.
# - Two grey bands that can't be switched off: **Metro 9-22 Feb 2026, not filed**, and **September 2026, partial**. Weeks inside the partial month are drawn hollow.
# - A fixed note at the top, outside the plotting area, that the legend and the zoom can't remove: *every mode fell; the network rose only through the mix*.
# - Controls: legend click (hide/show a mode), double-click a legend entry (show only that one), drag or the range slider to zoom, three buttons: **All data (reset)**, **2025 Q2 vs 2026 Q2**, **Last 6 complete months**.

# %%
fig = go.Figure()
partial = all_weeks >= pd.Timestamp("2026-08-31")
for md in MODES:
    y = drawn[md]
    hover = [f"<b>{md}</b> week of {w:%d %b %Y}<br>on time {r:.1f}%<br>filed days {int(n) if n == n else 0} of 7"
             + ("<br><i>September 2026 is partial</i>" if p else "")
             for w, r, n, p in zip(all_weeks, y, days[md], partial)]
    fig.add_trace(go.Scatter(
        x=all_weeks, y=y, name=md, mode="lines+markers", connectgaps=False,
        line=dict(color=COL[md], width=2), legendgroup=md,
        marker=dict(symbol=SYMBOL[md], size=6, color=[("white" if p else COL[md]) for p in partial],
                    line=dict(color=COL[md], width=1.2)),
        hovertext=hover, hoverinfo="text"))
    last = y.last_valid_index()
    fig.add_annotation(x=last, y=y[last], text=f"<b>{md}</b>", xanchor="left", xshift=8, showarrow=False,
                       font=dict(color=COL[md], size=12))
net_hover = [f"<b>Network</b> week of {w:%d %b %Y}<br>on time {r:.1f}%<br>share of departures: "
             + ", ".join(f"{m} {share.loc[w, m]:.0f}%" for m in MODES)
             for w, r in zip(all_weeks, net)]
fig.add_trace(go.Scatter(x=all_weeks, y=net, name="Network (all modes)", mode="lines", connectgaps=False,
                         line=dict(color=vl.PALETTE["ink"], width=3.5, dash="dash"), hovertext=net_hover, hoverinfo="text"))
lastn = net.last_valid_index()
fig.add_annotation(x=lastn, y=net[lastn], text="<b>Network</b>", xanchor="left", xshift=8, yshift=10, showarrow=False,
                   font=dict(color=vl.PALETTE["ink"], size=12))
fig.add_vrect(x0="2026-02-09", x1="2026-02-23", fillcolor="#9AA7B4", opacity=0.35, line_width=0, layer="below",
              annotation_text="Metro not filed<br>9-22 Feb", annotation_position="top left", annotation_font_size=10)
fig.add_vrect(x0="2026-09-01", x1="2026-10-01", fillcolor="#9AA7B4", opacity=0.35, line_width=0, layer="below",
              annotation_text="Sep 2026 partial:<br>Bus, Ferry stop 22 Sep", annotation_position="top left", annotation_font_size=10)
fig.add_annotation(
    xref="paper", yref="paper", x=0, y=1.03, xanchor="left", yanchor="bottom", showarrow=False, align="left",
    text=(f"<b>Note that stays on:</b> from 2025 Q2 to 2026 Q2 every mode ran less on time ({dec['groups'].delta.max():+.2f} to {dec['groups'].delta.min():+.2f} pts). "
          f"The network rose {dec['change']:+.2f} pts only because<br>Metro's share of departures went from {dec['groups'].loc['Metro', 'share_before']:.0f}% to "
          f"{dec['groups'].loc['Metro', 'share_after']:.0f}% (mix {dec['mix']:+.2f} pts, within-mode {dec['within']:+.2f} pts). Hiding modes in the legend does not change this."),
    font=dict(size=11, color=vl.PALETTE["ink"]))

FULL = ["2025-03-31", "2026-10-05"]
fig.update_layout(
    title=dict(text="<b>Weekly on-time rate: every mode drifted down while the network line rose</b>", x=0, xanchor="left", font=dict(size=17)),
    template="plotly_white", width=1150, height=680, margin=dict(t=175, r=130, b=110, l=80),
    hovermode="closest", legend=dict(orientation="h", y=-0.33, x=0, title_text="Click to hide, double-click to isolate: "),
    yaxis=dict(title="Departures on time, % of operated<br>(weekly, sum ÷ sum)", range=[60, 100], fixedrange=True),
    xaxis=dict(title=dict(text="Week (Mon-Sun)", standoff=6), range=FULL, rangeslider=dict(visible=True, thickness=0.06), type="date"),
    updatemenus=[dict(type="buttons", direction="right", x=1.0, xanchor="right", y=1.2, yanchor="bottom", showactive=True,
                      buttons=[dict(label="All data (reset)", method="relayout",
                                    args=[{"xaxis.range": FULL}]),
                               dict(label="2025 Q2 vs 2026 Q2", method="relayout",
                                    args=[{"xaxis.range": ["2025-03-31", "2026-07-06"]}]),
                               dict(label="Last 6 complete months", method="relayout",
                                    args=[{"xaxis.range": ["2026-02-23", "2026-08-31"]}])])],
)
fig.add_annotation(xref="paper", yref="paper", x=0, y=-0.42, xanchor="left", showarrow=False, align="left",
                   font=dict(size=9, color=vl.PALETTE["ink_soft"]),
                   text=f"Source: synthetic course data, CDB601220 Week 7 (ridership_daily.csv), cleaned by partA_process.py. A mode-week needs {MIN_DAYS} of 7 days filed; "
                        "the network needs all four. 7 impossible days are out of the rate. Hollow = partial month. Chart: Syed Sami Ullah.")

html = HERE / "partC_interactive.html"
fig.write_html(html, include_plotlyjs=True, full_html=True, config={"displaylogo": False, "doubleClick": "reset"})
print(f"wrote {html.name} ({html.stat().st_size / 1e6:.1f} MB, self-contained)")
try:
    fig.write_image(HERE / "partC_default.png", scale=300 / 96)
    if CHARTS != HERE:
        fig.write_image(CHARTS / "partC_default.png", scale=300 / 96)
    print("wrote partC_default.png (the default state, about 300 dpi)")
except Exception as e:                  # kaleido not installed: the HTML is still the deliverable
    print(f"PNG not written ({type(e).__name__}); pip install kaleido to export the default state")
if IN_NOTEBOOK:
    fig.show()

# %% [markdown]
# **What the view shows.** By default: all of the data, every mode on, every mode's line sloping gently down while the dashed network line climbs. The note above the chart says why before anyone touches anything.

# %% [markdown]
# ## Testing the controls without a mouse
#
# The buttons only change `xaxis.range`, so I check what each window contains, and what the network-only view (the one the legend makes easy) would claim in each.

# %%
def window(lo, hi):
    w = ok[(ok.date >= lo) & (ok.date <= hi)]
    return w


checks = {"All data": ("2025-04-01", "2026-09-30"), "2025 Q2 vs 2026 Q2": ("2025-04-01", "2026-06-30"),
          "Last 6 complete months": ("2026-03-01", "2026-08-31")}
for name, (lo, hi) in checks.items():
    w = window(lo, hi)
    unf = daily[(daily.date >= lo) & (daily.date <= hi) & ~daily.filed]
    part = (pd.Timestamp(hi) >= pd.Timestamp("2026-09-01"))
    print(f"{name:<24} {lo} -> {hi}: {len(w):>5} filed mode-days, {len(unf):>3} unfiled; ends in the partial month: {part}")

# the same reversal, whatever window: first k complete months against last k
for k in (3, 6):
    months = pd.period_range("2025-04", "2026-08", freq="M")
    a = ok[ok.date.dt.to_period("M").isin(months[:k])]
    b = ok[ok.date.dt.to_period("M").isin(months[-k:])]
    r = dl.rate_decomposition(a, b, "mode", "trips_on_time", "trips_operated")
    print(f"first {k} vs last {k} complete months: network {r['change']:+.2f} pts, every mode down: {bool((r['groups'].delta < 0).all())}, "
          f"within {r['within']:+.2f}, mix {r['mix']:+.2f}")
    assert r["reversal"]
    assert round(r["change"], 2) == {3: 2.02, 6: 1.52}[k]

# %% [markdown]
# The reversal holds in every window the buttons offer and in the brief's two alternatives (+2.02 and +1.52 pts, all four modes down). So the fixed note is true whatever range the reader picks, which is the point of making it un-hideable.
#
# The one window I *don't* offer as a button is anything ending in September 2026. The slider can still get there, so those weeks are hollow and sit under a labelled grey band.
