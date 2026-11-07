# %% [markdown]
# # Week 7 - Task A: make the four files trustworthy
#
# One script: four raw CSVs + the GeoJSON in, a printed audit, the fixes, a decisions table, and cleaned copies in `clean/`. Nothing is edited by hand and the files in `data/` are never written to (they are re-read and compared at the end).
#
# Everything the audit prints also goes to `partA_audit.txt` (including the screen's `channel_conflicts()` and `cvd_report()`, which Task D re-checks), and the decisions table goes to `partA_decisions.md` with the row counts filled in by the code.
#
# All data is synthetic course data for CDB601220 (Week 7).

# %%
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    HERE = Path(__file__).resolve().parent      # running as submission/partA_process.py
    IN_NOTEBOOK = False
except NameError:
    HERE = Path.cwd() / "submission"            # running the notebook from week7/
    IN_NOTEBOOK = True


def find_root(start):
    """The folder that holds data/ and the course toolkits (week7/, or the course's assignments/)."""
    for cand in (start.parent, start, start.parent / "assignments", start / "assignments"):
        if (cand / "data" / "district_transit.csv").exists() and (cand / "dashlib.py").exists():
            return cand
    raise SystemExit("Can't find data/ and the toolkits. Put this folder next to them (see README).")


ROOT = find_root(HERE)
sys.path.insert(0, str(ROOT))
import dashlib as dl
import geolib as gl
import tslib as tl
import vizlib as vl

DATA = ROOT / "data"
OUT = HERE
CLEAN = OUT / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)

LOG = []


def say(*parts):
    """print() that also keeps the line for partA_audit.txt"""
    line = " ".join(str(p) for p in parts)
    print(line)
    LOG.append(line)


def head(title):
    say("")
    say("=" * 78)
    say(title)
    say("=" * 78)


DECISIONS = []


def decide(file, what, detected, rule, rows):
    DECISIONS.append({"file": file, "what": what, "detected": detected, "rule": rule, "rows": rows})


SENTINELS = [-1, -9, -99, -999, 999, 9999]
pd.set_option("display.width", 150)

# %% [markdown]
# ## 1 · The district register (`district_transit.csv`)
#
# 25 rows for 24 districts, so something is extra before I even start. Dtypes, the key, sentinels, and the range of everything I will divide by.

# %%
head("FILE 1  district_transit.csv  (the district register)")
reg_raw = pd.read_csv(DATA / "district_transit.csv")
reg = reg_raw.copy()
say(f"rows {len(reg)}, columns {reg.shape[1]}")
say("dtypes: " + ", ".join(f"{c}={t}" for c, t in reg.dtypes.astype(str).items()))
say(f"duplicate rows: {int(reg.duplicated().sum())}")

feats = gl.read_geojson(DATA / "regions.geojson")
geo = {f["code"]: f for f in feats}
ok_shape = reg.code.str.fullmatch(r"D\d{2}")
say(f"key `code`: {reg.code.nunique()} unique of {len(reg)}; not in the D00 form: {reg.code[~ok_shape].tolist()}")
say(f"GeoJSON features matched on `code` as filed: {int(reg.code.isin(geo).sum())} of {len(feats)}; "
    f"register codes with no polygon: {sorted(set(reg.code) - set(geo))}")

for c in reg.select_dtypes("number").columns:
    hits = reg[reg[c].isin(SENTINELS) | (reg[c] < 0)]
    if len(hits):
        say(f"sentinel scan: {c} -> {hits.code.tolist()} = {hits[c].tolist()}")

say("ranges of anything I divide by (or that is a rate):")
for c in ["population", "households", "area_km2", "stops", "road_km", "boardings_annual", "fare_concession_pct"]:
    say(f"   {c:<20} min {reg[c].min():>14,.3f} ({reg.loc[reg[c].idxmin(), 'code']})   max {reg[c].max():>14,.1f} ({reg.loc[reg[c].idxmax(), 'code']})")
bpr = reg.boardings_annual / reg.population
say(f"   boardings per resident per year: lowest {bpr.nsmallest(4).round(3).tolist()} ({reg.loc[bpr.nsmallest(4).index, 'code'].tolist()}), median {bpr.median():.1f}")
say(f"   persons per household {(reg.population / reg.households).min():.2f} - {(reg.population / reg.households).max():.2f} (fine)")
say(f"   fare_concession_pct below 1: {reg.loc[reg.fare_concession_pct < 1, ['code', 'fare_concession_pct']].values.tolist()}")

# %% [markdown]
# Five things are wrong in the register:
#
# - **Two codes are typed wrong**: `d13` and `D 20`. That's why only 22 of 24 polygons join. The name, area and point match D13 and D20 exactly, so this is a repair (upper-case, remove the space).
# - **`D00 Qilabad Capital Territory` is not one of the 24 districts.** It has no polygon, its point falls *inside* D17 Qilabad, and its 2,890,000 people are not part of the federation's 57,857,000. The row is probably accurate, but it's a sub-area, so keeping it counts the capital twice. Proof from a second file: without it, the register's boardings agree with the route table to 700; with it they are 83 million over.
# - **`boardings_annual` for D05, D15 and D23 is 14,551 / 14,668 / 20,302**, which is 0.01-0.02 boardings per resident per year. Every other district is 4.7-30.7. They were filed in thousands, so I repair ×1000 (the total then matches the route table).
# - **`fare_concession_pct` is a fraction in 4 rows** (0.326, 0.327, 0.361, 0.426). A 0.3% concession share next to 21-39% everywhere else is a unit slip, so ×100.
# - **`road_km = -1`** for D06 and D16 is the not-available code. It becomes missing (22 usable), never zero.

# %%
# 1. key typos
bad_key = reg.code[~ok_shape].tolist()
reg["code"] = reg.code.str.upper().str.replace(r"\s+", "", regex=True)
fixed = reg[reg_raw.code != reg.code]
for _, row in fixed.iterrows():
    f = geo[row.code]
    assert f["name"] == row.district and abs(gl.polygon_area_km2(f["ring"]) / row.area_km2 - 1) < 1e-4
say(f"\nkey repair: {bad_key} -> {fixed.code.tolist()} (name and area match the polygon)")
decide("district_transit", f"Key typed wrong: {', '.join(repr(k) for k in bad_key)}",
       "Regex `D\\d{2}` on `code`; join to the GeoJSON matched only 22 of 24",
       "Upper-case and strip spaces. Name and area match that polygon, so it's a repair", f"{len(fixed)} repaired")

# 2. the capital territory row
d00 = reg[~reg.code.isin(geo)]
assert d00.code.tolist() == ["D00"]
inside = [f["code"] for f in feats if gl._point_in_ring(float(d00.lon.iloc[0]), float(d00.lat.iloc[0]), f["ring"])]
say(f"D00 '{d00.district.iloc[0]}': population {int(d00.population.iloc[0]):,}, area {float(d00.area_km2.iloc[0]):,.0f} km2, "
    f"boardings {int(d00.boardings_annual.iloc[0]):,}; its point lies inside polygon {inside}")
reg = reg[reg.code.isin(geo)].reset_index(drop=True)
decide("district_transit", "Extra row D00 'Qilabad Capital Territory' (a 25th row for 24 districts)",
       f"No polygon in the GeoJSON; its lon/lat falls inside {inside[0]}; population with it = 60,747,000, not the federation's 57,857,000",
       "A sub-area of D17, not a district. Accurate, but it doesn't belong in a by-district sum: dropped (kept in the audit)", "1 dropped")

# 3. boardings filed in thousands
low = reg.boardings_annual / reg.population < 1
low_codes, low_vals = reg.code[low].tolist(), reg.boardings_annual[low].tolist()
assert len(low_codes) == 3
reg.loc[low, "boardings_annual"] *= 1000
decide("district_transit", f"`boardings_annual` in thousands for {', '.join(low_codes)} ({', '.join(f'{v:,}' for v in low_vals)})",
       "Range check: boardings per resident per year < 1 (0.012-0.020) against 4.7-30.7 for the rest",
       "x1000. Repair, because the register total then agrees with the route table to 700 boardings", f"{len(low_codes)} repaired")

# 4. concession share as a fraction
frac = reg.fare_concession_pct < 1
frac_codes = reg.code[frac].tolist()
reg.loc[frac, "fare_concession_pct"] = (reg.loc[frac, "fare_concession_pct"] * 100).round(1)
decide("district_transit", f"`fare_concession_pct` stored as a fraction ({', '.join(frac_codes)})",
       "Range check: values 0.33-0.43 in a % column whose other 20 values are 20.9-38.5",
       "x100 (0.327 -> 32.7)", f"{int(frac.sum())} repaired")

# 5. road_km code
rk = reg.road_km.isin(SENTINELS) | (reg.road_km < 0)
rk_codes = reg.code[rk].tolist()
reg["road_km"] = reg.road_km.where(~rk)
decide("district_transit", "`road_km = -1` (not-available code)",
       "Sentinel scan; a negative road length is impossible",
       "Set to missing. Not used as a denominator anywhere", f"{int(rk.sum())} set missing ({', '.join(rk_codes)})")

reg["boardings_per_1000"] = reg.boardings_annual / reg.population * 1000
pooled = reg.boardings_annual.sum() / reg.population.sum() * 1000
say(f"after cleaning: {len(reg)} rows, {reg.code.nunique()} codes, population {reg.population.sum():,}, households {reg.households.sum():,}")
say(f"GeoJSON matched after repair: {int(reg.code.isin(geo).sum())} of {len(feats)} (both ways: {sorted(set(geo) - set(reg.code))} unmatched polygons)")
say(f"boardings_annual (24) {reg.boardings_annual.sum():,}; per 1,000 residents {reg.boardings_per_1000.min():,.0f} - {reg.boardings_per_1000.max():,.0f}, pooled {pooled:,.0f}")
say(f"fare_concession_pct {reg.fare_concession_pct.min()} - {reg.fare_concession_pct.max()}; road_km usable {int(reg.road_km.notna().sum())} of 24")
say(f"names match GeoJSON: {all(geo[c]['name'] == n for c, n in zip(reg.code, reg.district))}")

assert reg_raw.code.isin(geo).sum() == 22 and reg.code.isin(geo).sum() == 24 and len(reg) == 24 and reg.code.is_unique
assert reg.population.sum() == 57_857_000 and reg.households.sum() == 8_908_512
assert reg_raw.population.sum() == 60_747_000
assert reg.boardings_annual.sum() == 873_564_130
assert round(reg.boardings_per_1000.min()) == 4_683 and round(reg.boardings_per_1000.max()) == 30_655 and round(pooled) == 15_099
assert reg.fare_concession_pct.min() == 20.9 and reg.fare_concession_pct.max() == 42.6 and frac.sum() == 4
assert reg.road_km.notna().sum() == 22

# %% [markdown]
# ## 2 · The route table (`routes.csv`)
#
# 36 rows. The `value_counts()` on `mode` is the first thing to look at, then the codes, then the list column.

# %%
head("FILE 2  routes.csv  (one row per route)")
rt_raw = pd.read_csv(DATA / "routes.csv")
rt = rt_raw.copy()
say(f"rows {len(rt)}, columns {rt.shape[1]}, route_id unique: {rt.route_id.is_unique}, duplicate rows: {int(rt.duplicated().sum())}")
say("dtypes: " + ", ".join(f"{c}={t}" for c, t in rt.dtypes.astype(str).items()))
say(f"mode as filed ({rt['mode'].nunique()} labels): {rt['mode'].value_counts().to_dict()}")
for c in ["length_km", "stops", "fleet", "boardings_annual", "punctuality_pct", "crowding_index", "cost_recovery_pct", "subsidy_pkr_per_trip"]:
    say(f"   {c:<22} min {rt[c].min():>14,.2f}   max {rt[c].max():>14,.2f}")
say(f"punctuality_pct > 100: {rt.loc[rt.punctuality_pct > 100, ['route_id', 'punctuality_pct']].values.tolist()}")
say(f"cost_recovery_pct == 0: {rt.loc[rt.cost_recovery_pct <= 0, ['route_id', 'mode', 'boardings_annual', 'subsidy_pkr_per_trip']].values.tolist()}")
served = rt.districts_served.str.split(";")
all_codes = served.explode()
say(f"districts_served: every code is a real district: {bool(all_codes.isin(geo).all())}; districts never served: {sorted(set(geo) - set(all_codes))}")

# %%
# 6. mode labels
MODE_MAP = {"brt": "BRT", "bus rapid transit": "BRT", "bus": "Bus", "metro": "Metro", "ferry": "Ferry"}
rt["mode"] = rt["mode"].str.strip().str.lower().map(MODE_MAP)
assert rt["mode"].notna().all()
n_mode = int((rt_raw["mode"] != rt["mode"]).sum())
decide("routes", "`mode` typed 6 ways for 4 modes ('brt', 'Bus Rapid Transit')",
       "`value_counts()` on `mode`",
       "Map to the 4 modes in the dictionary (Metro, BRT, Bus, Ferry)", f"{n_mode} relabelled")

# 7. punctuality code
p999 = rt.punctuality_pct > 100
p_ids = rt.route_id[p999].tolist()
rt["punctuality_pct"] = rt.punctuality_pct.where(~p999)
decide("routes", "`punctuality_pct = 999` (AVL not-available code)",
       "Range check: a share of departures can't exceed 100",
       "Set to missing; route punctuality uses the other 33 routes and says n = 33", f"{int(p999.sum())} set missing ({', '.join(p_ids)})")

# 8. cost recovery code
c0 = rt.cost_recovery_pct <= 0
c_ids = rt.route_id[c0].tolist()
rt["cost_recovery_pct"] = rt.cost_recovery_pct.where(~c0)
decide("routes", "`cost_recovery_pct = 0.0` on two routes that carry millions of fare-paying boardings",
       "Range check; 0% recovery is impossible on a route that sells fares (both have a subsidy per journey and 5-10 million boardings)",
       "A code, not a measurement: set to missing", f"{int(c0.sum())} set missing ({', '.join(c_ids)})")

ov = dl.overlap_factor(rt, "route_id", "districts_served", "boardings_annual")
say(f"\nafter cleaning: modes {rt['mode'].value_counts().to_dict()}")
say(f"punctuality usable {int(rt.punctuality_pct.notna().sum())} of 36, range {rt.punctuality_pct.min()} - {rt.punctuality_pct.max()}")
say(f"boardings_annual summed over routes {rt.boardings_annual.sum():,} vs register {reg.boardings_annual.sum():,} "
    f"-> differ by {rt.boardings_annual.sum() - reg.boardings_annual.sum():,} boardings")
say(f"overlap_factor (districts_served): attributed to every district served {ov['attributed_total']:,.0f} = {ov['factor']:.3f}x the network; "
    f"{ov['units_multi']} of {ov['units']} routes serve more than one district, mean {ov['mean_parts']:.2f}, max {ov['max_parts']}")
decide("routes", "`districts_served` is a list, so a by-district sum credits a route to every district it touches",
       "`dashlib.overlap_factor()`: attributed total / route total",
       f"Not 'fixed' (the list is right). `routes_by_district.csv` is written with a warning column; nothing adds it up. Factor {ov['factor']:.3f}x", f"{ov['units_multi']} routes in >1 district")

assert rt_raw["mode"].nunique() == 6 and rt["mode"].nunique() == 4
assert rt["mode"].value_counts().to_dict() == {"Bus": 22, "BRT": 6, "Metro": 4, "Ferry": 4}
assert rt.punctuality_pct.notna().sum() == 33 and rt.punctuality_pct.min() == 62.9 and rt.punctuality_pct.max() == 98.8
assert c0.sum() == 2
assert rt.boardings_annual.sum() == 873_564_820 and abs(rt.boardings_annual.sum() - reg.boardings_annual.sum()) <= 700
assert round(ov["attributed_total"]) == 2_704_739_571 and round(ov["factor"], 3) == 3.096
assert ov["units_multi"] == 28 and round(ov["mean_parts"], 2) == 2.56 and ov["max_parts"] == 4

# %% [markdown]
# ## 3 · The daily returns (`ridership_daily.csv`)
#
# Two thousand shuffled rows. Nothing here is found by reading, so everything below is computed.

# %%
head("FILE 3  ridership_daily.csv  (one row per mode per filed day)")
day_raw = pd.read_csv(DATA / "ridership_daily.csv")
day = day_raw.copy()
say(f"rows {len(day)}, columns {day.shape[1]}")
say("dtypes: " + ", ".join(f"{c}={t}" for c, t in day.dtypes.astype(str).items()))
say(f"modes: {day['mode'].value_counts().to_dict()}")

shape = day.date.str.replace(r"\d", "9", regex=True)
say(f"date shapes: {shape.value_counts().to_dict()}")
iso = shape == "9999-99-99"
slash = shape == "99/99/9999"
assert (iso | slash).all()
first = day.date[slash].str[:2].astype(int)
second = day.date[slash].str[3:5].astype(int)
mf = pd.to_datetime(day.date[slash], format="%m/%d/%Y", errors="coerce")
say(f"the {int(slash.sum())} slash dates: first field {first.min():02d}-{first.max():02d}, second {second.min():02d}-{second.max():02d}")
say(f"   a month-first parse FAILS on {int(mf.isna().sum())} of them (first field > 12) and would silently accept {int(mf.notna().sum())} as a different day")

# %% [markdown]
# **Date rule.** 385 dates are `DD/MM/YYYY` and the rest are ISO. The slash dates have a first field up to 31 and a second field up to 12, so they are day-first. A month-first parse would crash on 230 and, worse, quietly turn 155 into a different day (2 December into 12 February). Each shape is parsed with its own explicit format.

# %%
day["date"] = pd.to_datetime(day_raw.date.where(iso), format="%Y-%m-%d")
day.loc[slash, "date"] = pd.to_datetime(day_raw.date[slash], format="%d/%m/%Y")
day["date"] = pd.to_datetime(day.date)
decide("ridership_daily", "Two date formats: 385 rows as DD/MM/YYYY, spread over every month",
       "Shape of each string; first field up to 31, second up to 12; a month-first parse fails on 230 and silently misreads 155",
       "Parse each shape with its own explicit format (`%Y-%m-%d`, `%d/%m/%Y`). No guessing, no text sort", f"{int(slash.sum())} parsed")

mono = bool(day.date.is_monotonic_increasing)
day = day.sort_values(["mode", "date"], kind="stable").reset_index(drop=True)
decide("ridership_daily", "Rows in no order (shuffled)",
       "`is_monotonic_increasing` is False on the parsed dates",
       "Sort by mode, then date, after parsing; reindex to a full calendar (below). Never plot against row number", f"{len(day):,} reordered, 0 values changed")

# duplicates: compare on the PARSED date (7 of the copies were typed in the other format)
VALS = ["trips_scheduled", "trips_operated", "trips_on_time", "boardings", "delay_minutes"]
raw_exact = int(day_raw.duplicated().sum())
dup = day.duplicated(["date", "mode"] + VALS, keep="first")
dd = day[day.duplicated(["date", "mode"] + VALS, keep=False)]
say(f"\nexact copies on the raw text: {raw_exact}; on the parsed date: {int(dup.sum())} "
    f"(modes {sorted(dd['mode'].unique())}, months {sorted(dd.date.dt.strftime('%Y-%m').unique())})")
bus_may_with = day[(day["mode"] == "Bus") & (day.date.dt.to_period("M") == "2026-05")].boardings.sum()
day = day[~dup].reset_index(drop=True)
bus_may = day[(day["mode"] == "Bus") & (day.date.dt.to_period("M") == "2026-05")].boardings.sum()
say(f"Bus May 2026 boardings with the copies {bus_may_with:,} vs without {bus_may:,} = {bus_may_with / bus_may:.2f}x")
say(f"rows after de-duplication {len(day):,}; mode-days filed twice that still differ: {int(day.duplicated(['date', 'mode']).sum())}")
decide("ridership_daily", "Bus May 2026 filed twice: exact re-submissions",
       "`duplicated()` on mode + parsed date + all values (only 23 match on the raw text, because 7 copies use the other date format)",
       "Drop the copy, keep one. Leaving them in doubles Bus May 2026 (2.00x)", f"{int(dup.sum())} dropped")

# impossible rows
for c in VALS:
    say(f"   {c:<16} min {day[c].min():>10,}   max {day[c].max():>10,}   negative {int((day[c] < 0).sum())}")
imp = day.trips_on_time > day.trips_operated
say(f"operated > scheduled: {int((day.trips_operated > day.trips_scheduled).sum())}; on time > operated: {int(imp.sum())}")
say(day.loc[imp, ["date", "mode", "trips_scheduled", "trips_operated", "trips_on_time", "boardings"]]
    .assign(date=lambda d: d.date.dt.strftime("%Y-%m-%d")).to_string(index=False))

# %% [markdown]
# **The 7 impossible rows** have more departures on time than departures run (by 3 to 21). I can't say which count is wrong, so I can't repair them. But the boardings and the departures on those days look normal, so dropping the whole row would create 7 more unfiled days. My rule: keep the row, set `trips_on_time` to missing, and leave the day out of every punctuality sum (numerator *and* denominator). Boardings still count.

# %%
day["punct_ok"] = ~imp
day["trips_on_time"] = day.trips_on_time.where(~imp).astype("Int64")
decide("ridership_daily", "`trips_on_time` > `trips_operated` (more departures on time than were run)",
       "Logic check between columns",
       "Can't tell which count is wrong: `trips_on_time` set missing and the day left out of punctuality (both counts). Boardings kept, so no new gap", f"{int(imp.sum())} set missing")

# calendar
start, end = day.date.min(), day.date.max()
cal = pd.MultiIndex.from_product([pd.date_range(start, end, freq="D"), ["Metro", "BRT", "Bus", "Ferry"]], names=["date", "mode"])
full = day.set_index(["date", "mode"]).reindex(cal)
full["filed"] = full.boardings.notna()
n_days = len(cal.levels[0])
missing = full[~full.filed]
say(f"\nspan {start.date()} -> {end.date()} = {n_days} days x 4 modes = {len(cal):,} slots; filed {int(full.filed.sum()):,}; never filed {len(missing)}")
by_mode = missing.groupby(level="mode").size().reindex(["Ferry", "Bus", "Metro", "BRT"])
say(f"unfiled by mode: {by_mode.to_dict()}")
runs = []
for m in ["Metro", "BRT", "Bus", "Ferry"]:
    s = ~full.xs(m, level="mode").filed
    grp = (s != s.shift()).cumsum()
    for _, g in s[s].groupby(grp[s]):
        runs.append((m, g.index.min(), g.index.max(), len(g)))
runs = pd.DataFrame(runs, columns=["mode", "first", "last", "days"]).sort_values("days", ascending=False)
say("longest unfiled runs:")
say(runs.head(4).assign(first=lambda d: d["first"].dt.strftime("%Y-%m-%d"), last=lambda d: d["last"].dt.strftime("%Y-%m-%d")).to_string(index=False))
tail = full.loc["2026-09-22":]
say(f"slots filed from 2026-09-22: {int(tail.filed.sum())} of {len(tail)} -> {tail.filed.groupby(level='mode').sum().to_dict()}")
for m in ["Metro", "BRT", "Bus", "Ferry"]:
    a = tl.audit_index(full.xs(m, level="mode").boardings.dropna(), "D")
    say(f"   tslib.audit_index {m:<5}: span {a['span'][0][:10]} -> {a['span'][1][:10]}, {a['n_missing']} missing days inside its own span, duplicated {a['n_duplicated']}")
decide("ridership_daily", "Mode-days nobody filed (Ferry 22, Bus 19, Metro 18, BRT 4; Metro 9-22 Feb 2026 is a 14-day block)",
       "Reindex each mode to the full 548-day calendar",
       "Not filled and never zero. The clean file has every slot with `filed` = False, so lines break and sums say how many days they cover", f"{len(missing)} slots stay empty")
decide("ridership_daily", "Bus and Ferry stopped filing on 2026-09-22, so September 2026 is partial",
       "Filed slots per mode in the last days of the calendar",
       "Every window ends 2026-08-31. September 2026 is kept in the clean file, flagged `complete_month = False`, and drawn lighter where shown", f"{len(tail) - int(tail.filed.sum())} slots, 2 modes")

# the 12-month total and what it says about the register
w = day[(day.date >= "2025-09-01") & (day.date <= "2026-08-31")]
w_dup = day_raw.assign(date=pd.to_datetime(day_raw.date.where(iso), format="%Y-%m-%d"))
w_dup.loc[slash, "date"] = pd.to_datetime(day_raw.date[slash], format="%d/%m/%Y")
w_dup = w_dup[(w_dup.date >= "2025-09-01") & (w_dup.date <= "2026-08-31")]
b12, b12_dup = int(w.boardings.sum()), int(w_dup.boardings.sum())
cover = b12 / reg.boardings_annual.sum()
say(f"\nboardings, 12 months to 2026-08-31: {b12:,} (with the re-submissions left in {b12_dup:,}, {b12_dup / b12 - 1:+.2%})")
say(f"register's annual total {reg.boardings_annual.sum():,} vs returns {b12:,} -> the returns cover {cover:.1%}; "
    f"unfiled slots in that window: {int((~full.loc['2025-09-01':'2026-08-31'].filed).sum())}")

assert len(day_raw) == 2_159 and slash.sum() == 385 and mf.isna().sum() == 230 and mf.notna().sum() == 155
assert dup.sum() == 30 and dd["mode"].nunique() == 1 and dd.date.dt.to_period("M").nunique() == 1
assert len(day) == 2_129 and imp.sum() == 7
assert n_days == 548 and len(cal) == 2_192 and len(missing) == 63
assert by_mode.to_dict() == {"Ferry": 22, "Bus": 19, "Metro": 18, "BRT": 4}
r0 = runs.iloc[0]
assert r0.days == 14 and str(r0["first"].date()) == "2026-02-09" and str(r0["last"].date()) == "2026-02-22"
assert tail.filed.sum() == 18 and len(tail) == 36
assert b12 == 845_531_940 and b12_dup == 864_127_819 and round(b12_dup / b12 - 1, 4) == 0.0220
assert round(bus_may_with / bus_may, 2) == 2.00 and round(cover, 3) == 0.968

# %% [markdown]
# **Two files disagreeing is a finding.** The register says 873.6 million boardings in the 12 months to August 2026; the control rooms account for 845.5 million, 96.8%. The other 3.2% is the 38 mode-days in that window nobody filed, not lost passengers. So any total I draw from the daily file is a total *of filed days*, and I say so.

# %% [markdown]
# ## 4 · The fare table (`fare_revenue.csv`)
#
# A published table. Before summing I check the rows are all the same kind of thing.

# %%
head("FILE 4  fare_revenue.csv  (published fare table)")
fare_raw = pd.read_csv(DATA / "fare_revenue.csv")
fare = fare_raw.copy()
say(f"rows {len(fare)}, columns {fare.shape[1]}, duplicate rows {int(fare.duplicated().sum())}")
say("dtypes: " + ", ".join(f"{c}={t}" for c, t in fare.dtypes.astype(str).items()))
say(f"months {fare.month.min()} -> {fare.month.max()} ({fare.month.nunique()}), modes {sorted(fare['mode'].unique())}, ticket types {fare.ticket_type.value_counts().to_dict()}")
say(f"key (month, mode, ticket_type) unique: {not fare.duplicated(['month', 'mode', 'ticket_type']).any()}; negatives: {int((fare[['trips', 'revenue_pkr']] < 0).sum().sum())}")
chk_t = dl.drilldown_check(fare, "ticket_type", "trips", within=("month", "mode"), total_label="All tickets")
chk_r = dl.drilldown_check(fare, "ticket_type", "revenue_pkr", within=("month", "mode"), total_label="All tickets")
say(f"drilldown_check: summing every row = {chk_t['sum_all_pct']:.1f}% of journeys, {chk_r['sum_all_pct']:.1f}% of revenue; "
    f"{chk_t['parts_rows']} part rows + {chk_t['total_rows']} 'All tickets' rows; parts reconcile with the total: {chk_t['reconciles'] and chk_r['reconciles']} (worst gap {chk_t['worst_abs']:.0f})")

parts = fare[fare.ticket_type != "All tickets"].reset_index(drop=True)
totals = fare[fare.ticket_type == "All tickets"].reset_index(drop=True)
decide("fare_revenue", "The ministry's 'All tickets' total is filed as if it were a fare product",
       "`dashlib.drilldown_check()`: summing every row = exactly 200.0%; Daily + Monthly + Single = All tickets in all 72 month-modes",
       "Move the total out of the parts table (kept in `fare_totals.csv` for the check). Shares use the 3 products only", f"{len(totals)} moved out")

J, R = int(parts.trips.sum()), int(parts.revenue_pkr.sum())
say(f"journeys over 18 months {J:,}; revenue {R:,} PKR; mean fare {R / J:.1f} PKR per journey")
bj_kept = day.boardings.sum() / J
bj_drop = day.loc[day.punct_ok, "boardings"].sum() / J
say(f"boardings / journeys over the whole file: {bj_kept:.3f} (keeping the 7 rows' boardings) or {bj_drop:.3f} (dropping them) -> ~1.30")
say("   so boardings and journeys are never added or drawn on one axis")
per_day = parts.groupby(["month", "mode"]).trips.sum().unstack()
per_day = per_day.div(pd.PeriodIndex(per_day.index, freq="M").days_in_month, axis=0)
say(f"journeys per day, last 3 months (thousands): {(per_day.tail(3) / 1000).round(0).to_dict('index')}")
say("   2026-09 is not visibly short in the fare file, but the daily file is (2 modes stopped on the 22nd), so I compare the complete months 2025-04 -> 2026-08 in both")

assert len(fare) == 288 and len(parts) == 216 and len(totals) == 72
assert round(chk_t["sum_all_pct"], 1) == 200.0 and round(chk_r["sum_all_pct"], 1) == 200.0 and chk_t["reconciles"] and chk_r["reconciles"]
assert J == 934_051_014 and R == 36_669_953_119 and round(R / J, 1) == 39.3
assert round(bj_kept, 2) == 1.30 and round(bj_drop, 2) == 1.30 and 1.300 <= bj_drop <= bj_kept <= 1.306

# %% [markdown]
# ## 5 · The screen's channel plan and palette (checked here, re-checked in Task D)
#
# The brief wants `channel_conflicts()` and `cvd_report()` in this audit. The plan below is the one `partD_screen.py` draws; it asserts the same dict, so the two can't drift apart.

# %%
head("SCREEN PLAN  channel_conflicts() and cvd_report()")
MODE_COLOURS = {"Metro": vl.PALETTE["series"][0], "BRT": vl.PALETTE["series"][2],
                "Bus": vl.PALETTE["series"][1], "Ferry": vl.PALETTE["series_4th"]}
PANELS = [
    {"panel": "kpi", "y": "network on-time %"},
    {"panel": "split", "x": "change in on-time, pts", "y": "mode", "hue": "mode"},
    {"panel": "trend", "x": "month", "y": "on-time % (sum/sum)", "hue": "mode", "shape": "mode"},
    {"panel": "mix", "x": "share of departures %", "y": "quarter", "hue": "mode"},
    {"panel": "map", "lightness": "boardings per 1,000 residents"},
    {"panel": "fare", "x": "change since Apr 2025 %", "y": "mode", "hue": "mode"},
]
cc = dl.channel_conflicts(PANELS)
say(f"conflicts: {cc['conflicts']}  ok={cc['ok']}")
say(f"redundant (deliberate): {cc['redundant']}")
say(f"channels used: {cc['channels_used']}")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    sim = vl.cvd_report(list(MODE_COLOURS.values()), "deutan")
    vl.cvd_report(list(MODE_COLOURS.values()), "protan")
for line in buf.getvalue().splitlines():
    say(line)
wp = vl.worst_pair(list(MODE_COLOURS.values()), "deutan")
say(f"worst pair under deutan: {wp}")
say("Ferry's pink (#CC79A7) is the 4th hue, below the 3-hue margin, so every mode is also direct-labelled and has its own marker shape")
assert cc["ok"]

# %% [markdown]
# ## 6 · Write the clean files, the audit and the decisions table

# %%
head("WRITE clean/")
reg.drop(columns=[]).to_csv(CLEAN / "district_transit_clean.csv", index=False)
rt.to_csv(CLEAN / "routes_clean.csv", index=False)
rbd = rt.assign(district=served).explode("district")[["route_id", "mode", "district", "boardings_annual"]]
rbd["warning"] = "attributed: a route appears under every district it serves; do not sum (3.096x)"
rbd.to_csv(CLEAN / "routes_by_district.csv", index=False)

daily = full.reset_index()
daily["complete_month"] = daily.date.dt.to_period("M") != "2026-09"
daily["date"] = daily.date.dt.strftime("%Y-%m-%d")
daily["punct_ok"] = daily.punct_ok.fillna(False).astype(bool)
for c in VALS:
    daily[c] = daily[c].astype("Int64")
daily[["date", "mode", "filed", "complete_month", "punct_ok"] + VALS].to_csv(CLEAN / "ridership_daily_clean.csv", index=False)
parts.to_csv(CLEAN / "fare_parts.csv", index=False)
totals.rename(columns={"trips": "published_trips", "revenue_pkr": "published_revenue_pkr"}).drop(columns="ticket_type").to_csv(CLEAN / "fare_totals.csv", index=False)

for f in sorted(CLEAN.glob("*.csv")):
    say(f"   clean/{f.name:<28} {sum(1 for _ in open(f)) - 1:>5} rows")
assert int(daily.filed.sum()) == 2_129

for name, raw in [("district_transit.csv", reg_raw), ("routes.csv", rt_raw), ("ridership_daily.csv", day_raw), ("fare_revenue.csv", fare_raw)]:
    assert raw.equals(pd.read_csv(DATA / name)), name
say("raw files in data/ re-read and compared: unchanged")

n_drop = 1 + int(dup.sum())
table = ["# Task A - decisions table", "",
         "Written by `partA_process.py`; the row counts come from the code. One row per decision.", "",
         "| # | File | What | How I detected it | Rule applied | Rows affected |",
         "|---|---|---|---|---|---|"]
for i, d in enumerate(DECISIONS, 1):
    table.append(f"| {i} | `{d['file']}` | {d['what']} | {d['detected']} | {d['rule']} | {d['rows']} |")
table += ["", f"Repaired = the true value can be stated (2 codes, 3 boardings, 4 concession shares, 6 mode labels, 385 dates). "
          f"Dropped = {n_drop} rows in all: D00 (doesn't belong in a district sum) and {int(dup.sum())} re-submitted copies. "
          f"Set missing = operator codes or values I can't recover (2 road_km, 3 punctuality, 2 cost recovery, 7 trips_on_time). "
          f"Moved out = the 72 published totals. Nothing missing is ever turned into a zero.", ""]
(OUT / "partA_decisions.md").write_text("\n".join(table), encoding="utf-8")
say(f"wrote partA_decisions.md ({len(DECISIONS)} decisions)")
(OUT / "partA_audit.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print("wrote partA_audit.txt")

# %% [markdown]
# ## The decisions table

# %%
if IN_NOTEBOOK:
    from IPython.display import Markdown, display
    display(Markdown((OUT / "partA_decisions.md").read_text(encoding="utf-8")))

# %% [markdown]
# ## Self-check against the brief
#
# Every row of the brief's Task A table is an `assert` above, so if this notebook ran to here they all passed.
#
# | Check | Brief | Mine |
# |---|---|---|
# | Register rows in / out | 25 / 24 | 25 / 24 |
# | GeoJSON matched as filed / after repair | 22 / 24 | 22 / 24 |
# | Population / households | 57,857,000 / 8,908,512 | same (60,747,000 with D00) |
# | Boardings (register) | 873,564,130; 4,683 - 30,655 per 1,000, pooled 15,099 | same |
# | Concession share | 20.9 - 42.6, 4 repaired | same |
# | Route modes / per mode | 6 -> 4; 22 / 6 / 4 / 4 | same |
# | Route punctuality usable | 33, 62.9 - 98.8 | same |
# | Routes vs register | 873,564,820, within 700 | 690 apart |
# | Attributed to every district | 2,704,739,571 = 3.096x | same |
# | Daily rows / non-ISO / fail / silent | 2,159 / 385 / 230 / 155 | same |
# | Re-submissions / after de-dup | 30 / 2,129 | same |
# | Impossible rows | 7 | 7 |
# | Slots / unfiled / longest gap | 2,192 / 63 / 14 days (Metro, 9-22 Feb 2026) | same |
# | Filed from 22 Sep 2026 | 18 of 36 | same |
# | Boardings, 12 months / with copies / cover | 845,531,940 / 864,127,819 (+2.20%) / 96.8% | same |
# | Fare rows / all rows | 216 + 72 / 200.0% | same |
# | Journeys / revenue / mean fare | 934,051,014 / 36,669,953,119 PKR / 39.3 | same |
# | Boardings ÷ journeys | 1.30 | 1.305 (rows kept), 1.301 (dropped) |
