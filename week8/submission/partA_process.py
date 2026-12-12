# %% [markdown]
# # Week 8 - Task A: make the three files trustworthy
#
# One script: three raw CSVs + the GeoJSON in, a printed audit, the fixes, a decisions table, and cleaned copies in `clean/`. Nothing is edited by hand, and the files in `data/` are never written to (they are hashed at the start and re-checked at the end).
#
# The panel is 9,300 rows by 48 columns, so nothing in it is found by reading. Every finding below is computed, and every number the brief publishes is an `assert`.
#
# Everything the audit prints also goes to `partA_audit.txt`, and the decisions table goes to `partA_decisions.md` with the row counts filled in by the code.
#
# All data is synthetic course data for CDB601220 (Week 8).

# %%
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    HERE = Path(__file__).resolve().parent      # running as submission/partA_process.py
    IN_NOTEBOOK = False
except NameError:
    HERE = Path.cwd() / "submission"            # running the notebook from week8/
    IN_NOTEBOOK = True


def find_root(start):
    """The folder that holds data/ and the course toolkits (week8/, or the course's assignments/)."""
    for cand in (start.parent, start, start.parent / "assignments", start / "assignments"):
        if (cand / "data" / "screening_panel.csv").exists() and (cand / "edalib.py").exists():
            return cand
    raise SystemExit("Can't find data/ and the toolkits. Put this folder next to them (see README).")


ROOT = find_root(HERE)
sys.path.insert(0, str(ROOT))
import edalib as el
import geolib as gl

DATA = ROOT / "data"
OUT = HERE
CLEAN = OUT / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

RAW_FILES = ["screening_panel.csv", "lab_batches.csv", "district_health.csv", "regions.geojson"]
RAW_HASH = {f: hashlib.sha256((DATA / f).read_bytes()).hexdigest() for f in RAW_FILES}

LOG, DECISIONS = [], []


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


def show(frame):
    """print a table into the audit too"""
    say(frame.to_string())


def decide(file, what, how, rule, affected):
    DECISIONS.append({"File": file, "What": what, "How I detected it": how,
                      "Rule applied": rule, "Rows / columns affected": affected})


# %% [markdown]
# ## 1 · The district register (`district_health.csv`)
#
# 25 rows for 24 districts, so one row is extra before I start. Key, join to the GeoJSON, and the range of everything I will divide by.

# %%
head("FILE 1  district_health.csv  (the district register)")
reg_raw = pd.read_csv(DATA / "district_health.csv")
reg = reg_raw.copy()
say(f"rows {len(reg)}, columns {reg.shape[1]}, exact duplicate rows {int(reg.duplicated().sum())}")
say("dtypes: " + ", ".join(f"{c}={t}" for c, t in reg.dtypes.astype(str).items()))

feats = gl.read_geojson(DATA / "regions.geojson")
geo = {f["code"]: f for f in feats}
ok_shape = reg.code.str.fullmatch(r"D\d{2}")
say(f"key `code`: {reg.code.nunique()} unique of {len(reg)}; not in the Dnn form: {reg.code[~ok_shape].tolist()}")
say(f"GeoJSON polygons matched on `code` as filed: {int(pd.Series(list(geo)).isin(reg.code).sum())} of {len(feats)}; "
    f"register codes with no polygon: {sorted(set(reg.code) - set(geo))}")
say(f"population as filed: {reg.population.sum():,}")
for c in ["population", "households", "area_km2", "clinics", "screened", "diagnosed", "staff_per_10k"]:
    say(f"   {c:<14} min {reg[c].min():>14,.2f}   max {reg[c].max():>14,.2f}")
say(f"diagnosed > screened anywhere: {int((reg.diagnosed > reg.screened).sum())}")

assert len(reg_raw) == 25 and reg_raw.population.sum() == 60_747_000

# %% [markdown]
# Two things are wrong, and both are Week 7's register again:
#
# - **`d13` and `D 20`** are the codes typed wrong. Their name, area and point match the D13 and D20 polygons, so this is a repair.
# - **`D00 Qilabad Capital Territory`** is a 25th row for 24 districts. No polygon, its point is inside D17 Qilabad, and with it the population is 60,747,000 instead of the federation's 57,857,000. It's a sub-area counted twice, so it comes out of every by-district sum.

# %%
bad_key = reg.code[~ok_shape].tolist()
reg["code"] = reg.code.str.upper().str.replace(r"\s+", "", regex=True)
for c in bad_key:
    row = reg[reg_raw.code == c].iloc[0]
    f = geo[row.code]
    assert f["name"] == row.district and abs(gl.polygon_area_km2(f["ring"]) / row.area_km2 - 1) < 1e-3
say(f"\nkey repair: {bad_key} -> {reg.code[reg_raw.code.isin(bad_key)].tolist()} (name and area match the polygon)")
decide("`district_health`", f"Register codes typed wrong: {', '.join(repr(k) for k in bad_key)}",
       "Regex `D\\d{2}`; only 22 of 24 polygons joined as filed",
       "Upper-case, strip spaces. Name and area match that polygon, so it is a repair", f"{len(bad_key)} rows repaired")

d00 = reg[reg.code == "D00"].iloc[0]
inside = None
for f in feats:
    ring = np.asarray(f["ring"])
    if gl._point_in_ring(d00.lon, d00.lat, ring):
        inside = f["code"]
say(f"D00 '{d00.district}': population {d00.population:,}, area {d00.area_km2} km2, its point falls inside {inside}")
reg = reg[reg.code != "D00"].reset_index(drop=True)
assert len(reg) == 24 and reg.population.sum() == 57_857_000 and set(reg.code) == set(geo)
assert inside == "D17"
decide("`district_health`", "Extra row D00 'Qilabad Capital Territory' (25 rows for 24 districts)",
       "No polygon; its lon/lat falls inside D17; population with it 60,747,000, not 57,857,000",
       "A sub-area of D17, not a district: dropped from by-district sums (kept in the audit)",
       "1 row dropped (25 -> 24)")

reg["positive_rate_pct"] = reg.diagnosed / reg.screened * 100
reg["screened_per_100"] = reg.screened / reg.population * 100
say(f"after repair: 24 rows, population {reg.population.sum():,}, screened {reg.screened.sum():,}, "
    f"diagnosed {reg.diagnosed.sum():,}")
say(f"pooled positive rate {reg.diagnosed.sum() / reg.screened.sum() * 100:.2f}% "
    f"(district range {reg.positive_rate_pct.min():.2f} - {reg.positive_rate_pct.max():.2f}%, "
    f"mean of the 24 rates {reg.positive_rate_pct.mean():.2f}% - not the pooled rate)")
say(f"screened per 100 residents: {reg.screened_per_100.min():.2f} - {reg.screened_per_100.max():.2f} "
    f"(the smallest denominator I divide by is {reg.screened.min():,} screened, in {reg.loc[reg.screened.idxmin(), 'code']})")
assert reg.screened.sum() == 2_953_788 and reg.diagnosed.sum() == 766_027

# %% [markdown]
# ## 2 · The laboratory register (`lab_batches.csv`)
#
# 39 rows. `value_counts()` on the key and on `machine`, and every date checked against the drive (November 2025 - September 2026).

# %%
head("FILE 2  lab_batches.csv  (the laboratory register)")
lab_raw = pd.read_csv(DATA / "lab_batches.csv")
lab = lab_raw.copy()
say(f"rows {len(lab)}, columns {lab.shape[1]}, distinct batch_id {lab.batch_id.nunique()}, "
    f"exact duplicate rows {int(lab.duplicated().sum())}")
say("dtypes: " + ", ".join(f"{c}={t}" for c, t in lab.dtypes.astype(str).items()))
say(f"batch_id filed more than once: {lab.batch_id[lab.batch_id.duplicated()].tolist()}")
say(f"machine as filed ({lab.machine.nunique()} labels): {lab.machine.value_counts().to_dict()}")
say(f"lab_site: {lab.lab_site.value_counts().to_dict()}")
lab["calibration_date"] = pd.to_datetime(lab.calibration_date, format="%Y-%m-%d")
say(f"calibration_date range: {lab.calibration_date.min().date()} - {lab.calibration_date.max().date()}")
for c in ["offset_units", "plate_rows"]:
    say(f"   {c:<14} min {lab[c].min():>8}   max {lab[c].max():>8}")
assert len(lab_raw) == 39 and lab_raw.batch_id.nunique() == 38 and lab_raw.machine.nunique() == 6

# %%
n_dup = int(lab.duplicated().sum())
lab = lab.drop_duplicates().reset_index(drop=True)
assert lab.batch_id.is_unique
decide("`lab_batches`", "B008 filed twice, byte-identical",
       "`duplicated()`; 39 rows but 38 distinct `batch_id`",
       "A re-submission: keep one copy", f"{n_dup} row dropped (39 -> 38)")

MACHINES = {"cobasc702": "Cobas c702", "cobasc501": "Cobas c501",
            "architectci4100": "Architect ci4100", "alinityci": "Alinity ci"}
key = lab.machine.str.lower().str.replace(r"[\s\-]", "", regex=True)
n_relab = int((~lab.machine.isin(["Cobas-c702", "Cobas-c501", "Architect-ci4100", "Alinity-ci"])).sum())
lab["machine"] = key.map(MACHINES)
assert lab.machine.notna().all() and lab.machine.nunique() == 4
say(f"machine after repair: {lab.machine.value_counts().to_dict()}")
decide("`lab_batches`", "`machine` typed 6 ways for 4 analysers ('cobas c501', 'COBAS-C501')",
       "`value_counts()` on `machine`",
       "Lower-case, strip spaces/hyphens, map to the 4 analysers", f"{n_relab} rows relabelled")

# %% [markdown]
# ## 3 · The screening panel (`screening_panel.csv`)
#
# First the raw read, with `keep_default_na=False` once, so I can see what the file actually writes before pandas decides what is missing.

# %%
head("FILE 3  screening_panel.csv  (one row per screening visit)")
txt = pd.read_csv(DATA / "screening_panel.csv", dtype=str, keep_default_na=False)
raw = pd.read_csv(DATA / "screening_panel.csv")
is_text = [c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c])]
say(f"rows {len(raw):,}, columns {raw.shape[1]}; read_csv gives {len(is_text)} text and "
    f"{raw.shape[1] - len(is_text)} numeric columns")
say(f"text columns: {is_text}")
say(f"assay_counts_raw as written: {txt.assay_counts_raw.head(3).tolist()} (thousands separators)")
lit = {c: {"empty": int((txt[c] == "").sum()), "literal N/A": int((txt[c] == "N/A").sum())}
       for c in txt.columns if (txt[c] == "").any() or (txt[c] == "N/A").any()}
say(f"cells that read_csv turns into NaN, by what the file writes: {lit}")
assert raw.shape == (9300, 48) and len(is_text) == 14
assert lit["insurance"] == {"empty": 0, "literal N/A": 338} and raw.insurance.isna().sum() == 338

au = el.audit_frame(raw, key="patient_id")
say(f"\naudit_frame(): key unique {au.attrs['key_unique']}, repeated keys {au.attrs['key_duplicates']}")
show(au[["dtype", "n", "missing", "distinct", "min", "max", "constant", "text_but_numeric", "has_negative"]])

# %% [markdown]
# `assay_counts_raw` is the one text column that has no business being text: it's a count written with thousands separators. The other 13 text columns are genuinely categorical, but most are typed several ways. The spellings first.

# %%
say("\nspellings as filed:")
for c in ["sex", "smoking", "diet_quality", "urban_rural", "district_code", "district_name", "panel_version", "cohort"]:
    say(f"   {c:<14} {raw[c].nunique():>3} distinct")
say(f"   sex: {raw.sex.value_counts().to_dict()}")
say(f"   smoking: {raw.smoking.value_counts().to_dict()}")
say(f"   diet_quality: {raw.diet_quality.map(repr).value_counts().to_dict()}")
assert [raw[c].nunique() for c in ["sex", "smoking", "diet_quality", "district_code", "district_name"]] == [8, 12, 6, 26, 62]

# %% [markdown]
# ### The keys: duplicates and the dates they depend on
#
# The file is shuffled, so "keep the last copy" in file order is not "keep the latest visit". The date has to be parsed before any duplicate rule can be applied.

# %%
shape = raw.visit_date.str.replace(r"\d", "9", regex=True)
say(f"\nvisit_date shapes: {shape.value_counts().to_dict()}")
iso, slash = shape == "9999-99-99", shape == "99/99/9999"
assert (iso | slash).all()
first, second = raw.visit_date[slash].str[:2].astype(int), raw.visit_date[slash].str[3:5].astype(int)
say(f"in the slash dates the first field runs {first.min()}-{first.max()} and the second {second.min()}-{second.max()}, so they are day-first")
dayfirst = pd.to_datetime(raw.visit_date[slash], format="%d/%m/%Y")
monthfirst = pd.to_datetime(raw.visit_date[slash], format="%m/%d/%Y", errors="coerce")
n_fail = int(monthfirst.isna().sum())
n_accept = int(monthfirst.notna().sum())
n_moved = int((monthfirst.notna() & (monthfirst != dayfirst)).sum())
say(f"a month-first parse fails on {n_fail} and silently accepts {n_accept}; of those {n_moved} land on a "
    f"different day and {n_accept - n_moved} are unchanged only because day = month")
assert (int(iso.sum()), int(slash.sum()), n_fail, n_accept) == (8767, 533, 339, 194)

panel = raw.copy()
panel["visit_date"] = pd.to_datetime(raw.visit_date.where(iso), format="%Y-%m-%d")
panel.loc[slash, "visit_date"] = dayfirst
panel["visit_date"] = pd.to_datetime(panel.visit_date)
say(f"parsed: {panel.visit_date.min().date()} - {panel.visit_date.max().date()}; file in date order: "
    f"{panel.visit_date.is_monotonic_increasing}; in patient_id order: {panel.patient_id.is_monotonic_increasing}")
say(f"by cohort: {panel.groupby('cohort').visit_date.agg(['min', 'max', 'size']).astype(str).to_dict('index')}")
decide("`screening_panel`", "`visit_date` in two formats: 533 rows as dd/mm/yyyy",
       f"Shape of each string; first field up to {first.max()}, second up to {second.max()}. A month-first parse fails on {n_fail} and silently accepts {n_accept} ({n_moved} on a different day)",
       "Parse each shape with its own explicit format (`%Y-%m-%d`, `%d/%m/%Y`); no guessing", f"{int(slash.sum())} rows parsed")

panel["assay_counts_raw"] = raw.assay_counts_raw.str.replace(",", "", regex=False).astype("int64")
decide("`screening_panel`", "`assay_counts_raw` read as text ('25,817')",
       "The only text column whose values are all digits once the commas go",
       "Strip the thousands separator, read as integer", "9,300 rows (1 column)")

# %%
dr = el.duplicate_report(raw, "patient_id")
say(f"\nduplicate_report(): {dr}")
assert (dr["exact_duplicate_rows"], dr["distinct_keys"], dr["rows_with_repeated_key"],
        dr["surplus_rows"], dr["keys_whose_rows_conflict"]) == (240, 9000, 600, 300, 60)

n_before = len(panel)
panel = panel.drop_duplicates().reset_index(drop=True)
n_exact = n_before - len(panel)
decide("`screening_panel`", "Byte-identical rows: the same visit re-submitted",
       "`duplicate_report()`: 240 exact duplicates (still 240 after the date parse)",
       "A re-submission: keep one copy", f"{n_exact} rows dropped (9,300 -> {len(panel):,})")

rep = panel[panel.patient_id.duplicated(keep=False)].sort_values(["patient_id", "visit_date"])
say(f"after that, {rep.patient_id.nunique()} patients still have two rows, and they disagree in: "
    f"{[c for c in rep.columns if rep.groupby('patient_id')[c].nunique(dropna=False).gt(1).any()]}")
say("an example:")
show(rep[["patient_id", "visit_date", "glucose_mgdl", "glucose_mmol", "sbp_mmhg", "diagnosis"]].head(4))
gap = rep.groupby("patient_id").visit_date.agg(lambda s: (s.max() - s.min()).days)
say(f"days between the two visits: {gap.min()} - {gap.max()} (median {gap.median():.0f}); "
    f"same diagnosis on both: {int(rep.groupby('patient_id').diagnosis.nunique().eq(1).sum())} of {len(gap)}")

file_last = panel.drop_duplicates("patient_id", keep="last").set_index("patient_id").visit_date
date_last = panel.sort_values("visit_date", kind="stable").drop_duplicates("patient_id", keep="last").set_index("patient_id").visit_date
wrong = int((file_last.loc[gap.index] != date_last.loc[gap.index]).sum())
say(f"'keep last' in FILE order would keep the earlier visit for {wrong} of the {len(gap)} patients (the file is shuffled)")

panel = (panel.sort_values("visit_date", kind="stable")
         .drop_duplicates("patient_id", keep="last")
         .sort_values("patient_id").reset_index(drop=True))
assert len(panel) == 9000 and panel.patient_id.is_unique
as_filed = panel.copy()          # the 9,000 kept rows with their values as filed (for the blank checks below)
decide("`screening_panel`", "60 patients with two different visits (repeated key, rows disagree in date, glucose, sbp)",
       f"`duplicate_report()`: 300 surplus rows, 60 of them conflicting; the visits are {gap.min()}-{gap.max()} days apart",
       f"Keep the latest `visit_date` (a re-test replaces the first reading). File order is shuffled: 'keep last' by position would pick the wrong visit for {wrong} of 60",
       f"60 rows dropped ({n_before - n_exact:,} -> 9,000)")

# %% [markdown]
# Sorting by `patient_id` at the end is a choice too: the row order of the file carries no information (it's shuffled), so nothing downstream may depend on it.
#
# ### Labels

# %%
n0 = {c: panel[c].nunique() for c in ["sex", "smoking", "diet_quality", "district_code", "district_name"]}
panel["sex"] = panel.sex.str.strip().str.upper().str[0]
SMOKE = {"never": "never", "non-smoker": "never", "current": "current", "smoker": "current",
         "former": "former", "ex-smoker": "former"}
panel["smoking"] = panel.smoking.str.strip().str.lower().map(SMOKE)
panel["diet_quality"] = panel.diet_quality.str.strip()
assert panel[["sex", "smoking", "diet_quality"]].notna().all().all()
say(f"\nsex {panel.sex.value_counts().to_dict()}; smoking {panel.smoking.value_counts().to_dict()}; "
    f"diet {panel.diet_quality.value_counts().to_dict()}")
assert panel.sex.value_counts().to_dict() == {"F": 4604, "M": 4396}
assert panel.smoking.value_counts().to_dict() == {"never": 5221, "current": 2062, "former": 1717}
decide("`screening_panel`", "`sex` typed 8 ways ('Female', 'f', ' F', 'M ')", "`value_counts()`",
       "Strip, upper-case, first letter -> F / M", f"{n0['sex']} spellings -> 2")
decide("`screening_panel`", "`smoking` typed 12 ways, including synonyms ('non-smoker', 'ex-smoker', 'smoker')",
       "`value_counts()`", "Strip, lower-case, map synonyms to never / current / former",
       f"{n0['smoking']} spellings -> 3")
decide("`screening_panel`", "`diet_quality` with trailing spaces ('fair ')", "`value_counts()` with `repr`",
       "Strip", f"{n0['diet_quality']} spellings -> 3")

panel["district_code"] = panel.district_code.str.upper().str.replace(r"\s+", "", regex=True)
name_check = (pd.DataFrame({"code": panel.district_code, "raw_name": panel.district_name})
              .assign(norm=lambda d: d.raw_name.str.lower().str.replace(r"[\s\-]+", " ", regex=True).str.strip())
              .merge(reg[["code", "district"]], on="code", how="left"))
assert (name_check.norm == name_check.district.str.lower()).all()   # every spelling agrees with its code
panel["district_name"] = name_check.district.values
say(f"district_code {n0['district_code']} -> {panel.district_code.nunique()} codes; "
    f"district_name {n0['district_name']} -> {panel.district_name.nunique()} names "
    f"(every one of the 62 spellings agrees with its code once case, spaces and hyphens are normalised)")
decide("`screening_panel`", "`district_code` typed wrong: 'd13', 'D 20'", "Regex `D\\d{2}`; 26 codes for 24 districts",
       "Upper-case, strip spaces (same fix as the register)", f"{int((raw.district_code != raw.district_code.str.upper().str.replace(' ', '')).sum())} raw rows repaired")
decide("`screening_panel`", "`district_name` spelled 62 ways for 24 districts (case, trailing spaces, double spaces, hyphens)",
       "`nunique()`; then checked that each normalised spelling matches the register name for its code (all 9,000 do)",
       "Take the name from the register by code, so name and code can't disagree", "62 spellings -> 24")

# %% [markdown]
# ### Operator codes and impossible values
#
# `code_scan()` finds the sentinels; the zeros and the out-of-range values it can't know about I check by hand against what a living patient can have.

# %%
cs = el.code_scan(raw)
say("\ncode_scan() on the raw file:")
show(cs)
counts = {"hba1c -1": int((raw.hba1c_pct == -1).sum()), "vitd 9999": int((raw.vitd_ngml == 9999).sum()),
          "ferritin -9": int((raw.ferritin_ngml == -9).sum()), "age 999": int((raw.age_years == 999).sum()),
          "age 0": int((raw.age_years == 0).sum()), "sbp 0": int((raw.sbp_mmhg == 0).sum()),
          "dbp >= sbp": int((raw.dbp_mmhg >= raw.sbp_mmhg).sum()),
          "bmi outside 12-70": int(((raw.bmi < 12) | (raw.bmi > 70)).sum())}
say(f"raw counts: {counts}")
assert list(counts.values()) == [265, 100, 74, 42, 15, 12, 62, 44]
hb_unusable = int(raw.hba1c_pct.isna().sum() + counts["hba1c -1"])
say(f"hba1c_pct unusable (blank or -1): {hb_unusable:,} = {hb_unusable / len(raw):.1%} of rows")
assert hb_unusable == 2646

before_means = {"hba1c_pct": raw.hba1c_pct.mean(), "vitd_ngml": raw.vitd_ngml.mean(), "age_years": raw.age_years.mean()}
CODES = [("hba1c_pct", -1, "HbA1c 'not available'"), ("vitd_ngml", 9999, "vitamin D 'above range / not run'"),
         ("ferritin_ngml", -9, "ferritin 'not run'"), ("age_years", 999, "age 'unknown'"),
         ("age_years", 0, "age not entered"), ("sbp_mmhg", 0, "systolic not taken")]
for col, code, meaning in CODES:
    m = panel[col] == code
    panel.loc[m, col] = np.nan
    decide("`screening_panel`", f"`{col} = {code}` ({meaning})",
           "`code_scan()`" if code not in (0,) else "Range check: 0 is impossible in a living patient",
           "A code, not a measurement: set to missing. Never averaged, never filled with 0",
           f"{int(m.sum())} rows set missing ({int((raw[col] == code).sum())} raw)")
after_means = {"hba1c_pct": panel.hba1c_pct.mean(), "vitd_ngml": panel.vitd_ngml.mean(), "age_years": panel.age_years.mean()}
say("what leaving the codes in does to a mean (raw 9,300 with codes  ->  clean 9,000 without):")
for c in before_means:
    say(f"   {c:<10} {before_means[c]:8.3f}  ->  {after_means[c]:7.3f}")
assert round(before_means["hba1c_pct"], 3) == 6.358 and round(after_means["hba1c_pct"], 3) == 6.650
assert round(before_means["vitd_ngml"], 2) == 128.23 and round(after_means["vitd_ngml"], 2) == 20.94
assert round(before_means["age_years"], 2) == 48.48 and round(after_means["age_years"], 2) == 44.24

# %% [markdown]
# **Diastolic above systolic.** 62 rows in the raw file. 12 of them are the `sbp = 0` code. The other 50 aren't random: in those rows the "diastolic" averages like a normal systolic and the "systolic" like a normal diastolic, so the two columns were entered the wrong way round.

# %%
sw = panel.dbp_mmhg >= panel.sbp_mmhg          # sbp = 0 is already missing, so these are the 48 left after dedup
say(f"\nrows with dbp >= sbp after the codes: {int(sw.sum())} "
    f"(raw: 62, of which 12 are sbp = 0 and {62 - 12 - int(sw.sum())} were duplicate copies)")
say(f"   in those rows: sbp mean {panel.sbp_mmhg[sw].mean():.1f}, dbp mean {panel.dbp_mmhg[sw].mean():.1f}")
say(f"   everyone else: sbp mean {panel.sbp_mmhg[~sw].mean():.1f}, dbp mean {panel.dbp_mmhg[~sw].mean():.1f}")
panel.loc[sw, ["sbp_mmhg", "dbp_mmhg"]] = panel.loc[sw, ["dbp_mmhg", "sbp_mmhg"]].to_numpy()
assert ((panel.dbp_mmhg < panel.sbp_mmhg) | panel.sbp_mmhg.isna()).all()
decide("`screening_panel`", "Diastolic >= systolic (impossible): 62 raw rows, 12 of them `sbp = 0`",
       "Logic check between columns. In the other 50 the 'dbp' averages like a systolic and the 'sbp' like a diastolic",
       "Columns entered the wrong way round: swap them back", f"{int(sw.sum())} rows swapped (after dedup)")

# %% [markdown]
# **BMI outside 12-70.** 44 raw rows, and they are two different things. 22 are the same few values repeated across unrelated patients (3.2, 4.1, 96.0, 118.5) with ordinary lipids: placeholder entries. The other 21 run 8-12 and come with very lean lipid profiles (HDL ~73, triglycerides ~52), so they may well be real, extremely underweight people. Either way a BMI under 12 is below what an adult can have outside hospital, so I set all 43 to missing (one was a duplicate) and say so.

# %%
bmi_bad = (panel.bmi < 12) | (panel.bmi > 70)
grp = pd.cut(panel.bmi[bmi_bad], [0, 5, 12, 200], labels=["3.2 / 4.1", "8 - 12", "96 / 118.5"])
show(panel[bmi_bad].groupby(grp, observed=True)[["bmi", "hdl_mgdl", "trig_mgdl"]].agg(["size", "mean"]).round(1))
panel.loc[bmi_bad, "bmi"] = np.nan
decide("`screening_panel`", "`bmi` outside 12-70 (3.2, 4.1, 96, 118.5 repeated; and 21 values of 8-12)",
       "Range check against the brief's plausibility window; then lipids by group (the 8-12 rows have lean lipid profiles, the repeated values don't)",
       "Set missing. The repeated values are placeholders; the 8-12 values may be real but are below any adult survivable BMI. Flagged for the clinics",
       f"{int(bmi_bad.sum())} rows set missing (44 raw)")

# %% [markdown]
# **Negative concentrations.** Not in the brief's list, but the data dictionary says a negative concentration is a code. `vitamin D` has 16 raw values below zero (down to -12.2) and `hdl_mgdl` one (-2.3). These aren't sentinels, so `code_scan()` can't see them; they're impossible, so they go to missing. The vitamin-D mean moves from 20.94 to 20.98.

# %%
neg = {c: panel[c] < 0 for c in ["vitd_ngml", "hdl_mgdl", "ferritin_ngml", "crp_mgl", "trig_mgdl", "chol_total_mgdl"]}
say(f"\nnegative values left after the codes: { {c: int(m.sum()) for c, m in neg.items()} }")
v_before = panel.vitd_ngml.mean()
for c in ["vitd_ngml", "hdl_mgdl"]:
    panel.loc[neg[c], c] = np.nan
panel.loc[neg["hdl_mgdl"], "ldl_calc_mgdl"] = np.nan     # LDL is computed from that HDL, so it goes with it
say(f"vitd_ngml mean {v_before:.2f} -> {panel.vitd_ngml.mean():.2f} once the {int(neg['vitd_ngml'].sum())} negatives are out")
decide("`screening_panel`", "Negative concentrations: `vitd_ngml` < 0 (down to -12.2), `hdl_mgdl` = -2.3",
       "`has_negative` in `audit_frame()`; not a sentinel, so `code_scan()` misses it",
       "Impossible, so set missing (and the LDL computed from that HDL with it)",
       f"{int(neg['vitd_ngml'].sum())} + {int(neg['hdl_mgdl'].sum())} rows set missing")

# %% [markdown]
# ### The derived `age_band`
#
# The dictionary says the clinic software computes `age_band` from `age_years`. In 159 rows with a usable age it disagrees, always by one band. The measurement is `age_years`; the band is arithmetic on it, so the band is recomputed. Where the age itself is a code (57 rows) the filed band is the only age information, so it is kept.

# %%
rawd = raw.assign(_a=raw.age_years.where(~raw.age_years.isin([0, 999])))
rb = pd.cut(rawd._a, [17, 29, 44, 59, 200], labels=["18-29", "30-44", "45-59", "60+"]).astype(str)
ok = rawd._a.notna()
n_mis_raw = int((rb[ok] != raw.age_band[ok]).sum())
say(f"\nraw: age_band disagrees with age_years in {n_mis_raw} of {int(ok.sum()):,} rows with a usable age")
assert (n_mis_raw, int(ok.sum())) == (159, 9243)
panel["age_band_filed"] = panel.age_band
newb = pd.cut(panel.age_years, [17, 29, 44, 59, 200], labels=["18-29", "30-44", "45-59", "60+"]).astype(str)
fix = panel.age_years.notna() & (newb != panel.age_band)
panel.loc[fix, "age_band"] = newb[fix]
say(f"after dedup: {int(fix.sum())} bands recomputed; {int(panel.age_years.isna().sum())} rows keep the filed band (age is a code)")
decide("`screening_panel`", "`age_band` (derived) disagrees with `age_years`, always by one band",
       "Recompute the band from the age and compare: 159 of 9,243 raw rows with a usable age",
       "Trust the measurement: recompute the band. Keep the filed band only where the age is a code (57 rows). Filed band kept as `age_band_filed`",
       f"{int(fix.sum())} rows recomputed")

# %% [markdown]
# ### `insurance`: a code is not a blank
#
# All 338 cells pandas shows as `NaN` are the literal text `N/A` on the form, and the rate is flat across age, area, income and diagnosis. That's an answer ("not applicable") rather than a value nobody wrote down, so it stays a category of its own and is never imputed.

# %%
panel["insurance"] = panel.insurance.fillna("N/A")      # every NaN here is the literal text N/A (checked above)
panel["insurance"] = panel.insurance.replace({"N/A": "n/a (form)"})
na = panel.insurance == "n/a (form)"
say(f"\ninsurance: {panel.insurance.value_counts().to_dict()}")
say(f"   'n/a' share by area: {panel.groupby('urban_rural').insurance.apply(lambda s: round((s == 'n/a (form)').mean() * 100, 1)).to_dict()}; "
    f"diagnosis rate with / without: {panel.diagnosis[na].mean():.3f} / {panel.diagnosis[~na].mean():.3f}")
decide("`screening_panel`", "`insurance` written as the text 'N/A', which pandas reads as NaN",
       "`read_csv(keep_default_na=False)`: 338 literal 'N/A', 0 empty cells",
       "An answer on the form, not a blank: kept as its own category 'n/a (form)', never imputed",
       f"{int(na.sum())} rows (338 raw)")

# %% [markdown]
# ### The joins

# %%
say("")
pan_codes_raw = raw.district_code.isin(reg_raw.code)
say(f"district_code -> register, both as filed: {int(pan_codes_raw.sum()):,} of {len(raw):,}")
say(f"district_code -> register, after repairing both sides: {int(raw.district_code.str.upper().str.replace(' ', '').isin(reg.code).sum()):,} of {len(raw):,}; "
    f"clean panel: {int(panel.district_code.isin(reg.code).sum()):,} of {len(panel):,}")
assert pan_codes_raw.sum() == 8600 and panel.district_code.isin(reg.code).all()

unk = ~raw.batch_id.isin(lab.batch_id)
say(f"batch_id not in lab_batches.csv (raw): {int(unk.sum())} rows, {raw.batch_id[unk].nunique()} ids {sorted(raw.batch_id[unk].unique())}")
assert (int(unk.sum()), raw.batch_id[unk].nunique()) == (135, 7)
panel["batch_known"] = panel.batch_id.isin(lab.batch_id)
k = panel.batch_known
say(f"   clean panel: {int((~k).sum())} rows; their lab values look like everyone else's "
    f"(glucose {panel.glucose_mgdl[~k].mean():.1f} vs {panel.glucose_mgdl[k].mean():.1f}), so the rows stay")
decide("`screening_panel`", "`batch_id` B900-B906 not in the lab register (a join miss)",
       "Anti-join to `lab_batches.csv`: 135 raw rows, 7 unknown ids",
       "Keep the patients (their results look normal); flag `batch_known = False`; any batch-level analysis says n",
       f"{int((~k).sum())} rows flagged (135 raw)")

last_visit = panel.visit_date.max()
late = lab.calibration_date > last_visit
b = lab.loc[late, "batch_id"].tolist()
say(f"calibration dates after the last visit ({last_visit.date()}): {lab.loc[late, ['batch_id', 'calibration_date']].astype(str).to_dict('records')}; "
    f"{b[0]}'s own samples were run {panel.loc[panel.batch_id == b[0], 'visit_date'].min().date()} - {panel.loc[panel.batch_id == b[0], 'visit_date'].max().date()}")
assert late.sum() == 1
lab.loc[late, "calibration_date"] = pd.NaT
decide("`lab_batches`", f"{b[0]} calibrated on 2027-03-18, after the last visit",
       f"Every date checked against the drive; the last visit is {last_visit.date()}",
       "A calibration that hasn't happened yet calibrated nothing: date set missing, the batch kept", "1 row")

# %% [markdown]
# ### Blanks and their mechanism
#
# `missingness_report()` compares every other column between the rows where a value is blank and the rows where it isn't, and keeps the biggest standardised difference `d`. With only 60-400 blanks and 25 columns to pick the biggest from, a `d` of 0.2 can happen by chance, so I also ran a permutation check: shuffle the blank pattern 200 times and see how big the biggest `d` gets with no mechanism at all.

# %%
CAND = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg", "pulse_bpm", "glucose_mgdl", "hba1c_pct",
        "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "creatinine_mgdl", "hb_gdl", "wbc_k", "platelets_k", "alt_u",
        "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml", "ferritin_ngml", "albumin_gdl", "sodium_mmol",
        "potassium_mmol", "income_household_pkr"]
V = panel[CAND].to_numpy(float)


def max_d(mask, skip):
    best, col = 0.0, ""
    for j, c in enumerate(CAND):
        if c == skip:
            continue
        a, b_ = V[mask, j], V[~mask, j]
        a, b_ = a[~np.isnan(a)], b_[~np.isnan(b_)]
        if len(a) < 20 or len(b_) < 20:
            continue
        d = (a.mean() - b_.mean()) / np.sqrt((a.var(ddof=1) + b_.var(ddof=1)) / 2)
        if abs(d) > abs(best):
            best, col = d, c
    return best, col


rng = np.random.default_rng(8)          # seed for the permutation check
raw_last = as_filed.set_index("patient_id").loc[panel.patient_id]
rows = []
for c, mask, what in [("hba1c_pct", raw_last.hba1c_pct.isna(), "blank"), ("hba1c_pct", raw_last.hba1c_pct.eq(-1), "code -1"),
                      ("activity_score", panel.activity_score.isna(), "blank"), ("bmi", raw_last.bmi.isna(), "blank"),
                      ("albumin_gdl", panel.albumin_gdl.isna(), "blank")]:
    m = np.asarray(mask)
    d, on = max_d(m, c)
    null = np.array([abs(max_d(rng.permutation(m), c)[0]) for _ in range(200)])
    p = float((null >= abs(d)).mean())
    rows.append({"column": c, "kind": what, "rows": int(m.sum()), "biggest d": round(d, 3), "on": on,
                 "95% of chance d": round(float(np.quantile(null, .95)), 3), "p": round(p, 3),
                 "verdict": "depends on another column (not MCAR)" if p < 0.01 else "no evidence against MCAR"})
mech = pd.DataFrame(rows)
say("\nmissingness, with a permutation check (200 shuffles, seed 8):")
show(mech)
assert mech.loc[0, "on"] == "glucose_mgdl" and mech.loc[0, "p"] == 0
decide("`screening_panel`", "`hba1c_pct` blank in 2,381 raw rows, and the blanks depend on glucose",
       f"`missingness_report()` + permutation check: d = {mech.loc[0, 'biggest d']:+.2f} on glucose (chance tops out at {mech.loc[0, '95% of chance d']:.2f})",
       "Not missing at random, so NOT filled here. Task B prices the fills; the clean file keeps the blanks",
       f"{int(panel.hba1c_pct.isna().sum()):,} of 9,000 rows blank or coded")
decide("`screening_panel`", "Blanks in `activity_score`, `bmi`, `albumin_gdl`",
       "Same check: the biggest d is inside what shuffling produces (p 0.15-0.26)",
       "No evidence they depend on anything: left blank. Each analysis says its n (activity: 8,570)",
       f"{int(panel.activity_score.isna().sum())} / {int(raw_last.bmi.isna().sum())} / {int(panel.albumin_gdl.isna().sum())} rows")

# %% [markdown]
# ### Columns: constant, near-constant, derived, instrument, after
#
# Dropping a column is a bigger claim than dropping a row, so each one needs a reason. `constant_columns()` is scale-free, and `twin_columns()` finds pairs *and* exact linear combinations.

# %%
NUM31 = ["age_years", "activity_score", "bmi", "sbp_mmhg", "dbp_mmhg", "pulse_bpm", "glucose_mgdl", "glucose_mmol",
         "hba1c_pct", "chol_total_mgdl", "hdl_mgdl", "trig_mgdl", "ldl_calc_mgdl", "creatinine_mgdl", "egfr", "hb_gdl",
         "wbc_k", "platelets_k", "alt_u", "ast_u", "tsh_miu", "crp_mgl", "vitd_ngml", "ferritin_ngml", "albumin_gdl",
         "sodium_mmol", "potassium_mmol", "plate_well_noise", "machine_drift_units", "assay_counts_raw",
         "income_household_pkr"]
say(f"\npanel_version distinct values: {panel.panel_version.unique().tolist()}")
cc = el.constant_columns(panel, NUM31 + ["consent_flag"])
show(cc.head(4))
assert panel.panel_version.nunique() == 1 and int((raw.consent_flag == 0).sum()) == 6

tw = el.twin_columns(panel, NUM31)
say(f"\ntwin_columns(): pairs |r| > 0.95: {tw['pairs']}")
say(f"   exactly dependent (a linear combination of others): {[c for c, _ in tw['dependent']]}")
cm = panel[NUM31].corr().abs().where(np.triu(np.ones((31, 31), bool), 1))
say(f"   pairs |r| > 0.80: {int((cm > 0.8).sum().sum())}")
for c, _ in tw["dependent"]:
    others = cm.T[c].combine_first(cm[c]).drop(c)
    say(f"     {c:<16} highest pairwise |r| with anything: {others.max():.4f}")
mmol_gap = float((panel.glucose_mgdl / 18.0182 - panel.glucose_mmol).abs().max())
ldl_gap = float((panel.ldl_calc_mgdl - (panel.chol_total_mgdl - panel.hdl_mgdl - panel.trig_mgdl / 5)).abs().max())
say(f"   glucose_mgdl / 18.0182 - glucose_mmol: largest |gap| {mmol_gap:.4f};  "
    f"r = {panel.glucose_mgdl.corr(panel.glucose_mmol):.6f}")
say(f"   ldl_calc - (chol - hdl - trig/5): largest |gap| {ldl_gap:.2f} (rounding)")
say(f"   egfr vs creatinine r = {panel.creatinine_mgdl.corr(panel.egfr):.4f}: a power law in creatinine, age and sex, "
    f"so the linear check can't find it - the dictionary can")
assert tw["n_pairs"] == 2 and tw["n_dependent"] == 6 and int((cm > 0.8).sum().sum()) == 5
assert round(ldl_gap, 2) <= 0.14

say("\ninstrument housekeeping vs the label (r with diagnosis): " +
    ", ".join(f"{c} {panel[c].corr(panel.diagnosis):+.3f}" for c in ["plate_well_noise", "machine_drift_units", "assay_counts_raw"]))
v = panel[NUM31].var()
say(f"income_household_pkr: sd {panel.income_household_pkr.std():,.0f} PKR, {v.income_household_pkr / v.sum():.4%} of the raw total variance; "
    f"largest / smallest raw variance = {v.max() / v.min():.2g}")
say(f"after-the-outcome check: r(diagnosis, meds_dispensed) = {panel.diagnosis.corr(panel.meds_dispensed):+.4f} "
    f"({int((panel.diagnosis != panel.meds_dispensed).sum())} rows disagree); r(diagnosis, questionnaire_arm) = "
    f"{panel.diagnosis.corr(panel.questionnaire_arm):+.4f}")
assert round(panel.diagnosis.corr(panel.meds_dispensed), 4) == 0.9204

decide("`screening_panel`", "`panel_version` is 'v3.2' in every row", "`audit_frame()`: 1 distinct value",
       "Carries no information: column dropped from the clean file", "1 column dropped")
prev_consented = panel.diagnosis[panel.consent_flag == 1].mean()
say(f"prevalence without the {int((panel.consent_flag == 0).sum())} non-consenting rows: {prev_consented:.4f} (with them {panel.diagnosis.mean():.4f})")
decide("`screening_panel`", "`consent_flag` is 0 in 6 rows (near-constant, and an ethics flag)",
       "`constant_columns()`: top value covers 99.93%",
       f"Not a feature (dropped from every analysis). The 6 patients stay in the Ministry's programme counts; anything published as research must remove them first (prevalence {panel.diagnosis.mean():.4f} -> {prev_consented:.4f})",
       "6 rows flagged; column out of analyses")
decide("`screening_panel`", "Derived columns: `glucose_mmol` (= mg/dL / 18.0182), `ldl_calc_mgdl` (Friedewald), `egfr` (power law), `age_band`",
       "Data dictionary `kind`; `twin_columns()`: 2 pairs above 0.95 and 6 columns in 2 exactly dependent sets, only 1 of them above 0.97 pairwise",
       "Kept in the file, never used as independent evidence: out of the heatmap, the PCA and the models", "3 numeric columns out of analyses")
decide("`screening_panel`", "Instrument housekeeping: `plate_well_noise`, `machine_drift_units`, `assay_counts_raw`",
       "Dictionary: 'measurements of the analyser'; r with diagnosis within +/-0.01",
       "Kept in the file, out of every patient analysis", "3 columns out of analyses")
decide("`screening_panel`", "`income_household_pkr`: self-reported rupees, 99.997% of the raw variance",
       "Raw variances: ratio largest/smallest ~1.1e13",
       "Not a lab measurement: out of the lab-panel PCA (D3) and the 24 core columns; any PCA that includes it is standardised", "1 column")
decide("`screening_panel`", "`meds_dispensed` is recorded after the diagnosis", "Dictionary `kind = after`; r with diagnosis +0.92",
       "Never a predictor of `diagnosis` (Task E measures what it would do)", "1 column out of models")

# %% [markdown]
# ### Two files, one total
#
# The panel is the Ministry's *sample* of the drive and the register holds the *programme totals*, so they can't be compared as counts. As rates they can, and they agree.

# %%
pan_by = panel.groupby("district_code").agg(sample=("diagnosis", "size"), sample_rate=("diagnosis", "mean"))
cmp_ = reg.set_index("code")[["screened", "positive_rate_pct"]].join(pan_by)
say(f"\npanel prevalence {panel.diagnosis.mean():.4f} vs register pooled rate {reg.diagnosed.sum() / reg.screened.sum():.4f}")
say(f"panel rows per district vs register screened: r = {cmp_['sample'].corr(cmp_.screened):+.3f} "
    f"(the sample is proportional to the drive); district rates panel vs register: r = {cmp_.sample_rate.corr(cmp_.positive_rate_pct):+.3f}")
say(f"diagnosis prevalence: as filed (duplicates in) {raw.diagnosis.mean():.4f}, clean {panel.diagnosis.mean():.4f} "
    f"({int(panel.diagnosis.sum()):,} of {len(panel):,})")
assert round(panel.diagnosis.mean(), 4) == 0.2590 and round(raw.diagnosis.mean(), 4) == 0.2584

# %% [markdown]
# ## 4 · Write the clean files and the decisions table

# %%
kinds = {"patient_id": "admin", "district_code": "admin", "district_name": "admin", "visit_date": "admin",
         "batch_id": "admin", "cohort": "admin", "consent_flag": "admin", "batch_known": "admin (added)",
         "age_band": "derived", "age_band_filed": "derived (as filed)", "glucose_mmol": "derived",
         "ldl_calc_mgdl": "derived", "egfr": "derived", "meds_dispensed": "after", "questionnaire_arm": "admin",
         "plate_well_noise": "instrument", "machine_drift_units": "instrument", "assay_counts_raw": "instrument"}
CORE24 = [c for c in NUM31 if c not in ("glucose_mmol", "ldl_calc_mgdl", "egfr", "plate_well_noise",
                                         "machine_drift_units", "assay_counts_raw", "income_household_pkr")]
panel = panel.drop(columns=["panel_version"])
col_table = pd.DataFrame({"column": panel.columns,
                          "kind": [kinds.get(c, "measured") for c in panel.columns],
                          "numeric_31": [c in NUM31 for c in panel.columns],
                          "core_24": [c in CORE24 for c in panel.columns]})
assert col_table.numeric_31.sum() == 31 and col_table.core_24.sum() == 24

panel.to_csv(CLEAN / "screening_clean.csv", index=False, date_format="%Y-%m-%d")
lab.to_csv(CLEAN / "lab_batches_clean.csv", index=False, date_format="%Y-%m-%d")
reg.to_csv(CLEAN / "district_health_clean.csv", index=False)
col_table.to_csv(CLEAN / "column_kinds.csv", index=False)
head("WRITTEN")
for f in sorted(CLEAN.glob("*.csv")):
    d = pd.read_csv(f)
    say(f"clean/{f.name:<28} {len(d):>6,} rows x {d.shape[1]} columns")
say(f"core 24 columns (Tasks C-E): {CORE24}")

# %%
dec = pd.DataFrame(DECISIONS)
order = {"`district_health`": 0, "`lab_batches`": 1, "`screening_panel`": 2}
dec = dec.sort_values("File", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
dec.insert(0, "#", range(1, len(dec) + 1))
md = ["# Task A - decisions table", "",
      "Written by `partA_process.py`; the row counts come from the code. One row per decision. "
      "Counts are on the de-duplicated 9,000 rows unless the row says 'raw'.", "",
      "| " + " | ".join(dec.columns) + " |", "|" + "---|" * len(dec.columns)]
for _, r in dec.iterrows():
    md.append("| " + " | ".join(str(x).replace("|", "/") for x in r.values) + " |")
md += ["",
       f"**In one line:** 9,300 rows -> 9,000 (240 re-submissions and 60 earlier visits dropped, each with its rule); "
       f"25 register rows -> 24; 39 lab rows -> 38. Codes and impossible values became missing, never zero. "
       f"Nothing was imputed here: that's Task B's decision and it is priced there.",
       "",
       "**On the duplicates:** leaving them in moves the headline prevalence by only 0.06 points (0.2584 vs 0.2590). "
       "That is the one place they happen not to matter. In Task E they let a patient sit in both the training and the "
       "test fold, and a random forest then 'predicts' the random questionnaire arm above chance."]
(OUT / "partA_decisions.md").write_text("\n".join(md) + "\n", encoding="utf-8")
say(f"\n{len(dec)} decisions written to partA_decisions.md")

# %%
for f in RAW_FILES:
    assert hashlib.sha256((DATA / f).read_bytes()).hexdigest() == RAW_HASH[f], f"{f} was modified!"
say("raw files re-hashed: unchanged")
(OUT / "partA_audit.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
print("wrote partA_audit.txt")

# %%
dec[["#", "File", "What", "Rows / columns affected"]]
