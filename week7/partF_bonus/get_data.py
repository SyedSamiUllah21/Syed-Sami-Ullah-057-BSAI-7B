"""
Week 7 Task F1 - download the real data the bonus uses.

Source: Ansett Airlines weekly passenger numbers, 10 Australian routes x 3 cabin
classes, June 1987 - November 1992, as published in the R package `tsibbledata`
(dataset `ansett`, file data/ansett.rda) by the tidyverts team,
https://github.com/tidyverts/tsibbledata . Downloaded 7 Nov 2026; the SHA-256 of
the file I downloaded is printed and written next to the extract.

The .rda is read with pyreadr and saved as a CSV exactly as published (the week
is kept as R's day number AND as an ISO date). Nothing is cleaned here: the
audit and the cleaning happen in partF_real_data.py.

    pip install pyreadr
    python get_data.py
"""
import datetime
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd
import pyreadr

URL = "https://raw.githubusercontent.com/tidyverts/tsibbledata/master/data/ansett.rda"
HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "ansett_raw.csv"

raw = urllib.request.urlopen(URL, timeout=120).read()
sha = hashlib.sha256(raw).hexdigest()
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / "ansett.rda"
    p.write_bytes(raw)
    df = list(pyreadr.read_r(str(p)).values())[0]
df = df.rename(columns={"Week": "week_r_day"})
df.insert(1, "week_start", (pd.Timestamp("1970-01-01") + pd.to_timedelta(df.week_r_day, unit="D")).dt.strftime("%Y-%m-%d"))
OUT.parent.mkdir(exist_ok=True)
df.to_csv(OUT, index=False)
(OUT.parent / "SOURCE.txt").write_text(
    f"{URL}\ndownloaded {datetime.date.today().isoformat()}\nsha256 of ansett.rda: {sha}\n"
    f"{len(df)} rows x {df.shape[1]} columns (week_r_day = days since 1970-01-01, as stored by R; week_start = the same as a date)\n",
    encoding="utf-8")
print(f"{len(df)} rows, sha256 {sha[:16]}...  ->  {OUT.name}")
