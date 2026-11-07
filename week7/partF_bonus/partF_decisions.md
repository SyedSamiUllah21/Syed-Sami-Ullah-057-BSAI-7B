# Task F1 - decisions table (Ansett, real data)

| # | What | How I detected it | Rule applied | Rows affected |
|---|---|---|---|---|
| 1 | `Week` stored as R's day number (days since 1970-01-01), not a date | dtype float; 7130 etc.; every value lands on a Monday | Convert with an explicit origin (`get_data.py` keeps both); never sort or plot the number | 7,407 converted |
| 2 | Business class empty for every route before 1989-07-10 | Reindex to the full weekly calendar; the empty slots stop on the same Monday on all 10 routes; network total continuous across it | Class not offered yet, not missing: left empty, never zero. No class-share comparison across July 1989 | 1,070 slots |
| 3 | Gaps: 1987-09-14 (Economy and First, 5 routes), 1990-01-01 (SYD-PER First) and 2 single Business weeks | Same calendar reindex | Not filled. The network total is only computed for weeks where every route that flies has filed; that week is a break in the line | 13 slots |
| 4 | 297 zero rows, 21 Aug - 25 Dec 1989 (the pilots' dispute) | Value scan; every zero falls in those 19 weeks, and the network total collapses from 61,589 to 0 | True zeros, kept and flagged `dispute = True`. Excluded from yearly averages (1989 is not compared) and shaded on charts | 297 zeros, 627 rows flagged |
| 5 | Economy passengers filed as Business, network-wide, 16 Mar - 22 Jun 1992 | Business x4.0 in one week on 8 of 10 routes at once, Economy down by about the same, all-class total within 10% | Not repaired (the true split is unknown). Flagged `class_reliable = False`; the screen uses all-class totals; the defect panel labels it | 450 rows flagged |
