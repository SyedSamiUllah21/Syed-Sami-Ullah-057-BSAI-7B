# Task C - the interaction contract

**The view:** `partC_interactive.html` (built by `partC_interactive.py`), Chart 1 at weekly resolution in Plotly. One self-contained HTML file, opens in any browser. `partC_default.png` is what it shows before anyone touches it.

## The default state

All the data, all four modes and the network switched on: **every mode's line drifts down while the dashed network line rises, and the note above the chart says the rise is the mix of departures, not better running.** Most readers never touch the controls, so this sentence has to be true on its own, and it is.

## The controls

| Control | What it changes | What it does *not* change | Way back |
|---|---|---|---|
| Legend click | Hides or shows one line | The other lines, the y-axis (fixed 60-100%), the grey bands, the note | Click the entry again |
| Legend double-click | Shows only that line | Same as above | Double-click again shows all |
| Drag on the plot / range slider | The date window (x only; y is locked so a zoom can't stretch a 1-point change into a cliff) | The rates (a week's rate never depends on the window) | **All data (reset)** button, or double-click the plot |
| Buttons: *2025 Q2 vs 2026 Q2*, *Last 6 complete months* | Jump to a window I checked | Anything else | **All data (reset)** |
| Hover | Shows the week's rate and how many of its 7 days were filed (the network hover shows each mode's share of departures) | Nothing | Move away |

Every control has a way back to the default, and the reset is a visible button, not only a gesture.

## What the control must not invite, and what I did

**The wrong conclusion: "punctuality is improving".** The legend makes it one click away: double-click *Network* and the reader is left with one rising line, the Authority's headline, with the four falling mode lines gone. That's the reversal this whole week is about (network +1.73 pts, within-mode −1.10, mix +2.82). What I did:

1. The note that says so sits **outside the plot as a layout annotation**, so no legend click and no zoom can remove it. It's true for every window: I checked the buttons' windows and the brief's alternatives (first/last 3 months +2.02, first/last 6 months +1.52, every mode down each time).
2. Hovering the network line lists each mode's share of departures that week, so even a network-only view shows Metro's share rising.

**Two windows I didn't want trusted.** The zoom can land on the 14-day Metro gap (9-22 Feb 2026) or end inside the partial September (Bus and Ferry stopped filing on 22 Sep). Both have grey bands with labels that can't be switched off. A mode-week needs 5 of 7 days filed or it isn't drawn (the line breaks; nothing is filled). The network is drawn only in weeks where all four modes have 5+ days, because a week without Metro looks worse for no real reason. Weeks in September are hollow. No button lands on a window ending in September.

**Not an issue here, said anyway:** this view has no district filter, so the 3.096× double count from `districts_served` can't happen. I left that filter out on purpose; a by-district route filter would credit a route to up to four districts, and its views would add up to three times the network.
