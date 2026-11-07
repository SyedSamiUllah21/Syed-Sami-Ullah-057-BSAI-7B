# Week 7 - the dashboard - Syed Sami Ullah (BSAI-7B)

Put this folder next to the course's `data/` and toolkits (inside `week7/` or `week7/assignments/`). No absolute paths; libraries in `requirements.txt`.

Run in this order, from any folder:

1. `python partA_process.py` - reads the 4 raw CSVs + GeoJSON, prints the audit, writes `clean/` (6 CSVs), `partA_audit.txt` (with `channel_conflicts()` and `cvd_report()`) and `partA_decisions.md`. Raw files are never written to.
2. `python partB_charts.py` - reads `clean/`, writes `partB_1.png` (trend), `partB_2.png` (composition), `partB_3.png` (map), `partB_4.png` (distribution).
3. `python partC_interactive.py` - writes `partC_interactive.html` (open in a browser) and `partC_default.png`. The contract is `partC_contract.md`.
4. `python partD_screen.py` - writes `partD_screen.png` (300 dpi). The note is `partE_note.md`.

Every self-check number in TASKS.md is an `assert`, so a script stops if a number is off. Bonus (Task F1, real data) is in `../partF_bonus/`.
