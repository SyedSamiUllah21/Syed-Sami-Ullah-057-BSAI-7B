# Task E - the note

**The message:** the network's on-time rate rose 1.73 points only because the Authority ran fewer buses and more metro; every one of the four modes got worse.

**The reader:** the board, read through the Secretary's top-left tile. The tile carries the number *and* says it isn't real, so the 30-second reader leaves with the right sentence.

## Parameters, each with a reason

| Parameter | My choice | Why |
|---|---|---|
| Window | 2025 Q2 vs 2026 Q2, fixed before I drew anything | Two complete quarters, same season a year apart, and the brief's anchor. September 2026 is partial (Bus and Ferry stopped filing on the 22nd), so every window ends 31 Aug 2026 |
| Aggregation | Sum of on-time ÷ sum of operated, over filed days | Punctuality is a ratio of two counts. A mean of daily percentages gives 84.99% for April 2025 instead of 78.89%, because it weights a 300-departure ferry day like a 7,000-departure bus day |
| Unit | Boardings for ridership, journeys for fares, never on one axis | 1,000 journeys ≈ 1,300 boardings (1.30 over the file). The fare panel only shows % change per mode, so the two never meet |
| Denominator | Map: per 1,000 residents. Punctuality: departures operated. Fare shares: the 3 fare products | Each one is named in words on the figure |
| Breaks | Jenks natural breaks, 5 classes: 4,683 / 8,090 / 11,921 / 16,179 / 20,437 / 30,655 | 24 districts with a long upper tail; GVF 0.966. Printed in the legend |
| Projection | Equal-area (`geolib`) | Colour fills an area, so area must not be distorted |
| Exclusions | 7 impossible days out of the rate; 63 unfiled mode-days not filled; D00 out (inside D17); the 72 "All tickets" totals out | All counted in `partA_decisions.md` |

## The counterfactual

The board is choosing where the next corridor goes. Boardings as a raw count correlate with population at **r = +0.945**; per 1,000 residents the correlation drops to **+0.249**. So a count map is mostly a population map: the 5 most populous districts hold 59.9% of the people on 12.6% of the land, and they would fill the dark end of the scale whatever the transit use.

- **Count version, top 3:** D17 Qilabad, D09 Ilyaspur, D13 Mehrabad.
- **Rate version, top 3:** D12 Lashkar, D21 Ushkan, D09 Ilyaspur.

The count map sends the corridor to **Qilabad and Mehrabad**, which are only 7th and 8th per resident (Qilabad 16,179 is barely above the 15,099 national figure). It takes it away from **Lashkar and Ushkan**, which make the most use of transit per resident (30,655 and 28,101) but rank only 6th and 7th by count because they are small (1.4 and 1.1 million people).

**Ilyaspur (D09) is on both lists**, and the reason is the finding: it is big (2nd by population) *and* its residents ride a lot (3rd per resident). It's the one district where size and use point the same way, so it's the safest name on the shortlist.

One caution I'd give the board: the rate tracks **stops per resident** almost perfectly (r = +0.98). Boardings are attributed to where they happen, so a high rate partly measures service that already exists. The rate map says where transit is used intensively, not where unmet demand is. Before siting a corridor I'd want a rate with a demand denominator (trips by residents, from a survey) beside it.

## Ethics clause

Nothing was suppressed or merged. With hundreds of millions of boardings the counts are so large that the Poisson funnel around the pooled 15,099 is under ±23 per 1,000 even for the smallest district (`geolib.funnel_limits()`): 8 districts are above it, 16 below, none inside, so no district's rate is too uncertain to publish. The one row removed from the map, D00 Qilabad Capital Territory, is not a suppression: it is a sub-area of D17 with no boundary of its own, and keeping it would count 2.89 million people twice.
