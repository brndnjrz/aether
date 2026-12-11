# SPY-TREND-02: Intraday Trend Breakout, initial stop only, exit 15:55

**Status: locked December 10, 2026 (v1).** Locked by Brandon as written. The [verify] rules have not yet been checked against the original source; if a check finds a difference, the corrected rules become v2 with their own lock date and v1's results stay on record. Nothing in the rules changes after the first run. Not run yet.

## 1. Thesis, in plain English

Same entries as SPY-TREND-01. The difference: no trailing stop. Each trade keeps its initial stop and otherwise rides to 15:55. In the transcript (Nasdaq futures), this simpler exit did better than the trailing stop: +270R vs +197R, and +222R on the creator's own data, with max drawdown falling from 21R to 16R in the rebuild. Whether that holds on SPY is exactly what this test checks; it is not assumed.

## 2. Rules

**Entry:** identical to SPY-TREND-01 rules 1-5 (same values, same sources, same ambiguities settled).

**Exit:**

| # | Rule | Value | Source |
|---|---|---|---|
| 6 | Average range | Same as TREND-01 (14 bars, fixed at entry) | as TREND-01 |
| 7 | Initial stop | 2.0 x average range from entry | [source] |
| 8 | Trailing stop | **None** | [source] |
| 9 | Time exit | Close of the bar ending 15:55 ET (13:00 on early-close days) | [source] |
| 10 | Position limit | One at a time; re-entry needs all five entry rules again on a later bar | [proposed] |

## 3. Pass and fail

Shared criteria in `README.md`. Reported side by side with SPY-TREND-01 over identical dates. Because the two share entries, their difference measures **only the exit**.

## 4. Versions

- v1 (this file): drafted 2026-12-09, **locked 2026-12-10**.

## 5. Results

None yet. Not run on real data.
