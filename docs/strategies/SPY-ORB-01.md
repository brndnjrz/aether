# SPY-ORB-01: 5-Minute Opening Range Breakout (first-candle direction)

**Status: locked December 10, 2026 (v1).** Locked by Brandon as written. The [verify] rules have not yet been checked against the original source; if a check finds a difference, the corrected rules become v2 with their own lock date and v1's results stay on record. Nothing in the rules changes after the first run. Not run yet.

## 1. Thesis, in plain English

The first 5-minute candle of the day shows which side won the opening auction. Trade in that direction, with the stop at the other end of that candle and a far target, and let the rare big trend day pay for many small losses.

## 2. Source and confidence

From Brandon's research notes on a published 5-minute ORB study (the "paper" in those notes). The rules below marked **[verify]** come from those notes and should be checked against the paper's text before locking. Rules marked **[proposed]** are not in the source; they're settled here and must not be tuned on test data.

## 3. Instrument and data

SPY shares, regular hours only (09:30-16:00 ET), 5-minute bars, finished bars only. Early-close days end at 13:00 (`config/market_calendar.py`).

## 4. Rules (numbers to lock)

| # | Rule | Value | Source |
|---|---|---|---|
| 1 | Opening candle | The 09:30-09:35 bar. Sessions without a 09:30 bar are skipped | [verify] |
| 2 | Direction | Opening candle close > open: long. Close < open: short. Close = open: no trade | [verify] |
| 3 | Entry | The opening candle's close (Aether convention; about the 09:35 open in the paper) | [verify] |
| 4 | Stop | Long: opening candle low. Short: opening candle high. Fixed for the trade | [verify] |
| 5 | Target | 10R from entry | [verify] |
| 6 | Exit | Target, stop, or the session's last bar close (no overnight holds) | [verify] |
| 7 | Trades per day | One | [verify] |
| 8 | Minimum risk | Skip if entry-to-stop is under $0.01 (one tick) | [proposed] |
| 9 | Sizing | Measured in R only. The paper's dollar sizing (1% risk with a leverage cap) is not modeled, so days with a tiny stop count as 1R like any other | [proposed] |

## 5. Ambiguities, settled

- **Entry price:** Aether's close-to-close convention uses the opening candle's close. The paper enters at the next bar's open; on liquid SPY the two are usually within a cent or two.
- **Stop fills:** checked on closes, booked at the stop level (shared fill model); the `fill="close"` metrics show the conservative version.
- **Leverage cap:** ignored in R. Matters for dollar results; noted, not modeled.

## 6. Pass and fail

Shared criteria in `README.md` (DRAFT until locked). Long and short reported separately.

## 7. Look-ahead traps checked in code

- Direction and stop come only from the opening candle, which is finished at entry.
- The walk starts at the bar after entry.
- No same-day information beyond the opening candle is used to filter days.

## 8. Versions

- v1 (this file): drafted 2026-12-09, **locked 2026-12-10**.

## 9. Results

None yet. Not run on real data.
