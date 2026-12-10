# SPY-TREND-01: Intraday Trend Breakout, trailing stop

**Status: locked December 10, 2026 (v1).** Locked by Brandon as written. The [verify] rules have not yet been checked against the original source; if a check finds a difference, the corrected rules become v2 with their own lock date and v1's results stay on record. Nothing in the rules changes after the first run. Not run yet. Shares its entry rules with SPY-TREND-02; only the exit differs. Each is tested and reported separately. Shares its entry rules with SPY-TREND-02; only the exit differs. Each is tested and reported separately.

## 1. Thesis, in plain English

Join intraday trends only when several things line up at once: price is on the trending side of a rising (or falling) average, it just broke out of its recent 8-candle range, the move has been directional rather than choppy, and price has left the normal "noise" range for that time of day. Then let the trend run with a trailing stop.

## 2. Source and confidence

From a strategy transcript in Brandon's research notes, tested there on **Nasdaq futures** (reported S&P 500 futures result: about break-even; Russell 2000 futures: -104R). **[source]** = stated in the transcript. **[proposed]** = missing from the transcript, settled here, and never to be tuned on test data. **[candidate]** = a formula taken from a likely related SPY intraday momentum paper (Zarattini, Aziz and Barbon, 2024); verify before locking.

## 3. Instrument and data

SPY shares, regular hours only, 5-minute bars, finished bars only. Indicators run on the continuous 5-minute series (they carry over from the previous session). Needs at least 14 prior sessions for the noise band.

## 4. Entry rules (all five must be true on the signal bar's close)

| # | Rule | Long | Short | Value | Source |
|---|---|---|---|---|---|
| 1 | Trend | Close above the moving average, and the average rising | Close below it, average falling | SMA of 50 five-minute closes; rising = above its value 5 bars earlier | Rule [source]; 50 and 5 [proposed] |
| 2 | Breakout | Close above the highest **high** of the previous 8 bars | Close below the lowest **low** of the previous 8 bars | 8 bars | [source]; close-based break [proposed] |
| 3 | Efficiency ratio | Above 0.4 | Above 0.4 | Kaufman ER over 10 bars: abs(close - close 10 bars ago) / sum of abs(bar-to-bar changes) | 0.4 [source]; 10 [proposed] |
| 4 | Noise band | Close above the upper band | Close below the lower band | sigma(t) = mean over the prior 14 sessions of abs(close at clock time t / that session's open - 1). Upper = max(today's open, yesterday's close) x (1 + sigma); lower = min(...) x (1 - sigma) | 14 days [source]; formula [candidate] |
| 5 | Time window | The signal bar closes between 09:40 and 15:00 ET | same | inclusive | [source] |

## 5. Exit rules

| # | Rule | Value | Source |
|---|---|---|---|
| 6 | Average range | Mean of (high - low) over the 14 bars ending at the signal bar; **fixed at entry** for the whole trade | Concept [source]; 14 bars and fixed-at-entry [proposed] |
| 7 | Initial stop | Entry - 2.0 x average range (long); entry + 2.0 x average range (short) | [source] |
| 8 | Trailing stop | Long: highest close since entry - 3.5 x average range, raised only, never lowered. Short: mirror. Never looser than the initial stop | 3.5x [source]; "highest close" [proposed, close-based convention] |
| 9 | Time exit | Close of the bar ending 15:55 ET (13:00 session end on early-close days) | [source] |
| 10 | Position limit | One position at a time; after an exit, a new entry needs all five rules true on a later bar | [proposed] |
| 11 | Target | None | [source] |

## 6. Ambiguities, settled

- **"Breaks above the highest high"**: judged on the signal bar's close (close > prior 8-bar high) to fit the close-to-close fill model.
- **Stop distance recalculation**: the average range is frozen at entry.
- **Indicators across sessions**: the SMA, ER and average range use the continuous series, so the 09:40 entries have warmed-up values.

## 7. Pass and fail

Shared criteria in `README.md` (DRAFT until locked). Compared with SPY-TREND-02 over identical dates.

## 8. Look-ahead traps checked in code

- The 8-bar high/low excludes the signal bar (`shift(1)`).
- The noise band uses strictly prior sessions; today's open and yesterday's close are known at 09:30.
- The average range ends at the signal bar, which is finished at entry.
- The trailing stop updates after each bar's stop check, using that bar's close only.

## 9. Versions

- v1 (this file): drafted 2026-12-09, **locked 2026-12-10**.

## 10. Results

None yet. Not run on real data.
