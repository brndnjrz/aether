# SPY Strategy Registry

One file per strategy, each with its own experiment ID, so every strategy is tested on its own and compared like for like. Code: one module per strategy in `analysis/strategies/`, all scored by the same harness, `analysis/strategy_harness.py`.

**Status words** follow `docs/ANALYST_PLAYBOOK.md` section 7: *Exploratory* (in-sample or too little data), *Unvalidated* (no completed out-of-sample test), *Validated* (passed its pre-registered criteria on untouched data), *Uneconomic* (fails realistic costs), *Parked*.

| ID | Strategy | Spec | Code | Status (2026-12-09) |
|---|---|---|---|---|
| SPY-ORBC-v1 | Aether's ORBC: 15-min range, 2nd consecutive close confirms | [SPY-ORBC-v1.md](SPY-ORBC-v1.md) | `analysis/orbc_strategy.py` (+ `strategies/orbc_adapter.py`) | Rules locked v1 2026-12-10; Exploratory |
| SPY-ORB-01 | 5-minute ORB: first candle's direction | [SPY-ORB-01.md](SPY-ORB-01.md) | `analysis/strategies/orb_5m.py` | Locked v1 2026-12-10, not run |
| SPY-TREND-01 | Intraday trend breakout, trailing stop | [SPY-TREND-01.md](SPY-TREND-01.md) | `analysis/strategies/trend_breakout.py` (`TREND_01`) | Locked v1 2026-12-10, not run |
| SPY-TREND-02 | Intraday trend breakout, initial stop only, exit 15:55 | [SPY-TREND-02.md](SPY-TREND-02.md) | `analysis/strategies/trend_breakout.py` (`TREND_02`) | Locked v1 2026-12-10, not run |

## Rules that apply to every strategy

1. **Lock before running.** A spec is locked (date written in it) before its first run on real data. Changing a rule after that is a new version (`-v2`) with its own lock date; old results stay on record.
2. **Same harness, same fill model, same costs** for every strategy (below), so results are comparable.
3. **Separate results.** Each strategy is reported on its own. Agreement between strategies is a separate, later analysis; it never changes any strategy's own result.
4. **Nasdaq results are not SPY evidence.** The trend-breakout transcript tested Nasdaq futures; its S&P 500 futures result was about flat and Russell 2000 futures lost (-104R). SPY starts with no evidence either way.
5. **Results are in R on SPY shares.** They are not evidence for SPY options (playbook section 7). Translating a validated strategy to options is a separate test.

**Data source (pending, Brandon):** leaning toward FirstRate Data for multi-year 1-minute SPY history; deciding on cost. Until a source is bought, new strategies can only run on the ~60 days (yfinance) or ~6 months (TradingView) available, and any such result is Exploratory. Data requirements: vault note `Strategy-Experiments`.

## Shared fill model (Aether convention)

- Signals are judged on **finished 5-minute bars**. Entry price = the signal bar's **close**; the simulation walks from the **next** bar.
- Stops, targets and trailing stops are checked against **closes**. When a close crosses a level, the trade books **at the level** (`exit_price`, Aether's convention, same as ORBC) and the crossing close is also recorded (`exit_close`). Metrics can be run with either (`fill="level"` or `fill="close"`). The `close` version is the conservative one, since real stops can fill worse than the level on a gap.
- **Costs:** 2 basis points (0.02%) round trip by default, charged in R per trade. Every report includes a cost sweep at 0, 1, 2, 5 and 10 bps.
- **1R** = the distance from entry to the initial stop, per share.

## Shared measurements (harness)

Trades, win rate, total R, average R, profit factor, max drawdown in R, longest losing streak, share of total R from the best 5% of trades, longest stretch between equity highs (trades and sessions), Sharpe and Sortino of daily R, trades per session, and all of it split long vs short. Plus the cost sweep.

**Random-direction control** (for every strategy): keep each trade's exact entry bar, stop distance and exit rules, randomize only the direction, 10,000 runs. The control answers whether the entry *direction* adds value beyond the exit mechanics. Caveat: it keeps the same entry set, so it ignores how a different direction would have changed later entries.

**Parameter sensitivity** (after a strategy passes): nearby values of each unsourced setting, reported as a table. Used to show robustness, never to choose new settings.

## Pass and fail, decided before running (locked 2026-12-10 with the v1 specs)

On the **validation** period, net of 2 bps, a strategy passes only if all hold:

1. At least **100 trades**.
2. Average R **> 0**, and still **> 0 at 5 bps**.
3. Profit factor **≥ 1.2**.
4. Beats the random-direction control: **p < 0.05**.
5. The best 5% of trades produce **less than 100%** of total R (the other 95% are not net losers in aggregate).

Long and short are reported separately; a strategy can pass one side only.

## Data split (locked 2026-12-10; needs a multi-year data source)

- **Exploratory:** whatever is available now (yfinance about 60 days, TradingView about 6 months). Code checks only; any result is labeled Exploratory and decides nothing.
- **Development:** 2017-01 to 2020-12. Used to find bugs; rules may not be tuned on it.
- **Validation (untouched):** 2021-01 to 2026-06. Run once per locked version.
- **Forward:** from the lock date on, paper-graded through `/eod-review`.

For SPY-ORBC-v1, the last 6 months before 2026-12-07 were already studied, so they can't serve as validation for ORBC.

## Agreement between strategies (planned; separate from each strategy's result)

Two strategies **agree** when both enter in the same direction in the same session within **30 minutes** of each other (window locked 2026-12-10). The harness's `agreement()` reports, for each strategy, results on trades with agreement vs trades without. Agreement only enters the analyst playbook as evidence once the strategies involved are each Validated, and once agreement itself shows better results than either alone on validation data.
