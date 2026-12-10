# SPY-ORBC-v1: Aether's Opening Range Breakout Confirmation

**Status: Exploratory. Reference strategy. Rules locked December 10, 2026 as v1** (`ORBCConfig()` defaults at commit `e10a86a`). The rules are Aether's current ORBC defaults (`ORBCConfig()` in `analysis/orbc_strategy.py`), unchanged. Registered here so it gets the same harness measurements as the new strategies. See `docs/ORBC_PLAYBOOK.md` for the full rules and design decisions.

## 1. Thesis

The first 15 minutes set a range. A breakout that closes outside it **twice in a row** is more likely to follow through than the first poke outside, which often reverses.

## 2. Rules (as coded, `ORBCConfig()` defaults)

| Rule | Value |
|---|---|
| Opening range | 09:30 to 09:45 ET (15 minutes) |
| Signal | 2nd consecutive close outside the range; falls through to the 3rd if a filter blocks the 2nd |
| Entry window | End of opening range to 11:00 ET |
| Filters | Volume above the same-time-of-day average (prior 10 sessions); price on the right side of VWAP; range wider than 0.5 x ATR |
| Entry | Confirming bar's close |
| Stop | Opposite side of the opening range |
| Target | 2:1 reward:risk |
| Exit | Target, stop, or session end |
| Trades | One per session |

## 3. What's known (exploratory)

On about 6 months of SPY 5-minute data (Aether and the TradingView Pine port agree on entries): longs profit factor 0.77, shorts 1.61, time-of-day volume version, 88 trades. All 6 months were studied while making decisions, so there's **no holdout**. The VWAP and ATR filters never changed a trade on SPY (kept by decision, `docs/ORBC_PLAYBOOK.md`).

## 4. To do

- First harness run on the 60 days currently available, to check the harness (December 9, 2026; results in section 5).
- Validation needs the multi-year data source; only data before about 2026-06 is usable for ORBC validation (the later months were studied).

## 5. Results

See the harness run log in the vault note `Strategy-Experiments`.
