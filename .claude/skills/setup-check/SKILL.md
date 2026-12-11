---
name: setup-check
description: Full analyst check on one ticker in Aether - regime, model trust, every setup tool, evidence groups, underlying risk plan, options execution status, and devil's advocate. Use when Brandon says "/setup-check TICKER", "check SPY", "is there a setup on NVDA", or "should I take this trade". Argument - one ticker (default SPY).
---

# /setup-check TICKER

Read `docs/ANALYST_PLAYBOOK.md` first and follow it; it holds every rule. This file only says what to run and in what order. Put the playbook version in the report.

**Ticker:** the argument, uppercased. Default `SPY`. One ticker only.

## Steps

1. **Clock and session** (playbook 1, 10).
2. **Regime:** `market_context`, then the maximum risk from playbook 2. A premarket report from today in `analyst_reports/` may supply the regime only if it's under 2 hours old; say so.
3. **Snapshot:** `ticker_snapshot`.
4. **Trust:** `model_track_record`, then `horizon_consensus`. Apply all six conditions in playbook 3.
5. **Setups:**
   - `daytrading_signals` at 5m (add 15m if the intraday cards disagree).
   - `orbc_scan` (can confirm only before the 11:00 ET cutoff on the current session).
   - `mtf_setup` (long setups only).
   - `flag_pennant` at 1d, plus 15m during regular hours.
6. **Evidence:** fill the playbook 11 Evidence table, one row per group (A-E), each with direction and "Counts?" plus why. Then apply playbook 4: 2+ groups, at least one price-structure group, no conflicting group.
7. **Underlying setup** only for a `Trade candidate` or `Watch` (playbook 5): tool levels first, else the ATR fallback with its formula and date. Reward:risk at least 1.5.
8. **Options execution:** "Underlying setup only — options execution unverified" (playbook 5).
8a. **TradingView cross-check** (playbook 13, at most 5 calls): `mcp-tv-get-ohlcv` 5m, count 3-5, compare the matching finished bar's close with Aether's (mismatch over 0.05% means `Conflicting evidence` and `Watch`); `mcp-tv-get-economic-calendar` for today (a release in the holding window goes in the devil's advocate; note the DRAFT 15-minute rule); optionally `mcp-tv-get-news` titles. A Pine backtest only if Brandon asks.
9. **Exposure** (playbook 9): ask Brandon for today's risk used and open positions if they matter; otherwise report "not provided".
10. **Devil's advocate** (playbook 6), always, even for `No trade`.
11. **Evidence quality** (playbook 7): validation status of whichever strategy produced the setup.
12. **Save** to `analyst_reports/YYYY-MM-DD-setup-<TICKER>-<HHMM>.md` (HHMM in ET).
13. **Show Brandon** the final decision, groups confirming, and the plan or trigger first, then the table.

## Rules

- Never upgrade `No trade` because the story sounds good; the evidence groups decide.
- If Brandon pushes back ("but it looks bullish"), re-check the readings and change the call only if a tool reading changes.
