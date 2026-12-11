---
name: premarket
description: Morning market brief for Aether. Reads the regime, caps risk, checks model trust, and scans the watchlist for setups. Use when Brandon says "/premarket", "premarket", "morning brief", "what's the market doing", or "what should I watch today". Optional argument - tickers to scan (default SPY QQQ IWM).
---

# /premarket

Read `docs/ANALYST_PLAYBOOK.md` first and follow it; it holds every rule. This file only says what to run and in what order. Put the playbook version in the report.

**Tickers:** the arguments if given (space or comma separated), otherwise `SPY QQQ IWM`. Maximum 6.

## Steps

1. **Clock and session** (playbook 1, 10). Before 09:30 ET, intraday readings are from the previous session; say so once. Note early-close days and holidays.
2. **Event risk (TradingView, 1 call):** `mcp-tv-get-economic-calendar`, US, `min_importance` 1, today. List each release with its ET time and, once out, actual vs forecast (playbook 13).
3. **Regime:** `market_context` once. Report the S&P regime and distance from the 200-day, the VIX number, its bucket, and whether it's live or the previous close, plus the Markov state and the 2-3 strongest and weakest sectors (1M). Set today's **maximum risk per trade** from playbook 2.
4. **Per ticker:**
   - `ticker_snapshot`: price, change, RSI, ATR % (with its date), 52-week position.
   - `daytrading_signals` (5m): the three intraday cards and the trend card, separately.
   - `model_track_record`: verdict and `n_resolved` per horizon, judged by playbook 3.
   - `flag_pennant` (1d): any pattern at confidence 60+.
   - SPY and QQQ only: `orbc_scan` and `mtf_setup`.
5. **Price cross-check (TradingView, 1 call):** `mcp-tv-get-symbol-data-batch` for the scanned tickers (`AMEX:SPY`, `NASDAQ:QQQ`, `AMEX:IWM`, ...) vs Aether's prices; flag any gap over 0.05% (playbook 13). Optional third call: `mcp-tv-get-news` for SPY, titles only.
6. **Evidence groups** per ticker (playbook 4). Rank by groups confirming, require a price-structure group, and flag conflicts. Keep the top 1-3 worth watching, each with the trigger that would make it a `Trade candidate`.
7. **Overlap** (playbook 9): SPY, QQQ and IWM count as one market bet. Say so if more than one is on the watch list.
8. **Write the report:** playbook 11 template, one Evidence table per ranked ticker, and one line for "Not worth watching today".
9. **Save** to `analyst_reports/YYYY-MM-DD-premarket.md` (create the folder if needed; on a same-day re-run, overwrite and note "re-run at HH:MM").
10. **Show Brandon** the bottom line, the maximum risk, and the watch list with triggers first. Keep the chat version short; the file has the detail.

At most 3 TradingView calls; if it's unavailable, say so and continue with Aether only.

"Nothing worth trading today" is a valid bottom line. Say it plainly.
