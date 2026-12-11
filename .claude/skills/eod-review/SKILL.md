---
name: eod-review
description: End-of-day review for Aether - grades today's saved analyst reports against what the market did and against the playbook, and summarizes Brandon's journal. Use when Brandon says "/eod-review", "end of day review", "how did today's calls do", or "grade today's setups".
---

# /eod-review

Read `docs/ANALYST_PLAYBOOK.md` first; grade each report against the playbook **version it names**.

## Steps

1. **Collect today's reports:** `analyst_reports/YYYY-MM-DD-*.md` for today's ET date. If there are none, say so and skip to step 4.
2. **Grade each `Trade candidate` and `Watch`:**
   - Re-read the current state with the tool the call relied on (`ticker_snapshot`, `daytrading_signals`, `orbc_scan`, `mtf_setup`).
   - For an underlying plan: did price reach the target or the stop first? Get the session's 5m bars with `mcp-tv-get-ohlcv` (`AMEX:SPY` style symbol, `date_from`/`date_to` = today, at most 1 call per report) and walk them on closes from the entry bar, like the harness. If TradingView is unavailable, write "can't grade from tool data" rather than guessing.
   - For a `Watch`: did the named trigger happen?
   - For `No trade`: note the day's move from `ticker_snapshot` so Brandon sees what sitting out cost or saved. A `No trade` isn't wrong just because price moved; the rule is about evidence, not hindsight.
3. **Process check** per report: regime first, model trust conditions (playbook 3), evidence groups with a price-structure group and no conflict (4), stop method stated (5), "options execution unverified" (5), devil's advocate (6), validation status (7), sample sizes and bar timestamps (8). List every miss.
4. **Journal:** `journal_stats` for the day's tickers and overall, with sample sizes. Note trades the reports didn't cover, without judgment. If Brandon gave today's realized risk, compare it with the daily limit (playbook 9).
5. **Lessons:** at most 3 bullets, each tied to a specific report or trade.
6. **Save** to `analyst_reports/YYYY-MM-DD-eod.md`.
7. **Show Brandon** the scoreboard first: reports, calls graded, target first, stop first, can't grade, process misses.

Any hit rate comes with "n = <count>". A day's results prove nothing about the playbook.
