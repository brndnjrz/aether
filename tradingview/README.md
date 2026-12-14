# tradingview

TradingView Pine scripts and the Python helpers that compare them with Aether. Part of the Aether repo since December 13, 2026 (moved from `stock-app/tv_scripts/`, which had no version control), so Pine changes and the Aether code they mirror can land in the same commit. Cached TradingView data stays outside the repo in `stock-app/tv_data/`.

TradingView status checked December 13, 2026 against the saved scripts in Brandon's account (`search_pine_scripts`, scope "mine").

## Layout

```
tradingview/
  pine/
    indicators/              draw on the chart, no Strategy Tester
    strategies/
      aether-ports/          ports of Aether's existing strategies
      registry/              the locked SPY strategy specs (docs/strategies/ in the repo)
      parked/                not in use
    archive/                 superseded versions, kept for comparison
  python/                    data conversion and Pine-vs-Aether comparison scripts
```

## Pine scripts

| File | Kind | What it is | On TradingView? |
|---|---|---|---|
| `pine/indicators/daytrading_signals.pine` | Indicator | Aether's four Day Trading cards in a chart table | **Saved, up to date** ("Aether Day Trading Signals", v2.0) |
| `pine/indicators/candlestick_patterns.pine` | Indicator | Engulfing, doji, inside bar, NR4 labels, plus optional stricter engulfing filters, a swing-level location filter, and a "what happened next" stats table (updated Dec 13; same filters in Aether's `analysis/patterns.py`) | **Saved but OUTDATED** ("Aether candlestick patterns", v1.0): re-paste the Dec 13 version |
| `pine/indicators/trendlines.pine` | Indicator | Aether's support/resistance lines and swing points | **Saved, up to date** ("Aether Trendlines + Swings", v1.0) |
| `pine/strategies/aether-ports/orbc_full.pine` | Strategy | ORBC with all filters (SPY-ORBC-v1 rules) | **Saved, up to date** ("Aether ORBC full (default config)", v1.0) |
| `pine/strategies/aether-ports/mtf_setup.pine` | Strategy | 4H trend / 30m pullback / 5m shift setup | **Saved, up to date** ("Aether MTF setup...", v2.0: Strict 4H defaults) |
| `pine/strategies/aether-ports/flag_pennant.pine` | Strategy | Flag/pennant detection and trades | **Saved, up to date** ("Aether Flag/Pennant", v3.0: ADX fix) |
| `pine/strategies/aether-ports/orbc_plain.pine` | Strategy | Plain 1:1 opening-range breakout (a test tool that proved Pine and Aether match) | Not saved |
| `pine/strategies/registry/spy_orb_01.pine` | Strategy | SPY-ORB-01, locked v1 | **Not saved yet** |
| `pine/strategies/registry/spy_trend_01.pine` | Strategy | SPY-TREND-01, locked v1 (trailing stop) | **Not saved yet** |
| `pine/strategies/registry/spy_trend_02.pine` | Strategy | SPY-TREND-02, locked v1 (no trail, exit 15:55) | **Not saved yet** |
| `pine/strategies/parked/hs_v1.pine` | Strategy | Harry Sharp two-candle v1 (parked: 0 trades on SPY's first hour) | Not saved |
| `pine/archive/daytrading_signals.pine.bak-2026-12-07` | Indicator | Day Trading cards before the Dec 11 update | Not saved (old version) |
| `pine/archive/candlestick_patterns.pine.bak-2026-12-13a` | Indicator | Candlestick patterns, Dec 13 first update (before the location filter) | Not saved (intermediate) |
| `pine/archive/candlestick_patterns.pine.bak-2026-12-06` | Indicator | Candlestick patterns before the Dec 13 update (same as TradingView v1.0) | Not saved (old version) |

**Registry strategies:** 5-minute SPY chart, extended hours off. Each trade risks $1,000, so total R = Net Profit / 1,000. Fills at the triggering bar's close, which equals the harness's `fill="close"` results. Results are Exploratory (a few months of intraday history).

**When you change a file here,** paste it into the matching saved script in TradingView and save (that bumps its version), then update the table above.

## Python helpers

Run from the `aether/` folder: `.venv/bin/python -I tradingview/python/<script> ...` (cached data: `../tv_data/`)

| File | What it does |
|---|---|
| `python/tv_to_csv.py <raw.json> <out.csv>` | Converts a TradingView OHLCV JSON dump into a CSV |
| `python/compare_yf.py <tv.csv> [yf_cache.csv]` | Compares TradingView 5m bars with yfinance, row by row |
| `python/aether_orbc_plain.py <tv.csv>` | Runs Aether's plain ORBC on a TradingView CSV |
| `python/compare_pine_aether.py <pine_trades.csv> <yf_60d_cache.csv> [--full]` | Matches Pine strategy trades against Aether's, entry by entry |
| `python/hs_funnel.py <bars.csv> [--end DATE]` | Harry Sharp rule funnel (how many sessions pass each rule) |
| `python/hs_setup_counts.py <bars.csv> [--end DATE]` | Harry Sharp setup counts |
