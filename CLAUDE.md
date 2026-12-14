# Aether — Claude Code Notes

Streamlit intraday/swing trading research dashboard. Six pages, all data live
from yfinance, all state on local disk. See `README.md` for what the app *does*
and how a user drives it — this file is conventions, commands, and traps.

## Repo context

- **Standalone git repo.** Lives at `Finance/stock-app/aether/` but is gitignored
  by the parent `Finance` monorepo and has its own history. `git` commands run
  here affect only Aether.
- Python 3.12, no build step, no server — `streamlit run app.py` is the whole app.

## Commands

```bash
streamlit run app.py          # run the dashboard (localhost:8501)
pytest tests/ -q              # full suite (~650 tests), ~2 min, no network needed.
                               # tests/conftest.py's autouse fast_model_config shrinks
                               # models and search grids; tests marked
                               # @pytest.mark.full_models run at production settings
pytest tests/test_horizon_clock.py tests/test_options_tradeability.py -q   # ~2s
pytest tests/test_orbc_strategy.py -q   # fast subset, ~3s
python3 -m py_compile <files> # quick syntax check before running anything slow
sqlite3 storage/journal.db "select * from activity_log"
```

## Layer rules

- `analysis/` and `data/` are **Streamlit-free** — pure functions over DataFrames.
  Never import `streamlit` there; it makes the logic untestable.
- `pages/` are **display-only**. Detection/scoring/backtest logic belongs in
  `analysis/`. If a page starts computing, move it.
- `pages/trading.py` is only the entry point. Its sections live in `ui/trading/`
  (daytrading, options, news, predictions, predictions_daily,
  predictions_intraday, horizon_cockpit, common), a plain package, so importing
  a section runs nothing. Only the selected section renders: the page uses a
  segmented control, not `st.tabs`, which runs every tab on every rerun.
- Every `pages/*.py` calls `render()` at module level, so **importing a page runs
  it**. Streamlit tolerates this in bare mode (`test_pages_trading_imports_cleanly`
  relies on it as an import-crash guard), but a page that fetches on load will hit
  the network. Prefer testing the `analysis/` module plus an import-contract
  assertion (see `test_page_import_contract_is_satisfied`).
- **App shell lives in `ui/`.** `ui/shell.py` (sidebar, watchlist, market tape,
  `page_header`), `ui/charts.py` (multi-timeframe grid, runs in `st.fragment`),
  `ui/chart_figures.py` and `ui/ticker_sync.py` (both Streamlit-free, tested in
  `tests/test_ui_shell.py`), `ui/theme.py` (restyles the built-in `plotly_dark` /
  `plotly_white` templates in place, so existing `template=` call sites get the
  theme for free). Theme colors live in `.streamlit/config.toml`.
- **One active ticker.** `app.py` calls `sync_active_ticker()` before anything
  renders; it writes the sidebar's `global_ticker` into every section's ticker
  key (`ui/ticker_sync.SECTION_KEYS`). A new section with its own ticker box must
  add its widget key there, or it won't follow the sidebar.
- Chart-grid panes show the still-forming bar, like any charting platform. That
  is display only; never feed `ui/chart_figures` output to a model.
- `config/settings.py` centralizes thresholds. Don't hardcode a cutoff in a page.
- **`tradingview/` holds the Pine ports** of Aether's logic (`pine/indicators`, `pine/strategies/{aether-ports,registry,parked}`,
  `pine/archive`) and helper scripts (`python/`); `tradingview/README.md` lists each script and whether it's saved in
  TradingView. When you change logic a port mirrors (e.g. `analysis/patterns.py` ↔ `candlestick_patterns.pine`), update
  both in the same commit. Pine scripts aren't run by pytest; compile-check them with the TradingView MCP.
- **`mcp_server/` is a read-only MCP server for Claude** (`server.py` registers,
  `tools.py` holds plain testable functions, `tests/test_mcp_tools.py`). It must
  never train, call `predict()`, resolve a log, or write to `storage/`: read
  models through `build_consensus()` / `compare_horizons()` (both
  `resolve=False`), open `journal.db` with `mode=ro`, and route every fetch
  through `tools._fetch` so tests stay offline. Note that
  `compute_*_prediction_metrics(ticker)` without `history=` resolves (writes).
  Uses the mcp 2.x API (`MCPServer`, not v1 `FastMCP`); log to stderr only.

## Timestamps — the recurring source of bugs

- Always use `config/tz.py` (`now_et()`, `now_et_iso()`, `utc_iso_to_et_str()`,
  `MARKET_TZ`). Never bare `datetime.now()` or `datetime.utcnow()`.
- **Stored logs mix formats.** `storage/*_predictions.jsonl` has both legacy naive
  (`datetime.utcnow().isoformat()`) and current tz-aware rows. Parsing them needs
  `pd.to_datetime(..., utc=True, format="mixed")` — without `format="mixed"`,
  pandas infers one format from row 1 and silently coerces the rest to `NaT`,
  which a downstream `dropna()` then drops. This exact bug hid every prediction
  newer than 2026-07-09 for weeks.
- When parsing a stored timestamp, treat **naive as UTC** (matches
  `utc_iso_to_et_str`). But for **intraday market data**, treat naive as
  market-local ET — yfinance returns exchange-local timestamps, and localizing to
  UTC instead would shift 09:30 ET to 05:30 and break session-window logic. See
  `orbc_strategy.to_market_tz()`.
- Time-of-day comparisons (market open, entry cutoffs) must happen *after*
  normalizing to `MARKET_TZ`.
- **Finished bars only.** The provider returns the still-forming bar (today's
  daily bar before the close, the current intraday bar). Every model path
  (train, predict, evaluate, compare) and both resolvers call
  `data.price_data.drop_incomplete_bars()`. A daily bar is final at 16:00 ET +
  `DAILY_BAR_SETTLE_MINUTES`. Consequence: a daily prediction made during market
  hours is from the previous close, and records carry `bar_date`, which grading
  counts `horizon_days` bars forward from, exactly as the label does.

## Backtest conventions

- **Close-to-close, no intrabar fills.** Entries and exits are evaluated on bar
  closes. Consistent across `analysis/backtest.py`,
  `mtf_strategy.evaluate_setup_trade`, `flag_pennant_backtest`, and
  `orbc_strategy.evaluate_orbc_trade`. Don't mix in high/low touches.
- **No lookahead.** Two specific traps:
  - Resampled bars (e.g. `resample_to_4h`) are labeled at their **start**, so
    `df[df.index <= ts]` includes a bar that isn't finished yet and whose
    High/Low/Close aggregate future data. Require the bar's full duration to have
    elapsed: `index <= ts - Timedelta(hours=4)`.
  - Simulate from the bar **after** the signal bar, never from the signal bar.
- Intraday history is capped by yfinance at ~60 days for 5m/30m bars. Report the
  window actually fetched rather than the window requested.
- Report sample size alongside win rate. A few dozen trades is not a result.

## Testing

- `storage/` holds **real trained models and real trade history** and is
  gitignored. Tests must never write there — use the `isolated_storage` fixture
  (monkeypatches `ml_prediction._STORAGE_DIR` to `tmp_path`).
- Statistical tests (random walk not reliable, holdout significance) depend on
  model capacity. Mark them `@pytest.mark.full_models` so the fast fixture
  leaves them at production settings.
- No network in tests. Don't rely on yfinance being unreachable: since
  2026-12-07 the work Mac's Claude sandbox allows Yahoo, and a test that was
  "safe offline" (importing `pages.model_lab`) graded the real prediction logs.
  Any test that can reach a resolver needs `isolated_storage` *and*
  `isolated_intraday_storage`. Use the synthetic fixtures in `tests/conftest.py`:
  - `synthetic_indicators_df` — daily OHLCV through real `calculate_indicators()`
  - `make_intraday_session(closes, date=...)` — one ET session from an explicit
    list of closes, for testing bar-by-bar state machines deterministically
- Functions that fetch accept an optional `df=` override so they can be tested
  offline (see `backtest_orbc`).

## Gotchas

- **Two prediction models, deliberately separate.** `analysis/ml_prediction.py`
  is daily; `analysis/intraday_prediction.py` is intraday. Do **not** merge them
  or add an `interval` param to the daily one — `ml_prediction.predict()` is
  consumed by two pages (trading, research), so changes
  there have a wide blast radius. The intraday module imports the daily module's
  `_run_walk_forward` / `_xgb_config` / `_rf_config` / `_filter_directional`
  **read-only**; keep it that way. Storage is interval-scoped
  (`SPY_15m_xgb.pkl`) so the two never collide.
- **Both models hold out a tail before any search.** Daily: last 20% of bars,
  purged by `horizon_days` *bars*. Intraday: last 20% moved back to a session
  boundary (labels never cross a session, so no extra purge), skipped with a
  logged reason when the search portion would be too thin. When a holdout is
  usable, `_reliability_from_holdout()` decides `is_reliable` for training *and*
  for `evaluate_model`, and intraday tradeability uses `decision_accuracy` (the
  holdout figure), not the walk-forward one, which carries search selection bias.
- **Intraday labels need two guards.** Forward returns must not cross a session
  boundary, and the neutral band must scale with *trailing* volatility (a
  full-series sigma makes each label depend on future bars). A fixed percentage
  band calibrated for daily bars labels 66-93% of 15m bars neutral, and neutral
  rows are dropped before training. See `build_intraday_labels()`.
- **`st.session_state` cache keys need a date component** or they serve stale
  results for the whole browser session while the rest of the page refreshes.
- **`st.cache_data(ttl=...)`** — pick a TTL that matches the bar size; a 60s TTL
  on a 60-day fetch refetches constantly.
- **Filters skip, don't fail, on missing indicator columns.** Short history means
  NaN ATR/VWAP/`vol_sma_20`. The convention (`passes_trend_filter`,
  `orbc_strategy._check_filters`) is to skip the filter and record that it was
  skipped — never silently reject every signal.
- **Growth/ratio units.** `data/fundamentals.py` returns growth rates as
  *fractions*. Don't add "is it already a percent?" heuristics like
  `x * 100 if abs(x) < 1 else x` — they misread ≥100% growth as ~1%.
- **`ai/client.py` is multi-provider.** Gate AI features on `ai_available()`, not
  on `ANTHROPIC_API_KEY` — Ollama works with no key.
- Optional imports (`_ML_AVAILABLE`, `_NEWS_AVAILABLE`) let pages degrade if
  sklearn/xgboost/feedparser are missing. Keep that pattern when adding heavy deps.
- `narwhals` is pinned in `requirements.txt` on purpose — a transitive
  sklearn/plotly dep whose version drift once took down the whole Predictions tab.
- **Model Lab (`pages/model_lab.py`) is read-only, with four exceptions.**
  `compare_models()`/`compare_intraday_models()` fit throwaway models in-memory
  purely to score them (nothing persisted); Version History's rollback button
  copies archived files back into place (a file copy, never a retrain); Failure
  Analysis's "recompute legacy" checkbox re-fetches price history; and the Horizon
  Scoreboard's "price with live options quotes" checkbox fetches an ATM expiry
  ladder. The last two are opt-in network reads that write nothing. Keep all four
  named explicitly in the page's docstring/caption — don't let the "read-only"
  claim silently go stale as more panels get added. Nothing there may train,
  predict, or append to a prediction log: `predict()`/`predict_intraday()` persist
  by default, so a page that generated predictions would inflate the very win rate
  it reports.
- **Retrain thresholds live in `config/settings.py`**
  (`RETRAIN_STALENESS_DAYS`, `RETRAIN_ACCURACY_DROP_THRESHOLD`,
  `RETRAIN_MIN_RESOLVED_FOR_DROP_CHECK`), read by `analysis/retrain_triggers.py`.
  Don't hardcode a threshold in a page or script — that's exactly the bug this
  module was extracted to fix (`pages/trading.py` used to own a bare `30`).
- **`scripts/` holds standalone CLIs, not imported by the app.**
  `scheduled_retrain.py` (retrain sweep) and `alert_sweep.py` (alert conditions)
  both discover tickers from `storage/*_accuracy.json` filenames — don't wire
  either into a page; run them via cron/launchd outside the repo. Streamlit has
  no background loop, so anything periodic has to live here.
- **Verify "unused" before deleting.** Grep for real call sites across
  `pages/`, `ui/`, `analysis/`, `scripts/`, `mcp_server/` and `tests/` first; a
  name in an `__init__.py`'s `__all__` is not evidence it's used. Example: Strategy
  Lab's old multi-timeframe tab (`_render_mtf` and seven helpers, removed
  2026-12-07) had zero callers outside its own chain, but `analysis/mtf_strategy.py`
  behind it is live (the MCP `mtf_setup` tool uses it) and stays.

## Docs

`docs/ML_PREDICTION.md` (ensemble internals), `docs/workflow.md` (intended daily
usage), `docs/ORBC_PLAYBOOK.md` (ORBC rules + design decisions + trading routine),
`docs/UI_DESIGN_SPEC.md` (theme tokens — global stylesheet lives only in `app.py`),
`docs/VERIFICATION_CHECKLIST.md` (manual checks; its line numbers drift).
`docs/DATA_STORAGE.md` and `docs/MONOREPO_EXTRACTION.md` are gitignored/local-only.

`docs/ROADMAP.md` is the **design record for the Horizon Cockpit work** (all 14
items implemented on `feat/horizon-cockpit`) — the why behind each item, decisions
settled before building, ideas deliberately rejected, and four traps to avoid.
Two things in it are load-bearing for anyone touching the prediction models:

- `assess_tradeability()` models costs in **underlying** percentage points, which
  is correct for shares and wrong for the options actually traded — it ignores
  delta leverage and has no theta term. `options_pricing.assess_options_tradeability()`
  is the contract-aware version; prefer it, and note that a verdict can flip sign
  across the expiry ladder (`sweep_expiries()`), which is why one number per
  horizon was never enough.
- `predict()` / `predict_intraday()` call `save_*_prediction()` unless
  `persist=False` is passed, so **any** automated caller (alert sweep, scanner,
  auto-refresh) silently inflates the prediction log and corrupts the live win
  rate that Model Lab, the retrain triggers, and the horizon scoreboard all read.
  `scripts/alert_sweep.py` is the one automated caller and passes `persist=False`.

New modules from that work, all Streamlit-free: `analysis/horizon_clock.py`
(when a signal stops being evidence — including horizons that cross the 4 PM close
and can therefore *never* be graded), `analysis/interval_consensus.py`
(cross-horizon read + agreement backtest; read-only by construction),
`analysis/signal_attribution.py` (fitted signal weights, refuses to fit under 30
events), `analysis/trade_attribution.py` (model-vs-discretionary, gated on sample
size). `portfolio/db.py` now runs additive column migrations via `_MIGRATIONS` —
`CREATE TABLE IF NOT EXISTS` is a no-op on the existing `journal.db`, which holds
real trade history.
