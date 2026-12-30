"""
UI shell logic that can be tested without Streamlit: the one-ticker sync
(ui/ticker_sync.py) and the multi-timeframe chart builder (ui/chart_figures.py).
No network: synthetic frames only.
"""
import numpy as np
import pandas as pd
import pytest

from ui.chart_figures import (
    TIMEFRAMES, build_chart, pane_stats, to_display_frame, trend_state, visible_slice,
)
from ui.ticker_sync import (
    GLOBAL_KEY, LOOKUP_KEY, SECTION_KEYS, SEEDED_KEY, reconcile_active_ticker,
)


# ── Ticker sync ─────────────────────────────────────────────────────────────

def test_first_run_seeds_every_box_with_default():
    state = {}
    assert reconcile_active_ticker(state, default="spy") == "SPY"
    assert all(state[k] == "SPY" for k in SECTION_KEYS)
    assert state[LOOKUP_KEY] == "SPY"


def test_sidebar_change_propagates_to_all_sections():
    state = {}
    reconcile_active_ticker(state)
    state[GLOBAL_KEY] = "nvda "
    assert reconcile_active_ticker(state) == "NVDA"
    assert all(state[k] == "NVDA" for k in SECTION_KEYS)


def test_edit_in_a_section_box_becomes_the_active_ticker():
    state = {}
    reconcile_active_ticker(state)
    state["opt_ticker"] = "aapl"  # user typed in the Options box
    assert reconcile_active_ticker(state) == "AAPL"
    assert state[GLOBAL_KEY] == "AAPL"
    assert state["dt_ticker"] == "AAPL"


def test_discarded_widget_state_is_reseeded_not_adopted():
    state = {}
    reconcile_active_ticker(state)
    del state["news_ticker"]  # Streamlit drops state for widgets not rendered
    assert reconcile_active_ticker(state) == "SPY"
    assert state["news_ticker"] == "SPY"
    assert state[SEEDED_KEY]["news_ticker"] == "SPY"


def test_blank_global_falls_back_to_default():
    state = {GLOBAL_KEY: "   "}
    assert reconcile_active_ticker(state, default="QQQ") == "QQQ"


# ── Chart figures ───────────────────────────────────────────────────────────

def _intraday_frame(days: int = 6, freq: str = "5min", tz: str = "America/New_York") -> pd.DataFrame:
    sessions = pd.bdate_range("2026-11-02", periods=days)
    idx = pd.DatetimeIndex(np.concatenate([
        pd.date_range(f"{d.date()} 09:30", f"{d.date()} 15:55", freq=freq).values for d in sessions
    ])).tz_localize(tz)
    rng = np.random.default_rng(1)
    close = 100 + rng.normal(0, 0.1, len(idx)).cumsum()
    return pd.DataFrame({
        "Open": close + rng.normal(0, 0.02, len(idx)), "High": close + 0.1, "Low": close - 0.1,
        "Close": close, "Volume": rng.integers(1_000, 5_000, len(idx)).astype(float),
    }, index=idx)


def test_display_frame_is_naive_et_wall_clock():
    out = to_display_frame(_intraday_frame(), TIMEFRAMES["5m"])
    assert out.index.tz is None
    assert out.index[0].strftime("%H:%M") == "09:30"  # not shifted to UTC
    assert "EMA_20" in out.columns and "VWAP" in out.columns


def test_naive_intraday_input_is_treated_as_et_not_utc():
    df = _intraday_frame()
    df.index = df.index.tz_localize(None)
    out = to_display_frame(df, TIMEFRAMES["5m"])
    assert out.index[0].strftime("%H:%M") == "09:30"


def test_4h_resample_is_anchored_to_the_open():
    out = to_display_frame(_intraday_frame(freq="1h", days=30).iloc[:], TIMEFRAMES["4h"])
    times = set(out.index.strftime("%H:%M"))
    assert times <= {"09:30", "13:30"}


def test_visible_slice_respects_zoom(synthetic_indicators_df):
    tf = TIMEFRAMES["1D"]
    assert len(visible_slice(synthetic_indicators_df, tf, "Normal")) == tf.bars
    assert len(visible_slice(synthetic_indicators_df, tf, "Tight")) == tf.bars // 2


def test_build_chart_rows_and_overlays(synthetic_indicators_df):
    tf = TIMEFRAMES["1D"]
    view = visible_slice(synthetic_indicators_df, tf)
    fig = build_chart(view, tf, overlays=["EMA 20", "SMA 50", "VWAP"], show_volume=True, show_rsi=True)
    names = [t.name for t in fig.data]
    assert names[0] == "Price"
    assert "EMA 20" in names and "SMA 50" in names
    assert "VWAP" not in names  # skipped on daily bars
    assert "Volume" in names and "RSI" in names
    assert fig.layout.yaxis3 is not None  # three stacked panes


def test_build_chart_skips_missing_overlay_columns():
    tf = TIMEFRAMES["5m"]
    df = _intraday_frame(days=1)
    df.index = df.index.tz_localize(None)  # raw OHLCV, no indicator columns
    fig = build_chart(df, tf, overlays=["EMA 20", "Bollinger"], show_volume=False)
    assert [t.name for t in fig.data] == ["Price"]


def test_trend_state_reads_direction():
    idx = pd.date_range("2026-01-01", periods=60, freq="D")
    up = pd.DataFrame({"Close": np.linspace(100, 160, 60)}, index=idx)
    up["EMA_20"] = up["Close"].ewm(span=20, adjust=False).mean()
    down = up.iloc[::-1].copy()
    down.index = idx
    down["EMA_20"] = down["Close"].ewm(span=20, adjust=False).mean()
    assert trend_state(up) == "up"
    assert trend_state(down) == "down"
    assert trend_state(None) == "flat"


def test_pane_stats_handles_empty_and_normal(synthetic_indicators_df):
    assert pane_stats(None)["last"] is None
    stats = pane_stats(synthetic_indicators_df)
    assert stats["last"] == pytest.approx(float(synthetic_indicators_df["Close"].iloc[-1]))
    assert stats["trend"] in {"up", "down", "flat"}


def test_intraday_holiday_break_covers_session_only():
    """A full-day holiday break overlaps the overnight break and folds the axis."""
    from ui.chart_figures import _rangebreaks

    df = _intraday_frame(days=6)  # 2026-11-02 .. 11-09
    df = df[df.index.normalize() != pd.Timestamp("2026-11-04", tz="America/New_York")]
    df.index = df.index.tz_localize(None)
    breaks = _rangebreaks(pd.DatetimeIndex(df.index), intraday=True, weekly=False)
    holiday = [b for b in breaks if "values" in b][0]
    assert holiday["values"] == ["2026-11-04 09:30"]
    assert holiday["dvalue"] == 6.5 * 3600 * 1000


def test_pane_title_is_a_plotly_title_with_room_reserved(synthetic_indicators_df):
    from ui.chart_figures import pane_title

    tf = TIMEFRAMES["1D"]
    title = pane_title("1D", pane_stats(synthetic_indicators_df))
    fig = build_chart(visible_slice(synthetic_indicators_df, tf), tf, title=title)
    assert "<b>1D</b>" in fig.layout.title.text
    assert fig.layout.margin.t >= 30  # space reserved above the plot
    assert fig.layout.legend.yanchor == "top"  # legend inside the plot, not over the title


# ── Saved watchlist (ui/watchlist_store.py) ─────────────────────────────────

import json  # noqa: E402

import config.settings as _settings  # noqa: E402
from ui.watchlist_store import (  # noqa: E402
    load_watchlist, parse_tickers, save_watchlist, watchlist_path,
)


def test_watchlist_file_is_in_the_isolated_test_storage():
    # The autouse _isolate_storage fixture repoints settings.STORAGE_DIR; the
    # path is resolved at call time, so tests never touch the real storage/.
    from pathlib import Path

    real_storage = (Path(__file__).resolve().parent.parent / "storage").resolve()
    assert watchlist_path().parent == Path(_settings.STORAGE_DIR)
    assert real_storage not in watchlist_path().resolve().parents


def test_no_saved_file_gives_the_default():
    assert not watchlist_path().exists()
    assert load_watchlist() == list(_settings.DEFAULT_WATCHLIST)


def test_save_then_load_round_trip_keeps_order():
    assert save_watchlist(["fxaix", "SPY", "kstr"])
    assert load_watchlist() == ["FXAIX", "SPY", "KSTR"]
    data = json.loads(watchlist_path().read_text())
    assert data["tickers"] == ["FXAIX", "SPY", "KSTR"] and "updated_at" in data
    assert not watchlist_path().with_suffix(".json.tmp").exists()


def test_parse_cleans_text_and_keeps_yahoo_symbols():
    raw = " spy, aapl\nSPY,, brk-b, ^vix, es=f, not a ticker!, "
    assert parse_tickers(raw) == ["SPY", "AAPL", "BRK-B", "^VIX", "ES=F"]


def test_corrupt_or_empty_file_falls_back_without_raising():
    path = watchlist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    assert load_watchlist() == list(_settings.DEFAULT_WATCHLIST)
    path.write_text(json.dumps({"tickers": []}))
    assert load_watchlist() == list(_settings.DEFAULT_WATCHLIST)
    path.write_text(json.dumps({"tickers": "SPY"}))  # wrong type
    assert isinstance(load_watchlist(), list)


def test_a_bare_list_is_accepted_for_hand_edits():
    path = watchlist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('["nvda", "tsla"]')
    assert load_watchlist() == ["NVDA", "TSLA"]


def test_failed_save_returns_false(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")  # a file where the folder should be
    assert save_watchlist(["SPY"], path=blocker / "watchlist.json") is False
