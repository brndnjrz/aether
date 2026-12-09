"""Strategy modules: SPY-ORB-01, SPY-TREND-01/02, SPY-ORBC-v1 adapter. Synthetic data only."""
from datetime import time

import numpy as np
import pandas as pd
import pytest

from analysis.indicators import calculate_indicators
from analysis.strategies import orb_5m, orbc_adapter, trend_breakout
from tests.conftest import make_intraday_history

TZ = "America/New_York"


def _day(date, bars, step=0.0, first_open=None, first_close=None, base=100.0):
    """78 five-minute RTH bars; optional custom first candle; then a steady drift of `step` per bar."""
    idx = pd.date_range(pd.Timestamp(f"{date} 09:30", tz=TZ), periods=bars, freq="5min")
    closes = base + step * np.arange(bars)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    if first_open is not None:
        opens[0], closes[0] = first_open, first_close
        closes[1:] = first_close + step * np.arange(1, bars)
        opens[1:] = closes[:-1]
    high = np.maximum(opens, closes) + 0.02
    low = np.minimum(opens, closes) - 0.02
    return pd.DataFrame({"Open": opens, "High": high, "Low": low, "Close": closes, "Volume": 1_000_000}, index=idx)


# ── SPY-ORB-01 ────────────────────────────────────────────────────────────

def test_orb_bullish_first_candle_goes_long_and_hits_10r():
    df = _day("2026-07-07", 78, step=0.10, first_open=100.0, first_close=100.2)
    (t,) = orb_5m.find_trades(df)
    assert t["direction"] == "long" and t["entry_price"] == pytest.approx(100.2)
    assert t["initial_stop"] == pytest.approx(99.98)        # first candle low
    assert t["exit_reason"] == "target" and t["r"] == pytest.approx(10.0)
    assert t["entry_time"].time() == time(9, 35)           # decision at the candle's close
    assert t["r_short"] < 0


def test_orb_doji_first_candle_is_skipped():
    df = _day("2026-07-07", 78, step=0.1, first_open=100.0, first_close=100.0)
    assert orb_5m.find_trades(df) == []


def test_orb_bearish_first_candle_goes_short_and_stops_out():
    df = _day("2026-07-07", 78, step=0.05, first_open=100.2, first_close=100.0)
    (t,) = orb_5m.find_trades(df)
    assert t["direction"] == "short" and t["exit_reason"] == "stop" and t["r"] == pytest.approx(-1.0)


def test_orb_skips_market_holidays():
    df = _day("2026-07-03", 78, step=0.1, first_open=100.0, first_close=100.2)   # observed July 4th
    assert orb_5m.find_trades(df) == []


# ── SPY-TREND-01 / 02 ─────────────────────────────────────────────────────

def _trend_history():
    """20 quiet random-walk sessions, then a strong steady uptrend day."""
    quiet = make_intraday_history(n_sessions=20, bars_per_session=78, interval_minutes=5,
                                  start_date="2026-06-01", daily_vol=0.004)
    last = quiet["Close"].iloc[-1]
    trend = _day("2026-06-29", 78, step=last * 0.0009, base=last)
    return pd.concat([quiet, trend])


def test_trend_breakout_takes_the_uptrend_day_within_the_window():
    trades = trend_breakout.find_trades(_trend_history(), trend_breakout.TREND_01)
    day = [t for t in trades if t["session"] == "2026-06-29"]
    assert day and all(t["direction"] == "long" for t in day)
    for t in trades:
        assert time(9, 40) <= t["entry_time"].time() <= time(15, 0)
        assert t["exit_time"].time() <= time(15, 50)   # bar starting 15:50 ends 15:55


def test_trend_positions_never_overlap():
    trades = trend_breakout.find_trades(_trend_history(), trend_breakout.TREND_01)
    by_day = {}
    for t in trades:
        by_day.setdefault(t["session"], []).append(t)
    for ts in by_day.values():
        for a, b in zip(ts, ts[1:]):
            assert b["entry_pos"] > a["exit_pos"]


def test_trend_02_never_uses_a_trailing_stop():
    trades = trend_breakout.find_trades(_trend_history(), trend_breakout.TREND_02)
    assert trades and all(t["exit_reason"] != "trail_stop" for t in trades)
    assert {t["strategy"] for t in trades} == {"SPY-TREND-02"}


def test_trend_features_have_no_look_ahead():
    """Indicators at a bar must not change when later bars are removed."""
    hist = _trend_history()
    full = trend_breakout.add_features(hist)
    cut = 1500
    partial = trend_breakout.add_features(hist.iloc[: cut + 1])
    cols = ["ma", "ma_rising", "prior_high", "prior_low", "er", "avg_range", "noise_upper", "noise_lower"]
    pd.testing.assert_series_equal(full[cols].iloc[cut], partial[cols].iloc[cut], check_names=False)


def test_trend_needs_14_prior_sessions_for_the_noise_band():
    short = make_intraday_history(n_sessions=10, bars_per_session=78, interval_minutes=5, start_date="2026-06-01")
    assert trend_breakout.find_trades(short) == []


# ── SPY-ORBC-v1 adapter ───────────────────────────────────────────────────

def test_orbc_adapter_matches_orbc_and_harness_reproduces_it():
    df = calculate_indicators(make_intraday_history(n_sessions=30, bars_per_session=78, interval_minutes=5,
                                                    start_date="2026-05-04", seed=7, daily_vol=0.012))
    trades = orbc_adapter.find_trades(df)
    assert trades, "synthetic history should produce ORBC signals"
    for t in trades:
        # The harness simulator, run in the trade's own direction, must reproduce ORBC's outcome.
        own = t["r_long"] if t["direction"] == "long" else t["r_short"]
        assert own == pytest.approx(t["r"], abs=1e-3)
        assert t["strategy"] == "SPY-ORBC-v1"
