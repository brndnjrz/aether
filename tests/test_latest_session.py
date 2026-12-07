"""
Tests for data.price_data.latest_session and the warm-up it enables on the
Day Trading page: indicators computed over several sessions, then trimmed to
the latest one, are populated from the session's first bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.indicators import calculate_indicators
from data.price_data import latest_session
from tests.conftest import make_intraday_session


def _sessions(dates, bars=26, tz="America/New_York"):
    frames = []
    rng = np.random.default_rng(0)
    for d in dates:
        closes = 100 + np.cumsum(rng.normal(0, 0.2, bars))
        frames.append(make_intraday_session(list(closes), date=d, interval_minutes=15, tz=tz))
    return pd.concat(frames)


DATES = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]


def test_latest_session_keeps_only_the_last_new_york_date():
    df = _sessions(DATES)
    out = latest_session(df)
    assert len(out) == 26
    assert set(out.index.date) == {pd.Timestamp("2026-12-04").date()}
    assert out.index[0].strftime("%H:%M") == "09:30"


def test_latest_session_uses_new_york_dates_for_a_utc_index():
    """15:45 ET is 20:45 UTC (same date), but the date split must be done in ET regardless."""
    df = _sessions(DATES)
    utc = df.copy()
    utc.index = utc.index.tz_convert("UTC")
    assert len(latest_session(utc)) == len(latest_session(df))


def test_latest_session_treats_a_naive_index_as_new_york():
    df = _sessions(DATES)
    naive = df.copy()
    naive.index = naive.index.tz_localize(None)
    assert len(latest_session(naive)) == 26


def test_latest_session_passes_through_empty_and_none():
    assert latest_session(None) is None
    empty = pd.DataFrame(columns=["Close"])
    assert latest_session(empty) is empty


def test_indicators_warmed_over_prior_sessions_are_populated_at_the_open():
    """The Day Trading bug: with only today's bars, RSI/MACD/vol_sma_20 were NaN until mid-session."""
    multi = latest_session(calculate_indicators(_sessions(DATES)))
    first = multi.iloc[0]
    for col in ("RSI", "MACD", "MACD_signal", "vol_sma_20", "EMA_20"):
        assert pd.notna(first[col]), f"{col} should be warm at 09:30"

    today_only = calculate_indicators(_sessions(DATES[-1:]))
    assert pd.isna(today_only.iloc[0]["RSI"]), "sanity: one session alone is still cold at the open"
