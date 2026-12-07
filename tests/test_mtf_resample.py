"""
Tests for analysis/mtf_strategy.resample_to_4h — bucket layout and completion
times. Both were wrong before: buckets shifted by an hour across a daylight
saving change, and a bucket was treated as final at label + 4h even though its
last 1h bar closes 30 minutes later (look-ahead in backtest_setup).
"""
from __future__ import annotations

import pandas as pd
import pytest

from analysis.indicators import calculate_indicators
from analysis.mtf_strategy import resample_to_4h

ET = "America/New_York"
HOURS = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]


def _hourly(days, tz=ET):
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d} {h}", tz=ET) for d in days for h in HOURS])
    if tz is None:
        idx = idx.tz_localize(None)
    elif tz != ET:
        idx = idx.tz_convert(tz)
    n = len(idx)
    close = pd.Series(range(n), dtype=float).to_numpy() + 100
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                         "Volume": [1000] * n}, index=idx)


def _labels_by_day(out):
    by_day = {}
    for t in out.index:
        by_day.setdefault(t.strftime("%Y-%m-%d"), []).append(t.strftime("%H:%M"))
    return by_day


def test_buckets_do_not_shift_across_daylight_saving_change():
    # DST ended 2026-11-01. Before the fix, Nov 2/3 became 07:00/11:00/15:00.
    out = resample_to_4h(_hourly(["2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03"]))
    for day, labels in _labels_by_day(out).items():
        assert labels == ["08:00", "12:00"], f"{day} buckets drifted: {labels}"


def test_complete_at_is_when_the_last_hourly_bar_closes():
    out = resample_to_4h(_hourly(["2026-11-02"]))
    morning, afternoon = out.iloc[0], out.iloc[1]
    # 08:00 bucket = 09:30, 10:30, 11:30 bars -> final when 11:30 closes at 12:30.
    assert morning["complete_at"] == pd.Timestamp("2026-11-02 12:30", tz=ET)
    assert afternoon["complete_at"] == pd.Timestamp("2026-11-02 16:30", tz=ET)
    # The old rule (label + 4h = 12:00) was 30 minutes early.
    assert morning["complete_at"] > out.index[0] + pd.Timedelta(hours=4)


def test_backtest_filter_excludes_a_bucket_until_its_last_bar_closes():
    out = resample_to_4h(_hourly(["2026-11-02"]))
    at_1215 = out[out["complete_at"] <= pd.Timestamp("2026-11-02 12:15", tz=ET)]
    at_1230 = out[out["complete_at"] <= pd.Timestamp("2026-11-02 12:30", tz=ET)]
    assert len(at_1215) == 0, "at 12:15 the 11:30 bar hasn't closed, so the 08:00 bucket isn't known"
    assert len(at_1230) == 1


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_same_buckets_for_naive_and_utc_input(tz):
    days = ["2026-10-30", "2026-11-02"]
    ref = resample_to_4h(_hourly(days))
    other = resample_to_4h(_hourly(days, tz=tz))
    assert list(other.index) == list(ref.index)
    assert list(other["complete_at"]) == list(ref["complete_at"])
    assert other["Close"].tolist() == ref["Close"].tolist()


def test_complete_at_survives_calculate_indicators():
    """backtest_setup runs calculate_indicators on the 4H frame before filtering on complete_at."""
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-10-01", periods=10)]
    out = calculate_indicators(resample_to_4h(_hourly(days)))
    assert "complete_at" in out.columns
    assert out["complete_at"].notna().all()
