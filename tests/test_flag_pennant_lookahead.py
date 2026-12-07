"""
Tests for the no-look-ahead rule in analysis/flag_pennant_detection.py.

A flag's pole tip is a zigzag swing, and the zigzag only confirms a swing once
price has moved more than one ATR away from it. A breakout close that happens
before that confirmation bar could not have been recognized as a breakout of
the pattern at the time, so a backtest must not enter on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.flag_pennant_detection import _detect_poles, _find_breakout


def _flat_resistance_pattern(tip_confirmed_index: int) -> dict:
    """A bull pattern whose upper line is flat at 100 (log space, slope 0)."""
    return {
        "direction": "bull",
        "pole_tip_index": 0,
        "pole_tip_confirmed_index": tip_confirmed_index,
        "flag_start_index": 0,
        "flag_end_index": 5,
        "flag_width": 5,               # breakout window = bars 6..10
        "upper_slope": 0.0,
        "upper_intercept": float(np.log(100.0)),
        "lower_slope": 0.0,
        "lower_intercept": float(np.log(90.0)),
        "breakout_index": None,
        "breakout_price": None,
        "breakout_confirmed": False,
    }


def _closes_df(closes):
    idx = pd.date_range("2026-01-05", periods=len(closes), freq="B")
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": c, "High": c + 0.1, "Low": c - 0.1, "Close": c,
                         "Volume": np.full(len(c), 1_000_000)}, index=idx)


# Bar 6 breaks above 100; bar 9 is also above 100.
CLOSES = [95, 96, 97, 96, 97, 96, 101, 99, 99, 102, 99, 99]


def test_breakout_found_immediately_when_tip_already_confirmed():
    out = _find_breakout(_closes_df(CLOSES), _flat_resistance_pattern(tip_confirmed_index=3))
    assert out is not None
    assert out["breakout_index"] == 6


def test_breakout_before_tip_confirmation_is_not_counted():
    """Bar 6's close is above the line, but the tip isn't confirmed until bar 7."""
    out = _find_breakout(_closes_df(CLOSES), _flat_resistance_pattern(tip_confirmed_index=7))
    assert out is not None
    assert out["breakout_index"] == 9, "must take the first knowable breakout, not bar 6"
    assert out["breakout_price"] == pytest.approx(102.0)


def test_tip_confirmed_after_breakout_window_means_no_pattern():
    out = _find_breakout(_closes_df(CLOSES), _flat_resistance_pattern(tip_confirmed_index=12))
    assert out is None


def test_poles_carry_the_tip_confirmation_bar():
    swings = [
        {"type": "low", "index": 2, "price": 100.0, "confirmed_index": 4},
        {"type": "high", "index": 10, "price": 110.0, "confirmed_index": 14},
    ]
    poles = _detect_poles(swings, min_pole_pct=0.05)
    assert len(poles) == 1
    assert poles[0]["pole_tip_index"] == 10
    assert poles[0]["pole_tip_confirmed_index"] == 14
