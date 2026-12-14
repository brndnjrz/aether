"""analysis/patterns.py: original rules (defaults) and the optional engulfing filters."""
import pandas as pd
import pytest

from analysis.patterns import CandleFilters, detect_candlestick_pattern
from analysis.trendlines import detect_swing_points


def _frame(bars):
    """bars: list of (open, high, low, close)."""
    idx = pd.date_range("2026-07-06 09:30", periods=len(bars), freq="5min", tz="America/New_York")
    return pd.DataFrame(bars, columns=["Open", "High", "Low", "Close"], index=idx).assign(Volume=1_000)


FILLER = [(100, 101, 99, 100.5)] * 3


# ── Original rules are unchanged by default ──────────────────────────────

def test_bullish_engulfing_default_counts_ties():
    df = _frame(FILLER + [(101, 101.2, 99.8, 100.0), (100.0, 101.3, 99.9, 101.0)])  # open == prior close, close == prior open
    assert detect_candlestick_pattern(df)["name"] == "Bullish Engulfing"
    assert detect_candlestick_pattern(df, CandleFilters())["name"] == "Bullish Engulfing"


def test_other_patterns_unchanged():
    doji = _frame(FILLER + [(100, 101, 99, 100.5), (100.0, 101.0, 99.0, 100.05)])
    assert detect_candlestick_pattern(doji)["name"] == "Doji"
    inside = _frame(FILLER + [(100, 102, 98, 101), (100.5, 101.5, 99.5, 101.2)])
    assert detect_candlestick_pattern(inside)["name"] == "Inside Bar"


def test_too_few_bars_returns_none():
    assert detect_candlestick_pattern(_frame(FILLER)) is None


# ── Strict engulfing ─────────────────────────────────────────────────────

def test_strict_engulfing_rejects_ties_and_falls_through():
    df = _frame(FILLER + [(101, 101.2, 99.8, 100.0), (100.0, 101.3, 99.9, 101.0)])
    out = detect_candlestick_pattern(df, CandleFilters(strict_engulfing=True))
    assert out is None or out["name"] != "Bullish Engulfing"


def test_strict_engulfing_accepts_a_true_engulf():
    df = _frame(FILLER + [(101, 101.2, 99.8, 100.0), (99.9, 101.3, 99.8, 101.1)])
    out = detect_candlestick_pattern(df, CandleFilters(strict_engulfing=True))
    assert out["name"] == "Bullish Engulfing"
    assert "extra engulfing filters" in out["note"]


# ── Prior move ───────────────────────────────────────────────────────────

def _engulf_after(closes_before):
    bars = [(c + 0.2, c + 0.4, c - 0.4, c) for c in closes_before]
    last = closes_before[-1]
    bars += [(last + 1.0, last + 1.1, last - 0.1, last), (last - 0.1, last + 1.3, last - 0.2, last + 1.2)]
    return _frame(bars)


def test_prior_move_requires_a_decline_for_a_bullish_engulf():
    falling = _engulf_after([106, 105, 104, 103, 102, 101])
    rising = _engulf_after([95, 96, 97, 98, 99, 100])
    f = CandleFilters(require_prior_move=True, prior_move_bars=5)
    assert detect_candlestick_pattern(falling, f)["name"] == "Bullish Engulfing"
    out = detect_candlestick_pattern(rising, f)
    assert out is None or out["name"] != "Bullish Engulfing"


# ── Minimum body ─────────────────────────────────────────────────────────

def test_min_body_filters_tiny_engulfing_candles():
    bars = [(100, 102, 98, 100.5)] * 16 + [(100.30, 100.4, 100.1, 100.20), (100.19, 100.40, 100.1, 100.31)]
    df = _frame(bars)
    assert detect_candlestick_pattern(df)["name"] == "Bullish Engulfing"
    out = detect_candlestick_pattern(df, CandleFilters(min_body_atr=0.5))
    assert out is None or out["name"] != "Bullish Engulfing"


# ── Location (swing level) ───────────────────────────────────────────────

def _decline_rally_pullback(engulf_low_offset):
    """20-bar decline, 4-bar rally (confirms a swing low), 3-bar pullback, bearish bar, bullish engulf."""
    bars = []
    c = 120.0
    for _ in range(20):
        bars.append((c + 0.5, c + 0.75, c - 0.25, c))
        c -= 1.0
    for _ in range(4):
        bars.append((c, c + 1.75, c - 0.25, c + 1.5))
        c += 1.5
    swing_low = min(b[2] for b in bars)   # the lowest low so far (the first rally bar dips lowest)
    for _ in range(3):
        bars.append((c, c + 0.25, c - 0.75, c - 0.5))
        c -= 0.5
    base = swing_low + engulf_low_offset
    bars.append((base + 1.0, base + 1.1, base + 0.2, base + 0.3))     # bearish
    bars.append((base + 0.25, base + 1.4, base, base + 1.3))          # bullish engulf, low = base
    return _frame(bars), swing_low


def test_location_filter_keeps_an_engulf_at_the_swing_low():
    df, swing_low = _decline_rally_pullback(engulf_low_offset=0.2)
    lows = [s for s in detect_swing_points(df) if s["type"] == "low" and s["confirmed_index"] < len(df) - 1]
    assert lows and lows[-1]["price"] == pytest.approx(swing_low)
    out = detect_candlestick_pattern(df, CandleFilters(at_swing_level=True, level_atr=0.5))
    assert out["name"] == "Bullish Engulfing"


def test_location_filter_drops_an_engulf_far_above_the_swing_low():
    df, _ = _decline_rally_pullback(engulf_low_offset=6.0)
    assert detect_candlestick_pattern(df)["name"] == "Bullish Engulfing"
    out = detect_candlestick_pattern(df, CandleFilters(at_swing_level=True, level_atr=0.5))
    assert out is None or out["name"] != "Bullish Engulfing"


def test_location_filter_needs_a_confirmed_swing():
    df = _frame([(100, 101, 99, 100.5)] * 3 + [(101, 101.2, 99.8, 100.0), (99.9, 101.3, 99.8, 101.1)])
    out = detect_candlestick_pattern(df, CandleFilters(at_swing_level=True))
    assert out is None or out["name"] != "Bullish Engulfing"


# ── Context frame ────────────────────────────────────────────────────────

def test_filters_read_the_context_frame_when_it_ends_at_the_same_bar():
    full, _ = _decline_rally_pullback(engulf_low_offset=0.2)
    session = full.iloc[-5:]   # like the Day Trading page's trimmed frame: too short for swings
    f = CandleFilters(at_swing_level=True, level_atr=0.5)
    without = detect_candlestick_pattern(session, f)
    assert without is None or without["name"] != "Bullish Engulfing"
    assert detect_candlestick_pattern(session, f, context=full)["name"] == "Bullish Engulfing"


def test_context_ending_at_another_bar_is_ignored():
    full, _ = _decline_rally_pullback(engulf_low_offset=0.2)
    session = full.iloc[-5:]
    f = CandleFilters(at_swing_level=True, level_atr=0.5)
    out = detect_candlestick_pattern(session, f, context=full.iloc[:-1])
    assert out is None or out["name"] != "Bullish Engulfing"
