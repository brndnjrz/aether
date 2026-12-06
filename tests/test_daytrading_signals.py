"""
Day Trading signal cards (analysis/daytrading_signals.py).

Thresholds come from config/settings.py, so tests read them rather than
hardcoding the numbers.
"""
import pytest

from analysis.daytrading_signals import (
    momentum_signal,
    trend_alignment_signal,
    volume_signal,
    vwap_signal,
)
from config.settings import (
    DT_VOL_ABOVE_AVG_RATIO,
    DT_VOL_LOW_RATIO,
    DT_VOL_STRONG_RATIO,
    DT_VWAP_AT_PCT,
    DT_VWAP_EXTENDED_PCT,
)


# ── VWAP ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dev_pct, direction", [
    (DT_VWAP_EXTENDED_PCT + 0.5, "bear"),    # extended above: mean reversion
    (-(DT_VWAP_EXTENDED_PCT + 0.5), "bull"),  # extended below: bounce zone
    (DT_VWAP_AT_PCT / 2, "neutral"),          # at VWAP
    (1.0, "bull"),                            # above, not extended
    (-1.0, "bear"),                           # below, not extended
])
def test_vwap_bands(dev_pct, direction):
    vwap = 100.0
    out = vwap_signal(vwap * (1 + dev_pct / 100), vwap)
    assert out["direction"] == direction
    assert out["dev_pct"] == pytest.approx(dev_pct)


@pytest.mark.parametrize("vwap", [float("nan"), None, 0.0])
def test_missing_vwap_is_neutral_not_bearish(vwap):
    # A NaN VWAP used to fall through every comparison into "sellers in control".
    out = vwap_signal(100.0, vwap)
    assert out["direction"] == "neutral"
    assert out["dev_pct"] is None


# ── Momentum ─────────────────────────────────────────────────────────────────

def test_momentum_two_of_three_is_bullish():
    out = momentum_signal(price=101, rsi=60, macd=1.0, macd_signal=0.5, ema20=105)
    assert out["direction"] == "bull"
    assert out["value"] == "2/3 Bullish Signals"


def test_momentum_none_bullish_is_bearish():
    out = momentum_signal(price=99, rsi=40, macd=0.1, macd_signal=0.5, ema20=105)
    assert out["direction"] == "bear"


def test_momentum_skips_warming_up_inputs():
    out = momentum_signal(price=101, rsi=float("nan"), macd=1.0, macd_signal=0.5, ema20=100)
    assert out["value"] == "2/2 Bullish Signals"
    assert "RSI n/a" in out["note"]


def test_momentum_with_nothing_available_is_neutral():
    nan = float("nan")
    assert momentum_signal(100, nan, nan, nan, nan)["direction"] == "neutral"


# ── Volume ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ratio, direction", [
    (DT_VOL_STRONG_RATIO + 0.1, "bull"),
    (DT_VOL_ABOVE_AVG_RATIO + 0.1, "bull"),
    (DT_VOL_LOW_RATIO - 0.1, "bear"),
    (1.0, "neutral"),
    (float("nan"), "neutral"),
])
def test_volume_bands(ratio, direction):
    assert volume_signal(ratio)["direction"] == direction


# ── Trend alignment ──────────────────────────────────────────────────────────

def test_trend_all_four_above_is_aligned_up():
    out = trend_alignment_signal(110, 100, 100, 100, 100)
    assert out["direction"] == "bull"
    assert out["value"] == "All Timeframes Aligned ↑"


def test_trend_two_of_four_is_mixed():
    out = trend_alignment_signal(100, 90, 90, 110, 110)
    assert out["direction"] == "neutral"


def test_trend_skips_missing_average_instead_of_counting_it_bearish():
    # Short history: no 200-day average yet. Before, a missing MA counted as
    # "price below it", dragging the read bearish.
    out = trend_alignment_signal(110, 100, 100, float("nan"), 100)
    assert out["direction"] == "bull"
    assert out["value"] == "All Timeframes Aligned ↑"
    assert "200MA" in out["note"] and "skipped" in out["note"]


def test_trend_with_no_averages_is_neutral():
    nan = float("nan")
    assert trend_alignment_signal(100, nan, nan, nan, nan)["direction"] == "neutral"
