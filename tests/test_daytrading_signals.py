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
    (DT_VOL_LOW_RATIO - 0.1, "neutral"),
    (1.0, "neutral"),
    (float("nan"), "neutral"),
])
def test_volume_bands_on_a_rising_bar(ratio, direction):
    assert volume_signal(ratio, bar_open=100, bar_close=101)["direction"] == direction


def test_heavy_volume_on_a_falling_bar_is_bearish():
    out = volume_signal(DT_VOL_STRONG_RATIO + 1, bar_open=101, bar_close=100)
    assert out["direction"] == "bear"
    assert "sellers" in out["note"]


def test_heavy_volume_without_bar_direction_is_neutral():
    assert volume_signal(DT_VOL_STRONG_RATIO + 1)["direction"] == "neutral"
    assert volume_signal(DT_VOL_STRONG_RATIO + 1, bar_open=100, bar_close=100)["direction"] == "neutral"


def test_thin_volume_is_not_bearish():
    assert volume_signal(DT_VOL_LOW_RATIO - 0.1, bar_open=101, bar_close=100)["direction"] == "neutral"


def test_volume_value_names_its_baseline():
    assert volume_signal(1.2, baseline="same-time avg")["value"] == "1.2x same-time avg"


def test_closing_bar_is_normal_against_its_own_time_of_day():
    """The last bar of every session is the busiest; same-time baseline must not call it a surge."""
    from analysis.daytrading_signals import add_volume_baseline, volume_ratio_for_card
    from tests.conftest import make_intraday_history

    df = make_intraday_history(n_sessions=15, bars_per_session=78, interval_minutes=5)
    df["Volume"] = 1_000_000
    closing = df.index.strftime("%H:%M") == df.index[77].strftime("%H:%M")
    df.loc[closing, "Volume"] = 5_000_000  # every session's last bar is 5x the rest
    from analysis.indicators import calculate_indicators

    out = add_volume_baseline(calculate_indicators(df))
    last = out.iloc[-1]
    assert last["vol_ratio"] > 2           # the old 20-bar ratio calls it a surge
    pick = volume_ratio_for_card(last)
    assert pick["baseline"] == "same-time avg"
    assert abs(pick["ratio"] - 1.0) < 1e-9  # against its own clock time it's normal


def test_volume_ratio_falls_back_to_rolling_without_history():
    from analysis.daytrading_signals import volume_ratio_for_card

    assert volume_ratio_for_card({"vol_tod_ratio": float("nan"), "vol_ratio": 1.7}) == {"ratio": 1.7, "baseline": "20-bar avg"}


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
