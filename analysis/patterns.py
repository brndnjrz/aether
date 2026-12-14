"""
Candlestick pattern detectors — deterministic geometric rules on OHLCV bars.
Ported from docs/Identifying-Chart-Patterns.md (Fidelity/Kirkpatrick reference).
No ML, no external data — pure price-action geometry, same category as the
app's other rule-based signals (VWAP deviation, momentum count, trend alignment).

Optional engulfing filters (CandleFilters, all off by default, so the default
result is unchanged): strict engulfing (no ties), a prior move against the
pattern, a minimum body in ATR, and a location filter (the pattern must form
near or beyond the last swing low/high confirmed BEFORE the latest bar).
They mirror tradingview/pine/indicators/candlestick_patterns.pine exactly, so the
Day Trading card and the TradingView indicator agree when set the same way.
"""
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)

DOJI_BODY_RATIO = 0.1
ATR_PERIOD = 14   # Aether's ATR: plain 14-bar mean of true range (analysis/indicators.py)


@dataclass(frozen=True)
class CandleFilters:
    """Engulfing filters. Every field at its default = the original rules."""
    strict_engulfing: bool = False     # open/close must be strictly beyond the prior body
    require_prior_move: bool = False   # bullish only after a decline, bearish only after a rise
    prior_move_bars: int = 5           # prior close vs the close this many bars before the latest bar
    min_body_atr: float = 0.0          # body >= this x ATR(14); 0 = off
    at_swing_level: bool = False       # near/beyond the last confirmed swing low (bull) / high (bear)
    level_atr: float = 0.5             # "near" = within this x ATR of the swing level
    swing_atr_lookback: int = 14       # trendlines.SWING_ATR_LOOKBACK

    @property
    def active(self) -> bool:
        return (self.strict_engulfing or self.require_prior_move or self.min_body_atr > 0
                or self.at_swing_level)


def filters_from_settings() -> CandleFilters:
    """The CANDLE_* values in config/settings.py."""
    from config import settings as s

    return CandleFilters(
        strict_engulfing=s.CANDLE_STRICT_ENGULFING,
        require_prior_move=s.CANDLE_REQUIRE_PRIOR_MOVE,
        prior_move_bars=s.CANDLE_PRIOR_MOVE_BARS,
        min_body_atr=s.CANDLE_MIN_BODY_ATR,
        at_swing_level=s.CANDLE_AT_SWING_LEVEL,
        level_atr=s.CANDLE_LEVEL_ATR,
    )


def _is_doji(open_: float, high: float, low: float, close: float) -> bool:
    full_range = high - low
    if full_range <= 0:
        return False
    return abs(close - open_) / full_range <= DOJI_BODY_RATIO


def _is_bullish_engulfing(prev_open: float, prev_close: float, open_: float, close: float,
                          strict: bool = False) -> bool:
    prev_bearish = prev_close < prev_open
    curr_bullish = close > open_
    if strict:
        engulfs = open_ < prev_close and close > prev_open
    else:
        engulfs = open_ <= prev_close and close >= prev_open
    return prev_bearish and curr_bullish and engulfs


def _is_bearish_engulfing(prev_open: float, prev_close: float, open_: float, close: float,
                          strict: bool = False) -> bool:
    prev_bullish = prev_close > prev_open
    curr_bearish = close < open_
    if strict:
        engulfs = open_ > prev_close and close < prev_open
    else:
        engulfs = open_ >= prev_close and close <= prev_open
    return prev_bullish and curr_bearish and engulfs


def _is_inside_bar(prev_high: float, prev_low: float, high: float, low: float) -> bool:
    return high <= prev_high and low >= prev_low


def _is_nr4(ranges: list) -> bool:
    """ranges: last 4 bar ranges (High-Low), most recent last."""
    if len(ranges) < 4:
        return False
    return ranges[-1] < min(ranges[:-1])


def _latest_atr(df: pd.DataFrame, period: int) -> Optional[float]:
    """Mean true range of the `period` bars ending at the latest bar (Aether / Pine ta.sma(ta.tr(true)))."""
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]   # first bar: no prior close (Pine ta.tr(true))
    value = tr.rolling(period).mean().iloc[-1]
    return None if pd.isna(value) else float(value)


def _last_confirmed_swings(df: pd.DataFrame, atr_lookback: int) -> Dict[str, Optional[float]]:
    """
    Price of the most recent swing high and low confirmed BEFORE the latest bar
    (confirmed_index <= len(df) - 2), from trendlines.detect_swing_points.
    A swing confirmed on the latest bar itself isn't used, same as the Pine script.
    """
    from analysis.trendlines import detect_swing_points

    last_i = len(df) - 1
    out: Dict[str, Optional[float]] = {"high": None, "low": None}
    for sw in detect_swing_points(df, atr_lookback=atr_lookback):
        if sw["confirmed_index"] < last_i:
            out[sw["type"]] = float(sw["price"])
    return out


def _engulfing_filters_pass(df: pd.DataFrame, direction: str, filters: CandleFilters) -> bool:
    """
    Extra conditions on an engulfing candle at the latest bar of `df`. All must hold.
    `df` here is the context frame: the longest history available, ending at the pattern bar.
    """
    last = df.iloc[-1]
    sign = 1 if direction == "bull" else -1

    if filters.require_prior_move:
        k = filters.prior_move_bars
        if len(df) < k + 1:
            return False
        prior_close = float(df["Close"].iloc[-2])
        ref_close = float(df["Close"].iloc[-1 - k])
        # Bullish: prior close below the close k bars ago (a decline into the pattern).
        if not (prior_close - ref_close) * sign < 0:
            return False

    if filters.min_body_atr > 0:
        atr = _latest_atr(df, ATR_PERIOD)
        if atr is None or abs(float(last["Close"]) - float(last["Open"])) < filters.min_body_atr * atr:
            return False

    if filters.at_swing_level:
        swings = _last_confirmed_swings(df, filters.swing_atr_lookback)
        atr = _latest_atr(df, filters.swing_atr_lookback)
        level = swings["low"] if direction == "bull" else swings["high"]
        if level is None or atr is None:
            return False
        if direction == "bull" and not float(last["Low"]) <= level + filters.level_atr * atr:
            return False
        if direction == "bear" and not float(last["High"]) >= level - filters.level_atr * atr:
            return False

    return True


def detect_candlestick_pattern(
    df: pd.DataFrame,
    filters: Optional[CandleFilters] = None,
    context: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, Any]]:
    """
    Detect the most relevant candlestick pattern on the latest bar of `df`.
    Checked in priority order: Engulfing (most decisive), Doji, Inside Bar, NR4
    (both volatility-contraction setups). Returns None if no pattern matches,
    else {"name": str, "direction": "bull"|"bear"|"neutral", "note": str}.

    `filters` (optional) tightens the engulfing rules; see CandleFilters. With
    None or all-default filters the result is the original one. A filtered-out
    engulfing falls through to Doji / Inside Bar / NR4, same as the Pine script.

    `context` (optional): a longer frame ending at the same bar, used only by the
    filters (swing levels, ATR, prior move). The Day Trading page trims 5m/15m to
    today's session, which is too short for swings early in the day; the TradingView
    indicator sees the whole chart. Passing the untrimmed frame keeps them in step.
    Ignored (with a log line) if it doesn't end at the same bar as `df`.
    """
    if df is None or len(df) < 4:
        logger.warning(f"detect_candlestick_pattern: not enough bars to detect a pattern (len={0 if df is None else len(df)}).")
        return None

    filters = filters or CandleFilters()
    ctx = df
    if context is not None and len(context) and context.index[-1] == df.index[-1]:
        ctx = context
    elif context is not None:
        logger.info("detect_candlestick_pattern: context frame ends at a different bar; filters use df")
    last = df.iloc[-1]
    prev = df.iloc[-2]

    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    po, pc = float(prev["Open"]), float(prev["Close"])
    ph, pl = float(prev["High"]), float(prev["Low"])
    note_suffix = " (passed the extra engulfing filters)" if filters.active else ""

    if _is_bullish_engulfing(po, pc, o, c, filters.strict_engulfing) and _engulfing_filters_pass(ctx, "bull", filters):
        pattern = {
            "name": "Bullish Engulfing", "direction": "bull",
            "note": "Prior bearish candle fully engulfed by today's bullish candle — buyers took control" + note_suffix,
        }
        logger.debug(f"detect_candlestick_pattern: found {pattern['name']} ({pattern['direction']})")
        return pattern
    if _is_bearish_engulfing(po, pc, o, c, filters.strict_engulfing) and _engulfing_filters_pass(ctx, "bear", filters):
        pattern = {
            "name": "Bearish Engulfing", "direction": "bear",
            "note": "Prior bullish candle fully engulfed by today's bearish candle — sellers took control" + note_suffix,
        }
        logger.debug(f"detect_candlestick_pattern: found {pattern['name']} ({pattern['direction']})")
        return pattern

    if _is_doji(o, h, l, c):
        pattern = {
            "name": "Doji", "direction": "neutral",
            "note": "Open ≈ close — indecision, possible warning of a trend change",
        }
        logger.debug(f"detect_candlestick_pattern: found {pattern['name']} ({pattern['direction']})")
        return pattern

    if _is_inside_bar(ph, pl, h, l):
        pattern = {
            "name": "Inside Bar", "direction": "neutral",
            "note": "Today's range is inside yesterday's — volatility contraction, watch for a breakout",
        }
        logger.debug(f"detect_candlestick_pattern: found {pattern['name']} ({pattern['direction']})")
        return pattern

    ranges = (df["High"] - df["Low"]).tail(4).tolist()
    if _is_nr4(ranges):
        pattern = {
            "name": "NR4", "direction": "neutral",
            "note": "Narrowest range of the last 4 bars — coiling before a potential breakout",
        }
        logger.debug(f"detect_candlestick_pattern: found {pattern['name']} ({pattern['direction']})")
        return pattern

    logger.debug("detect_candlestick_pattern: no pattern matched on the latest bar.")
    return None
