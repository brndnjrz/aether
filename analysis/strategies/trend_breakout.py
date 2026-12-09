"""
SPY-TREND-01 / SPY-TREND-02: intraday trend breakout.
Specs: docs/strategies/SPY-TREND-01.md and SPY-TREND-02.md (DRAFT until locked).

Entry (all on the signal bar's close): trend (close vs a rising/falling SMA),
8-bar breakout, Kaufman efficiency ratio above 0.4, outside the 14-session
time-of-day noise band, signal bar closing 09:40-15:00 ET. Exit: initial stop
2x average range, optional 3.5x trailing stop (TREND-01), time exit at the bar
ending 15:55 ET. One position at a time; re-entry allowed on a later bar.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from analysis.orbc_strategy import to_market_tz
from analysis.strategies.common import bar_close_times, bar_minutes, regular_sessions
from analysis.strategy_harness import both_direction_r, simulate_exit


@dataclass(frozen=True)
class TrendConfig:
    strategy_id: str = "SPY-TREND-01"
    ma_period: int = 50            # [proposed]
    ma_slope_bars: int = 5         # [proposed]
    breakout_bars: int = 8         # [source]
    er_period: int = 10            # [proposed]
    er_min: float = 0.4            # [source]
    noise_sessions: int = 14       # [source]
    range_period: int = 14         # [proposed]
    stop_mult: float = 2.0         # [source]
    trail_mult: Optional[float] = 3.5   # [source]; None = no trailing stop
    entry_start: time = time(9, 40)     # signal bar close, inclusive [source]
    entry_end: time = time(15, 0)       # [source]
    exit_time: time = time(15, 55)      # bar ending at this time [source]


TREND_01 = TrendConfig()
TREND_02 = replace(TREND_01, strategy_id="SPY-TREND-02", trail_mult=None)


def add_features(df: pd.DataFrame, config: TrendConfig = TREND_01) -> pd.DataFrame:
    """Indicator columns on the continuous series, in market time. No look-ahead."""
    out = to_market_tz(df).sort_index().copy()
    close, high, low = out["Close"], out["High"], out["Low"]

    out["ma"] = close.rolling(config.ma_period).mean()
    slope = out["ma"] - out["ma"].shift(config.ma_slope_bars)
    out["ma_rising"], out["ma_falling"] = slope > 0, slope < 0

    # Prior 8 bars only: shift(1) keeps the signal bar out of its own breakout level.
    out["prior_high"] = high.rolling(config.breakout_bars).max().shift(1)
    out["prior_low"] = low.rolling(config.breakout_bars).min().shift(1)

    change = (close - close.shift(config.er_period)).abs()
    path = close.diff().abs().rolling(config.er_period).sum()
    out["er"] = change / path.replace(0, np.nan)

    # Average range over the bars ending at the signal bar (known at its close).
    out["avg_range"] = (high - low).rolling(config.range_period).mean()

    # Noise band: same-clock-time average move from the session open over
    # strictly prior sessions; anchored on max/min(today's open, prior close).
    day = out.index.normalize()
    session_open = out.groupby(day)["Open"].transform("first")
    last_close = out.groupby(day)["Close"].last()
    prev_close = pd.Series(last_close.shift(1).to_numpy(), index=last_close.index).reindex(day).to_numpy()
    move = (close / session_open - 1).abs()
    clock = out.index.strftime("%H:%M")
    sigma = move.groupby(clock).transform(
        lambda s: s.shift(1).rolling(config.noise_sessions, min_periods=config.noise_sessions).mean()
    )
    hi_anchor = np.fmax(session_open.to_numpy(), prev_close)
    lo_anchor = np.fmin(session_open.to_numpy(), prev_close)
    out["noise_upper"] = hi_anchor * (1 + sigma)
    out["noise_lower"] = lo_anchor * (1 - sigma)
    return out


def _signal(row: pd.Series, config: TrendConfig) -> Optional[str]:
    needed = ("ma", "prior_high", "prior_low", "er", "avg_range", "noise_upper", "noise_lower")
    if any(pd.isna(row[k]) for k in needed) or not row["avg_range"] > 0:
        return None
    c = row["Close"]
    if row["er"] <= config.er_min:
        return None
    if c > row["ma"] and row["ma_rising"] and c > row["prior_high"] and c > row["noise_upper"]:
        return "long"
    if c < row["ma"] and row["ma_falling"] and c < row["prior_low"] and c < row["noise_lower"]:
        return "short"
    return None


def find_trades(df: pd.DataFrame, config: TrendConfig = TREND_01) -> List[Dict[str, Any]]:
    """Harness trade records for every session in `df` (finished 5-minute bars)."""
    feats = add_features(df, config)
    minutes = bar_minutes(feats)
    trades: List[Dict[str, Any]] = []
    for day, session in regular_sessions(feats):
        closes_at = list(bar_close_times(session, minutes))
        # Time exit: the bar that ends at exit_time, or the session's last bar (early closes).
        exit_pos = next((i for i, t in enumerate(closes_at) if t >= config.exit_time), len(session) - 1)
        pos = 0
        while pos < exit_pos:
            t = closes_at[pos]
            if not (config.entry_start <= t <= config.entry_end):
                pos += 1
                continue
            row = session.iloc[pos]
            direction = _signal(row, config)
            if direction is None:
                pos += 1
                continue
            entry, risk_unit = float(row["Close"]), float(row["avg_range"])
            stop_distance = config.stop_mult * risk_unit
            rules = {"trail_distance": config.trail_mult * risk_unit if config.trail_mult else None,
                     "exit_pos": exit_pos}
            ex = simulate_exit(session, pos, direction, entry, stop_distance, **rules)
            sign = 1 if direction == "long" else -1
            trades.append({
                "strategy": config.strategy_id, "session": day.date().isoformat(), "direction": direction,
                "entry_time": session.index[pos] + pd.Timedelta(minutes=minutes), "entry_pos": pos,
                "entry_price": entry, "initial_stop": entry - sign * stop_distance, "risk": stop_distance,
                "avg_range_at_entry": risk_unit, **ex,
                **both_direction_r(session, pos, entry, stop_distance, **rules),
            })
            pos = ex["exit_pos"] + 1   # one position at a time; re-entry on a later bar
    return trades
