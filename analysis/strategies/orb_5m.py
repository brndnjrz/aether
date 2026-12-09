"""
SPY-ORB-01: 5-minute opening range breakout, first-candle direction.
Spec: docs/strategies/SPY-ORB-01.md (DRAFT until locked).

Opening candle = the 09:30-09:35 bar. Its direction picks the trade (close >
open long, close < open short, equal: no trade). Entry at its close, stop at
its other extreme, target 10R, otherwise exit on the session's last bar. One
trade per session.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Any, Dict, List

import pandas as pd

from analysis.strategies.common import bar_minutes, regular_sessions
from analysis.strategy_harness import both_direction_r, simulate_exit

STRATEGY_ID = "SPY-ORB-01"


@dataclass(frozen=True)
class ORB5Config:
    target_r: float = 10.0
    min_risk: float = 0.01   # one tick; spec rule 8 [proposed]


def find_trades(df: pd.DataFrame, config: ORB5Config = ORB5Config()) -> List[Dict[str, Any]]:
    """Harness trade records for every session in `df` (finished 5-minute bars)."""
    trades: List[Dict[str, Any]] = []
    minutes = bar_minutes(df)
    for day, session in regular_sessions(df):
        first = session.iloc[0]
        if session.index[0].time() != time(9, 30) or len(session) < 2:
            continue
        o, c = float(first["Open"]), float(first["Close"])
        if c == o:
            continue
        direction = "long" if c > o else "short"
        stop = float(first["Low"]) if direction == "long" else float(first["High"])
        risk = abs(c - stop)
        if risk < config.min_risk:
            continue
        rules = {"target_r": config.target_r}
        ex = simulate_exit(session, 0, direction, c, risk, **rules)
        trades.append({
            "strategy": STRATEGY_ID, "session": day.date().isoformat(), "direction": direction,
            "entry_time": session.index[0] + pd.Timedelta(minutes=minutes), "entry_pos": 0, "entry_price": c,
            "initial_stop": stop, "risk": risk, **ex, **both_direction_r(session, 0, c, risk, **rules),
        })
    return trades
