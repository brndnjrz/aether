"""
SPY-ORBC-v1: Aether's ORBC, converted into harness trade records so it gets
the same measurements as the new strategies. Spec: docs/strategies/SPY-ORBC-v1.md.

ORBC itself is unchanged: signals and outcomes come from
orbc_strategy.backtest_orbc(). This adapter only reshapes each trade, adds the
close-fill R, and computes r_long / r_short for the random-direction control
with the harness simulator (same stop distance, target multiple and session
exit, mirrored).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from analysis.orbc_strategy import ORBCConfig, _prepare_market_frame, backtest_orbc
from analysis.strategies.common import bar_minutes
from analysis.strategy_harness import both_direction_r

STRATEGY_ID = "SPY-ORBC-v1"


def find_trades(df: pd.DataFrame, config: Optional[ORBCConfig] = None, ticker: str = "SPY") -> List[Dict[str, Any]]:
    """`df` must already carry calculate_indicators() columns (ORBC's filters read them)."""
    config = config or ORBCConfig()
    result = backtest_orbc(ticker, config, df=df)
    if result.get("error"):
        return []
    market = _prepare_market_frame(df, config)
    minutes = bar_minutes(market)
    trades: List[Dict[str, Any]] = []
    for t in result["trades"]:
        if t.get("exit_price") is None:
            continue
        day = pd.Timestamp(t["timestamp"]).normalize()
        session = market[market.index.normalize() == day]
        pos = int(t["bar_position"])
        sign = 1.0 if t["direction"] == "long" else -1.0
        entry, risk = float(t["entry_price"]), float(t["risk"])
        exit_close = float(session["Close"].loc[t["exit_timestamp"]])
        target_r = float(t["reward"]) / risk if t.get("reward") else None
        trades.append({
            "strategy": STRATEGY_ID, "session": day.date().isoformat(), "direction": t["direction"],
            "entry_time": pd.Timestamp(t["timestamp"]) + pd.Timedelta(minutes=minutes), "entry_pos": pos,
            "entry_price": entry, "initial_stop": float(t["stop_price"]), "risk": risk,
            "exit_time": t["exit_timestamp"], "exit_price": float(t["exit_price"]), "exit_close": exit_close,
            "exit_reason": t["exit_reason"],
            "r": (float(t["exit_price"]) - entry) * sign / risk,
            "r_close": (exit_close - entry) * sign / risk,
            **both_direction_r(session, pos, entry, risk, target_r=target_r),
        })
    return trades
