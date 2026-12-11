"""Session helpers shared by the strategy modules."""
from __future__ import annotations

from datetime import datetime, time
from typing import Iterator, Tuple

import pandas as pd

from analysis.orbc_strategy import to_market_tz
from config.market_calendar import REGULAR_OPEN, close_time


def bar_minutes(df: pd.DataFrame) -> int:
    """Bar size in minutes, from the most common gap between bars."""
    gaps = pd.Series(pd.DatetimeIndex(df.index)).diff().dropna()
    return int(gaps.mode().iloc[0].total_seconds() // 60) if len(gaps) else 5


def regular_sessions(df: pd.DataFrame) -> Iterator[Tuple[pd.Timestamp, pd.DataFrame]]:
    """
    (session date, that day's regular-hours bars) in time order, in market time.
    Bars are kept when they start at or after 09:30 and end by the session's
    close (16:00, or 13:00 on early-close days). Non-trading days are skipped.
    """
    market = to_market_tz(df).sort_index()
    minutes = bar_minutes(market)
    for day, session in market.groupby(market.index.normalize()):
        close = close_time(day.date())
        if close is None:
            continue
        starts = session.index.time
        ends = (session.index + pd.Timedelta(minutes=minutes)).time
        keep = (starts >= REGULAR_OPEN) & (ends <= close)
        session = session[keep]
        if not session.empty:
            yield day, session


def bar_close_times(session: pd.DataFrame, minutes: int) -> pd.Index:
    """Clock time at which each bar closes (bars are labeled at their start)."""
    return (session.index + pd.Timedelta(minutes=minutes)).time
