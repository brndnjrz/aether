"""
NYSE trading calendar: holidays and 1:00 PM early closes, by rule.

Streamlit-free and dependency-free (no pandas_market_calendars). Covers the
ten regular NYSE holidays with NYSE's weekend rules, plus the three regular
early closes. It does NOT know one-off closures (national days of mourning,
weather or emergency closures); those have to be added to _SPECIAL_CLOSURES
by hand when announced.

Rules:
- A holiday on Saturday is observed the Friday before, a holiday on Sunday the
  Monday after. Exception: New Year's Day on a Saturday is not observed (NYSE
  does not close on the last trading day of the year).
- Juneteenth is a holiday from 2022 on.
- Early close (1:00 PM ET): July 3, the day after Thanksgiving, and Dec 24,
  each only when it is a weekday and not itself a holiday.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Dict, Optional

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)

# One-off full-day closures, added by hand: {date: reason}.
_SPECIAL_CLOSURES: Dict[date, str] = {}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th (1-based) `weekday` (Mon=0) of the month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def holidays(year: int) -> Dict[date, str]:
    """NYSE full-day holidays for `year`: {date: name}."""
    out: Dict[date, str] = {}
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:  # Saturday New Year's Day is not observed
        out[_observed(new_year)] = "New Year's Day"
    out[_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    out[_nth_weekday(year, 2, 0, 3)] = "Presidents' Day"
    out[_easter(year) - timedelta(days=2)] = "Good Friday"
    out[_last_weekday(year, 5, 0)] = "Memorial Day"
    if year >= 2022:
        out[_observed(date(year, 6, 19))] = "Juneteenth"
    out[_observed(date(year, 7, 4))] = "Independence Day"
    out[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    out[_nth_weekday(year, 11, 3, 4)] = "Thanksgiving"
    out[_observed(date(year, 12, 25))] = "Christmas"
    # A Saturday Jan 1 of NEXT year is not observed on Dec 31 of this year, so
    # nothing to add here; the rule above already skips it.
    out.update({d: r for d, r in _SPECIAL_CLOSURES.items() if d.year == year})
    return out


def holiday_name(d: date) -> Optional[str]:
    """Name of the NYSE holiday on `d`, or None."""
    return holidays(d.year).get(d)


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and holiday_name(d) is None


def close_time(d: date) -> Optional[time]:
    """Regular-session close on `d` (13:00 on early-close days), or None if closed."""
    if not is_trading_day(d):
        return None
    thanksgiving = _nth_weekday(d.year, 11, 3, 4)
    early = {date(d.year, 7, 3), thanksgiving + timedelta(days=1), date(d.year, 12, 24)}
    return EARLY_CLOSE if d in early else REGULAR_CLOSE


def session_state(now_et: datetime) -> Dict[str, Optional[str]]:
    """
    Market session at `now_et` (a datetime in America/New_York).

    Returns {"state": "PRE-MARKET" | "OPEN" | "AFTER-HOURS" | "CLOSED",
             "reason": holiday name, "Weekend", "Early close 1:00 PM", or None}.
    """
    d = now_et.date()
    if d.weekday() >= 5:
        return {"state": "CLOSED", "reason": "Weekend"}
    name = holiday_name(d)
    if name:
        return {"state": "CLOSED", "reason": name}
    close = close_time(d)
    early = "Early close 1:00 PM" if close == EARLY_CLOSE else None
    t = now_et.time()
    if t < REGULAR_OPEN:
        return {"state": "PRE-MARKET", "reason": early}
    if t < close:
        return {"state": "OPEN", "reason": early}
    return {"state": "AFTER-HOURS", "reason": early}
