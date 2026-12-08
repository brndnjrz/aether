"""config/market_calendar.py against NYSE's published calendars."""
from datetime import date, datetime

from config.market_calendar import EARLY_CLOSE, REGULAR_CLOSE, close_time, holidays, session_state
from config.tz import MARKET_TZ


def test_2026_holidays_match_the_nyse_calendar():
    assert set(holidays(2026)) == {
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
        date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
        date(2026, 11, 26), date(2026, 12, 25),
    }


def test_weekend_observance_rules_2027():
    h = holidays(2027)
    assert date(2027, 6, 18) in h      # Juneteenth on Saturday -> Friday
    assert date(2027, 7, 5) in h       # July 4 on Sunday -> Monday
    assert date(2027, 12, 24) in h     # Christmas on Saturday -> Friday


def test_saturday_new_years_day_is_not_observed():
    assert date(2021, 12, 31) not in holidays(2021)   # Jan 1 2022 was a Saturday
    assert not any(d.month == 1 and d.day <= 3 and n == "New Year's Day" for d, n in holidays(2022).items())


def test_juneteenth_only_from_2022():
    assert "Juneteenth" not in holidays(2021).values()
    assert "Juneteenth" in holidays(2022).values()


def test_early_closes():
    assert close_time(date(2026, 11, 27)) == EARLY_CLOSE   # day after Thanksgiving
    assert close_time(date(2026, 12, 24)) == EARLY_CLOSE
    assert close_time(date(2025, 7, 3)) == EARLY_CLOSE     # Thursday before July 4
    assert close_time(date(2026, 7, 3)) is None            # 2026: July 3 is the observed holiday
    assert close_time(date(2026, 12, 7)) == REGULAR_CLOSE


def _at(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=MARKET_TZ)


def test_session_state_on_a_holiday_is_closed_with_its_name():
    assert session_state(_at(2026, 11, 26, 11, 0)) == {"state": "CLOSED", "reason": "Thanksgiving"}


def test_session_state_regular_day():
    assert session_state(_at(2026, 12, 7, 9, 0))["state"] == "PRE-MARKET"
    assert session_state(_at(2026, 12, 7, 12, 0)) == {"state": "OPEN", "reason": None}
    assert session_state(_at(2026, 12, 7, 16, 0))["state"] == "AFTER-HOURS"


def test_session_state_early_close_day():
    assert session_state(_at(2026, 11, 27, 12, 59))["state"] == "OPEN"
    assert session_state(_at(2026, 11, 27, 13, 0)) == {"state": "AFTER-HOURS", "reason": "Early close 1:00 PM"}


def test_weekend():
    assert session_state(_at(2026, 12, 5, 12, 0)) == {"state": "CLOSED", "reason": "Weekend"}
