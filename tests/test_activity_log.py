"""portfolio/activity_log.py on a temp journal (autouse _isolate_storage)."""
from portfolio.activity_log import get_activity_in_window, get_recent_activity
from portfolio.db import get_conn, init_db


def _insert(rows):
    init_db()
    with get_conn() as conn:
        conn.executemany(
            "INSERT INTO activity_log (event_type, ticker, detail_json, logged_at) VALUES (?, ?, '{}', ?)", rows)
        conn.commit()


def test_window_compares_instants_not_strings_across_offsets():
    # 08:45-04:00 is 12:45 UTC; a string compare against a -05:00 window misreads it.
    _insert([
        ("day_trading_analyze", "SPY", "2026-11-02T08:45:00-04:00"),  # 07:45 at -05:00: before the window
        ("day_trading_analyze", "SPY", "2026-11-02T10:00:00-05:00"),  # inside
        ("day_trading_analyze", "SPY", "2026-11-02T11:30:00-04:00"),  # 10:30 at -05:00: inside
    ])
    rows = get_activity_in_window("2026-11-02T09:30:00-05:00", "2026-11-02T11:00:00-05:00", "spy")
    assert [r["logged_at"] for r in rows] == ["2026-11-02T10:00:00-05:00", "2026-11-02T11:30:00-04:00"]


def test_window_with_bad_input_returns_empty():
    assert get_activity_in_window("not a date", "2026-11-02T11:00:00-05:00") == []


def test_recent_activity_is_newest_inserted_first():
    _insert([("orbc_signal", "SPY", "2026-11-01T01:50:00-04:00"),
             ("orbc_signal", "SPY", "2026-11-01T01:10:00-05:00")])  # later instant, smaller text
    assert [r["logged_at"] for r in get_recent_activity(2)] == ["2026-11-01T01:10:00-05:00", "2026-11-01T01:50:00-04:00"]
