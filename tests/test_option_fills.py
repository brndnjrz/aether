"""
portfolio/option_fills.py against a temp journal (the autouse _isolate_storage
fixture points portfolio.db.DB_PATH at a per-test temp file).
"""
import portfolio.db as db
from portfolio.option_fills import add_fill, get_fills, update_fill


def _one():
    add_fill("SPY", 600, "call", "2026-07-10", "buy", 1, 2.0, "2026-07-06T10:00:00-04:00",
             "first note", prediction_ref="15m|2026-07-06T09:45:00-04:00")
    return get_fills()[0]


def test_journal_is_isolated_to_a_temp_file():
    from tests.conftest import _REAL_STORAGE

    assert not db.DB_PATH.startswith(str(_REAL_STORAGE))


def test_editing_details_keeps_the_signal_link():
    f = _one()
    assert f["prediction_ref_source"] == "user"
    update_fill(f["id"], "SPY", 600, "call", "2026-07-10", "buy", 1, 2.0, f["filled_at"], "fixed typo")
    after = get_fills()[0]
    assert after["notes"] == "fixed typo"
    assert after["prediction_ref"] == "15m|2026-07-06T09:45:00-04:00"
    assert after["prediction_ref_source"] == "user"


def test_editing_can_mark_a_fill_discretionary():
    f = _one()
    update_fill(f["id"], "SPY", 600, "call", "2026-07-10", "buy", 1, 2.0, f["filled_at"], "", prediction_ref=None)
    after = get_fills()[0]
    assert after["prediction_ref"] is None
    assert after["prediction_ref_source"] is None


def test_editing_can_relink_to_another_signal_as_a_user_tag():
    f = _one()
    update_fill(f["id"], "SPY", 600, "call", "2026-07-10", "buy", 1, 2.0, f["filled_at"], "",
                prediction_ref="1h|2026-07-06T09:30:00-04:00")
    after = get_fills()[0]
    assert after["prediction_ref"] == "1h|2026-07-06T09:30:00-04:00"
    assert after["prediction_ref_source"] == "user"
