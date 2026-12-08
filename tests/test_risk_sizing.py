"""analysis/risk.py position sizing, including the MAX_POSITION_PCT flag."""
from analysis.risk import position_size_from_stop
from config.settings import MAX_POSITION_PCT


def test_normal_stop_stays_under_the_position_cap():
    out = position_size_from_stop(100_000, entry_price=100, stop_price=90, risk_pct=0.01)
    assert out["shares"] == 100            # $1,000 risk / $10 per share
    assert out["exceeds_max_position"] is False
    assert out["max_position_pct"] == MAX_POSITION_PCT * 100


def test_tight_stop_is_flagged_as_too_big():
    out = position_size_from_stop(100_000, entry_price=100, stop_price=99.5, risk_pct=0.01)
    assert out["position_pct"] == 200.0    # 2,000 shares = $200k on a $100k account
    assert out["exceeds_max_position"] is True
