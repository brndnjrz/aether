"""analysis/strategy_harness.py: exits, metrics, control, agreement."""
import math

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_harness import (
    agreement, cost_in_r, cost_sweep, metrics, random_direction_control, simulate_exit,
)


def _session(closes, start="2026-07-06 09:30"):
    idx = pd.date_range(pd.Timestamp(start, tz="America/New_York"), periods=len(closes), freq="5min")
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": c, "High": c + 0.05, "Low": c - 0.05, "Close": c, "Volume": 1_000}, index=idx)


def _trade(r, direction="long", session="2026-07-06", minute=0, entry=100.0, risk=1.0, r_close=None, r_other=None):
    t = pd.Timestamp(f"{session} 10:00", tz="America/New_York") + pd.Timedelta(minutes=minute)
    other = -r if r_other is None else r_other
    return {"strategy": "X", "session": session, "direction": direction, "entry_time": t, "entry_price": entry,
            "risk": risk, "r": r, "r_close": r if r_close is None else r_close, "exit_reason": "time_exit",
            "r_long": r if direction == "long" else other, "r_short": r if direction == "short" else other}


# ── simulate_exit ─────────────────────────────────────────────────────────

def test_stop_books_at_level_and_records_the_gap_close():
    s = _session([100, 100.5, 98.0, 101])        # gaps through the 99 stop
    ex = simulate_exit(s, 0, "long", 100.0, 1.0)
    assert ex["exit_reason"] == "stop" and ex["exit_pos"] == 2
    assert ex["r"] == -1.0
    assert ex["r_close"] == pytest.approx(-2.0)  # the conservative fill


def test_target_and_short_mirror():
    s = _session([100, 99.5, 97.9, 96])
    ex = simulate_exit(s, 0, "short", 100.0, 1.0, target_r=2.0)
    assert ex["exit_reason"] == "target" and ex["r"] == pytest.approx(2.0)


def test_trailing_stop_only_tightens():
    s = _session([100, 101, 103, 102.5, 101.9, 105])
    ex = simulate_exit(s, 0, "long", 100.0, 1.0, trail_distance=1.0)
    # best close 103 -> trail 102; 101.9 crosses it
    assert ex["exit_reason"] == "trail_stop" and ex["exit_price"] == pytest.approx(102.0)
    assert ex["r"] == pytest.approx(2.0)


def test_time_exit_at_last_bar_or_exit_pos():
    s = _session([100, 100.2, 100.4, 100.6])
    assert simulate_exit(s, 0, "long", 100.0, 1.0)["exit_reason"] == "time_exit"
    ex = simulate_exit(s, 0, "long", 100.0, 1.0, exit_pos=2)
    assert ex["exit_pos"] == 2 and ex["r"] == pytest.approx(0.4)


def test_simulate_exit_rejects_zero_risk():
    with pytest.raises(ValueError):
        simulate_exit(_session([100, 101]), 0, "long", 100.0, 0.0)


# ── metrics ───────────────────────────────────────────────────────────────

def test_cost_in_r():
    assert cost_in_r({"entry_price": 100.0, "risk": 1.0}, 2.0) == pytest.approx(0.02)


def test_metrics_hand_checked():
    trades = [_trade(2, minute=0), _trade(-1, minute=1), _trade(-1, minute=2), _trade(3, minute=3, direction="short")]
    m = metrics(trades, cost_bps=0)
    assert m["trades"] == 4 and m["total_r"] == pytest.approx(3.0)
    assert m["win_rate"] == 0.5
    assert m["profit_factor"] == pytest.approx(2.5)
    assert m["max_drawdown_r"] == pytest.approx(2.0)
    assert m["max_losing_streak"] == 2
    assert m["best_5pct_share"] == pytest.approx(1.0)   # top 1 of 4 trades = 3R of 3R total
    assert m["by_direction"]["short"]["total_r"] == pytest.approx(3.0)
    assert m["by_direction"]["long"]["trades"] == 3


def test_costs_reduce_r_and_sweep_is_monotone():
    trades = [_trade(1.0, minute=i, risk=0.5) for i in range(5)]
    sweep = cost_sweep(trades)
    totals = [row["total_r"] for row in sweep]
    assert totals == sorted(totals, reverse=True)
    assert sweep[0]["total_r"] == pytest.approx(5.0)


def test_close_fill_uses_r_close():
    m = metrics([_trade(-1.0, r_close=-1.8)], cost_bps=0, fill="close")
    assert m["total_r"] == pytest.approx(-1.8)


# ── random-direction control ──────────────────────────────────────────────

def test_control_flags_a_strategy_that_always_picks_the_winning_side():
    rng = np.random.default_rng(1)
    trades = []
    for i, size in enumerate(rng.uniform(0.5, 2.0, 60)):
        direction = "long" if i % 2 else "short"
        trades.append(_trade(float(size), direction=direction, minute=i))   # chosen side wins, other loses
    out = random_direction_control(trades, n_runs=2_000, cost_bps=0)
    assert out["p_value"] < 0.01
    assert out["actual_total_r"] > out["random_p95"]


def test_control_false_alarm_rate_is_about_five_percent():
    """Random direction choices should be 'significant' at p < 0.05 about 5% of the time."""
    rng = np.random.default_rng(2)
    flagged = 0
    n_strategies = 200
    for _ in range(n_strategies):
        trades = []
        for i in range(60):
            move = float(rng.normal(0, 1))
            direction = "long" if rng.random() < 0.5 else "short"
            trades.append(_trade(move if direction == "long" else -move, direction=direction, minute=i))
        flagged += random_direction_control(trades, n_runs=500, cost_bps=0, seed=int(rng.integers(1e9)))["p_value"] < 0.05
    assert flagged / n_strategies < 0.12


# ── agreement ─────────────────────────────────────────────────────────────

def test_agreement_splits_trades_without_changing_them():
    a = [_trade(2.0, minute=0), _trade(-1.0, minute=200)]
    b = [_trade(1.0, minute=20), _trade(1.0, minute=300, direction="short")]
    out = agreement({"A": a, "B": b}, window_minutes=30, cost_bps=0)
    assert out["by_strategy"]["A"]["with_agreement"]["trades"] == 1
    assert out["by_strategy"]["A"]["with_agreement"]["total_r"] == pytest.approx(2.0)
    assert out["by_strategy"]["A"]["without_agreement"]["trades"] == 1
    assert out["by_strategy"]["B"]["with_agreement"]["trades"] == 1
    assert len(a) == 2 and "agreed_with" not in a[0]
