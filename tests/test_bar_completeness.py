"""
Finished-bar rules: no model input and no grade may come from a bar that is
still forming.

The provider includes today's daily bar before the close and the current
intraday bar. Its Close is a live price and its Volume/High/Low cover part of
the bar. A grade written from it is saved and never revisited, so these tests
pin the clock with a monkeypatched config.tz.now_et.
"""
import json

import pandas as pd
import pytest

import analysis.ml_prediction as ml
import analysis.intraday_prediction as intra
from data.price_data import drop_incomplete_bars

ET = "America/New_York"


def _at(ts: str):
    return pd.Timestamp(ts, tz=ET).to_pydatetime()


def _freeze_now(monkeypatch, ts: str):
    import config.tz as tz
    monkeypatch.setattr(tz, "now_et", lambda: _at(ts))


def _write_log(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _read_log(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── drop_incomplete_bars ─────────────────────────────────────────────────────

def test_intraday_bar_still_forming_is_dropped():
    idx = pd.date_range("2026-11-23 09:30", periods=4, freq="15min", tz=ET)
    df = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0]}, index=idx)

    out = drop_incomplete_bars(df, "15m", now=pd.Timestamp("2026-11-23 10:20", tz=ET))

    # 10:00 bar ended 10:15, done. 10:15 bar ends 10:30, still forming.
    assert list(out["Close"]) == [1.0, 2.0, 3.0]


def test_intraday_naive_index_is_read_as_market_time():
    idx = pd.date_range("2026-11-23 09:30", periods=2, freq="1h")
    df = pd.DataFrame({"Close": [1.0, 2.0]}, index=idx)

    out = drop_incomplete_bars(df, "1h", now=pd.Timestamp("2026-11-23 10:45", tz=ET))

    assert list(out["Close"]) == [1.0]


@pytest.mark.parametrize("now, expected", [
    ("2026-11-23 15:59", 1),   # market still open: today's bar is forming
    ("2026-11-23 16:10", 1),   # closed, but inside the settle window
    ("2026-11-23 16:20", 2),   # final
])
def test_daily_bar_is_final_only_after_close_plus_settle(now, expected):
    df = pd.DataFrame({"Close": [1.0, 2.0]},
                      index=pd.DatetimeIndex(["2026-11-20", "2026-11-23"]).tz_localize(ET))
    out = drop_incomplete_bars(df, "1d", now=pd.Timestamp(now, tz=ET))
    assert len(out) == expected


def test_weekly_bars_pass_through_unchanged():
    df = pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2026-11-23"]))
    assert drop_incomplete_bars(df, "1wk", now=pd.Timestamp("2026-11-23 09:00", tz=ET)) is df


def test_empty_and_none_frames_pass_through():
    assert drop_incomplete_bars(None, "1d") is None
    empty = pd.DataFrame({"Close": []})
    assert drop_incomplete_bars(empty, "1d") is empty


# ── Daily grading ────────────────────────────────────────────────────────────

def _daily(closes, start):
    idx = pd.bdate_range(start=start, periods=len(closes), tz=ET)
    return pd.DataFrame({"Close": closes}, index=idx)


def _patch_prices(monkeypatch, df):
    import data.price_data as pdm
    monkeypatch.setattr(pdm, "get_price_history", lambda *a, **k: df)


def test_daily_grade_waits_for_the_horizon_bar_to_close(isolated_storage, monkeypatch):
    # Bars Mon 11/16 .. Mon 11/23. Prediction from the 11/16 close, horizon 5,
    # so the grading bar is Mon 11/23, which is still trading at 11:00.
    _patch_prices(monkeypatch, _daily([100, 101, 102, 103, 104, 90], "2026-11-16"))
    _freeze_now(monkeypatch, "2026-11-23 11:00")
    path = ml._predictions_path("TEST")
    _write_log(path, [{
        "predicted_at": "2026-11-16T17:00:00-05:00", "bar_date": "2026-11-16",
        "direction": "bullish", "horizon_days": 5, "price_at_prediction": 100.0,
        "neutral_threshold": 0.005, "actual_outcome": None, "correct": None,
    }])

    assert ml.resolve_predictions("TEST") == 0
    assert _read_log(path)[0]["correct"] is None


def test_daily_grade_lands_once_the_horizon_bar_is_final(isolated_storage, monkeypatch):
    _patch_prices(monkeypatch, _daily([100, 101, 102, 103, 104, 106], "2026-11-16"))
    _freeze_now(monkeypatch, "2026-11-23 16:30")
    path = ml._predictions_path("TEST")
    _write_log(path, [{
        "predicted_at": "2026-11-16T17:00:00-05:00", "bar_date": "2026-11-16",
        "direction": "bullish", "horizon_days": 5, "price_at_prediction": 100.0,
        "neutral_threshold": 0.005, "actual_outcome": None, "correct": None,
    }])

    assert ml.resolve_predictions("TEST") == 1
    rec = _read_log(path)[0]
    assert rec["correct"] is True
    assert rec["actual_outcome"] == pytest.approx(6.0, abs=0.01)


def test_daily_grade_counts_horizon_from_the_feature_bar(isolated_storage, monkeypatch):
    """
    A prediction made at 11:00 on 11/17 from the finished 11/16 bar has the
    same label as training: close[11/16 + h] vs close[11/16]. Anchoring on the
    11:00 wall clock instead would start counting one bar late.
    """
    closes = [100, 101, 102, 103, 104, 105, 120]  # 11/16 .. 11/24
    _patch_prices(monkeypatch, _daily(closes, "2026-11-16"))
    _freeze_now(monkeypatch, "2026-11-25 09:00")
    path = ml._predictions_path("TEST")
    _write_log(path, [{
        "predicted_at": "2026-11-17T11:00:00-05:00", "bar_date": "2026-11-16",
        "direction": "bullish", "horizon_days": 5, "price_at_prediction": 100.0,
        "neutral_threshold": 0.005, "actual_outcome": None, "correct": None,
    }])

    ml.resolve_predictions("TEST")
    # 5 bars after 11/16 is 11/23 (close 105), not 11/24 (close 120).
    assert _read_log(path)[0]["actual_outcome"] == pytest.approx(5.0, abs=0.01)


def test_legacy_naive_timestamp_is_read_as_utc(isolated_storage, monkeypatch):
    """
    Legacy rows were written with datetime.utcnow(). 2026-11-17T02:00 UTC is
    21:00 ET on 11/16, after the 11/16 close, so the first forward bar is 11/17.
    Read as ET (the old behaviour) it would skip 11/17.
    """
    closes = [100, 101, 102, 103, 104, 105, 120]  # 11/16 .. 11/24
    _patch_prices(monkeypatch, _daily(closes, "2026-11-16"))
    _freeze_now(monkeypatch, "2026-11-25 09:00")
    path = ml._predictions_path("TEST")
    _write_log(path, [{
        "predicted_at": "2026-11-17T02:00:00",
        "direction": "bullish", "horizon_days": 5, "price_at_prediction": 100.0,
        "neutral_threshold": 0.005, "actual_outcome": None, "correct": None,
    }])

    ml.resolve_predictions("TEST")
    # Forward bars from 11/17: the 5th is 11/23 (105).
    assert _read_log(path)[0]["actual_outcome"] == pytest.approx(5.0, abs=0.01)


def test_predict_uses_only_finished_bars(synthetic_indicators_df, isolated_storage, monkeypatch):
    df = synthetic_indicators_df.copy()
    last_day = df.index[-1]
    # Freeze the clock mid-session on the frame's last day: that bar is forming.
    _freeze_now(monkeypatch, f"{last_day.date()} 11:00")

    result = ml.predict("ZZBAR", df)

    assert result["error"] is None
    assert result["bar_date"] == df.index[-2].strftime("%Y-%m-%d")
    assert result["price_at_prediction"] == pytest.approx(float(df["Close"].iloc[-2]))
    assert result["predicted_at"]
    saved = _read_log(ml._predictions_path("ZZBAR"))[-1]
    assert saved["bar_date"] == result["bar_date"]


# ── Intraday grading ─────────────────────────────────────────────────────────

def test_intraday_grade_ignores_the_forming_bar(isolated_intraday_storage, monkeypatch):
    idx = pd.date_range("2026-11-23 09:30", periods=7, freq="15min", tz=ET)
    prices = pd.DataFrame({"Close": [100, 100.5, 101, 101.5, 102, 90.0, 103]}, index=idx)
    import data.price_data as pdm
    monkeypatch.setattr(pdm, "get_price_history", lambda *a, **k: prices)
    # 10:45 bar (index 5) is the horizon bar and is still forming at 10:50.
    _freeze_now(monkeypatch, "2026-11-23 10:50")

    path = intra._predictions_path("TEST", "15m")
    _write_log(path, [{
        "predicted_at": "2026-11-23T09:46:00-05:00",
        "bar_timestamp": idx[0].isoformat(),
        "direction": "bullish", "horizon_bars": 5,
        "price_at_prediction": 100.0, "threshold_pct": 0.1,
        "actual_outcome": None, "correct": None,
    }])

    assert intra.resolve_intraday_predictions("TEST", "15m") == 0
    assert _read_log(path)[0]["correct"] is None


# ── Read-only callers must not grade ─────────────────────────────────────────

def test_consensus_daily_row_does_not_resolve_the_log(isolated_storage, monkeypatch, synthetic_indicators_df):
    import analysis.interval_consensus as ic

    calls = {"n": 0}
    monkeypatch.setattr(ml, "resolve_predictions", lambda *a, **k: calls.__setitem__("n", calls["n"] + 1))
    ml.train_model("ZZRO", synthetic_indicators_df)

    ic.build_consensus("ZZRO")

    assert calls["n"] == 0


def test_horizon_scoreboard_does_not_resolve_either_log(isolated_storage, isolated_intraday_storage, monkeypatch):
    import analysis.prediction_performance as pp

    calls = {"daily": 0, "intraday": 0}
    monkeypatch.setattr(ml, "resolve_predictions",
                        lambda *a, **k: calls.__setitem__("daily", calls["daily"] + 1))
    monkeypatch.setattr(intra, "resolve_intraday_predictions",
                        lambda *a, **k: calls.__setitem__("intraday", calls["intraday"] + 1))
    monkeypatch.setattr(intra, "model_exists", lambda *a, **k: True)
    monkeypatch.setattr(intra, "load_metadata", lambda *a, **k: {"directional_accuracy": 0.55})
    for name in ("ZZRO_xgb.pkl", "ZZRO_rf.pkl"):
        (isolated_storage / name).write_bytes(b"")

    pp.compare_horizons("ZZRO", include_daily=True)

    assert calls == {"daily": 0, "intraday": 0}
