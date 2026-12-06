"""
Training, evaluation and inference must agree with each other.

Each test here pins a place where two code paths used to compute the same
thing differently: the reliability verdict (train_model vs evaluate_model),
the feature row (build_features vs build_predict_row), and intraday
reliability/tradeability (walk-forward vs held-out sessions).
"""
import numpy as np
import pandas as pd
import pytest

import analysis.ml_prediction as ml
import analysis.intraday_prediction as intra
from data.feature_engineering import FEATURE_NAMES, build_features, build_predict_row


def test_predict_row_matches_the_training_row(synthetic_indicators_df):
    df = synthetic_indicators_df
    X, _y = build_features(df, forward_bars=1)
    # With a 1-bar label, the last labelled training row is the second-to-last bar.
    row = build_predict_row(df.iloc[:-1])

    assert X.index[-1] == df.index[-2]
    np.testing.assert_allclose(
        X[FEATURE_NAMES].iloc[-1].values, row.values[0], rtol=0, atol=1e-6,
    )


def test_predict_row_rejects_a_zero_volatility_window(synthetic_indicators_df):
    # Training maps hv_21 == 0 to NaN and drops the row. Inference used to add
    # 1e-9 and emit a clipped 3.0 instead, a value training never produced.
    df = synthetic_indicators_df.copy()
    df.loc[df.index[-1], "hv_21"] = 0.0
    assert build_predict_row(df) is None


def test_evaluate_model_reports_the_same_reliability_as_training(synthetic_indicators_df, isolated_storage):
    trained = ml.train_model("ZZGATE", synthetic_indicators_df)
    assert trained["error"] is None
    assert trained.get("holdout_accuracy") is not None, "fixture too short for a holdout"

    evaluated = ml.evaluate_model("ZZGATE", synthetic_indicators_df)

    assert evaluated["is_reliable"] == trained["is_reliable"]
    assert evaluated["reliability_reason"] == trained["reliability_reason"]


def test_holdout_purge_is_counted_in_bars(isolated_storage):
    from tests.test_holdout_validation import _cfgs, _series

    df = _series(n=560)
    xgb_cfg, rf_cfg = _cfgs()
    search_pos = int(len(df) * 0.8)
    search_end = df.index[search_pos]
    horizon = 10

    out = ml._evaluate_on_holdout(
        df, "HOLD", horizon, 0.005, xgb_cfg, rf_cfg,
        {"xgb": 0.65, "rf": 0.35}, search_end,
    )
    first_test_pos = df.index.get_loc(pd.Timestamp(out["holdout_start"]))
    # 10 calendar days is only 8 bars; the label window is 10 bars.
    assert first_test_pos > search_pos + horizon


def test_fit_cache_returns_identical_probabilities_without_refitting(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5)).astype("float32")
    y = (X[:, 0] > 0).astype(int)
    cfg = ml._rf_config(n_features=5)

    fits = {"n": 0}
    orig = ml._fit_predict_proba_uncached

    def counting(*a, **k):
        fits["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(ml, "_fit_predict_proba_uncached", counting)
    monkeypatch.setattr(ml, "_FIT_CACHE", ml.OrderedDict())

    a = ml._fit_predict_proba("rf", cfg, X[:80], y[:80], X[80:], y[80:])
    b = ml._fit_predict_proba("rf", cfg, X[:80], y[:80], X[80:], y[80:])
    c = ml._fit_predict_proba("rf", {**cfg, "max_depth": 2}, X[:80], y[:80], X[80:], y[80:])

    np.testing.assert_array_equal(a, b)
    assert fits["n"] == 2  # the changed config is a miss; the repeat is not
    assert c.shape == a.shape


# ── Intraday holdout ─────────────────────────────────────────────────────────

def test_intraday_training_records_a_holdout(isolated_intraday_storage):
    from analysis.indicators import calculate_indicators
    from tests.conftest import make_intraday_history

    df = calculate_indicators(make_intraday_history(n_sessions=60, bars_per_session=26))
    result = intra.train_intraday_model("ZZHOLD", "15m", df=df)

    assert result["error"] is None
    meta = intra.load_metadata("ZZHOLD", "15m")
    assert meta["holdout_n"] > 0
    assert "holdout_note" in meta
    if meta["holdout_accuracy"] is not None:
        # The cost check is judged on the held-out figure, not the walk-forward one.
        assert meta["decision_accuracy"] == meta["holdout_accuracy"]


def test_intraday_holdout_split_falls_on_a_session_boundary():
    from analysis.indicators import calculate_indicators
    from tests.conftest import make_intraday_history

    df = calculate_indicators(make_intraday_history(n_sessions=40, bars_per_session=26))
    split = intra._holdout_split_point(df)

    assert split is not None
    pos = df.index.get_loc(split)
    # The next bar starts a new session, so no training label can reach it.
    assert df.index[pos + 1].date() != split.date()


def test_intraday_thin_history_trains_without_a_holdout(isolated_intraday_storage):
    from analysis.indicators import calculate_indicators
    from tests.conftest import make_intraday_history

    # 52 sessions of 13 30m bars: enough to train on, but withholding 20% leaves
    # the search too few directional rows. Training must fall back to the full
    # history, not refuse.
    df = calculate_indicators(make_intraday_history(n_sessions=52, bars_per_session=13, interval_minutes=30))
    result = intra.train_intraday_model("ZZTHIN", "30m", df=df)

    assert result["error"] is None
    meta = intra.load_metadata("ZZTHIN", "30m")
    assert meta["holdout_accuracy"] is None
    assert "insufficient history" in meta["holdout_note"]
    assert meta["decision_accuracy"] == meta["directional_accuracy"]
