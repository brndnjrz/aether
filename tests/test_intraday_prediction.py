"""
Tests for analysis/intraday_prediction.py.

Two priorities:

1. **Isolation.** The whole reason this module exists separately is that
   ml_prediction.predict() feeds two pages. These tests assert that nothing
   here writes to a daily model's files and that the daily module's public
   surface is untouched.

2. **The two label-correctness fixes**, which are the difference between a
   model worth believing and one that merely looks plausible:
   - forward-return labels must not span the overnight gap
   - the neutral band must scale with volatility, not be a fixed 0.5%

All data is synthetic; no network.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from analysis.intraday_prediction import (
    DEFAULT_INTERVAL,
    HORIZON_SEARCH_GRID,
    INTERVAL_SPECS,
    INTRADAY_FEATURE_NAMES,
    assess_tradeability,
    build_intraday_features,
    build_intraday_labels,
    get_intraday_prediction_history,
    load_metadata,
    model_exists,
    normalize_intraday_features,
    predict_intraday,
    save_intraday_prediction,
    train_intraday_model,
    _accuracy_path,
    _predictions_path,
    _rf_path,
    _to_market_tz,
    _xgb_path,
)
from tests.conftest import make_intraday_history


# ── Isolation from the daily model ──────────────────────────────────────────

def test_storage_paths_never_collide_with_daily_model():
    """
    The daily module writes SPY_xgb.pkl / SPY_predictions.jsonl. If this module
    produced the same names it would overwrite a trained daily model and mix two
    incompatible horizons into one history file.
    """
    for interval in INTERVAL_SPECS:
        assert _xgb_path("SPY", interval).name == f"SPY_{interval}_xgb.pkl"
        assert _rf_path("SPY", interval).name == f"SPY_{interval}_rf.pkl"
        assert _predictions_path("SPY", interval).name == f"SPY_{interval}_predictions.jsonl"
        assert _accuracy_path("SPY", interval).name == f"SPY_{interval}_accuracy.json"

    daily_names = {"SPY_xgb.pkl", "SPY_rf.pkl", "SPY_predictions.jsonl", "SPY_accuracy.json"}
    intraday_names = {
        p("SPY", i).name
        for i in INTERVAL_SPECS
        for p in (_xgb_path, _rf_path, _predictions_path, _accuracy_path)
    }
    assert daily_names.isdisjoint(intraday_names)


def test_daily_module_public_surface_is_untouched():
    """
    This module reuses ml_prediction's helpers read-only. If a future change
    renames or removes one, fail here rather than at runtime in the UI.
    """
    import analysis.ml_prediction as mlp

    for name in ("_run_walk_forward", "_xgb_config", "_rf_config",
                 "_to_binary_labels", "_filter_directional", "_directional_accuracy",
                 "predict", "train_model", "get_prediction_history", "_STORAGE_DIR"):
        assert hasattr(mlp, name), f"ml_prediction is missing {name}"


def test_training_writes_only_interval_scoped_files(intraday_indicators_df, isolated_intraday_storage):
    """A full training run must leave no file lacking the interval tag."""
    result = train_intraday_model("TEST", "15m", df=intraday_indicators_df)
    assert result.get("error") is None, result.get("error")

    written = sorted(p.name for p in isolated_intraday_storage.iterdir())
    assert written, "training wrote nothing"
    for name in written:
        assert "_15m_" in name, f"{name} is not interval-scoped and could clobber a daily file"


def test_invalid_interval_is_rejected():
    with pytest.raises(ValueError):
        _xgb_path("SPY", "1d")
    with pytest.raises(ValueError):
        _xgb_path("SPY", "7m")


# ── Session-boundary label masking ──────────────────────────────────────────

def test_labels_never_span_the_overnight_gap():
    """
    A bar near the session close has no in-session forward window, so its label
    must be NaN. Without this the model is trained to predict overnight gaps
    from intraday features, which is noise.
    """
    df = _to_market_tz(make_intraday_history(n_sessions=10, bars_per_session=26))
    horizon = 5
    labels, info = build_intraday_labels(df, horizon_bars=horizon, sigma_multiple=0.75)

    sessions = df.index.normalize()
    days = sorted(set(sessions))
    for day in days:
        day_labels = labels[sessions == day]
        # The last `horizon` bars of each session cannot have a label.
        assert day_labels.iloc[-horizon:].isna().all(), (
            f"session {day.date()} has labels within {horizon} bars of the close"
        )

    # Skip the first two sessions — the trailing volatility estimate needs a
    # 30-bar warm-up before any label can be decided at all.
    for day in days[2:]:
        day_labels = labels[sessions == day]
        assert day_labels.iloc[:-horizon].notna().any(), (
            f"session {day.date()} produced no labels outside the close window"
        )

    assert info["dropped_to_session_mask"] > 0


def test_session_mask_drop_count_scales_with_horizon():
    df = _to_market_tz(make_intraday_history(n_sessions=10, bars_per_session=26))
    dropped = {}
    for h in (3, 5, 10):
        _labels, info = build_intraday_labels(df, horizon_bars=h, sigma_multiple=0.75)
        dropped[h] = info["dropped_to_session_mask"]
    assert dropped[3] < dropped[5] < dropped[10]


def test_labels_do_not_depend_on_bars_beyond_the_trailing_window():
    """
    Bar t's label must depend only on closes at t and t+h, plus a *trailing*
    volatility estimate. Perturbing a bar far in the future must not change it.

    A full-series sigma estimate would fail this: the threshold would shift and
    with it every earlier label. That is label-definition leakage, and it is why
    the sigma estimate is a rolling window rather than a single global std.
    """
    df = _to_market_tz(make_intraday_history(n_sessions=20, bars_per_session=26, seed=9))
    horizon, vol_window = 3, 130
    base, _ = build_intraday_labels(df, horizon, 0.75, vol_window)

    tampered = df.copy()
    # Perturb a bar well past both the horizon and the trailing vol window of
    # the bar we assert on (index 200).
    tampered.iloc[420, tampered.columns.get_loc("Close")] *= 1.10
    after, _ = build_intraday_labels(tampered, horizon, 0.75, vol_window)

    assert base.iloc[200] == after.iloc[200]
    # And an early bar, far from the tampered region, is likewise untouched.
    assert base.iloc[150] == after.iloc[150]


# ── Volatility-scaled thresholds ────────────────────────────────────────────

def test_threshold_scales_with_realized_volatility():
    """
    A calm and a volatile series must get different neutral bands. A fixed 0.5%
    band would treat them identically and label almost everything neutral in the
    calm one.
    """
    calm = _to_market_tz(make_intraday_history(n_sessions=10, daily_vol=0.004, seed=1))
    wild = _to_market_tz(make_intraday_history(n_sessions=10, daily_vol=0.025, seed=1))

    _, calm_info = build_intraday_labels(calm, horizon_bars=5, sigma_multiple=0.75)
    _, wild_info = build_intraday_labels(wild, horizon_bars=5, sigma_multiple=0.75)

    assert wild_info["threshold"] > calm_info["threshold"] * 2


def test_threshold_grows_with_horizon_without_assuming_sqrt():
    """
    A longer horizon must widen the band, but not by exactly sqrt(h).

    This test used to assert the sqrt ratio precisely, which pinned the
    assumption that successive bar returns are independent. Intraday they are not
    — they mean-revert at short horizons and trend at longer ones — so the
    extrapolation drifted, and drifted differently per interval. On real SPY logs
    the 1h band came out 32% too narrow, leaving 74% of rows gradeable where the
    other intervals sat near 50% at the same sigma_multiple.

    build_intraday_labels now measures the realized h-bar move instead, so the
    ratio is whatever the data says. Monotonic growth is the real invariant: a
    16-bar window has to have a wider spread than a 4-bar one. The loose upper
    bound catches a genuinely broken estimator without re-pinning sqrt.
    """
    df = _to_market_tz(make_intraday_history(n_sessions=10))
    _, h4 = build_intraday_labels(df, horizon_bars=4, sigma_multiple=0.75)
    _, h16 = build_intraday_labels(df, horizon_bars=16, sigma_multiple=0.75)

    assert h16["threshold"] > h4["threshold"], (
        "a 16-bar move must have a wider spread than a 4-bar move"
    )
    ratio = h16["threshold"] / h4["threshold"]
    assert 1.2 < ratio < 4.0, (
        f"band ratio {ratio:.2f} between a 16-bar and 4-bar horizon is implausible; "
        "sqrt would give 2.0, and real intraday series land near it but not on it"
    )


def _fixed_band_directional(df: pd.DataFrame, horizon: int, threshold: float) -> int:
    """Directional sample count under a fixed percentage band, session-masked."""
    fwd = df["Close"].pct_change(horizon).shift(-horizon)
    sess = pd.Series(df.index.normalize(), index=df.index)
    fwd = fwd.where(sess.shift(-horizon) == sess).dropna()
    return int((fwd.abs() > threshold).sum())


def test_vol_scaled_band_is_stable_across_volatility_regimes():
    """
    The property that matters. A fixed +/-0.5% band calibrated for daily bars
    behaves wildly differently depending on intraday volatility — near-usable in
    a busy market, catastrophic in a calm one, where it discards almost every
    row before training. The scaled band holds a roughly constant directional
    share in both, which is what makes the training sample unbiased.
    """
    calm = _to_market_tz(make_intraday_history(n_sessions=40, daily_vol=0.005, seed=3))
    busy = _to_market_tz(make_intraday_history(n_sessions=40, daily_vol=0.020, seed=3))

    calm_labels, calm_info = build_intraday_labels(calm, horizon_bars=5, sigma_multiple=0.75)
    busy_labels, busy_info = build_intraday_labels(busy, horizon_bars=5, sigma_multiple=0.75)

    calm_share = (calm_labels.dropna() != 0).mean()
    busy_share = (busy_labels.dropna() != 0).mean()

    # Scaled band: directional share is essentially regime-independent.
    assert abs(calm_share - busy_share) < 0.10, (
        f"scaled band drifted across regimes: calm {calm_share:.0%} vs busy {busy_share:.0%}"
    )
    for share in (calm_share, busy_share):
        assert 0.30 < share < 0.70, f"directional share {share:.0%} is unusable"

    # Fixed band: collapses in the calm regime.
    calm_fixed = _fixed_band_directional(calm, 5, 0.005)
    busy_fixed = _fixed_band_directional(busy, 5, 0.005)
    calm_scaled = int((calm_labels.dropna() != 0).sum())

    assert calm_fixed < busy_fixed / 3, "expected the fixed band to collapse when volatility is low"
    assert calm_scaled > calm_fixed * 3, (
        f"in the calm regime the scaled band kept {calm_scaled} directional samples "
        f"vs only {calm_fixed} for the fixed 0.5% band"
    )
    assert calm_info["threshold"] < busy_info["threshold"]


def test_bar_sigma_excludes_the_overnight_gap():
    """
    Sigma must be estimated from within-session returns only. Including the
    first return of each session (which spans the overnight gap) inflates the
    estimate and over-widens the neutral band, silently discarding real signal.
    """
    df = _to_market_tz(make_intraday_history(
        n_sessions=30, daily_vol=0.008, overnight_gap_vol=0.05, seed=5,
    ))
    _labels, info = build_intraday_labels(df, horizon_bars=5, sigma_multiple=0.75)

    naive_sigma = float(df["Close"].pct_change().std())   # includes the gaps
    assert info["bar_sigma"] < naive_sigma / 2, (
        "bar_sigma looks contaminated by overnight gaps"
    )


def test_larger_sigma_multiple_yields_more_neutral_rows():
    df = _to_market_tz(make_intraday_history(n_sessions=20))
    shares = []
    for m in (0.5, 0.75, 1.0):
        labels, _ = build_intraday_labels(df, horizon_bars=5, sigma_multiple=m)
        labelled = labels.dropna()
        shares.append((labelled == 0).mean())
    assert shares[0] < shares[1] < shares[2]


def test_flat_series_raises_rather_than_dividing_by_zero():
    df = _to_market_tz(make_intraday_history(n_sessions=3))
    df["Close"] = 100.0
    with pytest.raises(ValueError, match="volatility"):
        build_intraday_labels(df, horizon_bars=5, sigma_multiple=0.75)


# ── Features ────────────────────────────────────────────────────────────────

def test_feature_matrix_has_expected_columns_and_no_nan(intraday_indicators_df):
    X, y, info = build_intraday_features(intraday_indicators_df, ticker="TEST", horizon_bars=5)

    assert list(X.columns) == INTRADAY_FEATURE_NAMES
    assert not X.isna().any().any()
    assert np.isfinite(X.values).all()
    assert set(y.unique()) <= {-1, 0, 1}
    assert len(X) == len(y) == info["n_samples"]


def test_intraday_feature_list_is_independent_of_the_frozen_daily_list():
    """
    feature_engineering.FEATURE_NAMES is frozen for saved daily-model
    compatibility. This module must not reuse or mutate it.
    """
    from data.feature_engineering import FEATURE_NAMES

    assert INTRADAY_FEATURE_NAMES is not FEATURE_NAMES
    assert "day_of_week" not in INTRADAY_FEATURE_NAMES, "day_of_week is near-useless intraday"
    for expected in ("minutes_since_open_norm", "price_vs_vwap", "pos_in_session_range"):
        assert expected in INTRADAY_FEATURE_NAMES


def test_minutes_since_open_is_bounded_and_rises_within_a_session(intraday_indicators_df):
    X, _y, _info = build_intraday_features(intraday_indicators_df, horizon_bars=5)
    col = X["minutes_since_open_norm"]
    assert col.min() >= 0.0 and col.max() <= 1.0
    assert col.nunique() > 5, "time-of-day feature is not varying"


def test_normalization_leaves_no_nan_and_skips_categorical_columns():
    df = _to_market_tz(make_intraday_history(n_sessions=20))
    from analysis.indicators import calculate_indicators
    from analysis.intraday_prediction import _add_intraday_features

    featured = _add_intraday_features(calculate_indicators(df))[INTRADAY_FEATURE_NAMES]
    normed = normalize_intraday_features(featured.dropna(), window=260)

    assert not normed.isna().any().any()
    # macd_hist_sign is a sign flag — normalizing it would destroy its meaning.
    assert set(np.unique(normed["macd_hist_sign"])) <= {-1.0, 0.0, 1.0}


def test_features_reject_too_little_history():
    small = _to_market_tz(make_intraday_history(n_sessions=2, bars_per_session=26))
    from analysis.indicators import calculate_indicators
    with pytest.raises(ValueError, match="at least"):
        build_intraday_features(calculate_indicators(small))


def test_naive_and_utc_indexes_produce_identical_features():
    """
    A naive index must be treated as market-local, not converted from UTC —
    otherwise 09:30 ET reads as 05:30 and every session feature is wrong.
    """
    from analysis.indicators import calculate_indicators

    aware = calculate_indicators(make_intraday_history(n_sessions=20))
    naive = aware.copy()
    naive.index = naive.index.tz_localize(None)
    utc = aware.copy()
    utc.index = utc.index.tz_convert("UTC")

    Xa, _, _ = build_intraday_features(aware, horizon_bars=5)
    Xn, _, _ = build_intraday_features(naive, horizon_bars=5)
    Xu, _, _ = build_intraday_features(utc, horizon_bars=5)

    assert len(Xa) == len(Xn) == len(Xu)
    np.testing.assert_allclose(
        Xa["minutes_since_open_norm"].values, Xn["minutes_since_open_norm"].values
    )
    np.testing.assert_allclose(
        Xa["minutes_since_open_norm"].values, Xu["minutes_since_open_norm"].values
    )


# ── Cost-aware tradeability ─────────────────────────────────────────────────

def test_marginal_accuracy_is_not_tradeable_after_costs():
    """
    A 53%-accurate model over a 0.35% sigma move is real but unprofitable once
    spread and commission are paid. Reporting accuracy alone would hide that.
    """
    verdict = assess_tradeability(0.53, horizon_sigma=0.0035, round_trip_cost_pct=0.02)
    assert verdict["gross_edge_pct"] > 0
    assert verdict["net_edge_pct"] < verdict["gross_edge_pct"]
    assert verdict["breakeven_accuracy"] > 0.5


def test_higher_accuracy_becomes_tradeable():
    weak = assess_tradeability(0.505, horizon_sigma=0.0035)
    strong = assess_tradeability(0.60, horizon_sigma=0.0035)
    assert not weak["is_tradeable"]
    assert strong["is_tradeable"]
    assert strong["net_edge_pct"] > weak["net_edge_pct"]


def test_costs_raise_the_breakeven_accuracy_bar():
    cheap = assess_tradeability(0.55, horizon_sigma=0.0035, round_trip_cost_pct=0.01)
    pricey = assess_tradeability(0.55, horizon_sigma=0.0035, round_trip_cost_pct=0.10)
    assert pricey["breakeven_accuracy"] > cheap["breakeven_accuracy"]
    assert pricey["net_edge_pct"] < cheap["net_edge_pct"]


# ── Train / predict ─────────────────────────────────────────────────────────

def test_train_returns_metrics_and_persists_a_loadable_model(intraday_indicators_df, isolated_intraday_storage):
    result = train_intraday_model("TEST", "15m", df=intraday_indicators_df)

    assert result["error"] is None
    assert result["horizon_bars"] in HORIZON_SEARCH_GRID
    assert 0.0 <= result["directional_accuracy"] <= 1.0
    assert result["horizon_minutes"] == result["horizon_bars"] * 15
    assert "tradeability" in result
    assert model_exists("TEST", "15m")

    meta = load_metadata("TEST", "15m")
    assert meta["interval"] == "15m"
    assert meta["horizon_bars"] == result["horizon_bars"]


def test_train_intraday_model_runs_hyperparam_search_via_daily_import(intraday_indicators_df, isolated_intraday_storage, monkeypatch):
    """Proves reuse, not reimplementation: train_intraday_model() must call
    ml_prediction.select_hyperparams()/select_rf_hyperparams() rather than
    forking its own search grid."""
    import analysis.ml_prediction as ml_prediction

    calls = {"select_hyperparams": 0, "select_rf_hyperparams": 0}
    real_select_hyperparams = ml_prediction.select_hyperparams
    real_select_rf_hyperparams = ml_prediction.select_rf_hyperparams

    def spy_select_hyperparams(*args, **kwargs):
        calls["select_hyperparams"] += 1
        return real_select_hyperparams(*args, **kwargs)

    def spy_select_rf_hyperparams(*args, **kwargs):
        calls["select_rf_hyperparams"] += 1
        return real_select_rf_hyperparams(*args, **kwargs)

    monkeypatch.setattr("analysis.intraday_prediction.select_hyperparams", spy_select_hyperparams)
    monkeypatch.setattr("analysis.intraday_prediction.select_rf_hyperparams", spy_select_rf_hyperparams)

    result = train_intraday_model("TEST", "15m", df=intraday_indicators_df)

    assert result["error"] is None
    assert calls["select_hyperparams"] == 1
    assert calls["select_rf_hyperparams"] == 1


def test_train_intraday_model_persists_hyperparam_overrides(intraday_indicators_df, isolated_intraday_storage):
    from analysis.ml_prediction import HYPERPARAM_SEARCH_GRID, RF_HYPERPARAM_SEARCH_GRID

    result = train_intraday_model("TEST", "15m", df=intraday_indicators_df)

    assert result["error"] is None
    assert result["hyperparam_overrides"] in HYPERPARAM_SEARCH_GRID
    assert result["rf_hyperparam_overrides"] in RF_HYPERPARAM_SEARCH_GRID

    meta = load_metadata("TEST", "15m")
    assert meta["hyperparam_overrides"] == result["hyperparam_overrides"]
    assert meta["rf_hyperparam_overrides"] == result["rf_hyperparam_overrides"]


def test_train_reports_structured_error_on_thin_history(isolated_intraday_storage):
    from analysis.indicators import calculate_indicators

    thin = calculate_indicators(make_intraday_history(n_sessions=3))
    result = train_intraday_model("TEST", "15m", df=thin)

    assert result["error"] is not None
    assert not model_exists("TEST", "15m")


def test_predict_auto_trains_then_returns_a_signal(intraday_indicators_df, isolated_intraday_storage):
    assert not model_exists("TEST", "15m")
    result = predict_intraday("TEST", "15m", df=intraday_indicators_df)

    assert result["error"] is None
    assert result["direction"] in ("bullish", "bearish", "neutral")
    assert 0.0 <= result["probability"] <= 1.0
    assert result["confidence"] in ("low", "medium", "high")
    assert result["interval"] == "15m"
    assert result["price_at_prediction"] > 0
    assert model_exists("TEST", "15m")


def test_predict_without_auto_train_errors_cleanly(intraday_indicators_df, isolated_intraday_storage):
    result = predict_intraday("TEST", "15m", df=intraday_indicators_df, auto_train=False)
    assert result["error"] is not None
    assert "not trained" in result["error"].lower() or "no 15m model" in result["error"].lower()


def test_predict_intraday_refuses_on_a_corrupted_last_bar(intraday_indicators_df, isolated_intraday_storage):
    """
    predict_intraday() shares ml_prediction's _price_sanity_error() rather
    than duplicating it, so a corrupted final bar is refused here the same
    way as the daily model — same failure class, same guard.
    """
    corrupted = intraday_indicators_df.copy()
    corrupted.iloc[-1, corrupted.columns.get_loc("Close")] = 1.0

    result = predict_intraday("TEST", "15m", df=corrupted)
    assert result["error"] is not None
    assert "deviates" in result["error"]


def test_predict_reuses_an_existing_model(intraday_indicators_df, isolated_intraday_storage):
    train_intraday_model("TEST", "15m", df=intraday_indicators_df)
    mtime = _xgb_path("TEST", "15m").stat().st_mtime

    predict_intraday("TEST", "15m", df=intraday_indicators_df)
    assert _xgb_path("TEST", "15m").stat().st_mtime == mtime, "predict retrained instead of loading"


def test_two_intervals_coexist_without_overwriting(isolated_intraday_storage):
    from analysis.indicators import calculate_indicators

    df15 = calculate_indicators(make_intraday_history(n_sessions=40, bars_per_session=26, interval_minutes=15))
    # 60 sessions, about what the provider's 60-day cap returns for 30m. 40
    # sessions of 13 bars leaves fewer directional rows than training needs.
    df30 = calculate_indicators(make_intraday_history(n_sessions=60, bars_per_session=13, interval_minutes=30))

    r15 = train_intraday_model("TEST", "15m", df=df15)
    r30 = train_intraday_model("TEST", "30m", df=df30)

    assert r15["error"] is None and r30["error"] is None
    assert model_exists("TEST", "15m") and model_exists("TEST", "30m")
    assert load_metadata("TEST", "15m")["interval"] == "15m"
    assert load_metadata("TEST", "30m")["interval"] == "30m"


# ── History ─────────────────────────────────────────────────────────────────

def test_history_empty_before_any_prediction(isolated_intraday_storage):
    hist = get_intraday_prediction_history("TEST", "15m", resolve=False)
    assert hist.empty
    assert "direction" in hist.columns


def test_prediction_round_trips_into_history(intraday_indicators_df, isolated_intraday_storage):
    predict_intraday("TEST", "15m", df=intraday_indicators_df)
    hist = get_intraday_prediction_history("TEST", "15m", resolve=False)

    assert len(hist) == 1
    assert hist.iloc[0]["direction"] in ("bullish", "bearish", "neutral")
    assert pd.notna(hist.iloc[0]["date"])
    assert pd.notna(hist.iloc[0]["price_at_prediction"])


def test_save_intraday_prediction_persists_indicator_snapshot(intraday_indicators_df, isolated_intraday_storage):
    """predict_intraday() must compute an indicator_snapshot and it must
    round-trip through save_intraday_prediction()/get_intraday_prediction_history()
    — mirrors the daily model's equivalent regression test."""
    result = predict_intraday("TEST", "15m", df=intraday_indicators_df)
    assert result["error"] is None
    assert isinstance(result["indicator_snapshot"], dict)
    assert result["indicator_snapshot"]

    hist = get_intraday_prediction_history("TEST", "15m", resolve=False)
    assert isinstance(hist.iloc[0]["indicator_snapshot"], dict)
    assert hist.iloc[0]["indicator_snapshot"] == result["indicator_snapshot"]


def test_intraday_history_backfills_missing_indicator_snapshot_for_legacy_rows(isolated_intraday_storage):
    """Rows logged before indicator_snapshot existed must backfill to None."""
    import json
    from analysis.intraday_prediction import _predictions_path

    record = {
        "predicted_at": "2026-06-01T10:00:00-04:00", "date": "2026-06-01T10:00:00-04:00",
        "ticker": "TEST", "interval": "15m", "bar_timestamp": "2026-06-01T10:00:00-04:00",
        "direction": "bullish", "probability": 0.6, "confidence": "medium",
        "horizon_bars": 5, "horizon_minutes": 75, "model_accuracy": 0.55,
        "price_at_prediction": 500.0, "actual_outcome": None, "correct": None,
    }
    path = _predictions_path("TEST", "15m")
    with open(path, "w") as f:
        f.write(json.dumps(record) + "\n")

    hist = get_intraday_prediction_history("TEST", "15m", resolve=False)
    assert hist.iloc[0]["indicator_snapshot"] is None


def test_history_appends_rather_than_overwrites(intraday_indicators_df, isolated_intraday_storage):
    # Two different bars. A repeat from the same bar is deliberately not logged
    # (see test_prediction_dedupe.py).
    predict_intraday("TEST", "15m", df=intraday_indicators_df.iloc[:-1])
    predict_intraday("TEST", "15m", df=intraday_indicators_df)
    assert len(get_intraday_prediction_history("TEST", "15m", resolve=False)) == 2


def test_history_parses_a_mixed_naive_and_aware_log(isolated_intraday_storage):
    """
    Regression guard for the bug that hid weeks of daily predictions: a log
    mixing naive and tz-aware timestamps must parse every row, not coerce the
    newer ones to NaT.
    """
    path = _predictions_path("TEST", "15m")
    rows = [
        {"date": "2026-07-06T10:00:00", "direction": "bullish", "probability": 0.7,
         "confidence": "high", "horizon_minutes": 75},
        {"date": "2026-07-07T10:00:00-04:00", "direction": "bearish", "probability": 0.3,
         "confidence": "high", "horizon_minutes": 75},
    ]
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    hist = get_intraday_prediction_history("TEST", "15m", resolve=False)
    assert len(hist) == 2
    assert hist["date"].notna().all(), "a tz-aware row was coerced to NaT"


def test_history_tolerates_malformed_lines(isolated_intraday_storage):
    path = _predictions_path("TEST", "15m")
    with open(path, "w") as f:
        f.write('{"date": "2026-07-06T10:00:00-04:00", "direction": "bullish"}\n')
        f.write("not json at all\n")
        f.write("\n")
    assert len(get_intraday_prediction_history("TEST", "15m", resolve=False)) == 1


def test_save_records_the_interval_so_resolution_uses_the_right_bars(isolated_intraday_storage):
    save_intraday_prediction("TEST", "15m", {
        "direction": "bullish", "probability": 0.7, "confidence": "high",
        "horizon_bars": 5, "horizon_minutes": 75, "price_at_prediction": 500.0,
        "bar_timestamp": "2026-07-06T10:00:00-04:00",
    })
    with open(_predictions_path("TEST", "15m")) as f:
        record = json.loads(f.readline())
    assert record["interval"] == "15m"
    assert record["horizon_bars"] == 5
    assert record["actual_outcome"] is None


# ── The neutral band is fixed, not searched ──────────────────────────────────

def test_sigma_multiple_is_a_scalar_not_a_search_grid():
    """
    Regression guard. Searching the band made every candidate a different exam:
    a wider band keeps only large obvious moves, which are mechanically easier to
    call, so accuracy rose for reasons unrelated to model quality and the search
    reliably picked the widest option. Measured on real SPY logs it had pushed the
    15m band above the median realized move, leaving 80% of live predictions
    permanently ungradeable.
    """
    from analysis import intraday_prediction as ip

    assert isinstance(ip.SIGMA_MULTIPLE, float)
    assert not hasattr(ip, "SIGMA_MULTIPLE_GRID"), (
        "the band grid is back — accuracy is no longer comparable across candidates"
    )


def test_every_label_candidate_uses_the_same_band(monkeypatch, intraday_indicators_df):
    """
    The surviving search varies only horizon_bars. If two candidates were scored
    under different bands their accuracies would not be comparable, which is the
    whole reason the grid was removed.
    """
    from analysis import intraday_prediction as ip

    seen = []
    real = ip.build_intraday_features

    def spy(df, **kwargs):
        seen.append(kwargs.get("sigma_multiple"))
        return real(df, **kwargs)

    monkeypatch.setattr(ip, "build_intraday_features", spy)
    try:
        ip.select_intraday_label_scheme(intraday_indicators_df, "TEST", "15m")
    except ValueError:
        pass  # too little synthetic history is fine; we only care what was asked for

    assert seen, "no label candidates were evaluated"
    assert set(seen) == {ip.SIGMA_MULTIPLE}, (
        f"candidates were scored under differing bands: {sorted(set(seen))}"
    )


def test_fallback_horizon_leaves_most_of_each_session_labelable():
    """
    Labels never cross the close, so an h-bar horizon can only label the first
    (bars_per_session - h) bars of a session. The old fixed 5-bar fallback left
    2 of 7 bars at 1h, which starved training below MIN_DIRECTIONAL_SAMPLES.
    """
    for interval, spec in INTERVAL_SPECS.items():
        h = spec["fallback_horizon_bars"]
        assert h in HORIZON_SEARCH_GRID, f"{interval} fallback {h} is not a searched horizon"
        labelable = spec["bars_per_session"] - h
        assert labelable >= spec["bars_per_session"] / 2, (
            f"{interval} fallback of {h} bars labels only {labelable} of "
            f"{spec['bars_per_session']} bars per session"
        )


def test_1h_fetches_the_providers_full_hourly_window():
    """yfinance serves ~730 days of 1h bars; 180 days was too thin to train on."""
    assert INTERVAL_SPECS["1h"]["max_period"] == "730d"


def test_1h_fallback_uses_three_bar_horizon(monkeypatch):
    """
    When no searched horizon clears the accuracy floor, 1h falls back to 3 bars,
    not 5, and that choice yields more training rows than 5 would.
    """
    from analysis import intraday_prediction as ip
    from analysis.indicators import calculate_indicators

    df = calculate_indicators(make_intraday_history(
        n_sessions=250, bars_per_session=7, interval_minutes=60, seed=5,
    ))
    # Force the fallback path regardless of what the synthetic walk scores.
    monkeypatch.setattr(ip, "_MIN_SEARCH_ACCURACY", 1.01)

    choice = ip.select_intraday_label_scheme(df, "TEST", "1h")

    assert choice["horizon_bars"] == 3
    assert choice["sigma_multiple"] == ip.SIGMA_MULTIPLE
    assert len(choice["X"]) >= ip.MIN_DIRECTIONAL_SAMPLES

    _X5, y5, _ = ip.build_intraday_features(
        df, ticker="TEST", horizon_bars=5, sigma_multiple=ip.SIGMA_MULTIPLE, interval="1h",
    )
    assert len(choice["X"]) > int((y5 != 0).sum())


def test_fixed_band_keeps_a_usable_share_of_rows_gradeable(intraday_indicators_df):
    """
    The band has to sit near the typical move, not above it. Above it, most
    predictions resolve inside the band and can never be scored — which is what
    made 15m live accuracy unmeasurable regardless of how long you waited.
    """
    from analysis import intraday_prediction as ip

    X, y, _info = ip.build_intraday_features(
        intraday_indicators_df, ticker="TEST", horizon_bars=5,
        sigma_multiple=ip.SIGMA_MULTIPLE, interval="15m",
    )
    retained = float((y != 0).mean())
    assert 0.25 <= retained <= 0.75, (
        f"{retained:.0%} of rows directional at sigma_multiple="
        f"{ip.SIGMA_MULTIPLE} — the band is badly mis-sized for this bar size"
    )


def test_horizon_volatility_is_measured_not_extrapolated():
    """
    The band must be sized from the realized h-bar move, not from the 1-bar move
    scaled by sqrt(h).

    sqrt(h) assumes successive bar returns are independent. Intraday they are
    not, so the extrapolation drifts — and drifts differently per interval. On
    real SPY logs, comparing median|move| against the predicted sigma (expected
    ~0.6745 for a normal) gave 0.58 at 5m but 0.89 at 1h: a 32% under-estimate
    that left 1h retaining 74% of rows while the others sat near 50% at the same
    sigma_multiple.

    Constructed here with positive autocorrelation, which is what breaks sqrt(h):
    a trending series has an h-bar move genuinely larger than sqrt(h) times its
    1-bar move, so an extrapolated band comes out too narrow.
    """
    from analysis.indicators import calculate_indicators
    from config.tz import MARKET_TZ

    from analysis import intraday_prediction as ip

    rng = np.random.default_rng(11)
    rows, px, prev = [], 100.0, 0.0
    for day in pd.bdate_range("2026-05-01", periods=45):
        prev = 0.0
        for b in range(26):
            ts = pd.Timestamp(f"{day.date()} 09:30", tz=MARKET_TZ) + pd.Timedelta(minutes=15 * b)
            r = 0.35 * prev + rng.normal(0, 0.0012)   # trending, not independent
            prev = r
            px *= float(np.exp(r))
            rows.append((ts, px * 0.9995, px * 1.0015, px * 0.9985, px, 1_000_000))
    df = pd.DataFrame(
        rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"]
    ).set_index("ts")

    horizon = 5
    _labels, info = ip.build_intraday_labels(
        df, horizon_bars=horizon, sigma_multiple=ip.SIGMA_MULTIPLE, vol_window=130,
    )

    # What sqrt-scaling would have predicted, from the same series.
    sessions = ip._session_ids(df.index)
    one_bar = df["Close"].pct_change().where(sessions.shift(1) == sessions)
    extrapolated = float(one_bar.std() * np.sqrt(horizon))
    measured = info["horizon_sigma"]

    assert measured > extrapolated, (
        f"on a trending series the realized {horizon}-bar sigma ({measured:.5f}) must "
        f"exceed the sqrt-extrapolated one ({extrapolated:.5f}); got the reverse, so "
        "the band is still being extrapolated"
    )


@pytest.mark.parametrize("interval", ["5m", "15m", "30m", "1h"])
def test_retention_is_comparable_across_intervals(interval):
    """
    At a fixed sigma_multiple every interval should keep a similar share of rows
    gradeable. Before the band was measured directly this ranged from 20% (15m)
    to 74% (1h) on real models, which meant accuracy was not comparable between
    timeframes and 15m could not be validated live at all.
    """
    from analysis.indicators import calculate_indicators
    from config.tz import MARKET_TZ

    from analysis import intraday_prediction as ip

    spec = ip.INTERVAL_SPECS[interval]
    bars = spec["bars_per_session"]
    step = int(390 / bars)
    rng = np.random.default_rng(7)
    rows, px, prev = [], 100.0, 0.0
    for day in pd.bdate_range("2026-05-01", periods=60):
        prev = 0.0
        for b in range(bars):
            ts = pd.Timestamp(f"{day.date()} 09:30", tz=MARKET_TZ) + pd.Timedelta(minutes=step * b)
            r = 0.35 * prev + rng.normal(0, 0.0012)
            prev = r
            px *= float(np.exp(r))
            rows.append((ts, px * 0.9995, px * 1.0015, px * 0.9985, px, 1_000_000))
    df = pd.DataFrame(
        rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"]
    ).set_index("ts")

    _X, y, _info = ip.build_intraday_features(
        calculate_indicators(df), ticker="T", horizon_bars=5,
        sigma_multiple=ip.SIGMA_MULTIPLE, interval=interval,
    )
    retained = float((y != 0).mean())
    assert 0.35 <= retained <= 0.65, (
        f"{interval} retained {retained:.0%} at sigma_multiple={ip.SIGMA_MULTIPLE}; "
        "intervals should be within a comparable band of each other"
    )
