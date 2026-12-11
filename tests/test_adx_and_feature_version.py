"""
ADX -DM fix (2026-12-07) and the version guards that keep old models from
predicting on the corrected feature.
"""
import json

import numpy as np
import pandas as pd

from analysis.indicators import calculate_indicators


def _trend(step: float, n: int = 60) -> pd.DataFrame:
    close = 100 + step * np.arange(n, dtype=float)
    return pd.DataFrame(
        {"Open": close - 0.2 * np.sign(step), "High": close + 0.5, "Low": close - 0.5,
         "Close": close, "Volume": 1_000_000},
        index=pd.bdate_range("2026-01-01", periods=n),
    )


def test_steady_downtrend_drives_minus_di_not_plus_di():
    """The old down-move (low - low[1]) was never positive in a downtrend, so -DI read 0."""
    last = calculate_indicators(_trend(-1.0)).iloc[-1]
    assert last["MINUS_DI"] > 50
    assert last["PLUS_DI"] == 0
    assert last["ADX"] > 90


def test_steady_uptrend_drives_plus_di():
    last = calculate_indicators(_trend(+1.0)).iloc[-1]
    assert last["PLUS_DI"] > 50
    assert last["MINUS_DI"] == 0
    assert last["ADX"] > 90


def test_daily_predict_refuses_a_model_saved_before_the_adx_fix(synthetic_indicators_df, isolated_storage):
    from analysis.ml_prediction import FEATURE_VERSION, predict, train_model

    assert train_model("ZZVER", synthetic_indicators_df).get("error") is None
    acc_path = isolated_storage / "ZZVER_accuracy.json"
    meta = json.loads(acc_path.read_text())
    assert meta["feature_version"] == FEATURE_VERSION

    meta.pop("feature_version")  # what a pre-fix model's metadata looks like
    acc_path.write_text(json.dumps(meta))
    out = predict("ZZVER", synthetic_indicators_df, persist=False)
    assert out["needs_retrain"] is True
    assert "Retrain" in out["error"]


def test_intraday_norm_version_was_bumped_for_the_adx_fix():
    from analysis.intraday_prediction import FEATURE_NORM_VERSION

    assert FEATURE_NORM_VERSION >= 3
