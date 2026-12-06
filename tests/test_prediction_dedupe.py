"""
One logged prediction per bar.

Predictions come only from finished bars, so predicting twice before the next
bar closes produces a second row that grades against the same outcome. Logging
it would count one outcome twice. The first call for a bar is kept.
"""
import json

import pytest

import analysis.ml_prediction as ml
import analysis.intraday_prediction as intra


def _rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_daily_repeat_from_the_same_bar_is_not_logged(synthetic_indicators_df, isolated_storage):
    first = ml.predict("ZZDUP", synthetic_indicators_df)
    second = ml.predict("ZZDUP", synthetic_indicators_df)

    assert first["logged"] is True and first["duplicate_of"] is None
    assert second["logged"] is False
    assert second["duplicate_of"] == _rows(ml._predictions_path("ZZDUP"))[0]["predicted_at"]
    assert "already in the log" in second["log_note"]
    assert len(_rows(ml._predictions_path("ZZDUP"))) == 1


def test_daily_first_call_stands_after_a_retrain(synthetic_indicators_df, isolated_storage):
    ml.predict("ZZDUP", synthetic_indicators_df)
    kept = _rows(ml._predictions_path("ZZDUP"))[0]

    ml.train_model("ZZDUP", synthetic_indicators_df)
    again = ml.predict("ZZDUP", synthetic_indicators_df)

    rows = _rows(ml._predictions_path("ZZDUP"))
    assert len(rows) == 1
    assert rows[0] == kept
    assert again["logged"] is False


def test_daily_next_bar_is_logged(synthetic_indicators_df, isolated_storage):
    ml.predict("ZZDUP", synthetic_indicators_df.iloc[:-1])
    nxt = ml.predict("ZZDUP", synthetic_indicators_df)

    assert nxt["logged"] is True
    assert len(_rows(ml._predictions_path("ZZDUP"))) == 2


def test_legacy_rows_without_a_bar_never_block_a_save(isolated_storage):
    path = ml._predictions_path("ZZLEG")
    with open(path, "w") as f:
        f.write(json.dumps({"predicted_at": "2026-07-01T10:00:00", "direction": "bullish"}) + "\n")

    out = ml.save_prediction("ZZLEG", {"direction": "bearish", "bar_date": "2026-07-01"})

    assert out["logged"] is True
    assert len(_rows(path)) == 2


def test_persist_false_reports_not_logged(synthetic_indicators_df, isolated_storage):
    ml.train_model("ZZNP", synthetic_indicators_df)
    out = ml.predict("ZZNP", synthetic_indicators_df, persist=False)

    assert out["logged"] is False and out["duplicate_of"] is None
    assert not ml._predictions_path("ZZNP").exists()


def test_intraday_repeat_from_the_same_bar_is_not_logged(intraday_indicators_df, isolated_intraday_storage):
    first = intra.predict_intraday("ZZDUP", "15m", df=intraday_indicators_df)
    second = intra.predict_intraday("ZZDUP", "15m", df=intraday_indicators_df)

    assert first["logged"] is True
    assert second["logged"] is False and second["duplicate_of"]
    assert len(_rows(intra._predictions_path("ZZDUP", "15m"))) == 1


def test_intraday_intervals_are_deduped_separately(intraday_indicators_df, isolated_intraday_storage):
    # Same bar timestamp in two interval logs is two different predictions.
    a = intra.save_intraday_prediction("ZZDUP", "15m", {"bar_timestamp": "2026-07-01T10:00:00-04:00"})
    b = intra.save_intraday_prediction("ZZDUP", "30m", {"bar_timestamp": "2026-07-01T10:00:00-04:00"})
    assert a["logged"] and b["logged"]
