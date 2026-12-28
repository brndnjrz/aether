"""
Intraday ML direction prediction — 15-minute (and other intraday) bars.

Deliberately a **separate module** from analysis/ml_prediction.py rather than an
interval parameter threaded through it. `ml_prediction.predict()` is called from
two pages (Trading Desk, Research), so modifying it to
serve intraday bars would put both in the blast radius of every change here.
This module instead **reuses ml_prediction's scaffolding read-only** — the
walk-forward runner, the model configs, and the label helpers are all pure and
bar-size agnostic, so they can be imported and called without being edited.

Nothing in this module writes to a daily model's files. Storage paths carry the
interval (`SPY_15m_xgb.pkl`), so a daily `SPY_xgb.pkl` and its prediction
history are never opened for writing from here.

Two things genuinely differ from the daily model, and both are correctness
issues rather than plumbing:

1. **Volatility-scaled neutral thresholds.** The daily grid uses a fixed +/-0.5%
   band. On 15-minute bars a 5-bar move spans 75 minutes, where 0.5% is a very
   large move — it would label 66-93% of bars neutral, and `_filter_directional`
   drops every neutral row before training. The survivors would all come from
   high-volatility windows: a biased sample that won't generalize. Here the
   threshold is a multiple of realized per-bar sigma scaled by sqrt(horizon), so
   the directional/neutral split stays sane at any bar size.

   That multiple is **fixed, not searched** (SIGMA_MULTIPLE). Searching it
   reintroduced the same failure in a subtler form: the search kept picking the
   widest band, because a wider band retains only large obvious moves and so
   scores higher for reasons that have nothing to do with the model. On real SPY
   logs it had driven the 15m band above the median realized move, leaving 80% of
   live predictions permanently ungradeable.

2. **Session-boundary label masking.** A forward return computed with
   `pct_change(n).shift(-n)` across an intraday index silently spans the
   overnight gap for the last n bars of every session. That gap is not something
   intraday features can predict, so those rows are labelled NaN and dropped
   rather than training the model on noise.

Intraday features add what actually matters within a session — minutes since the
open, position relative to session VWAP and the opening range — and drop
`day_of_week`, which carries almost no information inside a 60-day window.

Data ceiling: the provider caps 15m history at roughly 60 calendar days (~1560
bars). That is more rows than the daily model's 2-year set, but only 60 days of
regime diversity, so an intraday model goes stale far faster than a daily one.
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from config.tz import MARKET_TZ, now_et_iso

# ── Read-only reuse from the daily module ────────────────────────────────────
# These are pure, stateless, and make no assumption about bar size. Importing
# them keeps the ensemble/validation logic identical between daily and intraday
# without editing analysis/ml_prediction.py.
from analysis.ml_prediction import (
    _directional_accuracy,
    _filter_directional,
    _fit_predict_proba,
    _gbc_config,
    _jsonl_lock,
    _logreg_config,
    _majority_class_baseline,
    _price_sanity_error,
    _duplicate_result,
    _find_logged_bar,
    _read_jsonl,
    _UNSET,
    _reliability_from_holdout,
    _rf_config,
    _rewrite_jsonl_atomic,
    _run_walk_forward,
    _run_walk_forward_multi,
    _score_ensemble_weights,
    _softmax_ensemble_weights,
    _to_binary_labels,
    _xgb_config,
    _STORAGE_DIR,
    select_hyperparams,
    select_rf_hyperparams,
)
from config.settings import HOLDOUT_FRACTION, MIN_HOLDOUT_SAMPLES
from data.feature_engineering import class_balance_check

logger = logging.getLogger(__name__)

try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False
    logger.warning("intraday_prediction: xgboost unavailable — ensemble falls back to RandomForest only")

from sklearn.ensemble import RandomForestClassifier

# ── Supported intervals ──────────────────────────────────────────────────────
# bars_per_session is used to scale volatility and normalization windows. Values
# assume a 6.5-hour regular session (09:30-16:00 ET).
#
# max_period is the provider's ceiling for each bar size: yfinance serves ~60
# days of 5m/15m/30m bars and ~730 days of 1h bars. 1h needs the full 730: with
# 7 bars a session and labels that never cross the close, 180 days left fewer
# directional samples than MIN_DIRECTIONAL_SAMPLES.
#
# fallback_horizon_bars is the label horizon used when no searched horizon
# clears _MIN_SEARCH_ACCURACY. It must leave several bars per session that can
# be labeled (bars_per_session - horizon); 5 bars at 1h leaves only 2 of 7.
INTERVAL_SPECS: Dict[str, Dict[str, Any]] = {
    "5m":  {"minutes": 5,  "bars_per_session": 78, "max_period": "60d",  "fallback_horizon_bars": 5},
    "15m": {"minutes": 15, "bars_per_session": 26, "max_period": "60d",  "fallback_horizon_bars": 5},
    "30m": {"minutes": 30, "bars_per_session": 13, "max_period": "60d",  "fallback_horizon_bars": 5},
    "1h":  {"minutes": 60, "bars_per_session": 7,  "max_period": "730d", "fallback_horizon_bars": 3},
}
DEFAULT_INTERVAL = "15m"

# Horizons in *bars*, not days. At 15m these are 45 / 75 / 150 minutes.
HORIZON_SEARCH_GRID: List[int] = [3, 5, 10]

# Neutral band as a multiple of the realized sigma of an h-bar move.
#
# FIXED, deliberately not searched. Searching it made every candidate a
# different exam: a wider band keeps only the large, obvious moves, which are
# mechanically easier to call, so raw accuracy rises for a reason that has
# nothing to do with the model being better. The search reliably picked the
# widest option — 1.0 for both 5m and 15m — and the comparison it won was
# invalid, because accuracy at a 0.244% threshold is not commensurable with
# accuracy at a 0.106% one.
#
# Three things that cost, all of them measured on real SPY logs:
#   - Accuracy stopped being comparable across retrains, intervals, and time.
#     A change in the number could mean a change in the grading scale.
#   - Retention collapsed at short intervals: 32% of realized 5m moves and only
#     20% of 15m moves cleared their band, so four of five 15m predictions could
#     never be graded at all and live accuracy was unmeasurable no matter how
#     long you waited.
#   - It was a third argmax stage feeding the selection bias the holdout exists
#     to expose.
#
# 0.75 is the value this module was designed around before the search was added
# — see the docstring above on why a fixed percentage band is wrong for intraday
# bars. Measured retention at 0.75: 49% (5m), 40% (15m), 52% (30m), 74% (1h).
# Because the band scales as sigma * sqrt(horizon_bars), holding the multiple
# fixed also keeps retention roughly constant as HORIZON_SEARCH_GRID varies, so
# the surviving search stage compares like with like too.
#
# 1h sits high at 74%, which points at its trailing sigma running low — only 7
# bars per session makes for a thin vol_window. That is a separate issue from
# this one and is not a reason to reintroduce the search.
SIGMA_MULTIPLE: float = 0.75

MIN_ROWS_REQUIRED: int = 200
MIN_DIRECTIONAL_SAMPLES: int = 150
_SEARCH_N_SPLITS: int = 4
_FULL_N_SPLITS: int = 10  # full walk-forward for reporting; see ml_prediction
_MIN_SEARCH_ACCURACY: float = 0.50

# Bump whenever the feature normalization changes in a way that makes an
# existing model's learned splits invalid. predict_intraday() refuses to load a
# model saved under an older value rather than silently mispredicting against
# z-scores it was never fitted on. v2: normalize before neutral-filtering, so
# training and inference share one reference population. v3 (2026-12-07): ADX
# -DM fix in analysis/indicators.py changes adx_norm.
FEATURE_NORM_VERSION: int = 3

# Feature list for intraday models. Independent of feature_engineering's
# FEATURE_NAMES, which must stay frozen for daily model compatibility.
INTRADAY_FEATURE_NAMES: List[str] = [
    "rsi_norm",
    "rsi_5_norm",
    "macd_hist_sign",
    "adx_norm",
    "atr_pct",
    "bb_pct",
    "vol_ratio",
    "price_vs_sma20",
    "price_vs_sma50",
    "ret_1b",              # 1-bar return
    "ret_3b",
    "ret_5b",
    "hv_ratio",
    "obv_slope",
    "stoch_k_norm",
    "hl_range_pct",
    # ── Intraday-specific ────────────────────────────────────────────────────
    "minutes_since_open_norm",   # 0 at the open, 1 at the close
    "price_vs_vwap",             # (Close - session VWAP) / session VWAP
    "vwap_dist_atr",             # same distance expressed in ATRs
    "pos_in_session_range",      # 0 at session low, 1 at session high
    "pos_in_opening_range",      # position relative to the first 30 min
    "ret_since_open",            # return from the session's first close
]


# ── Storage (interval-scoped — never collides with daily model files) ────────

def _interval_tag(interval: str) -> str:
    if interval not in INTERVAL_SPECS:
        raise ValueError(f"interval must be one of {sorted(INTERVAL_SPECS)}; got {interval!r}")
    return interval


def _xgb_path(ticker: str, interval: str) -> Path:
    return _STORAGE_DIR / f"{ticker.upper()}_{_interval_tag(interval)}_xgb.pkl"


def _rf_path(ticker: str, interval: str) -> Path:
    return _STORAGE_DIR / f"{ticker.upper()}_{_interval_tag(interval)}_rf.pkl"


def _accuracy_path(ticker: str, interval: str) -> Path:
    return _STORAGE_DIR / f"{ticker.upper()}_{_interval_tag(interval)}_accuracy.json"


def _predictions_path(ticker: str, interval: str) -> Path:
    return _STORAGE_DIR / f"{ticker.upper()}_{_interval_tag(interval)}_predictions.jsonl"


# ── Model versioning (Prediction Improvement Engine, Phase 7) ────────────────
# Mirrors ml_prediction.py's versioning exactly, interval-scoped. A parallel
# archive tree alongside the flat "latest" files — _xgb_path()/_rf_path()/
# _accuracy_path() above are never touched by any of this.

_VERSION_HISTORY_COLUMNS = [
    "version", "ticker", "interval", "archived_at", "directional_accuracy",
    "accuracy_std", "mean_auc", "is_reliable", "horizon_bars", "sigma_multiple",
    "hyperparam_overrides", "rf_hyperparam_overrides", "ensemble_weights",
    "trained_at", "rolled_back_from_latest",
]


def _versions_dir(ticker: str, interval: str, create: bool = False) -> Path:
    """Path accessor — see ml_prediction._versions_dir. create=True only writes."""
    d = _STORAGE_DIR / "versions" / f"{ticker.upper()}_{_interval_tag(interval)}"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def _version_history_path(ticker: str, interval: str) -> Path:
    return _versions_dir(ticker, interval) / "history.jsonl"


def _next_version_number(ticker: str, interval: str) -> int:
    path = _version_history_path(ticker, interval)
    if not path.exists():
        return 1
    max_version = 0
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                max_version = max(max_version, int(record.get("version", 0)))
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
    return max_version + 1


def _archive_current_version(ticker: str, interval: str, acc_record: Dict[str, Any]) -> int:
    """Same contract as ml_prediction._archive_current_version(), interval-scoped."""
    ticker = ticker.upper()
    xgb_path = _xgb_path(ticker, interval)
    rf_path = _rf_path(ticker, interval)
    acc_path = _accuracy_path(ticker, interval)
    if not (xgb_path.exists() and rf_path.exists()):
        return 0

    version = _next_version_number(ticker, interval)
    versions_dir = _versions_dir(ticker, interval, create=True)
    try:
        shutil.copy2(xgb_path, versions_dir / f"v{version}_xgb.pkl")
        shutil.copy2(rf_path, versions_dir / f"v{version}_rf.pkl")
        if acc_path.exists():
            shutil.copy2(acc_path, versions_dir / f"v{version}_accuracy.json")
        history_record = {
            "version": version,
            "ticker": ticker,
            "interval": interval,
            "archived_at": now_et_iso(),
            "directional_accuracy": acc_record.get("directional_accuracy"),
            "accuracy_std": acc_record.get("accuracy_std"),
            "mean_auc": acc_record.get("mean_auc"),
            "is_reliable": acc_record.get("is_reliable"),
            "horizon_bars": acc_record.get("horizon_bars"),
            "sigma_multiple": acc_record.get("sigma_multiple"),
            "hyperparam_overrides": acc_record.get("hyperparam_overrides"),
            "rf_hyperparam_overrides": acc_record.get("rf_hyperparam_overrides"),
            "ensemble_weights": acc_record.get("ensemble_weights"),
            "trained_at": acc_record.get("trained_at"),
            "rolled_back_from_latest": False,
        }
        with open(_version_history_path(ticker, interval), "a") as f:
            f.write(json.dumps(history_record) + "\n")
        logger.info("_archive_current_version: %s %s archived as v%d", ticker, interval, version)
        return version
    except Exception as exc:
        logger.warning("_archive_current_version: failed to archive %s %s: %s", ticker, interval, exc)
        return 0


def get_version_history(ticker: str, interval: str = DEFAULT_INTERVAL) -> pd.DataFrame:
    """Same contract as ml_prediction.get_version_history(), interval-scoped."""
    path = _version_history_path(ticker, interval)
    if not path.exists():
        return pd.DataFrame(columns=_VERSION_HISTORY_COLUMNS)

    records = _read_jsonl(path)
    if not records:
        return pd.DataFrame(columns=_VERSION_HISTORY_COLUMNS)

    df = pd.DataFrame(records)
    for col in _VERSION_HISTORY_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[_VERSION_HISTORY_COLUMNS].sort_values("version", ascending=False).reset_index(drop=True)


def rollback_to_version(ticker: str, interval: str, version: int) -> Dict[str, Any]:
    """Same contract as ml_prediction.rollback_to_version(), interval-scoped."""
    ticker = ticker.upper()
    out: Dict[str, Any] = {
        "ticker": ticker, "interval": interval, "rolled_back_to_version": None,
        "new_current_version_archived": None, "error": None,
    }

    versions_dir = _versions_dir(ticker, interval, create=True)
    src_xgb = versions_dir / f"v{version}_xgb.pkl"
    src_rf = versions_dir / f"v{version}_rf.pkl"
    src_acc = versions_dir / f"v{version}_accuracy.json"
    if not (src_xgb.exists() and src_rf.exists()):
        out["error"] = f"Version {version} not found for {ticker} {interval}."
        return out

    current_meta = load_metadata(ticker, interval)
    archived_version = _archive_current_version(ticker, interval, current_meta)
    out["new_current_version_archived"] = archived_version or None

    try:
        shutil.copy2(src_xgb, _xgb_path(ticker, interval))
        shutil.copy2(src_rf, _rf_path(ticker, interval))
        if src_acc.exists():
            shutil.copy2(src_acc, _accuracy_path(ticker, interval))
    except Exception as exc:
        out["error"] = f"Rollback failed: {exc}"
        return out

    try:
        with open(_version_history_path(ticker, interval), "a") as f:
            f.write(json.dumps({
                "version": version, "ticker": ticker, "interval": interval,
                "archived_at": now_et_iso(), "rolled_back_from_latest": True,
            }) + "\n")
    except Exception as exc:
        logger.warning("rollback_to_version: could not append history record for %s %s: %s", ticker, interval, exc)

    out["rolled_back_to_version"] = version
    logger.info(
        "rollback_to_version: %s %s rolled back to v%d (archived previous latest as v%s)",
        ticker, interval, version, archived_version,
    )
    return out


def model_exists(ticker: str, interval: str = DEFAULT_INTERVAL) -> bool:
    return _xgb_path(ticker, interval).exists() and _rf_path(ticker, interval).exists()


def load_metadata(ticker: str, interval: str = DEFAULT_INTERVAL) -> Dict[str, Any]:
    """Read the saved accuracy/config record, or {} if the model is untrained."""
    path = _accuracy_path(ticker, interval)
    if not path.exists():
        return {}
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("load_metadata: could not read %s: %s", path, exc)
        return {}


# ── Session helpers ──────────────────────────────────────────────────────────

def _to_market_tz(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the index to America/New_York. A naive index is assumed to already
    be market-local (the provider returns exchange-local timestamps for
    intraday intervals) and is localized rather than shifted — converting from
    UTC instead would move 09:30 ET to 05:30 and break every session boundary.
    """
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize(MARKET_TZ)
    else:
        idx = idx.tz_convert(MARKET_TZ)
    out = df.copy()
    out.index = idx
    return out


def _session_ids(index: pd.DatetimeIndex) -> pd.Series:
    """Integer session id per bar, so boundaries can be compared cheaply."""
    dates = index.normalize()
    return pd.Series(pd.factorize(dates)[0], index=index)


def _minutes_since_open(index: pd.DatetimeIndex) -> pd.Series:
    mins = (index.hour - 9) * 60 + (index.minute - 30)
    return pd.Series(mins, index=index).astype("float32")


# ── Labels ───────────────────────────────────────────────────────────────────

def build_intraday_labels(
    df: pd.DataFrame,
    horizon_bars: int,
    sigma_multiple: float,
    vol_window: int = 130,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Forward-return direction labels for intraday bars.

    Three differences from the daily labeller, all correctness rather than
    plumbing:

    - The forward window must stay inside one session. A bar whose h-bar-ahead
      close belongs to a later session gets a NaN label and is dropped, so the
      model is never trained to "predict" an overnight gap it cannot see.
    - The neutral band is `sigma_multiple * sigma_t * sqrt(horizon_bars)`. A
      fixed percentage band calibrated for daily bars labels the overwhelming
      majority of intraday bars neutral, and the survivors come only from
      high-volatility windows — a biased training sample.
    - `sigma_t` is a **trailing** estimate over `vol_window` bars, using only
      returns up to and including bar t. A full-series sigma would make bar t's
      label depend on future bars, which is label-definition leakage, and would
      also fix one threshold across changing volatility regimes.

    Sigma is estimated from within-session returns only. The first return of
    each session spans the overnight gap, which is far larger than an intraday
    bar move and would inflate the estimate.

    Returns (labels, info) where labels holds {1, -1, 0, NaN}.
    """
    if horizon_bars < 1:
        raise ValueError("horizon_bars must be >= 1")

    close = df["Close"]
    fwd_ret = close.pct_change(horizon_bars).shift(-horizon_bars)
    sessions = _session_ids(df.index)

    intra_session_ret = close.pct_change().where(sessions.shift(1) == sessions)

    # Volatility of an h-bar move, measured directly rather than extrapolated
    # from the 1-bar figure by sqrt(h).
    #
    # sqrt(h) scaling assumes successive bar returns are independent. Intraday
    # they are not — they mean-revert at short horizons and trend at longer ones
    # — so the extrapolation drifts, and it drifts differently per interval.
    # Measured against realized SPY moves, where median|move| should be ~0.6745
    # sigma for a normal:
    #
    #     5m   ratio 0.58  (-13%)  band too wide
    #     15m  ratio 0.73  ( +9%)
    #     30m  ratio 0.72  ( +7%)
    #     1h   ratio 0.89  (+32%)  band far too narrow
    #
    # The 1h error is the worst because it compounds fastest: 7 bars per session
    # means a 5-bar horizon spans most of a session, where trending dominates and
    # independence is least true. That is what left 1h at 74% retention while the
    # other intervals sat near 50% at the same sigma_multiple.
    #
    # The h-bar return of the *same* series is the quantity the label actually
    # thresholds, so measure it. min_periods scales with the horizon because each
    # observation now consumes h bars.
    horizon_ret = close.pct_change(horizon_bars)
    # Only windows lying wholly inside one session — an h-bar return spanning the
    # overnight gap is dominated by it and would inflate the estimate, the same
    # reason intra_session_ret masks the first return of each session.
    horizon_ret = horizon_ret.where(sessions.shift(horizon_bars) == sessions)

    min_obs = max(30, horizon_bars * 5)
    horizon_sigma_t = horizon_ret.rolling(vol_window, min_periods=min_obs).std()
    horizon_sigma_t = horizon_sigma_t.fillna(
        horizon_ret.expanding(min_periods=min_obs).std()
    )

    # Fall back to the sqrt extrapolation only where the direct estimate has too
    # little history to exist — early bars of a short series.
    sigma_t = intra_session_ret.rolling(vol_window, min_periods=30).std()
    sigma_t = sigma_t.fillna(intra_session_ret.expanding(min_periods=30).std())
    horizon_sigma_t = horizon_sigma_t.fillna(sigma_t * np.sqrt(horizon_bars))

    if not np.isfinite(horizon_sigma_t.dropna()).any() or (horizon_sigma_t.dropna() <= 0).all():
        raise ValueError("Cannot estimate bar volatility — price series is flat or too short")

    threshold_t = sigma_multiple * horizon_sigma_t

    # Session mask: keep only bars whose forward window stays in-session.
    same_session = sessions.shift(-horizon_bars) == sessions
    n_before = int(fwd_ret.notna().sum())
    fwd_ret = fwd_ret.where(same_session)
    n_after = int(fwd_ret.notna().sum())

    labels = pd.Series(np.nan, index=df.index, dtype="float32")
    decidable = fwd_ret.notna() & threshold_t.notna() & (threshold_t > 0)
    labels[decidable & (fwd_ret > threshold_t)] = 1
    labels[decidable & (fwd_ret < -threshold_t)] = -1
    labels[decidable & (fwd_ret.abs() <= threshold_t)] = 0

    median_sigma = float(horizon_sigma_t.median())
    info = {
        "horizon_bars": horizon_bars,
        "sigma_multiple": sigma_multiple,
        "vol_window": vol_window,
        "bar_sigma": float(sigma_t.median()),
        "horizon_sigma": median_sigma,
        "threshold": float(threshold_t.median()),
        "threshold_pct": round(float(threshold_t.median()) * 100, 4),
        "dropped_to_session_mask": n_before - n_after,
    }
    return labels, info


# ── Features ─────────────────────────────────────────────────────────────────

def _add_intraday_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute INTRADAY_FEATURE_NAMES onto a copy of `df`, which must already carry
    the indicator columns from calculate_indicators(). Every value is derived
    from bar t or earlier — no forward-looking references.
    """
    out = df.copy()
    sessions = _session_ids(out.index)
    grp = out.groupby(sessions.values, sort=False)

    # Standard technicals, bar-count based rather than day based.
    out["rsi_norm"] = out["RSI"] / 100.0
    delta = out["Close"].diff()
    gain5 = delta.clip(lower=0).rolling(5).mean()
    loss5 = (-delta.clip(upper=0)).rolling(5).mean()
    rs5 = gain5 / loss5.replace(0, np.nan)
    out["rsi_5_norm"] = (100 - (100 / (1 + rs5))) / 100.0
    out["macd_hist_sign"] = np.sign(out["MACD_hist"].fillna(0)).astype("float32")
    out["adx_norm"] = (out["ADX"] / 100.0).clip(0, 1)
    out["atr_pct"] = out["ATR_pct"]
    out["bb_pct"] = out["BB_pct"].clip(-0.2, 1.2)
    out["vol_ratio"] = out["vol_ratio"].clip(0, 10)
    out["price_vs_sma20"] = (out["Close"] - out["SMA_20"]) / out["SMA_20"]
    out["price_vs_sma50"] = (out["Close"] - out["SMA_50"]) / out["SMA_50"]
    out["ret_1b"] = out["Close"].pct_change(1)
    out["ret_3b"] = out["Close"].pct_change(3)
    out["ret_5b"] = out["Close"].pct_change(5)

    hv_short = out["Close"].pct_change().rolling(10).std()
    hv_long = out["Close"].pct_change().rolling(30).std()
    out["hv_ratio"] = (hv_short / hv_long.replace(0, np.nan)).clip(0.2, 3.0)

    out["obv_slope"] = np.sign(out["OBV"].diff(5).fillna(0)).astype("float32")
    out["stoch_k_norm"] = (out["STOCH_K"] / 100.0).clip(0, 1)
    out["hl_range_pct"] = (out["High"] - out["Low"]) / out["Close"]

    # ── Intraday-specific ────────────────────────────────────────────────────
    mins = _minutes_since_open(out.index)
    out["minutes_since_open_norm"] = (mins / 390.0).clip(0, 1)

    vwap = out["VWAP"] if "VWAP" in out.columns else out["Close"]
    out["price_vs_vwap"] = (out["Close"] - vwap) / vwap.replace(0, np.nan)
    atr = out["ATR"].replace(0, np.nan)
    out["vwap_dist_atr"] = ((out["Close"] - vwap) / atr).clip(-5, 5)

    # Position within the session's range so far (expanding, so no lookahead).
    sess_high = grp["High"].cummax()
    sess_low = grp["Low"].cummin()
    span = (sess_high - sess_low).replace(0, np.nan)
    out["pos_in_session_range"] = ((out["Close"] - sess_low) / span).clip(0, 1)

    # Position relative to the first 30 minutes of the session.
    in_or = mins < 30
    or_high = out["High"].where(in_or).groupby(sessions.values).cummax().ffill()
    or_low = out["Low"].where(in_or).groupby(sessions.values).cummin().ffill()
    or_span = (or_high - or_low).replace(0, np.nan)
    out["pos_in_opening_range"] = ((out["Close"] - or_low) / or_span).clip(-3, 4)

    first_close = grp["Close"].transform("first")
    out["ret_since_open"] = (out["Close"] - first_close) / first_close

    return out


def build_intraday_features(
    df: pd.DataFrame,
    ticker: str = "",
    horizon_bars: int = 5,
    sigma_multiple: float = 0.75,
    vol_window: Optional[int] = None,
    interval: str = DEFAULT_INTERVAL,
    featured: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """
    Build (X, y, label_info) for intraday training.

    `df` must be the output of calculate_indicators() on intraday bars. The
    index is normalized to market time here, so a naive or UTC index is fine.

    `vol_window` defaults to five sessions' worth of bars for `interval`, which
    keeps the trailing volatility estimate comparable across bar sizes.

    `featured` is an optional precomputed `_add_intraday_features(_to_market_tz(df))`.
    Features do not depend on the label scheme, so a caller building labels for
    several horizons over the same frame can compute them once and pass them in.
    """
    if df is None or len(df) < MIN_ROWS_REQUIRED:
        raise ValueError(
            f"build_intraday_features requires at least {MIN_ROWS_REQUIRED} bars; "
            f"got {0 if df is None else len(df)}"
        )

    if vol_window is None:
        vol_window = INTERVAL_SPECS[_interval_tag(interval)]["bars_per_session"] * 5

    market_df = _to_market_tz(df)
    labels, info = build_intraday_labels(market_df, horizon_bars, sigma_multiple, vol_window)
    if featured is None:
        featured = _add_intraday_features(market_df)

    X_raw = featured[INTRADAY_FEATURE_NAMES]
    y_raw = labels.reindex(X_raw.index)

    valid = y_raw.notna() & X_raw.notna().all(axis=1) & np.isfinite(X_raw).all(axis=1)
    X = X_raw.loc[valid].astype("float32")
    y = y_raw.loc[valid].astype("int8")

    if len(X) == 0:
        raise ValueError(
            f"{ticker + ': ' if ticker else ''}build_intraday_features produced zero "
            "valid samples. Supply more intraday history."
        )

    info["n_samples"] = len(X)
    info["n_input_bars"] = len(df)
    logger.debug(
        "build_intraday_features: %s %d bars -> %d samples (threshold %.4f%%, "
        "session mask dropped %d)",
        ticker, len(df), len(X), info["threshold_pct"], info["dropped_to_session_mask"],
    )
    return X, y, info


def normalize_intraday_features(X: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Rolling z-score using only past observations. `window` is in *bars* and
    should be set from the interval (see train_intraday_model), not inherited
    from the daily module's 252 — which would mean ~10 days at 15m, not a year.
    """
    skip = {"macd_hist_sign", "obv_slope", "minutes_since_open_norm"}
    result = X.copy()
    for col in X.columns:
        if col in skip:
            continue
        roll_mean = X[col].rolling(window, min_periods=30).mean()
        roll_std = X[col].rolling(window, min_periods=30).std()
        exp_mean = X[col].expanding(min_periods=10).mean()
        exp_std = X[col].expanding(min_periods=10).std()
        mean = roll_mean.fillna(exp_mean)
        std = roll_std.fillna(exp_std).replace(0, 1e-8)
        result[col] = (X[col] - mean) / std
    return result.astype("float32").fillna(0.0)


def _normalized_feature_frame(
    df: pd.DataFrame, norm_window: int, featured: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    The one place the normalized feature matrix is built, for training *and*
    inference. Both paths must normalize over the same population or the
    z-scores they produce are not comparable.

    normalize_intraday_features is a rolling z-score over `norm_window` *rows*,
    so its output depends on which rows it is handed. Training used to normalize
    the neutral-filtered subset while inference normalized every bar: the same
    260-row window then covered ~37 days of disproportionately volatile bars in
    training but ~11 days of all bars at inference, so one atr_pct reading
    mapped to a different z-score in each path — off by ~0.5 sd on 39% of bars.
    Rows are filtered *after* normalizing now, never before.
    """
    if featured is None:
        featured = _add_intraday_features(_to_market_tz(df))
    featured = featured[INTRADAY_FEATURE_NAMES]
    featured = featured.replace([np.inf, -np.inf], np.nan).ffill().dropna()
    return normalize_intraday_features(featured, window=norm_window)


def _align_to_normalized(
    normed_full: pd.DataFrame,
    X_dir: pd.DataFrame,
    y_dir: pd.Series,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Pull the training rows' z-scores out of the full normalized frame."""
    X_norm = normed_full.reindex(X_dir.index)
    keep = X_norm.notna().all(axis=1)
    return X_norm.loc[keep], y_dir.loc[keep]


# ── Cost-aware reliability ───────────────────────────────────────────────────

def assess_tradeability(
    mean_accuracy: float,
    horizon_sigma: float,
    round_trip_cost_pct: float = 0.02,
) -> Dict[str, Any]:
    """
    Accuracy alone is misleading at intraday horizons. A 53%-accurate model
    whose average move is 0.2% can be statistically real and still lose money
    once spread and commission are paid.

    Models the edge as: (2 * accuracy - 1) * average favourable move, i.e. the
    expected signed return per trade from taking the predicted direction, then
    subtracts an assumed round-trip cost.

    `round_trip_cost_pct` defaults to 0.02% (2 bps), roughly spread plus
    commission on a liquid index ETF. Raise it for anything less liquid.
    """
    avg_move_pct = horizon_sigma * 100 * 0.8   # mean |move| ~ 0.8 sigma
    gross_edge_pct = (2 * mean_accuracy - 1) * avg_move_pct
    net_edge_pct = gross_edge_pct - round_trip_cost_pct

    breakeven_accuracy = (
        (round_trip_cost_pct / avg_move_pct + 1) / 2 if avg_move_pct > 0 else 1.0
    )

    return {
        "avg_move_pct": round(avg_move_pct, 4),
        "gross_edge_pct": round(gross_edge_pct, 4),
        "round_trip_cost_pct": round_trip_cost_pct,
        "net_edge_pct": round(net_edge_pct, 4),
        "breakeven_accuracy": round(breakeven_accuracy, 4),
        "is_tradeable": bool(net_edge_pct > 0),
    }


# ── Data loading ─────────────────────────────────────────────────────────────

def load_intraday_history(ticker: str, interval: str = DEFAULT_INTERVAL) -> Optional[pd.DataFrame]:
    """Fetch the maximum intraday history the provider allows for `interval`."""
    from data.price_data import drop_incomplete_bars, get_price_history
    from analysis.indicators import calculate_indicators

    spec = INTERVAL_SPECS[_interval_tag(interval)]
    raw = get_price_history(ticker, period=spec["max_period"], interval=interval)
    # The provider includes the bar that is still forming. Its volume and range
    # cover only part of the bar, so it is out of distribution for the model,
    # and its Close is not the price the label is measured from.
    raw = drop_incomplete_bars(raw, _interval_tag(interval))
    if raw is None or raw.empty:
        logger.warning("load_intraday_history: no %s data for %s", interval, ticker)
        return None
    return calculate_indicators(raw)


# ── Label / hyperparameter search ────────────────────────────────────────────

def select_intraday_label_scheme(
    df: pd.DataFrame,
    ticker: str,
    interval: str,
) -> Dict[str, Any]:
    """
    Search `horizon_bars` for the value this ticker's ensemble validates best on,
    using a reduced-fold walk-forward.

    Only the horizon is searched. sigma_multiple is pinned at SIGMA_MULTIPLE
    because varying it changes what "correct" means, and accuracy measured under
    two different neutral bands is not comparable -- a wider band retains only
    the large, obvious moves and scores higher for reasons unrelated to model
    quality. See the SIGMA_MULTIPLE comment for the measurements.

    The horizon is still searched because a 45-minute and a 150-minute forecast
    are genuinely different products and it is worth knowing which this ticker
    supports. That comparison stays fair because the band scales as
    sigma * sqrt(horizon_bars), so retention holds roughly constant across the
    grid rather than drifting with it.

    Falls back to the interval's fallback_horizon_bars (5, or 3 at 1h) if
    nothing clears _MIN_SEARCH_ACCURACY.
    """
    candidates: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None
    norm_window = INTERVAL_SPECS[interval]["bars_per_session"] * 10
    # Normalized once over every bar rather than per-candidate over each
    # candidate's filtered subset. Candidates differ only in how they label
    # bars, so the feature z-scores are shared — and normalizing the full frame
    # is what keeps them comparable to inference (_normalized_feature_frame).
    # Features depend only on the bars, not on the label scheme, so they are
    # computed once here and shared by every candidate below.
    featured = _add_intraday_features(_to_market_tz(df))
    normed_full = _normalized_feature_frame(df, norm_window, featured=featured)

    # One loop, not two. sigma_multiple is fixed at SIGMA_MULTIPLE so every
    # candidate is graded on the same exam and their accuracies are comparable.
    for horizon_bars in HORIZON_SEARCH_GRID:
        sigma_multiple = SIGMA_MULTIPLE
        try:
            X, y, info = build_intraday_features(
                df, ticker=ticker, horizon_bars=horizon_bars,
                sigma_multiple=sigma_multiple, interval=interval,
                featured=featured,
            )
        except ValueError as exc:
            logger.debug(
                "select_intraday_label_scheme: %s skipped h=%d m=%.2f: %s",
                ticker, horizon_bars, sigma_multiple, exc,
            )
            continue

        X_dir, y_dir = _filter_directional(X, y)
        if len(X_dir) < MIN_DIRECTIONAL_SAMPLES:
            continue

        X_norm, y_dir = _align_to_normalized(normed_full, X_dir, y_dir)
        if len(X_norm) < MIN_DIRECTIONAL_SAMPLES:
            continue
        balance = class_balance_check(y_dir)
        xgb_cfg = _xgb_config(scale_pos_weight=balance["recommended_scale_pos_weight"])
        rf_cfg = _rf_config(n_features=len(INTRADAY_FEATURE_NAMES))
        wf = _run_walk_forward(
            X_norm, y_dir, xgb_cfg, rf_cfg,
            n_splits=_SEARCH_N_SPLITS, gap=horizon_bars,
        )
        if wf["n_folds"] == 0:
            continue

        entry = {
            "horizon_bars": horizon_bars,
            "sigma_multiple": sigma_multiple,
            "threshold_pct": info["threshold_pct"],
            "mean_accuracy": wf["mean_directional_accuracy"],
            "std_accuracy": wf["std_directional_accuracy"],
            "n_folds": wf["n_folds"],
            "n_directional": len(X_norm),
            "neutral_pct": balance["neutral_pct"],
            "_X": X_norm,
            "_y": y_dir,
            "_info": info,
        }
        candidates.append(entry)
        if best is None or entry["mean_accuracy"] > best["mean_accuracy"]:
            best = entry

    if best is None or best["mean_accuracy"] < _MIN_SEARCH_ACCURACY:
        logger.warning(
            "select_intraday_label_scheme: %s no candidate cleared %.2f — using defaults",
            ticker, _MIN_SEARCH_ACCURACY,
        )
        fallback_h = INTERVAL_SPECS[interval]["fallback_horizon_bars"]
        X, y, info = build_intraday_features(
            df, ticker=ticker, horizon_bars=fallback_h, sigma_multiple=SIGMA_MULTIPLE,
            interval=interval, featured=featured,
        )
        X_dir, y_dir = _filter_directional(X, y)
        X_dir, y_dir = _align_to_normalized(normed_full, X_dir, y_dir)
        if len(X_dir) < MIN_DIRECTIONAL_SAMPLES:
            raise ValueError(
                f"Only {len(X_dir)} directional samples at the default label scheme "
                f"({fallback_h} bars; need {MIN_DIRECTIONAL_SAMPLES}). "
                "Not enough intraday history."
            )
        best = {
            "horizon_bars": fallback_h,
            "sigma_multiple": SIGMA_MULTIPLE,
            "threshold_pct": info["threshold_pct"],
            "_X": X_dir,
            "_y": y_dir,
            "_info": info,
        }

    return {
        "horizon_bars": best["horizon_bars"],
        "sigma_multiple": best["sigma_multiple"],
        "threshold_pct": best["threshold_pct"],
        "X": best["_X"],
        "y": best["_y"],
        "info": best["_info"],
        "candidates": sorted(
            [{k: v for k, v in c.items() if not k.startswith("_")} for c in candidates],
            key=lambda c: c.get("mean_accuracy", 0.0), reverse=True,
        ),
    }


# ── Train ────────────────────────────────────────────────────────────────────

def _holdout_split_point(df: pd.DataFrame) -> Optional[pd.Timestamp]:
    """
    Last bar the searches may see, or None when there is too little history to
    spare a holdout.

    The split is moved back to a session boundary. Labels never cross a
    session (build_intraday_labels masks that), so a training row's forward
    window always ends inside its own session, and a holdout that starts at the
    next session cannot overlap any training label. No extra purge is needed.
    """
    market_idx = _to_market_tz(df).index
    split_idx = int(len(df) * (1 - HOLDOUT_FRACTION))
    if split_idx < MIN_ROWS_REQUIRED or split_idx >= len(df):
        return None
    sessions = _session_ids(market_idx)
    first_holdout_session = sessions.iloc[split_idx]
    in_search = sessions < first_holdout_session
    if int(in_search.sum()) < MIN_ROWS_REQUIRED or bool(in_search.all()):
        return None
    return df.index[int(in_search.sum()) - 1]


def _evaluate_intraday_holdout(
    df: pd.DataFrame,
    ticker: str,
    interval: str,
    horizon_bars: int,
    sigma_multiple: float,
    xgb_cfg: Dict[str, Any],
    rf_cfg: Dict[str, Any],
    ensemble_weights: Dict[str, float],
    search_end: pd.Timestamp,
) -> Dict[str, Any]:
    """
    Fit on bars through `search_end`, score the untouched later sessions once.

    Intraday twin of ml_prediction._evaluate_on_holdout. The label horizon, both
    hyperparameter grids and the ensemble weights were all picked by maximizing
    the walk-forward score, so that score is an upper bound. This is the number
    no search stage saw. Returns the same keys as the daily version, plus the
    full-history (X, y) so the final fit can reuse them.
    """
    out: Dict[str, Any] = {
        "accuracy": None, "n": 0, "baseline_accuracy": None,
        "edge_over_baseline": None, "ci95_halfwidth": None, "reason": None,
        "holdout_start": None, "X_full": None, "y_full": None,
    }
    norm_window = INTERVAL_SPECS[interval]["bars_per_session"] * 10
    try:
        featured = _add_intraday_features(_to_market_tz(df))
        X_all, y_all, _info = build_intraday_features(
            df, ticker=ticker, horizon_bars=horizon_bars,
            sigma_multiple=sigma_multiple, interval=interval, featured=featured,
        )
        X_dir, y_dir = _filter_directional(X_all, y_all)
        normed_full = _normalized_feature_frame(df, norm_window, featured=featured)
        X_norm, y_dir = _align_to_normalized(normed_full, X_dir, y_dir)
    except (ValueError, KeyError) as exc:
        out["reason"] = f"Could not build holdout features: {exc}"
        return out
    out["X_full"], out["y_full"] = X_norm, y_dir

    end_ts = pd.Timestamp(search_end)
    end_ts = end_ts.tz_localize(MARKET_TZ) if end_ts.tz is None else end_ts.tz_convert(MARKET_TZ)
    train_mask = X_norm.index <= end_ts
    test_mask = X_norm.index > end_ts
    n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
    out["n"] = n_test
    if n_test:
        out["holdout_start"] = X_norm.index[test_mask][0].isoformat()
    if n_train < MIN_DIRECTIONAL_SAMPLES:
        out["reason"] = f"Only {n_train} rows before the holdout split — need >={MIN_DIRECTIONAL_SAMPLES}."
        return out
    if n_test < MIN_HOLDOUT_SAMPLES:
        out["reason"] = (
            f"Only {n_test} holdout rows (need >={MIN_HOLDOUT_SAMPLES}) — too few to "
            "estimate accuracy from. Reliability falls back to walk-forward."
        )
        return out

    X_tr = X_norm.loc[train_mask].values.astype("float32")
    y_tr = _to_binary_labels(y_dir.loc[train_mask])
    X_te = X_norm.loc[test_mask].values.astype("float32")
    y_te = _to_binary_labels(y_dir.loc[test_mask])
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        out["reason"] = "Holdout or training split is single-class."
        return out

    try:
        xgb_probs = _fit_predict_proba("xgb", xgb_cfg, X_tr, y_tr, X_te, y_te)
        rf_probs = _fit_predict_proba("rf", rf_cfg, X_tr, y_tr, X_te, y_te)
    except Exception as exc:
        out["reason"] = f"Holdout fit failed: {exc}"
        return out

    blended = (
        ensemble_weights.get("xgb", 0.65) * xgb_probs
        + ensemble_weights.get("rf", 0.35) * rf_probs
    )
    accuracy = _directional_accuracy(y_te, blended)
    baseline = _majority_class_baseline(y_dir.loc[test_mask])
    out.update({
        "accuracy": round(float(accuracy), 4),
        "baseline_accuracy": round(float(baseline), 4),
        "edge_over_baseline": round(float(accuracy - baseline), 4),
        "ci95_halfwidth": round(
            float(1.96 * np.sqrt(max(accuracy * (1 - accuracy), 1e-9) / n_test)), 4
        ),
        "reason": f"Fitted on {n_train} rows through {end_ts:%Y-%m-%d}, scored on {n_test} later rows.",
    })
    return out


def train_intraday_model(
    ticker: str,
    interval: str = DEFAULT_INTERVAL,
    df: Optional[pd.DataFrame] = None,
    round_trip_cost_pct: float = 0.02,
) -> Dict[str, Any]:
    """
    Train the intraday XGBoost + RandomForest ensemble for one ticker/interval.

    Writes only `{TICKER}_{interval}_*` files — a daily model's `{TICKER}_xgb.pkl`
    and prediction history are never touched.

    Returns a summary dict; on failure returns {"error": "..."} rather than
    raising, matching the daily module's contract so the UI can render either.
    """
    ticker = ticker.upper().strip()
    interval = _interval_tag(interval)

    result: Dict[str, Any] = {
        "ticker": ticker, "interval": interval, "error": None,
        "horizon_bars": None, "directional_accuracy": 0.0,
    }

    if df is None:
        df = load_intraday_history(ticker, interval)
    else:
        from data.price_data import drop_incomplete_bars
        df = drop_incomplete_bars(df, interval)
    if df is None or df.empty:
        result["error"] = f"No {interval} price data available for {ticker}."
        return result
    if len(df) < MIN_ROWS_REQUIRED:
        result["error"] = (
            f"Only {len(df)} bars of {interval} history for {ticker}; "
            f"need at least {MIN_ROWS_REQUIRED}."
        )
        return result

    # ── Carve the holdout out BEFORE any search sees the data ─────────────────
    # Same design as the daily train_model: every search stage below maximizes
    # over what it is scored on, so the walk-forward figure is an upper bound.
    search_end = _holdout_split_point(df)
    df_search = df.loc[:search_end] if search_end is not None else df

    try:
        choice = select_intraday_label_scheme(df_search, ticker, interval)
    except ValueError as exc:
        if search_end is None:
            result["error"] = str(exc)
            return result
        # Withholding the tail left too few directional rows to train on. Train
        # on everything and say so, as the daily model does under 300 bars,
        # rather than refusing a model the full history can support.
        logger.info(
            "train_intraday_model: %s %s too little history to spare a holdout (%s) — "
            "walk-forward only", ticker, interval, exc,
        )
        search_end = None
        df_search = df
        try:
            choice = select_intraday_label_scheme(df, ticker, interval)
        except ValueError as exc2:
            result["error"] = str(exc2)
            return result

    X, y_dir = choice["X"], choice["y"]
    horizon_bars = choice["horizon_bars"]
    balance = class_balance_check(y_dir)

    # ── Hyperparameter search — same grids/functions ml_prediction.py's daily
    # model uses, imported read-only, not a duplicated search. ─────────────
    hp_choice = select_hyperparams(X, y_dir, scale_pos_weight=balance["recommended_scale_pos_weight"], gap=horizon_bars)
    hp_overrides = hp_choice["overrides"]
    xgb_cfg = {**_xgb_config(scale_pos_weight=balance["recommended_scale_pos_weight"]), **hp_overrides}

    rf_hp_choice = select_rf_hyperparams(X, y_dir, xgb_cfg, gap=horizon_bars)
    rf_hp_overrides = rf_hp_choice["overrides"]
    rf_cfg = {**_rf_config(n_features=len(INTRADAY_FEATURE_NAMES)), **rf_hp_overrides}

    wf_multi = _run_walk_forward_multi(
        X, y_dir, {"xgb": ("xgb", xgb_cfg), "rf": ("rf", rf_cfg)},
        n_splits=_FULL_N_SPLITS, gap=horizon_bars, ensemble_weights={"xgb": 0.65, "rf": 0.35},
    )
    wf = wf_multi["ensemble"]
    if wf["n_folds"] == 0:
        result["error"] = "Walk-forward validation produced no valid folds — need more history."
        return result

    ensemble_weights = _softmax_ensemble_weights({
        name: m["mean_directional_accuracy"] for name, m in wf_multi["per_model"].items()
    })
    # Score the blend that predict_intraday() will actually run, not the fixed
    # 0.65/0.35 one used to validate. tradeability below reads this accuracy, so
    # the cost check was previously being fed a different model's number.
    wf = _score_ensemble_weights(wf_multi, ensemble_weights)

    # ── Out-of-sample check on the withheld sessions ─────────────────────────
    holdout: Dict[str, Any] = {"accuracy": None, "n": 0, "reason": "No holdout — insufficient history."}
    if search_end is not None:
        holdout = _evaluate_intraday_holdout(
            df, ticker, interval, horizon_bars, choice["sigma_multiple"],
            xgb_cfg, rf_cfg, ensemble_weights, search_end,
        )
        if holdout["accuracy"] is None:
            logger.warning("train_intraday_model: %s %s holdout unusable — %s",
                           ticker, interval, holdout["reason"])

    # The honest accuracy drives both the reliability verdict and the cost
    # check. Feeding the walk-forward figure to assess_tradeability let search
    # selection bias turn a no-edge model into a "tradeable" one.
    decision_accuracy = wf["mean_directional_accuracy"]
    if holdout["accuracy"] is not None:
        is_reliable, reliability_reason = _reliability_from_holdout(
            holdout, wf["mean_directional_accuracy"],
        )
        wf = {**wf, "is_reliable": is_reliable, "reliability_reason": reliability_reason}
        decision_accuracy = holdout["accuracy"]

    tradeability = assess_tradeability(
        decision_accuracy, choice["info"]["horizon_sigma"], round_trip_cost_pct,
    )

    # Final fit on all directional data, holdout included: the holdout exists to
    # produce an unbiased estimate, and once that is recorded there is no reason
    # to ship a model fitted on 80% of the history.
    if holdout.get("X_full") is not None and len(holdout["X_full"]) >= len(X):
        X, y_dir = holdout["X_full"], holdout["y_full"]
    X_arr = X.values.astype("float32")
    y_binary = _to_binary_labels(y_dir)
    if _XGBOOST_AVAILABLE:
        xgb_final = XGBClassifier(**xgb_cfg)
        xgb_final.fit(X_arr, y_binary, verbose=False)
    else:
        xgb_final = RandomForestClassifier(**rf_cfg)
        xgb_final.fit(X_arr, y_binary)
    rf_final = RandomForestClassifier(**rf_cfg)
    rf_final.fit(X_arr, y_binary)

    now_iso = now_et_iso()
    record = {
        "ticker": ticker,
        "interval": interval,
        "horizon_bars": horizon_bars,
        "horizon_minutes": horizon_bars * INTERVAL_SPECS[interval]["minutes"],
        "sigma_multiple": choice["sigma_multiple"],
        "threshold_pct": choice["threshold_pct"],
        "directional_accuracy": wf["mean_directional_accuracy"],
        "accuracy_std": wf["std_directional_accuracy"],
        "mean_auc": wf["mean_auc"],
        "is_reliable": wf["is_reliable"],
        "reliability_reason": wf["reliability_reason"],
        "trained_at": now_iso,
        "n_train": len(X),
        "tradeability": tradeability,
        # Accuracy the cost check and reliability gate were judged on: the
        # holdout figure when one was usable, else the walk-forward one.
        "decision_accuracy": decision_accuracy,
        "holdout_accuracy": holdout.get("accuracy"),
        "holdout_n": holdout.get("n"),
        "holdout_baseline_accuracy": holdout.get("baseline_accuracy"),
        "holdout_edge_over_baseline": holdout.get("edge_over_baseline"),
        "holdout_ci95_halfwidth": holdout.get("ci95_halfwidth"),
        "holdout_note": holdout.get("reason"),
        "hyperparam_overrides": hp_overrides,
        "rf_hyperparam_overrides": rf_hp_overrides,
        "ensemble_weights": ensemble_weights,
        "feature_norm_version": FEATURE_NORM_VERSION,
        "baseline_accuracy": wf.get("baseline_accuracy"),
        "edge_over_baseline": wf.get("edge_over_baseline"),
    }
    try:
        # Archive whatever model is currently deployed BEFORE overwriting it —
        # a no-op on this ticker+interval's first-ever train.
        archived_version = _archive_current_version(ticker, interval, load_metadata(ticker, interval))
        joblib.dump(xgb_final, _xgb_path(ticker, interval))
        joblib.dump(rf_final, _rf_path(ticker, interval))
        with open(_accuracy_path(ticker, interval), "w") as f:
            json.dump(record, f)
    except Exception as exc:
        logger.error("train_intraday_model: save failed: %s", exc)
        result["error"] = f"Model save failed: {exc}"
        return result

    logger.info(
        "train_intraday_model: %s %s h=%d bars acc=%.3f+/-%.3f reliable=%s tradeable=%s",
        ticker, interval, horizon_bars, wf["mean_directional_accuracy"],
        wf["std_directional_accuracy"], wf["is_reliable"], tradeability["is_tradeable"],
    )

    result.update(record)
    result.update({
        "reliability_reason": wf["reliability_reason"],
        "fold_accuracies": wf["fold_accuracies"],
        "n_validation_samples": wf["n_validation_samples"],
        "class_balance": balance,
        "label_search": choice["candidates"],
        "hyperparam_search": hp_choice["candidates"],
        "rf_hyperparam_search": rf_hp_choice["candidates"],
        "session_mask_dropped": choice["info"]["dropped_to_session_mask"],
        "archived_version": archived_version or None,
    })
    return result


# ── Predict ──────────────────────────────────────────────────────────────────

def predict_intraday(
    ticker: str,
    interval: str = DEFAULT_INTERVAL,
    df: Optional[pd.DataFrame] = None,
    auto_train: bool = True,
    round_trip_cost_pct: float = 0.02,
    *,
    persist: bool = True,
) -> Dict[str, Any]:
    """
    Direction prediction for the most recent intraday bar.

    Trains first if no model exists for this ticker/interval and `auto_train`.
    Returns {"error": ...} rather than raising, so the UI can always render.
    """
    ticker = ticker.upper().strip()
    interval = _interval_tag(interval)

    if df is None:
        df = load_intraday_history(ticker, interval)
    else:
        from data.price_data import drop_incomplete_bars
        df = drop_incomplete_bars(df, interval)
    if df is None or df.empty:
        return {"error": f"No {interval} price data available for {ticker}.",
                "ticker": ticker, "interval": interval}

    sanity_error = _price_sanity_error(df, ticker)
    if sanity_error:
        logger.error(f"predict_intraday: {ticker} {interval} failed price sanity check: {sanity_error}")
        return {"error": sanity_error, "ticker": ticker, "interval": interval}

    if not model_exists(ticker, interval):
        if not auto_train:
            return {"error": f"No {interval} model trained for {ticker}.",
                    "ticker": ticker, "interval": interval}
        train_result = train_intraday_model(
            ticker, interval, df=df, round_trip_cost_pct=round_trip_cost_pct,
        )
        if train_result.get("error"):
            return {"error": train_result["error"], "ticker": ticker, "interval": interval}

    meta = load_metadata(ticker, interval)

    # A model fitted under an older normalization learned splits on z-scores
    # that this code no longer produces, so its predictions would be confident
    # and wrong with nothing to show it. Refuse rather than degrade.
    saved_norm_version = int(meta.get("feature_norm_version") or 1)
    if saved_norm_version < FEATURE_NORM_VERSION:
        if not auto_train:
            return {
                "error": (
                    f"The saved {interval} model for {ticker} was trained under feature "
                    f"normalization v{saved_norm_version}; this build produces v"
                    f"{FEATURE_NORM_VERSION} z-scores. Retrain it — its current signals "
                    "are not valid."
                ),
                "ticker": ticker, "interval": interval, "needs_retrain": True,
            }
        logger.warning(
            "predict_intraday: %s %s model is norm v%d (need v%d) — retraining",
            ticker, interval, saved_norm_version, FEATURE_NORM_VERSION,
        )
        train_result = train_intraday_model(
            ticker, interval, df=df, round_trip_cost_pct=round_trip_cost_pct,
        )
        if train_result.get("error"):
            return {"error": train_result["error"], "ticker": ticker, "interval": interval}
        meta = load_metadata(ticker, interval)

    horizon_bars = int(meta.get("horizon_bars") or 5)
    sigma_multiple = float(meta.get("sigma_multiple") or 0.75)
    norm_window = INTERVAL_SPECS[interval]["bars_per_session"] * 10

    if len(df) < MIN_ROWS_REQUIRED:
        return {
            "error": (
                f"build_intraday_features requires at least {MIN_ROWS_REQUIRED} bars; "
                f"got {len(df)}"
            ),
            "ticker": ticker, "interval": interval,
        }

    # Inference needs only the label scheme's volatility figures (for the band
    # and the cost check), not a training matrix, so build the labels alone
    # rather than the full feature set a second time.
    market_df = _to_market_tz(df)
    try:
        _labels, info = build_intraday_labels(
            market_df, horizon_bars, sigma_multiple,
            INTERVAL_SPECS[interval]["bars_per_session"] * 5,
        )
    except ValueError as exc:
        return {"error": str(exc), "ticker": ticker, "interval": interval}

    # The most recent bar has no label (its forward window hasn't happened), so
    # the inference row comes from the full feature frame.
    # Same helper the training path normalizes with — that shared call is the
    # only thing keeping these z-scores comparable, so don't inline it again.
    normed = _normalized_feature_frame(df, norm_window)
    if normed.empty:
        return {"error": "Not enough warm-up data to build an inference row.",
                "ticker": ticker, "interval": interval}

    latest = normed.iloc[[-1]].values.astype("float32")

    try:
        xgb_model = joblib.load(_xgb_path(ticker, interval))
        rf_model = joblib.load(_rf_path(ticker, interval))
    except Exception as exc:
        return {"error": f"Could not load model: {exc}", "ticker": ticker, "interval": interval}

    ensemble_weights = meta.get("ensemble_weights") or {"xgb": 0.65, "rf": 0.35}
    try:
        xgb_prob = float(xgb_model.predict_proba(latest)[0, 1])
        rf_prob = float(rf_model.predict_proba(latest)[0, 1])
    except Exception as exc:
        # A feature-count change between fit and now raises here. The daily
        # module returns an error dict for this; do the same rather than letting
        # a ValueError escape a function documented never to raise.
        logger.error("predict_intraday: %s %s inference failed: %s", ticker, interval, exc)
        return {"error": f"Model inference error: {exc}. Retrain this model.",
                "ticker": ticker, "interval": interval, "needs_retrain": True}
    ensemble = ensemble_weights.get("xgb", 0.65) * xgb_prob + ensemble_weights.get("rf", 0.35) * rf_prob

    if ensemble >= 0.55:
        direction = "bullish"
    elif ensemble <= 0.45:
        direction = "bearish"
    else:
        direction = "neutral"

    distance = abs(ensemble - 0.5)
    confidence = "high" if distance >= 0.20 else ("medium" if distance >= 0.10 else "low")

    accuracy = float(meta.get("directional_accuracy") or 0.0)
    # Same accuracy training judged the model on — the holdout figure when it
    # had one. Older models without it fall back to the walk-forward number.
    decision_accuracy = float(meta.get("decision_accuracy") or accuracy)
    tradeability = assess_tradeability(decision_accuracy, info["horizon_sigma"], round_trip_cost_pct)
    bar_ts = market_df.index[-1]

    try:
        from analysis.prediction_errors import build_indicator_snapshot
        indicator_snapshot = build_indicator_snapshot(market_df)
    except Exception as exc:
        logger.debug("predict_intraday: indicator snapshot skipped for %s %s: %s", ticker, interval, exc)
        indicator_snapshot = {}

    result = {
        "ticker": ticker,
        "interval": interval,
        "error": None,
        "direction": direction,
        "probability": round(ensemble, 4),
        "confidence": confidence,
        "horizon_bars": horizon_bars,
        "horizon_minutes": horizon_bars * INTERVAL_SPECS[interval]["minutes"],
        "threshold_pct": info["threshold_pct"],
        "model_accuracy": accuracy,
        "is_reliable": bool(meta.get("is_reliable", False)),
        "tradeability": tradeability,
        "price_at_prediction": float(market_df["Close"].iloc[-1]),
        "bar_timestamp": bar_ts.isoformat(),
        "last_trained": meta.get("trained_at"),
        "indicator_snapshot": indicator_snapshot,
        "ensemble_weights": ensemble_weights,
    }
    if persist:
        result.update(save_intraday_prediction(ticker, interval, result))
    else:
        result.update({"logged": False, "duplicate_of": None, "log_note": "Not logged (persist=False)."})
    logger.info(
        "predict_intraday: %s %s direction=%s prob=%.4f confidence=%s",
        ticker, interval, direction, ensemble, confidence,
    )
    return result


def compare_intraday_models(
    ticker: str, interval: str = DEFAULT_INTERVAL, df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Intraday sibling of ml_prediction.compare_models() — scores XGBoost,
    RandomForest, LogisticRegression, and GradientBoosting through the same
    generalized walk-forward harness (ml_prediction._run_walk_forward_multi,
    imported read-only, not a duplicated harness), using the interval's
    already-selected label scheme and hyperparameters from load_metadata()
    so the comparison matches what's actually deployed. Pure read/compare —
    never retrains or overwrites _xgb_path()/_rf_path()/the accuracy JSON.

    Returns the same shape as ml_prediction.compare_models(), plus
    "interval".
    """
    ticker = ticker.upper().strip()
    interval = _interval_tag(interval)
    out: Dict[str, Any] = {
        "ticker": ticker, "interval": interval,
        "horizon_bars": None, "sigma_multiple": None,
        "models": {}, "best_single_model": None,
        "ensemble_weights": {}, "ensemble": {}, "error": None,
    }

    if df is None:
        df = load_intraday_history(ticker, interval)
    else:
        from data.price_data import drop_incomplete_bars
        df = drop_incomplete_bars(df, interval)
    if df is None or df.empty:
        out["error"] = f"No {interval} price data available for {ticker}."
        return out

    meta = load_metadata(ticker, interval)
    horizon_bars = meta.get("horizon_bars", 5)
    sigma_multiple = meta.get("sigma_multiple", 0.75)
    out["horizon_bars"] = horizon_bars
    out["sigma_multiple"] = sigma_multiple

    try:
        X, y, info = build_intraday_features(
            df, ticker=ticker, horizon_bars=horizon_bars,
            sigma_multiple=sigma_multiple, interval=interval,
        )
    except ValueError as exc:
        out["error"] = str(exc)
        return out

    X_dir, y_dir = _filter_directional(X, y)
    if len(X_dir) < MIN_DIRECTIONAL_SAMPLES:
        out["error"] = f"Only {len(X_dir)} directional samples for {ticker} {interval} — need more history."
        return out

    norm_window = INTERVAL_SPECS[interval]["bars_per_session"] * 10
    X_norm = normalize_intraday_features(X_dir, window=norm_window)

    balance = class_balance_check(y_dir)
    spw = balance["recommended_scale_pos_weight"]
    xgb_cfg = {**_xgb_config(scale_pos_weight=spw), **meta.get("hyperparam_overrides", {})}
    rf_cfg = {**_rf_config(n_features=len(INTRADAY_FEATURE_NAMES)), **meta.get("rf_hyperparam_overrides", {})}

    model_specs = {
        "xgb": ("xgb", xgb_cfg),
        "rf": ("rf", rf_cfg),
        "logreg": ("logreg", _logreg_config()),
        "gbc": ("gbc", _gbc_config()),
    }
    wf_multi = _run_walk_forward_multi(X_norm, y_dir, model_specs, n_splits=_FULL_N_SPLITS, gap=horizon_bars)
    out["models"] = wf_multi["per_model"]

    if wf_multi["n_folds"] == 0:
        out["error"] = "Walk-forward produced no valid folds — need more data"
        return out

    accuracies = {name: m["mean_directional_accuracy"] for name, m in wf_multi["per_model"].items()}
    out["best_single_model"] = max(accuracies, key=accuracies.get)
    out["ensemble_weights"] = _softmax_ensemble_weights(accuracies)
    out["ensemble"] = wf_multi["ensemble"]

    logger.info(
        "compare_intraday_models: %s %s best_single_model=%s accuracies=%s",
        ticker, interval, out["best_single_model"], accuracies,
    )
    return out


# ── Prediction history ───────────────────────────────────────────────────────

_HISTORY_COLS = ["date", "direction", "probability", "confidence",
                 "horizon_minutes", "actual_outcome", "correct", "price_at_prediction",
                 "indicator_snapshot",
                 # bar_timestamp and horizon_bars are written by every
                 # save_intraday_prediction() call but were absent from this list,
                 # so the final df[_HISTORY_COLS] slice silently dropped them —
                 # the same failure mode documented in
                 # ml_prediction.get_prediction_history(). analysis/horizon_clock.py
                 # needs bar_timestamp to compute when a signal expires, and
                 # resolve_intraday_predictions() already keys off it.
                 "bar_timestamp", "horizon_bars",
                 # Stored shares-model cost verdict. Kept so the consensus view can
                 # fall back to it when no live options chain is available.
                 "tradeability",
                 # Set when the realized move landed inside the model's neutral
                 # band, so the row is excluded from accuracy rather than still
                 # waiting. Without it in this list the slice dropped the flag and
                 # every excluded row rendered as "Pending" forever.
                 "neutral_outcome",
                 "threshold_pct"]


def save_intraday_prediction(ticker: str, interval: str, prediction: Dict[str, Any]) -> Dict[str, Any]:
    """
    Append one prediction to the interval-scoped JSONL log, at most once per bar.

    Same rule as ml_prediction.save_prediction: a second prediction from the same
    finished bar grades against the same outcome, so it is not logged, and the
    first call for a bar stands. Returns {"logged", "duplicate_of", "log_note"}.
    """
    path = _predictions_path(ticker, interval)
    try:
        record = {
            "predicted_at": now_et_iso(),
            "date": now_et_iso(),
            "ticker": ticker.upper(),
            "interval": interval,
            "bar_timestamp": prediction.get("bar_timestamp"),
            "direction": prediction.get("direction"),
            "probability": prediction.get("probability"),
            "confidence": prediction.get("confidence"),
            "horizon_bars": prediction.get("horizon_bars"),
            "horizon_minutes": prediction.get("horizon_minutes"),
            # The neutral band this model was trained under. resolve_* grades
            # against it so live accuracy measures the same population training
            # scored — without it the two numbers are not comparable and their
            # gap drives a retrain that can never close it.
            "threshold_pct": prediction.get("threshold_pct"),
            "model_accuracy": prediction.get("model_accuracy"),
            "price_at_prediction": prediction.get("price_at_prediction"),
            "indicator_snapshot": prediction.get("indicator_snapshot"),
            "actual_outcome": None,
            "correct": None,
        }
        with _jsonl_lock(path):
            existing = _find_logged_bar(path, "bar_timestamp", record["bar_timestamp"])
            if existing is not None:
                logger.info(
                    "save_intraday_prediction: %s %s already has a prediction from bar %s — not logged",
                    ticker, interval, record["bar_timestamp"],
                )
                return _duplicate_result(existing, str(record["bar_timestamp"]))
            with open(path, "a") as f:
                f.write(json.dumps(record) + "\n")
        return {"logged": True, "duplicate_of": None, "log_note": "Logged."}
    except Exception as exc:
        logger.warning("save_intraday_prediction: write failed for %s: %s", ticker, exc)
        return {"logged": False, "duplicate_of": None, "log_note": f"Not logged: write failed ({exc})."}


def get_intraday_prediction_history(
    ticker: str,
    interval: str = DEFAULT_INTERVAL,
    resolve: bool = True,
) -> pd.DataFrame:
    """
    All logged predictions for one ticker/interval, newest first.

    Timestamps are parsed with format="mixed" so a log that accumulates both
    naive and tz-aware rows can never silently coerce the newer ones to NaT —
    the failure that hid weeks of daily predictions before it was fixed.
    """
    ticker = ticker.upper()
    interval = _interval_tag(interval)
    if resolve:
        resolve_intraday_predictions(ticker, interval)

    path = _predictions_path(ticker, interval)
    if not path.exists():
        return pd.DataFrame(columns=_HISTORY_COLS)

    records = _read_jsonl(path)
    if not records:
        return pd.DataFrame(columns=_HISTORY_COLS)

    df = pd.DataFrame(records)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True, format="mixed", errors="coerce")
        df = df.sort_values("date", ascending=False)
    for col in _HISTORY_COLS:
        if col not in df.columns:
            df[col] = None
    return df[_HISTORY_COLS].reset_index(drop=True)


def resolve_intraday_predictions(ticker: str, interval: str = DEFAULT_INTERVAL) -> int:
    """
    Back-fill actual_outcome/correct for predictions whose horizon has elapsed,
    comparing against bars **at the prediction's own interval**. Resolving an
    intraday prediction against daily closes would score a 75-minute call over
    five days.

    A prediction whose horizon would cross the session close is left unresolved
    rather than scored across the overnight gap, matching how the labels were
    built. Neutral predictions are left unresolved.
    """
    ticker = ticker.upper()
    interval = _interval_tag(interval)
    path = _predictions_path(ticker, interval)
    if not path.exists():
        return 0

    records = _read_jsonl(path)

    pending = [
        r for r in records
        if r.get("correct") is None
        and not r.get("neutral_outcome")
        and r.get("direction") in ("bullish", "bearish")
        and r.get("price_at_prediction") is not None
        and r.get("bar_timestamp")
    ]
    if not pending:
        return 0

    from data.price_data import drop_incomplete_bars, get_price_history
    spec = INTERVAL_SPECS[interval]
    raw = get_price_history(ticker, period=spec["max_period"], interval=interval)
    # Grading on the still-forming bar would save a mid-bar price as the
    # outcome, permanently. Only finished bars may be graded against.
    raw = drop_incomplete_bars(raw, interval)
    if raw is None or raw.empty:
        logger.warning("resolve_intraday_predictions: no %s data for %s", interval, ticker)
        return 0

    price_df = _to_market_tz(raw)
    sessions = _session_ids(price_df.index)
    resolved = 0
    model_threshold_pct: Any = _UNSET

    for record in pending:
        try:
            bar_ts = pd.Timestamp(record["bar_timestamp"])
            if bar_ts.tz is None:
                bar_ts = bar_ts.tz_localize(MARKET_TZ)
            else:
                bar_ts = bar_ts.tz_convert(MARKET_TZ)
        except Exception:
            continue

        horizon = int(record.get("horizon_bars") or 5)
        # A tolerance is mandatory here: get_indexer(method="nearest") only ever
        # returns -1 when one is supplied, so without it a prediction whose bar
        # has aged out of the refetch window silently snaps to the nearest
        # surviving bar — in either direction — and gets graded against
        # unrelated prices. Half a bar keeps it to the intended bar or nothing.
        positions = price_df.index.get_indexer(
            [bar_ts], method="nearest",
            tolerance=pd.Timedelta(minutes=spec["minutes"]) / 2,
        )
        if len(positions) == 0 or positions[0] < 0:
            logger.debug(
                "resolve_intraday_predictions: %s %s bar %s not in the fetched "
                "window — left unresolved", ticker, interval, bar_ts,
            )
            continue
        start = int(positions[0])
        end = start + horizon
        if end >= len(price_df):
            continue  # horizon hasn't elapsed yet
        if sessions.iloc[end] != sessions.iloc[start]:
            continue  # would span the overnight gap — leave unresolved

        entry = float(record["price_at_prediction"])
        exit_price = float(price_df["Close"].iloc[end])
        actual_raw = (exit_price - entry) / entry * 100
        actual_pct = round(actual_raw, 4)
        record["actual_outcome"] = actual_pct

        # Grade inside the same neutral band the labels were built with. An
        # outcome smaller than the band was excluded from training entirely, so
        # scoring it here would measure something training never claimed.
        threshold_pct = record.get("threshold_pct")
        if threshold_pct is None:
            # Legacy rows predate the per-record band. Read the model's file
            # once for the whole loop, not once per row.
            if model_threshold_pct is _UNSET:
                model_threshold_pct = (load_metadata(ticker, interval) or {}).get("threshold_pct")
            threshold_pct = model_threshold_pct
        if threshold_pct is not None and abs(actual_raw) <= float(threshold_pct):
            record["correct"] = None
            record["neutral_outcome"] = True
            resolved += 1
            continue

        # Sign the unrounded return. Rounding first sent any move under
        # 0.00005% to exactly 0.0, which failed both comparisons below and was
        # recorded as incorrect no matter which way price actually went.
        record["correct"] = bool(
            actual_raw > 0 if record["direction"] == "bullish" else actual_raw < 0
        )
        resolved += 1

    if not resolved:
        return 0

    # Re-read under the lock and apply by predicted_at — see the daily twin in
    # ml_prediction.resolve_predictions. Writing back the pre-fetch snapshot
    # dropped any prediction appended during the fetch, and open(path, "w")
    # left the log empty if anything failed mid-write.
    updates = {
        r["predicted_at"]: {
            k: r[k] for k in ("actual_outcome", "correct", "neutral_outcome") if k in r
        }
        for r in pending
        if r.get("predicted_at")
        and (r.get("correct") is not None or r.get("neutral_outcome"))
    }

    applied = 0
    with _jsonl_lock(path):
        current = _read_jsonl(path)
        for rec in current:
            update = updates.get(rec.get("predicted_at"))
            if update and rec.get("correct") is None and not rec.get("neutral_outcome"):
                rec.update(update)
                applied += 1
        if applied:
            _rewrite_jsonl_atomic(path, current)

    logger.debug(
        "resolve_intraday_predictions: %s %s resolved %d", ticker, interval, applied
    )
    return applied
