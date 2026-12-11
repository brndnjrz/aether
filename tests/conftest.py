"""
Shared pytest fixtures for the aether test suite.

Ensures the project root is importable (mirrors the sys.path.insert() pattern
used by pages/*.py) and provides a synthetic OHLCV+indicators DataFrame that
lets analysis/ml_prediction.py be exercised end-to-end without any network
access. Don't assume yfinance is unreachable: every test runs against a temp
storage directory (see _isolate_storage) because it may not be.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest


def _make_synthetic_ohlcv(n: int = 520, seed: int = 42, drift: float = 0.0004) -> pd.DataFrame:
    """
    Geometric random-walk OHLCV series with the same column shape yfinance
    returns (Open, High, Low, Close, Volume — DatetimeIndex, business days).

    drift=0.0 produces a pure random walk with no real directional signal —
    used to sanity-check that the reliability gate in ml_prediction doesn't
    rubber-stamp a model as reliable when there's nothing to learn.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-06-01", periods=n)
    returns = rng.normal(drift, 0.014, n)
    close = 100 * np.cumprod(1 + returns)
    high = close * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.006, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    volume = rng.integers(1_000_000, 5_000_000, n)

    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


@pytest.fixture
def synthetic_price_df():
    """Raw OHLCV synthetic data, pre-indicators."""
    return _make_synthetic_ohlcv()


@pytest.fixture
def synthetic_indicators_df():
    """
    Synthetic OHLCV run through the real calculate_indicators() — this is
    the exact shape train_model()/predict()/evaluate_model() expect as `df`.
    """
    from analysis.indicators import calculate_indicators

    raw = _make_synthetic_ohlcv()
    return calculate_indicators(raw)


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """
    Redirect analysis.ml_prediction's module-level _STORAGE_DIR to a temp
    directory for the duration of a test, so tests never read/write the
    real storage/ directory (which holds live AAPL/SPY model + prediction
    data that must not be touched or polluted by test tickers).
    """
    import analysis.ml_prediction as ml_prediction

    monkeypatch.setattr(ml_prediction, "_STORAGE_DIR", tmp_path)
    return tmp_path


# ── Intraday fixtures (ORBC strategy) ───────────────────────────────────────

RTH_BARS_5M = 78  # 09:30-16:00 inclusive of the 09:30 bar, 5-minute interval


def make_intraday_session(
    closes: list,
    date: str = "2026-07-06",
    interval_minutes: int = 5,
    volume: int = 1_000_000,
    tz: str = "America/New_York",
) -> pd.DataFrame:
    """
    Build one ET trading session of intraday OHLCV from an explicit list of
    closes, starting at 09:30. High/Low are padded a hair beyond the
    open/close so each bar has a real range without perturbing the closes the
    ORBC state machine keys off of.

    Explicit closes (rather than a random walk) are what make the breakout
    state machine testable: a test can lay out exactly which bars close
    inside/outside the opening range.
    """
    n = len(closes)
    start = pd.Timestamp(f"{date} 09:30", tz=tz)
    idx = pd.date_range(start, periods=n, freq=f"{interval_minutes}min")

    close = np.asarray(closes, dtype=float)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.05
    low = np.minimum(open_, close) - 0.05

    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close,
         "Volume": np.full(n, volume, dtype=np.int64)},
        index=idx,
    )


@pytest.fixture
def intraday_session_factory():
    """Exposes make_intraday_session() to tests as a fixture."""
    return make_intraday_session


def make_intraday_history(
    n_sessions: int = 40,
    bars_per_session: int = 26,
    interval_minutes: int = 15,
    start_date: str = "2026-05-04",
    seed: int = 11,
    daily_vol: float = 0.010,
    overnight_gap_vol: float = 0.006,
    tz: str = "America/New_York",
) -> pd.DataFrame:
    """
    Multi-session intraday OHLCV on a realistic bar grid, with a deliberate
    overnight gap between sessions.

    The gap matters: it is what makes session-boundary label masking testable.
    Bars run 09:30 onward for `bars_per_session` bars per weekday, so the index
    has real discontinuities rather than being one continuous series.
    """
    rng = np.random.default_rng(seed)
    per_bar_vol = daily_vol / np.sqrt(bars_per_session)

    frames = []
    price = 500.0
    for day in pd.bdate_range(start_date, periods=n_sessions):
        rets = rng.normal(0.0, per_bar_vol, bars_per_session)
        close = price * np.cumprod(1 + rets)
        idx = pd.date_range(
            pd.Timestamp(f"{day.date()} 09:30", tz=tz),
            periods=bars_per_session,
            freq=f"{interval_minutes}min",
        )
        open_ = np.concatenate([[close[0]], close[:-1]])
        frames.append(pd.DataFrame(
            {
                "Open": open_,
                "High": np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0004, bars_per_session))),
                "Low": np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0004, bars_per_session))),
                "Close": close,
                "Volume": rng.integers(200_000, 2_000_000, bars_per_session),
            },
            index=idx,
        ))
        # Jump overnight so the gap is not just a continuation of the walk.
        price = close[-1] * (1 + rng.normal(0.0, overnight_gap_vol))

    return pd.concat(frames)


@pytest.fixture
def intraday_indicators_df():
    """
    40 sessions of synthetic 15m bars through the real calculate_indicators() —
    the shape train_intraday_model()/predict_intraday() expect as `df`.
    """
    from analysis.indicators import calculate_indicators

    return calculate_indicators(make_intraday_history())


@pytest.fixture
def isolated_intraday_storage(tmp_path, monkeypatch):
    """
    Point analysis.intraday_prediction's storage at a temp dir so tests never
    read or write the real storage/ directory, which holds live daily models
    and real prediction history.
    """
    import analysis.intraday_prediction as ip

    monkeypatch.setattr(ip, "_STORAGE_DIR", tmp_path)
    return tmp_path


# ── Fast model configuration for the test suite ─────────────────────────────
#
# Each train_model() call runs a label search, two hyperparameter searches and a
# full walk-forward, at production model sizes (200-400 XGBoost trees, 100 RF
# trees, multi-threaded). Repeated across ~55 training calls, that was ~14
# minutes per suite run. Most tests check plumbing (files written, keys present,
# versions archived), which does not need production-sized models.
#
# This autouse fixture shrinks the models and the search grids for every test.
# Tests whose assertion is statistical — "a random walk must not be judged
# reliable", "holdout accuracy is honest" — depend on real model capacity and
# are marked @pytest.mark.full_models to opt out and run at production settings.

_FAST_TREES = 30


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "full_models: run with production model sizes and search grids "
        "(statistical tests whose result depends on model capacity)",
    )


# ── Storage isolation, automatic for every test ─────────────────────────────
#
# storage/ holds real trained models, real prediction logs and the only copy of
# the trade journal. Opt-in fixtures were not enough: on 2026-12-07, once
# yfinance became reachable from the test process, a test that took no fixture
# graded the real SPY prediction logs. Two layers now:
#
# 1. _isolate_storage (autouse) points every module-level storage path at a
#    per-test temp dir. isolated_storage / isolated_intraday_storage still work
#    and still return a tmp_path tests can write into.
# 2. _real_storage_guard (session, autouse) records every file in the real
#    storage/ at the start of the run and fails the run if any changed.

_REAL_STORAGE = PROJECT_ROOT / "storage"


def _storage_signature() -> dict:
    sig = {}
    if not _REAL_STORAGE.exists():
        return sig
    for path in _REAL_STORAGE.rglob("*"):
        if path.is_file() and not path.name.endswith(".lock"):
            st = path.stat()
            sig[str(path.relative_to(_REAL_STORAGE))] = (st.st_size, st.st_mtime_ns)
    return sig


@pytest.fixture(scope="session", autouse=True)
def _real_storage_guard():
    before = _storage_signature()
    yield
    after = _storage_signature()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if changed:
        pytest.fail(
            "Tests changed the REAL storage/ directory: "
            + ", ".join(changed[:10])
            + (" ..." if len(changed) > 10 else "")
            + ". (If the Aether app or a script was running and wrote these, re-run with it stopped.)",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _isolate_storage(tmp_path_factory, monkeypatch):
    import analysis.intraday_prediction as ip
    import analysis.ml_prediction as mp
    import config.settings as settings
    import portfolio.db as db

    root = tmp_path_factory.mktemp("storage")
    monkeypatch.setattr(mp, "_STORAGE_DIR", root)
    monkeypatch.setattr(ip, "_STORAGE_DIR", root)
    monkeypatch.setattr(settings, "STORAGE_DIR", str(root))
    monkeypatch.setattr(db, "STORAGE_DIR", str(root))
    monkeypatch.setattr(db, "DB_PATH", str(root / "journal.db"))
    # init_db() caches "schema created" per process; each temp journal needs its own.
    monkeypatch.setattr(db, "_initialized", False)
    # Modules that keep their own copy of the path, patched only if a test loaded them.
    for name in ("scripts.alert_sweep",):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "STORAGE_DIR"):
            monkeypatch.setattr(mod, "STORAGE_DIR", root)
            if hasattr(mod, "ALERTS_PATH"):
                monkeypatch.setattr(mod, "ALERTS_PATH", root / "alerts.jsonl")
    yield root


@pytest.fixture(autouse=True)
def fast_model_config(request, monkeypatch):
    if request.node.get_closest_marker("full_models"):
        yield
        return

    import analysis.ml_prediction as mp

    def _shrink(fn):
        def wrapped(*args, **kwargs):
            cfg = fn(*args, **kwargs)
            if "n_estimators" in cfg:
                cfg["n_estimators"] = min(cfg["n_estimators"], _FAST_TREES)
            if "n_jobs" in cfg:
                # Thread start-up costs more than it saves on ~500-row fits.
                cfg["n_jobs"] = 1
            return cfg
        wrapped.__wrapped__ = fn
        return wrapped

    fast = {
        "_xgb_config": _shrink(mp._xgb_config),
        "_rf_config": _shrink(mp._rf_config),
        "_gbc_config": _shrink(mp._gbc_config),
    }
    # Keep each grid's first entry, the baseline that tests compare against,
    # plus one real alternative so the search still has something to choose.
    fast_xgb_grid = [{}, {"max_depth": 3, "learning_rate": 0.1, "n_estimators": _FAST_TREES}]
    fast_rf_grid = [{}, {"max_depth": 4, "min_samples_leaf": 30}]

    try:
        import analysis.intraday_prediction as ip
    except Exception:
        ip = None

    for mod in (mp, ip):
        if mod is None:
            continue
        for name, fn in fast.items():
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, fn)
    monkeypatch.setattr(mp, "HYPERPARAM_SEARCH_GRID", fast_xgb_grid)
    monkeypatch.setattr(mp, "RF_HYPERPARAM_SEARCH_GRID", fast_rf_grid)
    yield
