"""
Tests for the read-only Aether MCP server (mcp_server/).

No network: mcp_server.tools._fetch is replaced with synthetic frames from
conftest, and _now is pinned after the synthetic data ends so every bar counts
as finished. No test touches storage/: model and journal reads are pointed at
fakes or a tmp_path database.
"""
import asyncio
import json
import sqlite3

import pandas as pd
import pytest

from mcp_server import tools
from tests.conftest import _make_synthetic_ohlcv, make_intraday_history

_FIXED_NOW = pd.Timestamp("2027-01-04 12:00", tz="America/New_York")

_BARS_PER_SESSION = {"1m": 390, "5m": 78, "15m": 26, "30m": 13, "1h": 7}
_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


def _fake_fetch(ticker, period, interval):
    if interval == "1d":
        return _make_synthetic_ohlcv()
    sessions = 5 if period == "5d" else 40
    return make_intraday_history(
        n_sessions=sessions,
        bars_per_session=_BARS_PER_SESSION[interval],
        interval_minutes=_MINUTES[interval],
    )


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(tools, "_fetch", _fake_fetch)
    monkeypatch.setattr(tools, "_now", lambda: _FIXED_NOW)


@pytest.fixture
def no_data(monkeypatch):
    monkeypatch.setattr(tools, "_fetch", lambda ticker, period, interval: None)
    monkeypatch.setattr(tools, "_now", lambda: _FIXED_NOW)


def _assert_json_safe(result):
    json.dumps(result, allow_nan=False)


# ── to_jsonable ───────────────────────────────────────────────────────────

def test_to_jsonable_converts_pandas_numpy_and_nan():
    import numpy as np

    out = tools.to_jsonable({
        "ts": pd.Timestamp("2026-12-07 09:30", tz="America/New_York"),
        "f": np.float64(1.5), "i": np.int64(3), "nan": float("nan"), "b": np.bool_(True),
        "df": pd.DataFrame({"a": [1, 2]}),
    })
    assert out == {"ts": "2026-12-07T09:30:00-05:00", "f": 1.5, "i": 3, "nan": None, "b": True,
                   "df": {"_dataframe_rows": 2}}
    _assert_json_safe(out)


# ── market_context ────────────────────────────────────────────────────────

def test_market_context_happy_path(offline, monkeypatch):
    import data.macro_data as macro

    monkeypatch.setattr(macro, "get_market_overview", lambda: {"S&P 500": {"price": 6000.0, "change_pct": 0.4}})
    monkeypatch.setattr(macro, "get_vix_data", lambda: {"current": 15.2, "week_ago": 16.0})
    monkeypatch.setattr(macro, "get_sp500_regime", lambda: {"regime": "Uptrend", "pct_from_200ma": 4.1})
    monkeypatch.setattr(macro, "get_sector_performance", lambda: {"Tech": {"etf": "XLK", "1m_pct": 2.0, "3m_pct": 5.0}})
    out = tools.market_context()
    assert "error" not in out
    assert out["sp500_regime"]["regime"] == "Uptrend"
    assert "available" in out["sp500_markov_regime"]
    _assert_json_safe(out)


def test_market_context_error_path_returns_error_not_raise(no_data, monkeypatch):
    import data.macro_data as macro

    def boom():
        raise RuntimeError("provider down")

    monkeypatch.setattr(macro, "get_market_overview", boom)
    out = tools.market_context()
    assert out["error"] == "RuntimeError: provider down"


# ── ticker_snapshot ───────────────────────────────────────────────────────

def test_ticker_snapshot_happy_path(offline):
    out = tools.ticker_snapshot(" spy ")
    assert out["ticker"] == "SPY"
    assert out["last_bar_is_finished"] is True
    assert 0 <= out["range_52w"]["position_pct"] <= 100
    _assert_json_safe(out)


def test_ticker_snapshot_no_data(no_data):
    assert "No daily data" in tools.ticker_snapshot("ZZZZ")["error"]


# ── daytrading_signals ────────────────────────────────────────────────────

def test_daytrading_signals_happy_path(offline):
    out = tools.daytrading_signals("SPY", "5m")
    assert set(out["cards"]) == {"vwap", "momentum", "volume", "trend_alignment"}
    assert sum(out["tally"].values()) == 4
    _assert_json_safe(out)


def test_daytrading_signals_drops_forming_bar(monkeypatch):
    monkeypatch.setattr(tools, "_fetch", _fake_fetch)
    hist = _fake_fetch("SPY", "1mo", "5m")
    # "Now" is 2 minutes into the last 5m bar, so that bar is still forming.
    now = pd.Timestamp(hist.index[-1]) + pd.Timedelta(minutes=2)
    monkeypatch.setattr(tools, "_now", lambda: now)
    finished = tools.daytrading_signals("SPY", "5m")
    forming = tools.daytrading_signals("SPY", "5m", use_forming_bar=True)
    assert pd.Timestamp(finished["signal_bar"]) == hist.index[-2]
    assert pd.Timestamp(forming["signal_bar"]) == hist.index[-1]


def test_daytrading_signals_rejects_bad_interval(offline):
    assert "Unsupported interval" in tools.daytrading_signals("SPY", "2h")["error"]


def test_daytrading_signals_no_data(no_data):
    assert "No daily data" in tools.daytrading_signals("SPY")["error"]


# ── orbc_scan ─────────────────────────────────────────────────────────────

def test_orbc_scan_happy_path(offline):
    out = tools.orbc_scan("SPY")
    assert "error" not in out
    assert out["config"]["opening_range_minutes"] == 15
    assert len(out["rejections"]) <= tools._LIST_CAP
    assert "session_df" not in out
    _assert_json_safe(out)


def test_orbc_scan_no_data(no_data):
    assert "No 5m intraday data" in tools.orbc_scan("SPY")["error"]


# ── mtf_setup ─────────────────────────────────────────────────────────────

def test_mtf_setup_happy_path(offline):
    out = tools.mtf_setup("SPY")
    assert "error" not in out
    res = out["result"]
    assert set(res) >= {"trend_4h", "pullback_30m", "structure_shift_5m", "tape_proxy_5m", "setup_valid"}
    # 4H indicators must be computed, or the trend stage can never pass.
    assert res["trend_4h"]["reason"] != "Not enough 4H history to read a trend yet."
    _assert_json_safe(out)


def test_mtf_setup_no_data(no_data):
    assert "Not enough intraday history" in tools.mtf_setup("SPY")["error"]


# ── flag_pennant ──────────────────────────────────────────────────────────

def test_flag_pennant_happy_path(offline):
    out = tools.flag_pennant("QQQ")
    assert "error" not in out
    assert out["bars"] > 0
    assert out["patterns_total"] >= len(out["patterns"])
    _assert_json_safe(out)


def test_flag_pennant_no_data(no_data):
    assert "No 1d data" in tools.flag_pennant("QQQ")["error"]


# ── horizon_consensus / model_track_record ────────────────────────────────

def test_horizon_consensus_happy_path(offline, monkeypatch):
    import analysis.interval_consensus as ic

    monkeypatch.setattr(ic, "build_consensus", lambda t: {"ticker": t, "horizons": [], "alignment": {"net_direction": "none"}})
    out = tools.horizon_consensus("spy")
    assert out["consensus"]["ticker"] == "SPY"


def test_horizon_consensus_error_path(offline, monkeypatch):
    import analysis.interval_consensus as ic

    def boom(t):
        raise FileNotFoundError("no model")

    monkeypatch.setattr(ic, "build_consensus", boom)
    assert tools.horizon_consensus("SPY")["error"] == "FileNotFoundError: no model"


def test_model_track_record_happy_path(offline, monkeypatch):
    import analysis.prediction_performance as pp

    monkeypatch.setattr(pp, "compare_horizons", lambda t: {"ticker": t, "rows": [{"horizon": "5m", "n_resolved": 34}]})
    out = tools.model_track_record("SPY")
    assert out["scoreboard"]["rows"][0]["n_resolved"] == 34


def test_model_track_record_error_path(offline, monkeypatch):
    import analysis.prediction_performance as pp

    def boom(t):
        raise ValueError("bad log")

    monkeypatch.setattr(pp, "compare_horizons", boom)
    assert tools.model_track_record("SPY")["error"] == "ValueError: bad log"


# ── journal_stats ─────────────────────────────────────────────────────────

def _make_journal(path):
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE option_fills (id INTEGER PRIMARY KEY, ticker TEXT, strike REAL, option_type TEXT,
                    expiry_date TEXT, side TEXT, qty INTEGER, price REAL, filled_at TEXT, notes TEXT, prediction_ref TEXT)""")
    fills = [
        ("SPY", 600, "call", "2026-07-10", "buy", 1, 2.00, "2026-07-06T10:00:00-04:00"),
        ("SPY", 600, "call", "2026-07-10", "sell", 1, 3.00, "2026-07-06T11:00:00-04:00"),
        ("QQQ", 500, "put", "2026-07-10", "buy", 1, 4.00, "2026-07-07T10:00:00-04:00"),
        ("QQQ", 500, "put", "2026-07-10", "sell", 1, 3.00, "2026-07-07T10:30:00-04:00"),
    ]
    conn.executemany("INSERT INTO option_fills (ticker, strike, option_type, expiry_date, side, qty, price, filled_at) "
                     "VALUES (?,?,?,?,?,?,?,?)", fills)
    conn.commit()
    conn.close()


def test_journal_stats_happy_path_and_read_only(offline, monkeypatch, tmp_path):
    db = tmp_path / "journal.db"
    _make_journal(db)
    before = db.stat().st_mtime_ns
    monkeypatch.setattr(tools, "_journal_path", lambda: db)
    out = tools.journal_stats()
    assert out["round_trips"] == 2
    assert out["win_rate"] == 0.5
    assert out["total_pnl_dollars"] == 0.0  # +100 on SPY, -100 on QQQ
    assert db.stat().st_mtime_ns == before
    _assert_json_safe(out)
    assert tools.journal_stats("spy")["round_trips"] == 1


def test_journal_stats_missing_db(offline, monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "_journal_path", lambda: tmp_path / "missing.db")
    out = tools.journal_stats()
    assert out["round_trips"] == 0
    assert not (tmp_path / "missing.db").exists()


# ── server registration ───────────────────────────────────────────────────

def test_server_registers_all_tools_read_only():
    from mcp_server.server import server

    listed = asyncio.run(server.list_tools())
    names = {t.name for t in listed}
    assert names == {"market_context", "ticker_snapshot", "daytrading_signals", "orbc_scan", "mtf_setup",
                     "flag_pennant", "horizon_consensus", "model_track_record", "journal_stats"}
    assert all(t.annotations and t.annotations.read_only_hint for t in listed)
