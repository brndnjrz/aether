"""
Read-only tool functions behind the Aether MCP server.

Every function returns a JSON-safe dict and never raises: failures come back
as {"error": ...} so the agent can report them instead of the server dying.

Read-only guarantees, and how each is kept:
- No prediction is generated or logged. Model views come from
  build_consensus() and compare_horizons(), which read prediction logs with
  resolve=False (resolving fetches prices and rewrites the logs).
- No training, rollback, or retrain-trigger action.
- The trade journal is opened with SQLite's read-only URI mode, because
  portfolio.option_fills.get_fills() runs init_db(), which can alter the schema.
- Signals read finished bars by default (data.price_data.drop_incomplete_bars),
  matching the model paths. The app's live cards use the still-forming bar.
"""
import dataclasses
import logging
import math
import sqlite3
from datetime import date, datetime, time as dtime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Max list items returned for long diagnostic lists (rejections and the like).
_LIST_CAP = 10


# ── Helpers ───────────────────────────────────────────────────────────────

def _now() -> pd.Timestamp:
    from config.tz import now_et

    return pd.Timestamp(now_et())


def _fetch(ticker: str, period: str, interval: str) -> Optional[pd.DataFrame]:
    """Single fetch point, so tests can replace the network with fixtures."""
    from data.price_data import get_price_history

    return get_price_history(ticker, period=period, interval=interval, ttl=60)


def _norm_ticker(ticker: str) -> str:
    return str(ticker or "").upper().strip()


def to_jsonable(obj: Any, _depth: int = 0) -> Any:
    """Convert pandas/numpy/datetime values into plain JSON types."""
    if _depth > 12:
        return str(obj)
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, (datetime, date, dtime)):
        return obj.isoformat()
    if isinstance(obj, pd.Timedelta):
        return str(obj)
    if isinstance(obj, pd.DataFrame):
        return {"_dataframe_rows": int(len(obj))}
    if isinstance(obj, pd.Series):
        return {str(k): to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v, _depth + 1) for v in obj]
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def _envelope(tool: str, ticker: Optional[str], data: Dict[str, Any], notes: Optional[List[str]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"tool": tool, "as_of_et": _now().isoformat()}
    if ticker:
        out["ticker"] = ticker
    out.update(data)
    if notes:
        out["notes"] = notes
    return to_jsonable(out)


def _safe(tool: str, fn: Callable[[], Dict[str, Any]], ticker: Optional[str] = None) -> Dict[str, Any]:
    try:
        return fn()
    except Exception as e:  # report, never crash the server
        logger.error("%s failed for %s: %s", tool, ticker, e, exc_info=True)
        return to_jsonable({"tool": tool, "ticker": ticker, "error": f"{type(e).__name__}: {e}"})


def _last_bar_time(df: pd.DataFrame) -> Optional[str]:
    return pd.Timestamp(df.index[-1]).isoformat() if df is not None and len(df) else None


# ── market_context ────────────────────────────────────────────────────────

def market_context() -> Dict[str, Any]:
    """Tape, VIX, S&P regime, sector performance, and the S&P Markov regime."""
    def run() -> Dict[str, Any]:
        from analysis.indicators import calculate_indicators
        from analysis.regime_markov import analyze_regime_markov
        from data.macro_data import get_market_overview, get_sector_performance, get_sp500_regime, get_vix_data

        notes: List[str] = []
        markov: Dict[str, Any] = {"available": False}
        sp = _fetch("^GSPC", "2y", "1d")
        if sp is not None and not sp.empty:
            m = analyze_regime_markov(calculate_indicators(sp), "S&P 500")
            markov = {k: m.get(k) for k in ("available", "reason", "current_state", "signal", "confidence", "persistence", "n_bars")}
        else:
            notes.append("No S&P 500 daily history; Markov regime skipped.")
        return _envelope("market_context", None, {
            "indices": get_market_overview(),
            "vix": get_vix_data(),
            "sp500_regime": get_sp500_regime(),
            "sp500_markov_regime": markov,
            "sectors": get_sector_performance(),
        }, notes)

    return _safe("market_context", run)


# ── ticker_snapshot ───────────────────────────────────────────────────────

def ticker_snapshot(ticker: str) -> Dict[str, Any]:
    """Daily snapshot: price, change, range, ATR %, RSI, 52-week position, regime, signal summary."""
    t = _norm_ticker(ticker)

    def run() -> Dict[str, Any]:
        from analysis.indicators import calculate_indicators, get_signal_summary
        from analysis.regime import detect_regime
        from data.price_data import drop_incomplete_bars

        raw = _fetch(t, "1y", "1d")
        if raw is None or len(raw) < 2:
            return _envelope("ticker_snapshot", t, {"error": f"No daily data for {t}."})
        df = calculate_indicators(raw)
        finished = drop_incomplete_bars(df, "1d", now=_now())
        last, prev = df.iloc[-1], df.iloc[-2]
        year = df.iloc[-252:]
        lo52, hi52 = float(year["Low"].min()), float(year["High"].max())
        regime = detect_regime(df, t)
        return _envelope("ticker_snapshot", t, {
            "last_bar": _last_bar_time(df),
            "last_bar_is_finished": finished is not None and len(finished) == len(df),
            "price": last["Close"],
            "change_pct": (last["Close"] - prev["Close"]) / prev["Close"] * 100,
            "prev_close": prev["Close"],
            "day_low": last["Low"],
            "day_high": last["High"],
            "atr_pct": last.get("ATR_pct"),
            "rsi_14": last.get("RSI"),
            "vol_ratio_vs_20d": last.get("vol_ratio"),
            "range_52w": {"low": lo52, "high": hi52,
                          "position_pct": (last["Close"] - lo52) / (hi52 - lo52) * 100 if hi52 > lo52 else None},
            "moving_averages": {k: last.get(k) for k in ("EMA_20", "SMA_50", "SMA_200")},
            "regime": regime,
            "signal_summary": get_signal_summary(df),
        }, ["Daily bars. If last_bar_is_finished is false, price and range are live, intraday values."])

    return _safe("ticker_snapshot", run, t)


# ── daytrading_signals ────────────────────────────────────────────────────

def daytrading_signals(ticker: str, interval: str = "5m", use_forming_bar: bool = False) -> Dict[str, Any]:
    """The four Day Trading cards (VWAP, momentum, volume, trend alignment)."""
    t = _norm_ticker(ticker)

    def run() -> Dict[str, Any]:
        from analysis.daytrading_signals import (
            add_volume_baseline, momentum_signal, trend_alignment_signal, volume_ratio_for_card, volume_signal, vwap_signal,
        )
        from analysis.indicators import calculate_indicators
        from data.price_data import drop_incomplete_bars, latest_session

        if interval not in ("1m", "5m", "15m", "30m", "1h"):
            return _envelope("daytrading_signals", t, {"error": f"Unsupported interval {interval!r}."})

        daily_raw = _fetch(t, "1y", "1d")
        if daily_raw is None or daily_raw.empty:
            return _envelope("daytrading_signals", t, {"error": f"No daily data for {t}."})
        daily = calculate_indicators(daily_raw)
        last_d = daily.iloc[-1]

        # Same as the page: about a month for indicator warm-up and the
        # time-of-day volume baseline, then today's finished bars.
        intra_raw = _fetch(t, "7d" if interval == "1m" else "1mo", interval)
        notes: List[str] = []
        sig_row = None
        bar_time = None
        if intra_raw is not None and not intra_raw.empty:
            intra = add_volume_baseline(calculate_indicators(intra_raw))
            if not use_forming_bar:
                intra = drop_incomplete_bars(intra, interval, now=_now())
            intra = latest_session(intra) if intra is not None and not intra.empty else intra
            if intra is not None and not intra.empty:
                sig_row = intra.iloc[-1]
                bar_time = _last_bar_time(intra)
        if sig_row is None:
            sig_row = last_d
            bar_time = _last_bar_time(daily)
            notes.append(f"No finished {interval} bars; VWAP, momentum and volume read from the daily bar.")

        price = float(sig_row["Close"])
        cards = {
            "vwap": vwap_signal(price, sig_row.get("VWAP")),
            "momentum": momentum_signal(price, sig_row.get("RSI"), sig_row.get("MACD"),
                                        sig_row.get("MACD_signal"), sig_row.get("EMA_20")),
            "volume": volume_signal(volume_ratio_for_card(sig_row)["ratio"], sig_row.get("Open"),
                                    sig_row.get("Close"), volume_ratio_for_card(sig_row)["baseline"]),
            "trend_alignment": trend_alignment_signal(price, last_d.get("SMA_20"), last_d.get("SMA_50"),
                                                      last_d.get("SMA_200"), last_d.get("EMA_50")),
        }
        votes = [c.get("direction") for c in cards.values()]
        notes.append("Trend alignment always uses daily moving averages, whatever the interval.")
        if use_forming_bar:
            notes.append("use_forming_bar=True: the latest bar may still be forming.")
        return _envelope("daytrading_signals", t, {
            "interval": interval,
            "signal_bar": bar_time,
            "price": price,
            "cards": cards,
            "tally": {d: votes.count(d) for d in sorted(set(v for v in votes if v))},
        }, notes)

    return _safe("daytrading_signals", run, t)


# ── orbc_scan ─────────────────────────────────────────────────────────────

def orbc_scan(ticker: str = "SPY", interval: str = "5m") -> Dict[str, Any]:
    """Opening Range Breakout Confirmation state for the latest session, Aether defaults."""
    t = _norm_ticker(ticker)

    def run() -> Dict[str, Any]:
        from analysis.indicators import calculate_indicators
        from analysis.orbc_strategy import ORBCConfig, latest_session_state
        from data.price_data import drop_incomplete_bars

        raw = _fetch(t, "60d", interval)
        if raw is None or raw.empty:
            return _envelope("orbc_scan", t, {"error": f"No {interval} intraday data for {t}."})
        raw = drop_incomplete_bars(raw, interval, now=_now())
        if raw is None or raw.empty:
            return _envelope("orbc_scan", t, {"error": f"No finished {interval} bars for {t} yet."})
        config = ORBCConfig()
        state = latest_session_state(calculate_indicators(raw), config)
        rejections = state.get("rejections") or []
        return _envelope("orbc_scan", t, {
            "interval": interval,
            "session_date": state.get("session_date"),
            "opening_range": state.get("opening_range"),
            "signals": state.get("signals") or [],
            "rejections": rejections[-_LIST_CAP:],
            "rejections_total": len(rejections),
            "bars_scanned": state.get("bars_scanned"),
            "skip_reason": state.get("skip_reason"),
            "config": {
                "opening_range_minutes": config.opening_range_minutes,
                "confirmation_closes": config.confirmation_closes,
                "entry_cutoff": config.entry_cutoff,
                "require_volume": config.require_volume,
                "volume_baseline": config.volume_baseline,
                "require_vwap": config.require_vwap,
                "require_atr": config.require_atr,
            },
        }, ["Signals need a 2nd consecutive close outside the opening range before the entry cutoff.",
            "Finished bars only, like the Strategy Lab scanner."])

    return _safe("orbc_scan", run, t)


# ── mtf_setup ─────────────────────────────────────────────────────────────

def mtf_setup(ticker: str = "SPY") -> Dict[str, Any]:
    """4H trend, 30m pullback, 5m structure shift and tape check, on finished bars only."""
    t = _norm_ticker(ticker)

    def run() -> Dict[str, Any]:
        from analysis.indicators import calculate_indicators
        from analysis.mtf_strategy import MIN_BARS_4H, evaluate_setup, resample_to_4h
        from data.price_data import drop_incomplete_bars

        now = _now()
        df_5m, df_30m, df_1h = (_fetch(t, "60d", iv) for iv in ("5m", "30m", "1h"))
        if any(d is None or d.empty for d in (df_5m, df_30m, df_1h)):
            return _envelope("mtf_setup", t, {"error": f"Not enough intraday history for {t}."})
        df_5m = drop_incomplete_bars(df_5m, "5m", now=now)
        df_30m = drop_incomplete_bars(df_30m, "30m", now=now)
        df_4h = resample_to_4h(drop_incomplete_bars(df_1h, "1h", now=now))
        if df_4h is not None and "complete_at" in df_4h.columns:
            df_4h = df_4h[df_4h["complete_at"] <= now]
        if df_4h is None or len(df_4h) < MIN_BARS_4H:
            return _envelope("mtf_setup", t, {"error": f"Not enough finished 4H bars for {t}."})
        # Indicators on the finished 4H bars, as backtest_setup does after resampling.
        df_4h = calculate_indicators(df_4h)
        result = evaluate_setup(df_4h, calculate_indicators(df_30m), calculate_indicators(df_5m))
        return _envelope("mtf_setup", t, {
            "last_5m_bar": _last_bar_time(df_5m),
            "last_30m_bar": _last_bar_time(df_30m),
            "last_4h_bar": _last_bar_time(df_4h),
            "result": result,
        }, ["Long-only setup. All four stages must pass for setup_valid.",
            "Finished bars only; 4H bars count once their last 1h bar has closed."])

    return _safe("mtf_setup", run, t)


# ── flag_pennant ──────────────────────────────────────────────────────────

def flag_pennant(ticker: str, interval: str = "1d", min_confidence: float = 60.0) -> Dict[str, Any]:
    """Flag/pennant continuation patterns with Aether's 0-100 confidence score."""
    t = _norm_ticker(ticker)

    def run() -> Dict[str, Any]:
        from analysis.flag_pennant_detection import detect_flag_pennant_patterns
        from analysis.indicators import calculate_indicators
        from data.price_data import drop_incomplete_bars

        period = "2y" if interval == "1d" else "60d"
        raw = _fetch(t, period, interval)
        if raw is None or raw.empty:
            return _envelope("flag_pennant", t, {"error": f"No {interval} data for {t}."})
        df = calculate_indicators(drop_incomplete_bars(raw, interval, now=_now()))
        res = detect_flag_pennant_patterns(df, min_confidence=float(min_confidence))
        rejected = res.get("rejected") or []
        reasons: Dict[str, int] = {}
        for r in rejected:
            reasons[r.get("reason", "unknown")] = reasons.get(r.get("reason", "unknown"), 0) + 1
        return _envelope("flag_pennant", t, {
            "interval": interval,
            "bars": len(df),
            "last_bar": _last_bar_time(df),
            "signal": res.get("signal"),
            "latest_pattern": res.get("latest_pattern"),
            "patterns": (res.get("patterns") or [])[-_LIST_CAP:],
            "patterns_total": len(res.get("patterns") or []),
            "rejected_total": len(rejected),
            "rejected_by_reason": reasons,
        }, ["Finished bars only. Breakouts can't fire before the pole tip swing is confirmed.",
            "The trend filter uses ADX, which has a known -DM formula bug (see Where-I-Left-Off)."])

    return _safe("flag_pennant", run, t)


# ── horizon_consensus ─────────────────────────────────────────────────────

def horizon_consensus(ticker: str = "SPY") -> Dict[str, Any]:
    """The Horizon Cockpit: latest saved prediction per horizon, alignment, and costs. Never predicts."""
    t = _norm_ticker(ticker)

    def run() -> Dict[str, Any]:
        from analysis.interval_consensus import build_consensus

        res = build_consensus(t)
        return _envelope("horizon_consensus", t, {"consensus": res}, [
            "Reads the latest SAVED predictions; it does not generate new ones. Check is_stale/is_expired per horizon.",
            "Costs are priced as shares here (no live options ladder).",
        ])

    return _safe("horizon_consensus", run, t)


# ── model_track_record ────────────────────────────────────────────────────

def model_track_record(ticker: str = "SPY") -> Dict[str, Any]:
    """Horizon Scoreboard: trained vs live accuracy, graded sample size, and verdict per model."""
    t = _norm_ticker(ticker)

    def run() -> Dict[str, Any]:
        from analysis.prediction_performance import compare_horizons

        res = compare_horizons(t)
        return _envelope("model_track_record", t, {"scoreboard": res}, [
            "live_accuracy is from graded predictions (n_resolved). Small n means little evidence either way.",
            "Reads logs without resolving them, so the newest predictions may not be graded yet.",
        ])

    return _safe("model_track_record", run, t)


# ── journal_stats ─────────────────────────────────────────────────────────

def _journal_path() -> Path:
    from portfolio.db import DB_PATH

    return Path(DB_PATH)


def journal_stats(ticker: Optional[str] = None) -> Dict[str, Any]:
    """Options journal round trips: count, win rate, P&L, by option type and hold time. Read-only."""
    t = _norm_ticker(ticker) if ticker else None

    def run() -> Dict[str, Any]:
        from portfolio.round_trips import compute_round_trips

        path = _journal_path()
        if not path.exists():
            return _envelope("journal_stats", t, {"round_trips": 0}, ["No journal database found."])
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            sql = "SELECT * FROM option_fills"
            args: tuple = ()
            if t:
                sql += " WHERE ticker = ?"
                args = (t,)
            rows = [dict(r) for r in conn.execute(sql + " ORDER BY filled_at ASC", args).fetchall()]
        finally:
            conn.close()

        trips = compute_round_trips(rows)
        if not trips:
            return _envelope("journal_stats", t, {"fills": len(rows), "round_trips": 0},
                             ["No completed round trips yet."])

        def group(key: str) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for tr in trips:
                g = out.setdefault(str(tr.get(key)), {"n": 0, "wins": 0, "pnl_dollars": 0.0})
                g["n"] += 1
                g["wins"] += int(bool(tr.get("win")))
                g["pnl_dollars"] += float(tr.get("pnl_dollars") or 0)
            for g in out.values():
                g["win_rate"] = g["wins"] / g["n"]
            return out

        pnl = [float(tr.get("pnl_dollars") or 0) for tr in trips]
        wins = sum(1 for tr in trips if tr.get("win"))
        return _envelope("journal_stats", t, {
            "fills": len(rows),
            "round_trips": len(trips),
            "win_rate": wins / len(trips),
            "total_pnl_dollars": sum(pnl),
            "avg_pnl_dollars": sum(pnl) / len(pnl),
            "by_option_type": group("option_type"),
            "by_hold_bucket": group("hold_bucket"),
            "by_ticker": group("ticker") if not t else None,
        }, ["Breakeven trades count as wins (journal convention).",
            "Fewer than about 40 round trips is too few to draw conclusions."])

    return _safe("journal_stats", run, t)
