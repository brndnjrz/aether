"""
Day Trading signal cards: VWAP, momentum, volume and trend alignment.

Streamlit-free. These used to be computed inline in pages/trading.py with the
cutoffs hardcoded there, which broke both layer rules (pages are display-only,
thresholds live in config/settings.py) and left them untested.

Each function returns {"direction": "bull" | "bear" | "neutral", "value": str,
"note": str}, which is what the page's signal card renders. vwap_signal also
returns "dev_pct" (float, or None when VWAP is unavailable).

Missing inputs skip rather than fail, per the repo convention: a NaN VWAP or
moving average reads as "unavailable", never as a bearish signal.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

from config.settings import (
    DT_VOL_ABOVE_AVG_RATIO,
    DT_VOL_LOW_RATIO,
    DT_VOL_STRONG_RATIO,
    DT_VWAP_AT_PCT,
    DT_VWAP_EXTENDED_PCT,
)


def _num(x: Any) -> Optional[float]:
    """float(x), or None when x is missing or NaN."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def vwap_signal(price: float, vwap: Any) -> Dict[str, str]:
    """Distance from session VWAP, in percent."""
    vwap_v = _num(vwap)
    if vwap_v is None or vwap_v <= 0:
        # Before: a NaN VWAP made the deviation NaN, every comparison False, and
        # the card fell through to "Below VWAP — sellers in control".
        return {"direction": "neutral", "value": "VWAP unavailable",
                "note": "Not enough session bars to compute VWAP yet", "dev_pct": None}
    dev = (price - vwap_v) / vwap_v * 100
    if dev > DT_VWAP_EXTENDED_PCT:
        direction, note = "bear", "Extended above VWAP — mean reversion risk"
    elif dev < -DT_VWAP_EXTENDED_PCT:
        direction, note = "bull", "Extended below VWAP — potential bounce zone"
    elif abs(dev) < DT_VWAP_AT_PCT:
        direction, note = "neutral", "At VWAP — watch for directional breakout"
    elif dev > 0:
        direction, note = "bull", "Above VWAP — buyers in control"
    else:
        direction, note = "bear", "Below VWAP — sellers in control"
    return {"direction": direction, "value": f"{dev:+.1f}% vs VWAP (${vwap_v:.2f})",
            "note": note, "dev_pct": dev}


def momentum_signal(
    price: float, rsi: Any, macd: Any, macd_signal: Any, ema20: Any,
) -> Dict[str, str]:
    """Vote of RSI > 50, MACD above its signal line, and price above EMA20."""
    rsi_v, macd_v, sig_v, ema_v = _num(rsi), _num(macd), _num(macd_signal), _num(ema20)
    votes = []
    if rsi_v is not None:
        votes.append(rsi_v > 50)
    macd_bull = macd_v is not None and sig_v is not None and macd_v > sig_v
    if macd_v is not None and sig_v is not None:
        votes.append(macd_bull)
    above_ema = ema_v is not None and price > ema_v
    if ema_v is not None:
        votes.append(above_ema)

    if not votes:
        return {"direction": "neutral", "value": "Momentum unavailable",
                "note": "RSI, MACD and EMA20 are all still warming up"}
    bull = sum(votes)
    n = len(votes)
    if bull * 3 >= n * 2:  # at least two thirds bullish (2 of 3)
        direction = "bull"
    elif bull == 0:
        direction = "bear"
    else:
        direction = "neutral"
    note = (
        f"RSI {rsi_v:.0f}" if rsi_v is not None else "RSI n/a"
    ) + f" | MACD {'▲' if macd_bull else '▼'} | {'Above' if above_ema else 'Below'} EMA20"
    return {"direction": direction, "value": f"{bull}/{n} Bullish Signals", "note": note}


def add_volume_baseline(df, lookback_sessions: int = 10, min_sessions: int = 5):
    """
    Add `vol_tod_avg` and `vol_tod_ratio` to an intraday frame: each bar's volume
    against bars at the same ET clock time over the previous `lookback_sessions`
    sessions (prior sessions only, so no look-ahead).

    The rolling `vol_ratio` from calculate_indicators compares a bar with the
    last 20 bars, so the opening and closing bars, which are always the busiest
    of the day, read as huge surges (SPY's 15:55 bar read 4.9x on 2026-12-07).
    Same fix as the ORBC volume filter (commit 8e1cbae). Returns the frame in
    market time (America/New_York). NaN until `min_sessions` prior sessions
    exist at that clock time.
    """
    from analysis.orbc_strategy import add_time_of_day_volume, to_market_tz

    out = add_time_of_day_volume(to_market_tz(df), lookback_sessions, min_sessions)
    out["vol_tod_ratio"] = out["Volume"].where(out["Volume"] > 0) / out["vol_tod_avg"]
    return out


def volume_ratio_for_card(row: Any) -> Dict[str, Any]:
    """
    Pick the volume ratio a card should read from one bar: the time-of-day
    ratio when it exists, else the rolling 20-bar ratio (labeled as such).
    Returns {"ratio", "baseline"} for volume_signal().
    """
    get = row.get if hasattr(row, "get") else (lambda k, d=None: d)
    tod = _num(get("vol_tod_ratio"))
    if tod is not None:
        return {"ratio": tod, "baseline": "same-time avg"}
    return {"ratio": _num(get("vol_ratio")), "baseline": "20-bar avg"}


def volume_signal(
    vol_ratio: Any,
    bar_open: Any = None,
    bar_close: Any = None,
    baseline: str = "20-bar avg",
) -> Dict[str, str]:
    """
    Bar volume relative to a baseline, read together with the bar's direction.

    Heavy volume confirms whichever way the bar moved: a rising bar on heavy
    volume is bullish, a falling one bearish. Volume alone has no direction, so
    heavy volume on a flat bar (or with no open/close given) is neutral. Thin
    volume is neutral too (moves are less reliable), not bearish.
    """
    v = _num(vol_ratio)
    if v is None:
        return {"direction": "neutral", "value": "Volume n/a",
                "note": "Not enough history for a volume baseline yet"}

    o, c = _num(bar_open), _num(bar_close)
    bar_dir = None if o is None or c is None or c == o else ("bull" if c > o else "bear")
    value = f"{v:.1f}x {baseline}"

    if v > DT_VOL_ABOVE_AVG_RATIO:
        strength = "Heavy" if v > DT_VOL_STRONG_RATIO else "Above-average"
        if bar_dir == "bull":
            return {"direction": "bull", "value": value, "note": f"{strength} volume on a rising bar — buyers in control"}
        if bar_dir == "bear":
            return {"direction": "bear", "value": value, "note": f"{strength} volume on a falling bar — sellers in control"}
        return {"direction": "neutral", "value": value, "note": f"{strength} volume, but the bar went nowhere"}
    if v < DT_VOL_LOW_RATIO:
        return {"direction": "neutral", "value": value, "note": "Thin volume — moves are less reliable"}
    return {"direction": "neutral", "value": value, "note": "Normal volume — no edge from volume alone"}


def trend_alignment_signal(
    price: float, sma20: Any, sma50: Any, sma200: Any, ema50: Any,
) -> Dict[str, str]:
    """Price above each daily moving average. Missing averages are skipped."""
    labels = ["20MA", "50MA", "200MA", "EMA50"]
    values = [_num(sma20), _num(sma50), _num(sma200), _num(ema50)]
    checks = [(lbl, price > v) for lbl, v in zip(labels, values) if v is not None]
    if not checks:
        return {"direction": "neutral", "value": "Trend n/a",
                "note": "No daily moving averages available"}
    score, n = sum(ok for _, ok in checks), len(checks)
    if score == n:
        direction, label = "bull", "All Timeframes Aligned ↑"
    elif score == 0:
        direction, label = "bear", "All Timeframes Aligned ↓"
    elif score >= n - 1:
        direction, label = "bull", f"{score}/{n} Timeframes Bullish"
    elif score <= 1:
        direction, label = "bear", f"{score}/{n} Timeframes Bullish"
    else:
        direction, label = "neutral", f"{score}/{n} Mixed Alignment"
    note = " | ".join(f"{'✅' if ok else '❌'} {lbl}" for lbl, ok in checks)
    skipped = [lbl for lbl, v in zip(labels, values) if v is None]
    if skipped:
        note += f" | skipped (no data): {', '.join(skipped)}"
    return {"direction": direction, "value": label, "note": note}
