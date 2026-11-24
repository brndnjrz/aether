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


def volume_signal(vol_ratio: Any) -> Dict[str, str]:
    """Bar volume relative to its rolling average."""
    v = _num(vol_ratio)
    if v is None:
        return {"direction": "neutral", "value": "Volume n/a",
                "note": "Not enough bars for a volume average yet"}
    if v > DT_VOL_STRONG_RATIO:
        direction, note = "bull", "Strong institutional activity — trend is real"
    elif v > DT_VOL_ABOVE_AVG_RATIO:
        direction, note = "bull", "Above-average volume — move has conviction"
    elif v < DT_VOL_LOW_RATIO:
        direction, note = "bear", "Low volume — choppy, fade moves"
    else:
        direction, note = "neutral", "Average volume — no edge from volume alone"
    return {"direction": direction, "value": f"{v:.1f}x Average", "note": note}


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
