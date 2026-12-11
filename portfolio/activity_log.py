"""
Activity log — SQLite-backed record of meaningful signal views (Day Trading
analyze, Options chain view, Prediction generated), so a trade entry/exit
can be checked against what was actually on screen at the time.
"""
import json
import logging
from typing import List, Dict, Any, Optional

import pandas as pd
from portfolio.db import get_conn, init_db
from config.tz import now_et_iso

logger = logging.getLogger(__name__)

# Single source of truth for turning a raw event_type into something
# readable — shared by the Dashboard's Recent Activity feed and the Options
# Log's "what were you looking at" lookup, so the two can't drift apart.
EVENT_LABELS = {
    "day_trading_analyze": "Day Trading — Analyze",
    "options_view": "Options — Chain viewed",
    "options_expiry_view": "Options — Expiry picked",
    "prediction_generated": "Predictions — Daily signal",
    "intraday_prediction_generated": "Predictions — Intraday signal",
    "strategy_lab_setup": "Strategy Lab — MTF setup logged",
    "orbc_signal": "Strategy Lab — ORBC signal logged",
}


def log_activity(event_type: str, ticker: str, detail: Dict[str, Any]):
    init_db()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO activity_log (event_type, ticker, detail_json, logged_at) VALUES (?, ?, ?, ?)",
            (event_type, ticker.upper().strip(), json.dumps(detail, default=str), now_et_iso()),
        )
        conn.commit()
        logger.info(f"Logged activity id={cur.lastrowid} event_type={event_type} ticker={ticker.upper().strip()}")


def _to_utc(value: str) -> Optional[pd.Timestamp]:
    """Parse a stored ISO timestamp to UTC. Naive is treated as UTC (repo convention)."""
    try:
        ts = pd.to_datetime(value, utc=True, format="mixed")
    except (TypeError, ValueError):
        return None
    return None if pd.isna(ts) else ts


def get_activity_in_window(start_iso: str, end_iso: str, ticker: Optional[str] = None) -> List[Dict]:
    """
    Activity rows logged between two instants (inclusive), oldest first.

    Compared as real timestamps, not strings. `logged_at` mixes -04:00 and
    -05:00 offsets (daylight vs standard time), and SQL BETWEEN on ISO text
    compares the local clock digits and ignores the offset, so windows near a
    clock change, or given in a different offset, silently dropped or
    included the wrong rows.
    """
    start, end = _to_utc(start_iso), _to_utc(end_iso)
    if start is None or end is None:
        logger.warning(f"get_activity_in_window: unparseable window {start_iso!r} to {end_iso!r}")
        return []
    init_db()
    with get_conn() as conn:
        if ticker:
            rows = conn.execute(
                "SELECT * FROM activity_log WHERE ticker = ? ORDER BY id", (ticker.upper().strip(),),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM activity_log ORDER BY id").fetchall()
    out = []
    for r in rows:
        ts = _to_utc(r["logged_at"])
        if ts is not None and start <= ts <= end:
            out.append((ts, dict(r)))
    out.sort(key=lambda pair: pair[0])
    logger.debug(f"get_activity_in_window({start_iso} to {end_iso}, ticker={ticker}): {len(out)} rows")
    return [row for _, row in out]


def get_recent_activity(limit: int = 10) -> List[Dict]:
    """Most recent activity rows across all tickers/event types, newest first."""
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            # id is insertion order, which is time order; logged_at is text with mixed offsets.
            "SELECT * FROM activity_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        logger.debug(f"get_recent_activity(limit={limit}): {len(rows)} rows")
        return [dict(r) for r in rows]


def get_events_by_type(
    event_type: str, ticker: Optional[str] = None, limit: int = 1000,
) -> List[Dict]:
    """
    All rows of one event type, newest first.

    Added for analysis/signal_attribution.py, which needs the full
    `day_trading_analyze` history to fit signal weights — pulling that via
    get_recent_activity() would mean over-fetching a mixed log and filtering in
    Python, and would silently truncate once other event types outnumbered it.
    """
    init_db()
    sql = "SELECT * FROM activity_log WHERE event_type = ?"
    params: List = [event_type]
    if ticker:
        sql += " AND ticker = ?"
        params.append(ticker.upper())
    sql += " ORDER BY id DESC LIMIT ?"  # insertion order; logged_at text mixes offsets
    params.append(limit)

    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
        logger.debug(
            f"get_events_by_type({event_type}, ticker={ticker}, limit={limit}): {len(rows)} rows"
        )
        return [dict(r) for r in rows]
