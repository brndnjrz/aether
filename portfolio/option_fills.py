"""
Options trade log — SQLite-backed ledger of individual option fills (one row
per buy or sell), since brokers report fills, not round trips. Round-trip
P&L is derived separately in portfolio/round_trips.py.
"""
import logging
from typing import Any, List, Dict, Optional
from portfolio.db import get_conn, init_db

logger = logging.getLogger(__name__)


def add_fill(ticker: str, strike: float, option_type: str, expiry_date: str,
             side: str, qty: int, price: float, filled_at: str, notes: str = "",
             prediction_ref: Optional[str] = None,
             prediction_ref_source: Optional[str] = None):
    """
    `prediction_ref` (Roadmap Item 12) records which model signal motivated the
    fill, as "<horizon>|<prediction ISO timestamp>". None means discretionary —
    and that distinction is the point: it is what lets
    analysis/trade_attribution.py compare following the model against overriding
    it, using real fills rather than reconstructed outcomes.

    `prediction_ref_source` is "user" when the link came from the fill form and
    "inferred" when a backfill matched it after the fact. Only a user tag is
    evidence that a signal motivated the trade; an inferred one says only that a
    signal existed nearby. Defaults to "user" whenever a ref is supplied without
    a source, since every interactive caller is a user tag.
    """
    if prediction_ref and not prediction_ref_source:
        prediction_ref_source = "user"
    init_db()
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO option_fills
               (ticker, strike, option_type, expiry_date, side, qty, price, filled_at,
                notes, prediction_ref, prediction_ref_source)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (ticker.upper().strip(), strike, option_type.lower(), expiry_date,
             side.lower(), qty, price, filled_at, notes.strip(), prediction_ref,
             prediction_ref_source),
        )
        conn.commit()
        logger.info(
            f"Added option fill id={cur.lastrowid} {ticker.upper().strip()} "
            f"${strike:g} {option_type.lower()} {side.lower()} x{qty} @ {price}"
        )


def get_fills(ticker: Optional[str] = None) -> List[Dict]:
    init_db()
    with get_conn() as conn:
        if ticker:
            rows = conn.execute(
                "SELECT * FROM option_fills WHERE ticker = ? ORDER BY filled_at ASC",
                (ticker.upper().strip(),),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM option_fills ORDER BY filled_at ASC").fetchall()
        logger.debug(f"get_fills(ticker={ticker}): {len(rows)} rows")
        return [dict(r) for r in rows]


def remove_fill(fill_id: int):
    init_db()
    with get_conn() as conn:
        conn.execute("DELETE FROM option_fills WHERE id = ?", (fill_id,))
        conn.commit()
        logger.info(f"Removed option fill id={fill_id}")


# Sentinel: "leave the model-signal link as it is". None means "clear it".
KEEP_LINK = object()


def update_fill(fill_id: int, ticker: str, strike: float, option_type: str, expiry_date: str,
                 side: str, qty: int, price: float, filled_at: str, notes: str = "",
                 prediction_ref: Any = KEEP_LINK,
                 prediction_ref_source: Optional[str] = None):
    """
    Update a fill's trade details.

    The model-signal link (prediction_ref / prediction_ref_source) is left
    unchanged unless `prediction_ref` is passed. Editing a typo in the notes
    used to null both columns and silently erase the attribution that
    model-vs-discretionary depends on. Pass a ref to re-link (recorded as a
    "user" tag), or None to mark the fill discretionary.
    """
    trade_cols = (ticker.upper().strip(), strike, option_type.lower(), expiry_date,
                  side.lower(), qty, price, filled_at, notes.strip())
    init_db()
    with get_conn() as conn:
        if prediction_ref is KEEP_LINK:
            conn.execute(
                """UPDATE option_fills
                   SET ticker = ?, strike = ?, option_type = ?, expiry_date = ?,
                       side = ?, qty = ?, price = ?, filled_at = ?, notes = ?
                   WHERE id = ?""",
                (*trade_cols, fill_id),
            )
        else:
            if prediction_ref and not prediction_ref_source:
                prediction_ref_source = "user"
            if not prediction_ref:
                prediction_ref, prediction_ref_source = None, None
            conn.execute(
                """UPDATE option_fills
                   SET ticker = ?, strike = ?, option_type = ?, expiry_date = ?,
                       side = ?, qty = ?, price = ?, filled_at = ?, notes = ?,
                       prediction_ref = ?, prediction_ref_source = ?
                   WHERE id = ?""",
                (*trade_cols, prediction_ref, prediction_ref_source, fill_id),
            )
        conn.commit()
        logger.info(f"Updated option fill id={fill_id} ticker={ticker.upper().strip()}")
