"""
Saved sidebar watchlist: storage/watchlist.json.

Streamlit-free, so it is testable offline (tests/test_ui_shell.py). The sidebar
(ui/shell.py) loads the list when a browser session starts and saves it after
every edit, so the list survives reloads and app restarts. Before this, the
list lived only in st.session_state and was lost with the tab.

storage/ is gitignored, so the file stays on this machine. It is a UI
preference, kept out of journal.db on purpose: that file holds real trade
history, and its unused `watchlist` table no longer matches the DDL in
portfolio/db.py.

File format: {"tickers": ["SPY", ...], "updated_at": "<ET ISO>"}. A bare JSON
list is also accepted, for hand edits. A missing, unreadable, or empty file
falls back to config.settings.DEFAULT_WATCHLIST; nothing here raises.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Iterable, List, Optional

import config.settings as settings
from config.tz import now_et_iso
from ui.ticker_sync import normalize

logger = logging.getLogger(__name__)

FILENAME = "watchlist.json"
# Yahoo symbols: letters, digits and . ^ = - (BRK-B, ^VIX, ES=F, FXAIX).
_SYMBOL = re.compile(r"^[A-Z0-9.^=\-]{1,15}$")


def watchlist_path() -> Path:
    """Resolved at call time, so tests that repoint settings.STORAGE_DIR are isolated."""
    return Path(settings.STORAGE_DIR) / FILENAME


def parse_tickers(raw: Iterable[object] | str) -> List[str]:
    """Upper-case, strip, drop junk and duplicates, keep order. Accepts text or a list."""
    if isinstance(raw, str):
        raw = raw.replace("\n", ",").split(",")
    out: List[str] = []
    for item in raw:
        t = normalize(item)
        if not t:
            continue
        if not _SYMBOL.match(t):
            logger.info(f"[watchlist] Ignored invalid ticker {t!r}")
            continue
        if t not in out:
            out.append(t)
    return out


def load_watchlist(path: Optional[Path] = None) -> List[str]:
    """The saved list, or the default when there is no usable saved list."""
    path = path or watchlist_path()
    default = list(settings.DEFAULT_WATCHLIST)
    if not path.exists():
        return default
    try:
        data = json.loads(path.read_text())
        tickers = parse_tickers(data.get("tickers", []) if isinstance(data, dict) else data)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        logger.warning(f"[watchlist] Could not read {path} ({exc}); using the default list")
        return default
    return tickers or default


def save_watchlist(tickers: Iterable[object], path: Optional[Path] = None) -> bool:
    """
    Write the list atomically (temp file, then rename), so a crash mid-write
    never leaves a half-written file. Returns False, and logs, on failure.
    """
    path = path or watchlist_path()
    clean = parse_tickers(tickers)
    tmp = path.with_suffix(".json.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"tickers": clean, "updated_at": now_et_iso()}, indent=2) + "\n")
        os.replace(tmp, path)
    except OSError as exc:
        logger.error(f"[watchlist] Could not save {path}: {exc}")
        return False
    logger.info(f"[watchlist] Saved {len(clean)} tickers to {path}")
    return True
