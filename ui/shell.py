"""
App shell: sidebar (active ticker, watchlist, AI status) and the market tape.

Streamlit UI code. No analysis here; quotes come from data/.
"""
import html
import logging
from typing import Optional

import pandas as pd
import streamlit as st

from config.settings import DEFAULT_TICKER, DEFAULT_WATCHLIST, WATCHLIST_CACHE_TTL, PRICE_CACHE_TTL
from config.tz import now_et
from ui.ticker_sync import GLOBAL_KEY, normalize, reconcile_active_ticker
from ui.watchlist_store import load_watchlist, parse_tickers, save_watchlist

logger = logging.getLogger(__name__)

_WATCHLIST_KEY = "watchlist_tickers"
_WATCHLIST_TABLE_KEY = "watchlist_table"
_WATCHLIST_SAVE_FAILED_KEY = "watchlist_save_failed"


def active_ticker() -> str:
    return normalize(st.session_state.get(GLOBAL_KEY)) or DEFAULT_TICKER


def sync_active_ticker() -> str:
    """Call once per rerun, before the sidebar or any page renders."""
    before = st.session_state.get(GLOBAL_KEY)
    active = reconcile_active_ticker(st.session_state, default=DEFAULT_TICKER)
    if before != active:
        logger.info(f"[shell] Active ticker -> {active}")
    return active


# ── Quotes ────────────────────────────────────────────────────────────────

@st.cache_data(ttl=WATCHLIST_CACHE_TTL, show_spinner=False)
def _quotes(tickers: tuple) -> pd.DataFrame:
    """Last close and change vs the prior close for each ticker."""
    from data.price_data import get_multi_price_history

    frames = get_multi_price_history(list(tickers), period="5d", interval="1d")
    rows = []
    for t in tickers:
        df = frames.get(t)
        if df is None or df.empty or "Close" not in df or df["Close"].dropna().shape[0] < 2:
            rows.append({"Ticker": t, "Last": None, "Chg %": None})
            continue
        closes = df["Close"].dropna()
        last, prev = float(closes.iloc[-1]), float(closes.iloc[-2])
        rows.append({"Ticker": t, "Last": last, "Chg %": (last - prev) / prev * 100 if prev else None})
    return pd.DataFrame(rows)


# ── Sidebar ───────────────────────────────────────────────────────────────

def _on_watchlist_select() -> None:
    event = st.session_state.get(_WATCHLIST_TABLE_KEY)
    rows = getattr(getattr(event, "selection", None), "rows", None) or []
    tickers = st.session_state.get(_WATCHLIST_KEY, DEFAULT_WATCHLIST)
    if rows and rows[0] < len(tickers):
        st.session_state[GLOBAL_KEY] = tickers[rows[0]]


def _on_watchlist_edit() -> None:
    # An empty box resets to the default list, which is then saved like any edit.
    tickers = parse_tickers(st.session_state.get("watchlist_edit", "")) or list(DEFAULT_WATCHLIST)
    st.session_state[_WATCHLIST_KEY] = tickers
    st.session_state[_WATCHLIST_SAVE_FAILED_KEY] = not save_watchlist(tickers)


def _render_ai_status() -> None:
    from ai.client import active_provider

    label = active_provider()
    if "None" in label:
        st.caption(":orange[AI offline] · start Ollama or set ANTHROPIC_API_KEY")
    elif "no key" in label:
        st.caption(":orange[AI_PROVIDER=claude but no key set]")
    else:
        st.caption(f":green[AI online] · {label}")


def render_sidebar() -> None:
    if _WATCHLIST_KEY not in st.session_state:
        st.session_state[_WATCHLIST_KEY] = load_watchlist()
    with st.sidebar:
        st.markdown(
            '<div class="aeth-brand">AETHER<span>research desk</span></div>',
            unsafe_allow_html=True,
        )
        st.text_input(
            "Active ticker", key=GLOBAL_KEY, placeholder="Ticker…",
            help="Drives every page: charts, Trading Desk sections, Research, Strategy Lab, Model Lab.",
        )

        tickers = st.session_state[_WATCHLIST_KEY]
        st.caption("**WATCHLIST** · click a row to switch")
        quotes = _quotes(tuple(tickers))
        st.dataframe(
            quotes,
            key=_WATCHLIST_TABLE_KEY,
            on_select=_on_watchlist_select,
            selection_mode="single-row",
            hide_index=True,
            width="stretch",
            height=min(36 * (len(tickers) + 1) + 4, 420),
            column_config={
                "Ticker": st.column_config.TextColumn(width="small"),
                "Last": st.column_config.NumberColumn(format="%.2f"),
                "Chg %": st.column_config.NumberColumn(format="%+.2f%%"),
            },
        )
        with st.expander("Edit watchlist"):
            st.text_area(
                "Tickers (comma separated)", value=", ".join(tickers), key="watchlist_edit",
                on_change=_on_watchlist_edit, label_visibility="collapsed",
            )
            if st.session_state.get(_WATCHLIST_SAVE_FAILED_KEY):
                st.caption(":orange[Couldn't save; kept for this browser session only.]")
            else:
                st.caption("Edits are saved: reloads and restarts keep them. Clear the box to reset to the default.")

        st.divider()
        _render_ai_status()
        st.caption(f"{now_et().strftime('%a %b %d · %I:%M %p ET')}")


# ── Market tape ───────────────────────────────────────────────────────────

def _session_state_label() -> tuple:
    """Label and CSS class for the tape. Knows NYSE holidays and 1 PM early closes."""
    from config.market_calendar import session_state

    s = session_state(now_et())
    label = s["state"] if not s["reason"] or s["reason"] == "Weekend" else f"{s['state']} · {s['reason']}"
    css = {"OPEN": "open", "CLOSED": "closed"}.get(s["state"], "pre")
    return label, css


def _tape_item(label: str, value: str, chg: Optional[float], suffix: str = "%") -> str:
    if chg is None:
        chg_html = ""
    else:
        cls = "up" if chg > 0 else ("down" if chg < 0 else "")
        chg_html = f'<span class="chg {cls}">{chg:+.2f}{suffix}</span>'
    return (
        f'<div class="aeth-tape__item"><span class="lbl">{html.escape(label)}</span>'
        f'<span class="val">{value}</span>{chg_html}</div>'
    )


@st.cache_data(ttl=PRICE_CACHE_TTL, show_spinner=False)
def _tape_data() -> dict:
    from data.macro_data import get_market_overview, get_sp500_regime, get_vix_data

    return {"overview": get_market_overview(), "vix": get_vix_data(), "regime": get_sp500_regime()}


def render_market_tape() -> dict:
    """One-line strip: session state, indices, VIX, S&P regime. Returns the data."""
    data = _tape_data()
    overview, vix, regime = data["overview"], data["vix"], data["regime"]

    state_label, state_cls = _session_state_label()
    items = [f'<div class="aeth-tape__state {state_cls}">{state_label}</div>']
    for name, d in overview.items():
        items.append(_tape_item(name, f"{d['price']:,.2f}", d.get("change_pct")))

    vix_now, vix_week = vix.get("current"), vix.get("week_ago")
    if vix_now is None:
        items.append(_tape_item("VIX", "—", None))
    else:
        items.append(_tape_item(
            "VIX", f"{vix_now:.2f}", None if vix_week is None else vix_now - vix_week, suffix=" 1w",
        ))

    regime_label = regime.get("regime", "Unknown")
    regime_cls = {
        "Bull Market": "up", "Uptrend": "up", "Downtrend": "down", "Bear Market": "down",
    }.get(regime_label, "")
    pct_200 = regime.get("pct_from_200ma")
    extra = f" · {pct_200:+.1f}% vs 200MA" if pct_200 is not None else ""
    items.append(
        f'<div class="aeth-tape__item"><span class="lbl">S&amp;P regime</span>'
        f'<span class="val {regime_cls}">{html.escape(regime_label)}</span>'
        f'<span class="chg">{extra}</span></div>'
    )
    st.markdown(f'<div class="aeth-tape">{"".join(items)}</div>', unsafe_allow_html=True)
    return data


def page_header(title: str, subtitle: str = "") -> None:
    """Compact page title row used by every page."""
    sub = f'<span class="aeth-page-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(f'<div class="aeth-page-head"><h1>{html.escape(title)}</h1>{sub}</div>', unsafe_allow_html=True)
