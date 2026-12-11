"""
Command Center — landing page.

Top to bottom: market tape, active-ticker snapshot, multi-timeframe chart grid,
then the old Dashboard panels (sector performance, S&P Markov regime, open
positions, recent activity) side by side instead of stacked.

Display-only. The ticker comes from the sidebar (ui/shell.py).
"""
import logging
import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import PRICE_CACHE_TTL
from data.macro_data import get_sector_performance
from portfolio.activity_log import EVENT_LABELS
from ui.charts import load_timeframe, render_chart_grid
from ui.shell import active_ticker, page_header, render_market_tape
from ui.theme import BEAR, BULL, plotly_template

logger = logging.getLogger(__name__)


@st.cache_data(ttl=PRICE_CACHE_TTL, show_spinner=False)
def _sp500_regime_markov() -> dict:
    """
    Fit the S&P 500 Markov regime model at most once per PRICE_CACHE_TTL.

    It ran uncached on every rerun before, so any click on Home refit a model
    over two years of daily bars.
    """
    from data.price_data import get_price_history
    from analysis.indicators import calculate_indicators
    from analysis.regime_markov import analyze_regime_markov

    from config.settings import SP500_TICKER

    sp500_df = get_price_history(SP500_TICKER, period="2y", interval="1d")
    if sp500_df is None or sp500_df.empty:
        return {"available": False, "reason": "No S&P 500 price history available."}
    return analyze_regime_markov(calculate_indicators(sp500_df), "S&P 500")


def _render_snapshot(ticker: str) -> None:
    """Key daily stats for the active ticker, one row."""
    df = load_timeframe(ticker, "1D")
    if df is None or len(df) < 2:
        st.warning(f"No daily data for {ticker}. Check the symbol in the sidebar.")
        return
    last, prev = df.iloc[-1], df.iloc[-2]
    chg = (last["Close"] - prev["Close"]) / prev["Close"] * 100
    year = df.iloc[-252:]
    lo52, hi52 = float(year["Low"].min()), float(year["High"].max())
    pos52 = (last["Close"] - lo52) / (hi52 - lo52) * 100 if hi52 > lo52 else None
    vol_ratio = last.get("vol_ratio")
    atr_pct = last.get("ATR_pct")
    rsi = last.get("RSI")

    cols = st.columns([1.3, 1, 1.4, 1, 1, 1, 1.2])
    cols[0].metric(ticker, f"{last['Close']:,.2f}", f"{chg:+.2f}%")
    cols[1].metric("Prev close", f"{prev['Close']:,.2f}")
    cols[2].metric("Day range", f"{last['Low']:,.2f} – {last['High']:,.2f}")
    cols[3].metric("Vol vs 20d", f"{vol_ratio:.2f}x" if pd.notna(vol_ratio) else "—",
                   help="Today's volume so far vs the 20-day average. Low early in the session is expected.")
    cols[4].metric("ATR %", f"{atr_pct:.2f}%" if pd.notna(atr_pct) else "—", help="14-day average true range as % of price.")
    cols[5].metric("RSI (1D)", f"{rsi:.0f}" if pd.notna(rsi) else "—")
    cols[6].metric("52w position", f"{pos52:.0f}%" if pos52 is not None else "—",
                   help=f"Where price sits in its 52-week range ({lo52:,.2f} – {hi52:,.2f}). 0% = low, 100% = high.")


def _render_sectors(sectors: dict) -> None:
    st.markdown("**Sector performance**")
    if not sectors:
        st.info("Sector data unavailable.")
        return
    rows = sorted(sectors.items(), key=lambda kv: kv[1]["1m_pct"])
    names = [f"{s} ({d['etf']})" for s, d in rows]
    m1 = [d["1m_pct"] for _, d in rows]
    m3 = [d["3m_pct"] for _, d in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=m3, orientation="h", name="3M",
                         marker_color=["rgba(34,197,94,0.35)" if r > 0 else "rgba(239,68,68,0.35)" for r in m3],
                         hovertemplate="3M %{x:+.1f}%<extra></extra>"))
    fig.add_trace(go.Bar(y=names, x=m1, orientation="h", name="1M",
                         marker_color=[BULL if r > 0 else BEAR for r in m1],
                         hovertemplate="1M %{x:+.1f}%<extra></extra>"))
    fig.update_layout(
        template=plotly_template(st.context.theme.type), barmode="group", height=360,
        margin=dict(l=0, r=8, t=4, b=0), legend=dict(orientation="h", y=1.04, x=0),
        xaxis=dict(ticksuffix="%"), bargap=0.25,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _render_regime() -> None:
    st.markdown("**S&P 500 regime (Markov)**")
    with st.spinner("Fitting regime model..."):
        regime_markov = _sp500_regime_markov()
    if not regime_markov["available"]:
        logger.debug(f"[home] Regime Markov unavailable: {regime_markov['reason']}")
        st.info(regime_markov["reason"])
        return
    rm1, rm2, rm3 = st.columns(3)
    rm1.metric("State", regime_markov["current_state"])
    rm2.metric("Bull − Bear", f"{regime_markov['signal']:+.2f}")
    rm3.metric("Confidence", f"{regime_markov['confidence'] * 100:.0f}%",
               help="Scales with how many times the current state has occurred historically (30+ = full confidence).")
    persist = regime_markov["persistence"]
    st.caption(
        f"Chance each regime repeats the next day: Bear {persist['Bear'] * 100:.0f}% · "
        f"Neutral {persist['Neutral'] * 100:.0f}% · Bull {persist['Bull'] * 100:.0f}% "
        f"({regime_markov['n_bars']} days of history). A probabilistic second opinion on the regime in the tape."
    )


def _render_positions() -> None:
    from portfolio.journal import get_open_positions
    from data.price_data import get_current_price

    open_positions = get_open_positions()
    st.markdown(f"**Open positions ({len(open_positions)})**")
    if not open_positions:
        st.caption("No open positions.")
        return
    rows = []
    for p in open_positions[:6]:
        curr = get_current_price(p["ticker"])
        pnl = ((curr - p["entry_price"]) / p["entry_price"] * 100) if curr else None
        rows.append({"Ticker": p["ticker"], "Entry": p["entry_price"], "Last": curr, "P&L %": pnl})
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={
            "Entry": st.column_config.NumberColumn(format="%.2f"),
            "Last": st.column_config.NumberColumn(format="%.2f"),
            "P&L %": st.column_config.NumberColumn(format="%+.1f%%"),
        },
    )
    if len(open_positions) > 6:
        st.caption(f"+ {len(open_positions) - 6} more in Options Log.")


def _render_activity() -> None:
    from portfolio.activity_log import get_recent_activity

    st.markdown("**Recent activity**")
    recent = get_recent_activity(limit=10)
    if not recent:
        st.caption("Nothing logged yet. Analyze a ticker on Trading Desk to start the feed.")
        return
    rows = [{
        "Time": pd.Timestamp(a["logged_at"]).strftime("%m/%d %I:%M %p"),
        "Ticker": a["ticker"],
        "Event": EVENT_LABELS.get(a["event_type"], a["event_type"]),
    } for a in recent]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render():
    ticker = active_ticker()
    logger.debug(f"[home] Rendering Command Center for {ticker}")

    head, refresh = st.columns([5, 1.2], vertical_alignment="bottom")
    with head:
        page_header("Command Center", "Market tape · multi-timeframe charts · book")
    auto = refresh.toggle("Live charts (60s)", value=False, key="cc_auto_refresh",
                          help="Refresh only the chart grid every 60 seconds. The rest of the page stays put.")

    with st.spinner("Loading market data..."):
        render_market_tape()
        _render_snapshot(ticker)

    render_chart_grid(ticker, key_prefix="cc", default_layout=4, auto_refresh=auto)

    st.divider()
    with st.spinner("Loading sectors..."):
        sectors = get_sector_performance()
    c_sect, c_mid, c_act = st.columns([1.4, 1.2, 1], gap="medium")
    with c_sect:
        _render_sectors(sectors)
    with c_mid:
        _render_regime()
        _render_positions()
    with c_act:
        _render_activity()

    st.caption("Aether · Data from yfinance · For personal use only. Not financial advice.")


render()
