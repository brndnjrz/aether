"""
Multi-timeframe chart grid: 1, 2, or 4 panes of the active ticker, each on its
own timeframe, with shared overlay settings.

Streamlit UI code. Figures come from ui/chart_figures.py (Streamlit-free).
Runs inside st.fragment, so changing a chart control reruns only the grid,
never the page around it.
"""
import html
import logging
from typing import Optional

import pandas as pd
import streamlit as st

from config.settings import CHART_GRID_DEFAULTS
from ui.chart_figures import (
    OVERLAYS, PLOTLY_CONFIG, TIMEFRAMES, ZOOM, Timeframe, build_chart, pane_stats, pane_title,
    to_display_frame, visible_slice,
)
from ui.theme import plotly_template

logger = logging.getLogger(__name__)

_TREND_TEXT = {"up": ("▲", "up"), "down": ("▼", "down"), "flat": ("■", "")}


def _fetch(ticker: str, tf: Timeframe) -> Optional[pd.DataFrame]:
    from data.price_data import get_price_history

    return get_price_history(ticker, period=tf.period, interval=tf.interval, ttl=tf.ttl)


# One cached loader per TTL bucket so a weekly pane is not refetched every 30s.
@st.cache_data(ttl=30, show_spinner=False)
def _load_30(ticker: str, label: str):
    return to_display_frame(_fetch(ticker, TIMEFRAMES[label]), TIMEFRAMES[label])


@st.cache_data(ttl=60, show_spinner=False)
def _load_60(ticker: str, label: str):
    return to_display_frame(_fetch(ticker, TIMEFRAMES[label]), TIMEFRAMES[label])


@st.cache_data(ttl=300, show_spinner=False)
def _load_300(ticker: str, label: str):
    return to_display_frame(_fetch(ticker, TIMEFRAMES[label]), TIMEFRAMES[label])


@st.cache_data(ttl=3600, show_spinner=False)
def _load_3600(ticker: str, label: str):
    return to_display_frame(_fetch(ticker, TIMEFRAMES[label]), TIMEFRAMES[label])


def load_timeframe(ticker: str, label: str) -> Optional[pd.DataFrame]:
    ttl = TIMEFRAMES[label].ttl
    loader = _load_30 if ttl <= 30 else _load_60 if ttl <= 60 else _load_300 if ttl <= 600 else _load_3600
    try:
        return loader(ticker, label)
    except Exception as exc:  # a bad ticker or provider hiccup must not take the page down
        logger.warning(f"[charts] {ticker} {label} load failed: {exc}")
        return None


def _pane_header(label: str, stats: dict) -> str:
    arrow, cls = _TREND_TEXT[stats["trend"]]
    last = f"{stats['last']:,.2f}" if stats["last"] is not None else "—"
    chg = stats["chg_pct"]
    chg_html = ""
    if chg is not None:
        chg_cls = "up" if chg > 0 else ("down" if chg < 0 else "")
        chg_html = f'<span class="chg {chg_cls}">{chg:+.2f}%</span>'
    rsi = f'<span class="meta">RSI {stats["rsi"]:.0f}</span>' if stats["rsi"] is not None else ""
    return (
        f'<div class="aeth-pane-head"><span class="tf">{html.escape(label)}</span>'
        f'<span class="trend {cls}">{arrow}</span><span class="px">{last}</span>{chg_html}{rsi}</div>'
    )


def render_alignment_strip(ticker: str, labels: list) -> None:
    """
    One row of trend arrows across timeframes. Display-only (price vs a
    rising/falling EMA 20 per pane), meant to show at a glance whether the
    timeframes agree. It is not a model output and is not logged anywhere.
    """
    cells = []
    for label in labels:
        stats = pane_stats(load_timeframe(ticker, label))
        arrow, cls = _TREND_TEXT[stats["trend"]]
        cells.append(f'<div class="aeth-align__cell"><span class="tf">{label}</span>'
                     f'<span class="trend {cls}">{arrow}</span></div>')
    st.markdown(
        f'<div class="aeth-align"><span class="lbl">Trend alignment</span>{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def _render_pane(ticker: str, label: str, overlays: list, show_volume: bool, show_rsi: bool,
                 zoom: str, height: int, key: str) -> None:
    tf = TIMEFRAMES[label]
    df = load_timeframe(ticker, label)
    if df is None or df.empty:
        st.markdown(_pane_header(label, pane_stats(None)), unsafe_allow_html=True)
        st.info(f"No {label} data for {ticker}. Intraday bars are only available on trading days "
                "and yfinance caps 1m history at about a week.")
        return
    view = visible_slice(df, tf, zoom)
    fig = build_chart(
        view, tf, overlays=overlays, show_volume=show_volume, show_rsi=show_rsi,
        template=plotly_template(st.context.theme.type), height=height,
        revision=f"{ticker}-{label}-{zoom}", title=pane_title(label, pane_stats(df)),
    )
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key)
    st.caption(f"{len(view)} of {len(df)} bars · fetched {tf.period} of {tf.interval}"
               + (" resampled to 4h" if tf.resample else ""))


def _grid_body(ticker: str, key_prefix: str, default_layout: int, compact: bool) -> None:
    options = list(TIMEFRAMES)
    c_layout, c_ovl, c_zoom, c_vol, c_rsi = st.columns([1.1, 3.2, 1.2, 0.8, 0.8], vertical_alignment="bottom")
    layout = c_layout.segmented_control(
        "Panes", [1, 2, 4], default=default_layout, key=f"{key_prefix}_layout",
        format_func=lambda n: {1: "1", 2: "2", 4: "4"}[n],
    ) or default_layout
    overlays = c_ovl.multiselect(
        "Overlays", list(OVERLAYS), default=["EMA 20", "SMA 50", "VWAP"], key=f"{key_prefix}_overlays",
    )
    zoom = c_zoom.selectbox("Zoom", list(ZOOM), index=1, key=f"{key_prefix}_zoom")
    show_volume = c_vol.toggle("Volume", value=True, key=f"{key_prefix}_vol")
    show_rsi = c_rsi.toggle("RSI", value=not compact, key=f"{key_prefix}_rsi")

    defaults = CHART_GRID_DEFAULTS[layout]
    tf_cols = st.columns(layout)
    labels = []
    for i, col in enumerate(tf_cols):
        labels.append(col.selectbox(
            f"Pane {i + 1}", options, index=options.index(defaults[i]),
            key=f"{key_prefix}_tf_{layout}_{i}", label_visibility="collapsed",
        ))

    if layout > 1:
        render_alignment_strip(ticker, labels)

    height = {1: 620, 2: 520, 4: 400}[layout]
    if compact:
        height = int(height * 0.8)
    per_row = 1 if layout == 1 else 2
    for start in range(0, layout, per_row):
        cols = st.columns(per_row, gap="small")
        for j, col in enumerate(cols):
            i = start + j
            with col, st.container(border=True):
                _render_pane(ticker, labels[i], overlays, show_volume, show_rsi, zoom, height,
                             key=f"{key_prefix}_chart_{i}")


def render_chart_grid(ticker: str, key_prefix: str = "grid", default_layout: int = 4,
                      compact: bool = False, auto_refresh: bool = False) -> None:
    """
    Render the grid inside a fragment. With auto_refresh, the fragment reruns
    every 60s on its own (only the charts refresh, not the page).
    """
    run_every = "60s" if auto_refresh else None
    st.fragment(_grid_body, run_every=run_every)(ticker, key_prefix, default_layout, compact)
