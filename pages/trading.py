"""
Trading Desk — Day Trading signals, Options analysis, and ML Predictions in one page.

This file is only the entry point. Each section lives in ui/trading/, a plain
package rather than a page, so importing a section does not run anything:

    ui/trading/daytrading.py            Day Trading
    ui/trading/options.py               Options
    ui/trading/news.py                  News & Sentiment
    ui/trading/predictions.py           Predictions dispatcher
    ui/trading/predictions_daily.py       daily model views
    ui/trading/predictions_intraday.py    intraday model views
    ui/trading/horizon_cockpit.py         cross-horizon cockpit
    ui/trading/common.py                shared constants and helpers
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Imported for the import-chain guard in tests/test_ml_prediction.py: if the ML
# stack is broken, importing this page must still succeed (common.py wraps it).
from ui.trading.common import _ML_AVAILABLE, _NEWS_AVAILABLE  # noqa: F401
from ui.trading.daytrading import _render_daytrading
from ui.trading.news import _render_news
from ui.trading.options import _render_options
from ui.trading.predictions import _render_predictions
from ui.charts import render_chart_grid
from ui.shell import active_ticker, page_header


def render():
    head, toggle = st.columns([5, 1.4], vertical_alignment="bottom")
    with head:
        page_header("Trading Desk", "Day trading · options · news · predictions")
    # Charts pinned above whichever section is open, so a timeframe check never
    # means leaving the section. Rendered in a fragment: its controls rerun
    # only the charts, not the section below.
    show_charts = toggle.toggle("Pin charts", value=True, key="td_pin_charts",
                                help="Two timeframes of the active ticker above every section.")
    if show_charts:
        render_chart_grid(active_ticker(), key_prefix="td", default_layout=2, compact=True)

    # A section switcher, not st.tabs. st.tabs runs every tab's body on every
    # rerun and only hides the inactive ones, so moving one slider on Day
    # Trading also re-ran the options chains, the news fetch, the cockpit's
    # option ladder and the retrain checks. Only the selected section runs now.
    sections = {
        "📉 Day Trading": _render_daytrading,
        "🎯 Options": _render_options,
        "📰 News": _render_news,
        "🤖 Predictions": _render_predictions,
    }
    labels = list(sections)
    choice = st.segmented_control(
        "Section", labels, default=labels[0], key="trading_section",
        label_visibility="collapsed",
    )
    # Clicking the active segment deselects it; keep showing that section
    # rather than an empty page.
    if choice is None:
        choice = st.session_state.get("trading_section_last", labels[0])
    st.session_state["trading_section_last"] = choice
    sections[choice]()


render()
