"""
Trading Desk: Predictions section dispatcher (daily, intraday, cockpit).

Split out of pages/trading.py unchanged. Streamlit UI code; analysis logic stays in analysis/.
"""
import logging
import streamlit as st
from ui.trading.common import _ML_AVAILABLE
from ui.trading.horizon_cockpit import _render_horizon_cockpit
from ui.trading.predictions_daily import _render_daily_predictions
from ui.trading.predictions_intraday import _render_intraday_predictions

logger = logging.getLogger(__name__)

def _render_predictions():
    """
    Dispatcher for the Predictions tab. Defaults to Daily, which renders the
    original code path unchanged — the intraday model lives in its own module
    (analysis/intraday_prediction.py) and its own storage files, so selecting it
    cannot affect daily models or the Research page.

    The Horizon Cockpit sits above the mode toggle because it spans both: it is
    the one view that answers "which horizon should I be trading right now."
    """
    st.subheader("AI Price Predictions")

    if not _ML_AVAILABLE:
        st.info("ML predictions require the `scikit-learn`, `xgboost`, and `narwhals` packages. Run `pip install -r requirements.txt`.")
        return

    _render_horizon_cockpit()

    st.markdown("---")

    horizon_mode = st.radio(
        "Prediction horizon",
        ["Daily (swing)", "Intraday (15-min bars)"],
        index=0,
        horizontal=True,
        key="pred_horizon_mode",
        help=(
            "Daily predicts direction several trading days out. Intraday predicts "
            "direction a few bars (minutes) out using a separate model with its own "
            "features, labels, and stored files."
        ),
    )

    if horizon_mode.startswith("Daily"):
        _render_daily_predictions()
    else:
        _render_intraday_predictions()
