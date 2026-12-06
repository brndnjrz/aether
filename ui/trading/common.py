"""
Shared constants and small helpers for the Trading Desk sections.

Split out of pages/trading.py unchanged. Streamlit UI code; analysis logic stays in analysis/.
"""
import logging
from pathlib import Path
from config.tz import now_et

logger = logging.getLogger(__name__)

# ML prediction — optional import so page still works if scikit-learn/xgboost/narwhals not installed
try:
    from analysis.ml_prediction import predict, train_model, get_prediction_history, evaluate_model
    from analysis.retrain_triggers import check_all_retrain_triggers
    _ML_AVAILABLE = True
except Exception:
    _ML_AVAILABLE = False
    logger.debug("[trading] ML prediction module unavailable — Predictions tab disabled")


# News sentiment — optional import so page still works if feedparser/vaderSentiment not installed
try:
    from data.news_data import fetch_ticker_news
    from analysis.sentiment import analyze_ticker_sentiment
    _NEWS_AVAILABLE = True
except Exception:
    _NEWS_AVAILABLE = False
    logger.debug("[trading] News sentiment module unavailable — News tab disabled")


# ui/trading/common.py -> repo root is three levels up.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
STORAGE_DIR = _PROJECT_ROOT / "storage"

FEATURE_DISPLAY_NAMES = {
    "rsi_norm":        "RSI-14 (Normalized)",
    "rsi_5_norm":      "RSI-5 (Short Momentum)",
    "macd_hist_sign":  "MACD Histogram Sign",
    "adx_norm":        "ADX Trend Strength",
    "atr_pct":         "ATR % of Price",
    "bb_pct":          "Bollinger Band Position",
    "vol_ratio":       "Volume vs 20d Average",
    "price_vs_sma20":  "Price vs SMA-20",
    "price_vs_sma50":  "Price vs SMA-50",
    "ret_1d":          "1-Day Return",
    "ret_5d":          "5-Day Return (Lagged)",
    "ret_10d":         "10-Day Return",
    "hv_ratio":        "Volatility Compression (HV10/HV21)",
    "obv_slope":       "OBV Slope (5-Bar)",
    "stoch_k_norm":    "Stochastic %K",
    "day_of_week":     "Day of Week",
    "above_200ma":     "Above 200-Day MA",
    "hl_range_pct":    "Daily Bar Range %",
}

SIGNAL_CONFIG = {
    "BULLISH": {"color": "#26a69a", "bg_color": "rgba(38, 166, 154, 0.12)", "border": "#26a69a", "icon": "▲", "gauge_color": "#26a69a"},
    "BEARISH": {"color": "#ef5350", "bg_color": "rgba(239, 83, 80, 0.12)", "border": "#ef5350", "icon": "▼", "gauge_color": "#ef5350"},
    "NEUTRAL": {"color": "#9e9e9e", "bg_color": "rgba(158, 158, 158, 0.10)", "border": "#9e9e9e", "icon": "◆", "gauge_color": "#9e9e9e"},
}

CONFIDENCE_COLORS = {"HIGH": "#26a69a", "MODERATE": "#ff9800", "LOW": "#9e9e9e"}


# ══════════════════════════════════════════════════════════════════════════
# ── Day Trading ──────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════

def _market_status() -> str:
    now = now_et()
    if now.weekday() >= 5:
        return "MARKET CLOSED (WEEKEND)"
    total = now.hour * 60 + now.minute
    if total < 570:
        return "PRE-MARKET"
    if total <= 960:
        return "MARKET OPEN"
    return "AFTER-HOURS"


def _signal_html(label: str, value: str, interpretation: str, direction: str) -> str:
    css = {"bull": "signal-bull", "bear": "signal-bear", "neutral": "signal-neutral"}.get(direction, "signal-neutral")
    icon = {"bull": "🟢", "bear": "🔴", "neutral": "🟡"}.get(direction, "⚪")
    return f"""
<div class="signal-card {css}">
  <strong>{icon} {label}</strong><br>
  <span class="signal-value">{value}</span><br>
  <span class="signal-note">{interpretation}</span>
</div>"""
