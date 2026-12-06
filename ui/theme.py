"""
Plotly styling shared by every chart in the app.

Most chart code passes template="plotly_dark" / "plotly_white" explicitly
(ui/trading/*, pages/*). Rather than edit each of those call sites, this
restyles the two built-in templates in place, once, at app start, so every
existing chart picks up the new look without its file changing.

Streamlit-free: plotly only.
"""
import plotly.graph_objects as go
import plotly.io as pio

BULL = "#22c55e"
BEAR = "#ef4444"
ACCENT = "#3b82f6"
WARN = "#f59e0b"
MUTED = "#8b95a7"

# Overlay colors for the chart grid, stable per indicator so the same line
# is the same color in every pane.
OVERLAY_COLORS = {
    "EMA_9": "#f59e0b",
    "EMA_20": "#3b82f6",
    "SMA_50": "#a855f7",
    "SMA_200": "#ec4899",
    "VWAP": "#14b8a6",
    "BB": "rgba(139,149,167,0.55)",
}

_COLORWAY = ["#3b82f6", "#f59e0b", "#a855f7", "#14b8a6", "#ec4899", "#84cc16", "#f97316", "#06b6d4"]
_FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', Inter, 'Segoe UI', Roboto, sans-serif"

_applied = False


def _restyle(name: str, grid: str, text: str, hover_bg: str) -> None:
    tpl = pio.templates[name]
    tpl.layout.update(
        font=dict(family=_FONT, size=12, color=text),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=_COLORWAY,
        hoverlabel=dict(bgcolor=hover_bg, bordercolor=grid, font=dict(family=_FONT, size=12)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        margin=dict(l=8, r=8, t=28, b=8),
    )
    axis = dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, tickfont=dict(size=11))
    tpl.layout.xaxis.update(**axis)
    tpl.layout.yaxis.update(**axis)
    # Candles default to these when a call site does not set its own colors.
    tpl.data.candlestick = [go.Candlestick(
        increasing=dict(line=dict(color=BULL), fillcolor=BULL),
        decreasing=dict(line=dict(color=BEAR), fillcolor=BEAR),
    )]


def apply_plotly_theme() -> None:
    """Restyle plotly_dark and plotly_white in place. Safe to call every rerun."""
    global _applied
    if _applied:
        return
    _restyle("plotly_dark", grid="rgba(148,163,184,0.10)", text="#c3cad6", hover_bg="#111827")
    _restyle("plotly_white", grid="rgba(15,23,42,0.08)", text="#1f2937", hover_bg="#ffffff")
    _applied = True


def plotly_template(theme_type: str) -> str:
    """Template name for a Streamlit theme type ("dark" / "light")."""
    return "plotly_dark" if theme_type == "dark" else "plotly_white"
