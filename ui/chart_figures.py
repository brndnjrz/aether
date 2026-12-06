"""
Figure building for the multi-timeframe chart grid.

Streamlit-free: pandas + plotly only, so it is testable offline. Fetching and
layout live in ui/charts.py.

Charts show the still-forming bar, as any charting platform does. That is
deliberate and different from the model paths, which drop unfinished bars
(data.price_data.drop_incomplete_bars) before training or predicting. Nothing
in this module feeds a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis.indicators import calculate_indicators
from config.tz import MARKET_TZ
from ui.theme import BEAR, BULL, MUTED, OVERLAY_COLORS


@dataclass(frozen=True)
class Timeframe:
    label: str
    interval: str          # yfinance interval actually fetched
    period: str            # yfinance period actually fetched
    intraday: bool
    bars: int              # bars shown at "Normal" zoom
    resample: Optional[str] = None
    ttl: int = 60          # cache seconds; matches bar size, not a flat 60s


# Periods respect yfinance caps: 1m <= 7d, 5m/15m/30m <= 60d, 1h <= 730d.
# Fetches are longer than the visible window so SMA/EMA are warmed up.
TIMEFRAMES: dict[str, Timeframe] = {
    "1m":  Timeframe("1m", "1m", "5d", True, 195, ttl=30),
    "5m":  Timeframe("5m", "5m", "1mo", True, 156, ttl=60),
    "15m": Timeframe("15m", "15m", "1mo", True, 130, ttl=60),
    "30m": Timeframe("30m", "30m", "60d", True, 130, ttl=120),
    "1h":  Timeframe("1h", "1h", "6mo", True, 140, ttl=300),
    "4h":  Timeframe("4h", "1h", "1y", True, 120, resample="4h", ttl=600),
    "1D":  Timeframe("1D", "1d", "2y", False, 180, ttl=300),
    "1W":  Timeframe("1W", "1wk", "10y", False, 156, ttl=3600),
}

OVERLAYS = ("EMA 9", "EMA 20", "SMA 50", "SMA 200", "VWAP", "Bollinger")
_OVERLAY_COLUMN = {
    "EMA 9": "EMA_9", "EMA 20": "EMA_20", "SMA 50": "SMA_50",
    "SMA 200": "SMA_200", "VWAP": "VWAP",
}

ZOOM = {"Tight": 0.5, "Normal": 1.0, "Wide": 2.0}


def to_display_frame(df: Optional[pd.DataFrame], tf: Timeframe) -> Optional[pd.DataFrame]:
    """
    Normalize a provider frame for plotting: ET wall-clock index (naive, so
    plotly does not shift it), optional 4h resample anchored at the 09:30 open,
    and indicators computed on the full fetch before any trimming.

    Naive intraday timestamps are treated as market-local ET, matching what
    the provider returns (see orbc_strategy.to_market_tz).
    """
    if df is None or df.empty:
        return None
    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize(MARKET_TZ) if idx.tz is None else idx.tz_convert(MARKET_TZ)
    out.index = idx.tz_localize(None)

    if tf.resample:
        # Anchor buckets to the open (09:30-13:30, 13:30-16:00) so every bar
        # label falls inside regular hours and the overnight rangebreak holds.
        out = (
            out.resample(tf.resample, offset="9h30min")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna(subset=["Open", "Close"])
        )
        out = out[out["Volume"] > 0]
        if out.empty:
            return None

    return calculate_indicators(out)


def visible_slice(df: pd.DataFrame, tf: Timeframe, zoom: str = "Normal") -> pd.DataFrame:
    n = max(20, int(tf.bars * ZOOM.get(zoom, 1.0)))
    return df.iloc[-n:]


def trend_state(df: Optional[pd.DataFrame], lookback: int = 5) -> str:
    """
    Display-only read of the pane's trend: "up" when price is above a rising
    EMA 20, "down" when below a falling one, "flat" otherwise. Not a signal.
    """
    if df is None or "EMA_20" not in df.columns or len(df) <= lookback:
        return "flat"
    ema = df["EMA_20"]
    close, now, then = df["Close"].iloc[-1], ema.iloc[-1], ema.iloc[-1 - lookback]
    if pd.isna(now) or pd.isna(then):
        return "flat"
    if close > now and now > then:
        return "up"
    if close < now and now < then:
        return "down"
    return "flat"


def pane_title(label: str, stats: dict) -> str:
    """Plotly title for a pane: timeframe, trend arrow, last, change, RSI."""
    arrow = {"up": f"<span style='color:{BULL}'>▲</span>",
             "down": f"<span style='color:{BEAR}'>▼</span>"}.get(stats["trend"], f"<span style='color:{MUTED}'>■</span>")
    parts = [f"<b>{label}</b>", arrow]
    if stats["last"] is not None:
        parts.append(f"<b>{stats['last']:,.2f}</b>")
    chg = stats["chg_pct"]
    if chg is not None:
        color = BULL if chg > 0 else (BEAR if chg < 0 else MUTED)
        parts.append(f"<span style='color:{color}'>{chg:+.2f}%</span>")
    if stats["rsi"] is not None:
        parts.append(f"<span style='color:{MUTED}'>RSI {stats['rsi']:.0f}</span>")
    return "  ".join(parts)


def pane_stats(df: Optional[pd.DataFrame]) -> dict:
    """Last price, change vs the previous bar, RSI, and trend for a pane header."""
    if df is None or len(df) < 2:
        return {"last": None, "chg_pct": None, "rsi": None, "trend": "flat"}
    last, prev = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    rsi = df["RSI"].iloc[-1] if "RSI" in df.columns else None
    return {
        "last": last,
        "chg_pct": (last - prev) / prev * 100 if prev else None,
        "rsi": None if rsi is None or pd.isna(rsi) else float(rsi),
        "trend": trend_state(df),
    }


def _rangebreaks(index: pd.DatetimeIndex, intraday: bool, weekly: bool) -> list:
    if weekly or len(index) < 2:
        return []
    breaks = [dict(bounds=["sat", "mon"])]
    if intraday:
        breaks.append(dict(bounds=[16, 9.5], pattern="hour"))
    # Market holidays: weekdays with no bars inside the shown window.
    days = pd.DatetimeIndex(index.normalize().unique())
    missing = pd.bdate_range(days.min(), days.max()).difference(days)
    if len(missing):
        if intraday:
            # Only the 09:30-16:00 session. A full-day break would overlap the
            # overnight hour-pattern break, and plotly folds the axis back on
            # itself where two rangebreaks overlap (candles drawn backwards).
            breaks.append(dict(
                values=[(d + pd.Timedelta(hours=9, minutes=30)).strftime("%Y-%m-%d %H:%M") for d in missing],
                dvalue=int(pd.Timedelta(hours=6, minutes=30).total_seconds() * 1000),
            ))
        else:
            breaks.append(dict(values=[d.strftime("%Y-%m-%d") for d in missing], dvalue=86_400_000))
    return breaks


def build_chart(
    df: pd.DataFrame,
    tf: Timeframe,
    overlays: Iterable[str] = ("EMA 20", "SMA 50"),
    show_volume: bool = True,
    show_rsi: bool = False,
    template: str = "plotly_dark",
    height: int = 420,
    revision: str = "",
    title: str = "",
) -> go.Figure:
    """Candlestick pane with optional overlays, volume, and RSI sub-panes."""
    overlays = set(overlays)
    rows = 1 + int(show_volume) + int(show_rsi)
    heights = [0.72, 0.14, 0.14][:rows] if rows == 3 else ([0.78, 0.22] if rows == 2 else [1.0])
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.015, row_heights=heights)

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price", showlegend=False,
        increasing=dict(line=dict(color=BULL, width=1), fillcolor=BULL),
        decreasing=dict(line=dict(color=BEAR, width=1), fillcolor=BEAR),
    ), row=1, col=1)

    for name, col in _OVERLAY_COLUMN.items():
        if name not in overlays or col not in df.columns:
            continue
        if col == "VWAP" and not tf.intraday:
            continue  # cumulative VWAP over months of daily bars is not meaningful
        if df[col].notna().sum() == 0:
            continue
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col], name=name, mode="lines",
            line=dict(color=OVERLAY_COLORS[col], width=1.3),
            hovertemplate=f"{name} %{{y:,.2f}}<extra></extra>",
        ), row=1, col=1)

    if "Bollinger" in overlays and "BB_upper" in df.columns:
        band = OVERLAY_COLORS["BB"]
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB", mode="lines",
                                 line=dict(color=band, width=1, dash="dot"), hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB lower", mode="lines",
                                 line=dict(color=band, width=1, dash="dot"), fill="tonexty",
                                 fillcolor="rgba(139,149,167,0.06)", hoverinfo="skip", showlegend=False),
                      row=1, col=1)

    last = float(df["Close"].iloc[-1])
    up = last >= float(df["Open"].iloc[-1])
    fig.add_hline(
        y=last, line_dash="dot", line_width=1, line_color=BULL if up else BEAR, row=1, col=1,
        annotation_text=f" {last:,.2f} ", annotation_position="right",
        annotation_font=dict(color="#0b0f17", size=11),
        annotation_bgcolor=BULL if up else BEAR,
    )

    row = 2
    if show_volume:
        colors = [BULL if c >= o else BEAR for c, o in zip(df["Close"], df["Open"])]
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=colors,
                             marker_line_width=0, opacity=0.55, showlegend=False,
                             hovertemplate="Vol %{y:,.0f}<extra></extra>"), row=row, col=1)
        fig.update_yaxes(showticklabels=False, row=row, col=1)
        row += 1
    if show_rsi and "RSI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", mode="lines",
                                 line=dict(color="#a855f7", width=1.2), showlegend=False,
                                 hovertemplate="RSI %{y:.1f}<extra></extra>"), row=row, col=1)
        for lvl in (70, 30):
            fig.add_hline(y=lvl, line_dash="dot", line_width=1, line_color=MUTED, row=row, col=1)
        fig.update_yaxes(range=[0, 100], tickvals=[30, 70], row=row, col=1)

    weekly = tf.interval == "1wk"
    fig.update_xaxes(
        rangebreaks=_rangebreaks(pd.DatetimeIndex(df.index), tf.intraday, weekly),
        showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1,
        spikedash="dot", spikecolor=MUTED, rangeslider_visible=False,
    )
    fig.update_yaxes(side="right", showspikes=True, spikemode="across", spikethickness=1,
                     spikedash="dot", spikecolor=MUTED)
    fig.update_layout(
        template=template, height=height, hovermode="x unified", dragmode="pan",
        # The pane header is the plotly title, so plotly reserves room for it
        # and nothing can overlap it.
        title=dict(text=title, x=0.005, xanchor="left", y=0.995, yanchor="top",
                   font=dict(size=13)) if title else None,
        margin=dict(l=4, r=56, t=34 if title else 4, b=4), bargap=0.15,
        # Legend inside the plot's top-left corner, so it never covers the pane
        # header that sits above the chart.
        legend=dict(orientation="h", x=0.005, y=0.995, xanchor="left", yanchor="top",
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        showlegend=bool(overlays & set(_OVERLAY_COLUMN) | ({"Bollinger"} & overlays)),
        # Keeps a pane's zoom/pan across reruns until the ticker or timeframe changes.
        uirevision=revision or tf.label,
    )
    return fig


# Passed to st.plotly_chart(config=...): wheel zoom, no logo, trimmed modebar.
PLOTLY_CONFIG = {
    "scrollZoom": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
}
