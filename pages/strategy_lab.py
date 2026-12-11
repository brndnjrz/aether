"""
Strategy Lab — ORBC live scanner + backtest, plus a read-only Intraday
Predictions reference panel.

1. ORBC (Opening Range Breakout Confirmation) — define the opening range from
   the first N minutes after the 9:30 ET open, then require a second (or
   third) consecutive close outside that range before signalling, which
   filters the false breakouts common right after the open. Logic in
   analysis/orbc_strategy.py.

2. Intraday Predictions — read-only table of the latest saved Intraday
   Prediction per interval (5m/15m/30m/1h), so it can be checked without
   leaving this page. Training/refreshing models stays on Trading Desk.

This page is display only — all detection lives in the analysis modules.
"""
import logging
import os
import sys
from datetime import time as dtime

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ui.shell import page_header

from data.price_data import get_price_history
from analysis.indicators import calculate_indicators
from analysis.orbc_strategy import (
    ORBCConfig,
    backtest_orbc,
    latest_session_state,
)
from analysis.trendlines import detect_recent_trendlines, detect_swing_points
from analysis.intraday_prediction import (
    INTERVAL_SPECS,
    model_exists as intraday_model_exists,
    load_metadata as load_intraday_metadata,
    get_intraday_prediction_history,
)
from config.tz import MARKET_TZ
from portfolio.activity_log import log_activity

logger = logging.getLogger(__name__)

TAPE_PROXY_NOTICE = (
    "Tape reading here is a price/volume proxy — shrinking range and volume "
    "decline (absorption), then a high-volume reversal candle that reclaims "
    "VWAP/short structure (buyers-in-control proxy). This app has no Level 2 "
    "or order-flow data, so it is not literal absorption of passive offers."
)


_DIRECTION_ICONS = {"bullish": "🟢", "bearish": "🔴", "neutral": "⚪"}


def _render_intraday_predictions_reference(ticker: str):
    """
    Read-only reference panel: the latest saved Intraday Prediction per
    interval, for looking over while trading without leaving Strategy Lab.
    Training/refreshing models stays on Trading Desk — this tab only reads
    what's already saved there.
    """
    st.caption(
        "Latest saved Intraday Prediction per interval — train or refresh these "
        "from Trading Desk → Predictions → Intraday. This panel only reads what's "
        "already saved, it doesn't generate anything."
    )

    rows = []
    untrained = []
    for interval in INTERVAL_SPECS:
        if not intraday_model_exists(ticker, interval):
            untrained.append(interval)
            rows.append({
                "Interval": interval, "Status": "— No model trained",
                "Direction": "—", "Confidence": "—", "P(call)": "—",
                "Model Accuracy": "—", "Net edge": "—", "Generated": "—",
            })
            continue

        # resolve=False: this panel is read-only, and resolve=True (the default)
        # fires a fresh intraday fetch per interval on every rerun — four network
        # round trips just to render a table — and rewrites the prediction log
        # while doing it. Resolution belongs to Model Lab and the cron sweep.
        history = get_intraday_prediction_history(ticker, interval, resolve=False)
        if history.empty:
            rows.append({
                "Interval": interval, "Status": "— Trained, no prediction yet",
                "Direction": "—", "Confidence": "—", "P(call)": "—",
                "Model Accuracy": "—", "Net edge": "—", "Generated": "—",
            })
            continue

        latest = history.iloc[0]
        meta = load_intraday_metadata(ticker, interval)
        direction = (latest["direction"] or "neutral").lower()
        icon = _DIRECTION_ICONS.get(direction, "⚪")
        accuracy = meta.get("directional_accuracy")
        generated = latest["date"]
        # The logged probability is P(bullish), so a bearish call at 0.22 is 78%
        # confidence in the direction it actually called, not 22%. Showing the
        # raw value renders a strong bearish signal as "BEARISH | High | 22%",
        # which reads as weak. Same correction prediction_performance.py applies
        # for calibration.
        raw_prob = latest["probability"]
        if pd.notna(raw_prob):
            directional_prob = (1 - raw_prob) if direction == "bearish" else raw_prob
            prob_display = f"{directional_prob * 100:.0f}%"
        else:
            prob_display = "—"

        # Accuracy alone doesn't say whether a signal survives spread. The model's
        # own cost check is already stored at train time; surface its verdict here
        # rather than leaving a 53%-accurate, cost-negative signal looking green.
        #
        # This is assess_tradeability, which models cost in *underlying* percentage
        # points: no delta leverage, no theta. It is the right check for shares and
        # optimistic for contracts. The options-aware sweep needs live chain quotes,
        # which would mean a network fetch per interval on every rerun — so it lives
        # on Trading Desk's Horizon Cockpit, and the column is labelled accordingly.
        tradeability = meta.get("tradeability") or {}
        net_edge = tradeability.get("net_edge_pct")
        if net_edge is None:
            net_display = "—"
        else:
            net_display = f"{'✅' if net_edge > 0 else '❌'} {net_edge:+.3f}%"

        # Baseline is what "always predict the more common direction" scores.
        # An accuracy below it is worse than a constant guess.
        baseline = meta.get("baseline_accuracy")
        if accuracy is None:
            acc_display = "—"
        elif baseline:
            acc_display = f"{accuracy * 100:.1f}% (base {baseline * 100:.0f}%)"
        else:
            acc_display = f"{accuracy * 100:.1f}%"

        rows.append({
            "Interval": interval, "Status": "Saved prediction",
            "Direction": f"{icon} {direction.upper()}",
            "Confidence": (latest["confidence"] or "—").title() if latest["confidence"] else "—",
            "P(call)": prob_display,
            "Model Accuracy": acc_display,
            "Net edge": net_display,
            "Generated": generated.tz_convert(MARKET_TZ).strftime("%m/%d %I:%M %p ET") if pd.notna(generated) else "—",
        })

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "**Net edge** prices the signal as *shares* — a 2 bps round-trip spread, no "
        "delta leverage and no time decay. For contracts it is optimistic, not "
        "conservative: on a 30 DTE ATM option theta alone can run ~6% of premium over "
        "five days. For the options-priced verdict across the expiry ladder, use "
        "Trading Desk → Predictions → Horizon Cockpit. **Model Accuracy** shows the "
        "naive always-one-way baseline beside it; accuracy at or below that baseline "
        "is not an edge regardless of how high it reads."
    )

    if untrained:
        st.info(
            f"No model trained yet for {ticker} at {', '.join(untrained)} — "
            "head to Trading Desk → Predictions → Intraday to train it (or use "
            "Train / Update All to cover every interval at once)."
        )


# ══════════════════════════════════════════════════════════════════════════
# ── ORBC — Opening Range Breakout Confirmation ───────────────────────────
# ══════════════════════════════════════════════════════════════════════════

ORBC_INTERVALS = ["1m", "2m", "5m", "15m"]
ORBC_STOP_LABELS = {
    "Opening range (opposite side)": "opening_range",
    "ATR multiple": "atr",
    "Percent of entry": "percent",
}
ORBC_TARGET_LABELS = {
    "Risk/reward multiple": "risk_reward",
    "ATR multiple": "atr",
    "Opening range projection": "opening_range_extension",
}


@st.cache_data(ttl=1800)
def _orbc_history(ticker: str, interval: str):
    # 60 days of bars barely change minute to minute; refetch every 30 minutes.
    return get_price_history(ticker, period="60d", interval=interval, ttl=1800)


@st.cache_data(ttl=60)
def _orbc_recent(ticker: str, interval: str):
    # The last few sessions, refreshed every minute for the live scanner.
    return get_price_history(ticker, period="5d", interval=interval, ttl=60)


@st.cache_data(ttl=60)
def _load_orbc_intraday(ticker: str, interval: str):
    """
    60 days of intraday bars — enough for the backtest, and the same frame
    feeds the live scanner so ATR/VWAP/vol_sma_20 are fully warmed up rather
    than NaN for the first 20 bars of the session (which would silently skip
    every filter on today's signal).

    Built from a 30-minute-cached 60-day history plus a 60-second-cached 5-day
    tail (newer rows win), instead of re-downloading all 60 days every minute.
    """
    frames = [f for f in (_orbc_history(ticker, interval), _orbc_recent(ticker, interval))
              if f is not None and not f.empty]
    if not frames:
        logger.debug(f"[strategy_lab] ORBC {interval} load for {ticker} came back empty")
        return None
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    logger.debug(f"[strategy_lab] ORBC {interval} load for {ticker}: {len(df)} rows")
    return calculate_indicators(df)


def _orbc_config_controls(key_prefix: str) -> tuple:
    """Renders the ORBC parameter panel and returns (ORBCConfig, interval)."""
    with st.expander("Strategy parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        interval = c1.selectbox(
            "Bar interval", ORBC_INTERVALS, index=ORBC_INTERVALS.index("5m"),
            key=f"{key_prefix}_interval",
            help="Bar size used for both the opening range and the confirmation closes.",
        )
        opening_range_minutes = c2.number_input(
            "Opening range (minutes)", min_value=1, max_value=120, value=15, step=5,
            key=f"{key_prefix}_or_minutes",
            help="Window after 9:30 ET that defines the reference high/low.",
        )
        confirmation_closes = c3.number_input(
            "Confirm on close #", min_value=1, max_value=5, value=2, step=1,
            key=f"{key_prefix}_confirm",
            help="Number of consecutive closes outside the range required to signal.",
        )

        c4, c5, c6 = st.columns(3)
        max_confirmation_closes = c4.number_input(
            "Give up after close #", min_value=1, max_value=8, value=3, step=1,
            key=f"{key_prefix}_max_confirm",
            help=(
                "If a filter blocks the signal on the confirming close, later closes "
                "can still fire up to this count. The spec's 'second OR third candle'."
            ),
        )
        cutoff_hour = c5.number_input(
            "Entry cutoff hour (ET)", min_value=10, max_value=16, value=11, step=1,
            key=f"{key_prefix}_cutoff_h",
        )
        cutoff_minute = c6.number_input(
            "Entry cutoff minute", min_value=0, max_value=59, value=0, step=15,
            key=f"{key_prefix}_cutoff_m",
        )

        st.markdown("**Filters**")
        f1, f2, f3 = st.columns(3)
        require_volume = f1.checkbox("Volume confirmation", value=True, key=f"{key_prefix}_f_vol")
        volume_baseline_label = f1.selectbox(
            "Volume baseline",
            ["Same time of day (prior 10 sessions)", "Last 20 bars (legacy)"],
            index=0, key=f"{key_prefix}_vol_base", disabled=not require_volume,
            help=(
                "Same time of day compares a bar with earlier sessions' bars at the same "
                "clock time. The 20-bar average is inflated in the first hour by the "
                "opening and closing auction bars, so it rejects most morning breakouts."
            ),
        )
        volume_multiple = f1.number_input(
            "× baseline volume", min_value=0.1, max_value=5.0, value=1.0, step=0.1,
            key=f"{key_prefix}_vol_mult", disabled=not require_volume,
        )
        require_vwap = f2.checkbox("VWAP alignment", value=True, key=f"{key_prefix}_f_vwap",
                                   help="Longs only above VWAP, shorts only below.")
        require_atr = f3.checkbox("ATR range filter", value=True, key=f"{key_prefix}_f_atr")
        atr_multiple = f3.number_input(
            "Range > × ATR", min_value=0.1, max_value=5.0, value=0.5, step=0.1,
            key=f"{key_prefix}_atr_mult", disabled=not require_atr,
        )

        st.markdown("**Direction & exits**")
        d1, d2 = st.columns(2)
        allow_long = d1.checkbox("Allow longs", value=True, key=f"{key_prefix}_long")
        allow_short = d2.checkbox("Allow shorts", value=True, key=f"{key_prefix}_short")
        if not (allow_long or allow_short):
            st.warning("At least one direction must be enabled — re-enabling longs.")
            allow_long = True

        e1, e2 = st.columns(2)
        stop_label = e1.selectbox("Stop loss method", list(ORBC_STOP_LABELS), key=f"{key_prefix}_stop_m")
        stop_method = ORBC_STOP_LABELS[stop_label]
        stop_atr_multiple = e1.number_input(
            "Stop ATR ×", min_value=0.1, max_value=5.0, value=1.0, step=0.1,
            key=f"{key_prefix}_stop_atr", disabled=stop_method != "atr",
        )
        stop_percent = e1.number_input(
            "Stop %", min_value=0.05, max_value=10.0, value=0.5, step=0.05,
            key=f"{key_prefix}_stop_pct", disabled=stop_method != "percent",
        )

        target_label = e2.selectbox("Profit target method", list(ORBC_TARGET_LABELS), key=f"{key_prefix}_tgt_m")
        target_method = ORBC_TARGET_LABELS[target_label]
        target_rr = e2.number_input(
            "Target R:R", min_value=0.5, max_value=10.0, value=2.0, step=0.5,
            key=f"{key_prefix}_tgt_rr", disabled=target_method != "risk_reward",
        )
        target_atr_multiple = e2.number_input(
            "Target ATR ×", min_value=0.1, max_value=10.0, value=2.0, step=0.1,
            key=f"{key_prefix}_tgt_atr", disabled=target_method != "atr",
        )

        one_signal_per_session = st.checkbox(
            "One signal per session", value=True, key=f"{key_prefix}_one_sig",
            help=(
                "On: the first confirmed signal ends the day's scan, including a "
                "reversal. Off: allows re-entry after a fresh breakout episode."
            ),
        )

    config = ORBCConfig(
        opening_range_minutes=int(opening_range_minutes),
        confirmation_closes=int(confirmation_closes),
        max_confirmation_closes=max(int(max_confirmation_closes), int(confirmation_closes)),
        entry_cutoff=dtime(int(cutoff_hour), int(cutoff_minute)),
        require_volume=require_volume,
        volume_multiple=float(volume_multiple),
        volume_baseline="rolling_20" if volume_baseline_label.startswith("Last 20") else "time_of_day",
        require_vwap=require_vwap,
        require_atr=require_atr,
        atr_multiple=float(atr_multiple),
        allow_long=allow_long,
        allow_short=allow_short,
        stop_method=stop_method,
        stop_atr_multiple=float(stop_atr_multiple),
        stop_percent=float(stop_percent),
        target_method=target_method,
        target_rr=float(target_rr),
        target_atr_multiple=float(target_atr_multiple),
        one_signal_per_session=one_signal_per_session,
    )
    return config, interval


def _orbc_signal_chart(session_df: pd.DataFrame, orange: dict, signals: list, rejections: list, config: ORBCConfig):
    theme = "plotly_dark" if st.context.theme.type == "dark" else "plotly_white"
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.75, 0.25], subplot_titles=("Session", "Volume"),
    )

    fig.add_trace(
        go.Candlestick(
            x=session_df.index, open=session_df["Open"], high=session_df["High"],
            low=session_df["Low"], close=session_df["Close"], name="Price", showlegend=False,
        ),
        row=1, col=1,
    )

    if "VWAP" in session_df.columns:
        fig.add_trace(
            go.Scatter(x=session_df.index, y=session_df["VWAP"], name="VWAP",
                       line=dict(color="#ff9800", width=1.5)),
            row=1, col=1,
        )

    # Trendlines/swings — same detection + styling as the Day Trading 5m chart,
    # fit on the session bars so they scale to whatever interval is selected.
    trendlines = detect_recent_trendlines(session_df)
    swings = detect_swing_points(session_df)

    if trendlines:
        fig.add_trace(go.Scatter(
            x=trendlines["index"], y=trendlines["support_line"], name="Support Line",
            line=dict(color="#00e676", width=2, dash="dash"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=trendlines["index"], y=trendlines["resist_line"], name="Resistance Line",
            line=dict(color="#ff1744", width=2, dash="dash"),
        ), row=1, col=1)

    if swings:
        swing_highs = [s for s in swings if s["type"] == "high"]
        swing_lows = [s for s in swings if s["type"] == "low"]
        if swing_highs:
            fig.add_trace(go.Scatter(
                x=[s["timestamp"] for s in swing_highs], y=[s["price"] for s in swing_highs], name="Swing High",
                mode="markers", marker=dict(symbol="triangle-down", size=9, color="#ef5350"),
            ), row=1, col=1)
        if swing_lows:
            fig.add_trace(go.Scatter(
                x=[s["timestamp"] for s in swing_lows], y=[s["price"] for s in swing_lows], name="Swing Low",
                mode="markers", marker=dict(symbol="triangle-up", size=9, color="#26a69a"),
            ), row=1, col=1)

    # Opening range band + edges
    fig.add_hrect(
        y0=orange["opening_low"], y1=orange["opening_high"], row=1, col=1,
        fillcolor="#5c6bc0", opacity=0.12, line_width=0,
    )
    for price, label in [(orange["opening_high"], "Opening High"), (orange["opening_low"], "Opening Low")]:
        fig.add_hline(
            y=price, row=1, col=1, line_dash="dash", line_color="#5c6bc0",
            annotation_text=f"{label} {price:.2f}", annotation_position="left",
        )
    fig.add_vline(x=orange["range_end"], row=1, col=1, line_dash="dot", line_color="#9e9e9e")

    # Breakout closes (informational) — every close outside the range.
    oh, ol = orange["opening_high"], orange["opening_low"]
    scan = session_df[session_df.index > orange["range_end"]]
    outside = scan[(scan["Close"] > oh) | (scan["Close"] < ol)]
    if not outside.empty:
        fig.add_trace(
            go.Scatter(
                x=outside.index, y=outside["Close"], mode="markers", name="Close outside range",
                marker=dict(symbol="circle-open", size=8, color="#9e9e9e", line=dict(width=1.5)),
            ),
            row=1, col=1,
        )

    for rej in rejections:
        fig.add_trace(
            go.Scatter(
                x=[rej["timestamp"]], y=[float(session_df.loc[rej["timestamp"], "Close"])],
                mode="markers", name=f"Filtered (#{rej['confirmation_count']})",
                marker=dict(symbol="x", size=11, color="#ff9800"),
                hovertext="<br>".join(rej["reasons"]), hoverinfo="text",
            ),
            row=1, col=1,
        )

    for sig in signals:
        is_long = sig["direction"] == "long"
        fig.add_trace(
            go.Scatter(
                x=[sig["timestamp"]], y=[sig["entry_price"]], mode="markers",
                name=f"{sig['action']} signal",
                marker=dict(symbol="triangle-up" if is_long else "triangle-down",
                            size=16, color="#26a69a" if is_long else "#ef5350"),
            ),
            row=1, col=1,
        )
        for price, label, color in [
            (sig["entry_price"], "Entry", "#2196f3"),
            (sig["target_price"], "Target", "#26a69a"),
            (sig["stop_price"], "Stop", "#ef5350"),
        ]:
            fig.add_hline(
                y=price, row=1, col=1, line_dash="dot", line_color=color,
                annotation_text=f"{label} {price:.2f}", annotation_position="right",
            )

    vol_colors = ["#26a69a" if c >= o else "#ef5350"
                  for c, o in zip(session_df["Close"], session_df["Open"])]
    fig.add_trace(
        go.Bar(x=session_df.index, y=session_df["Volume"], marker_color=vol_colors,
               name="Volume", showlegend=False),
        row=2, col=1,
    )
    vol_col, vol_name = (
        ("vol_tod_avg", "Vol same-time avg") if config.volume_baseline == "time_of_day"
        else ("vol_sma_20", "Vol 20-bar avg")
    )
    if vol_col in session_df.columns:
        fig.add_trace(
            go.Scatter(x=session_df.index, y=session_df[vol_col], name=vol_name,
                       line=dict(color="#ff9800", width=1.5)),
            row=2, col=1,
        )

    fig.update_layout(
        template=theme, height=640, margin=dict(l=0, r=0, t=40, b=0),
        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.06),
    )
    fig.update_xaxes(rangeslider_visible=False)
    st.plotly_chart(fig, width="stretch")


def _render_orbc_scanner(ticker: str, config: ORBCConfig, interval: str):
    df = _load_orbc_intraday(ticker, interval)
    if df is None:
        st.warning(f"No {interval} intraday data available for {ticker}.")
        return

    # Finished bars only: a still-forming bar's "close" can confirm a breakout
    # and then finish back inside the range. Same rule as every model path.
    from data.price_data import drop_incomplete_bars
    df = drop_incomplete_bars(df, interval)
    if df is None or df.empty:
        st.info("No finished bars yet for this session.")
        return

    state = latest_session_state(df, config)
    session_df = state.get("session_df")
    orange = state.get("opening_range")

    if orange is None or session_df is None:
        st.info(state.get("skip_reason") or "No opening range could be established for the latest session.")
        return

    st.caption(
        f"Session {state['session_date']:%A, %B %d, %Y} · {interval} bars · "
        f"opening range from {orange['bar_count']} bar(s) "
        f"({orange['range_start']:%H:%M}–{orange['range_end']:%H:%M} ET)"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Opening High", f"{orange['opening_high']:.2f}")
    m2.metric("Opening Low", f"{orange['opening_low']:.2f}")
    m3.metric("Range Size", f"{orange['range_size']:.2f}")
    last_close = float(session_df["Close"].iloc[-1])
    if last_close > orange["opening_high"]:
        posn = "Above range"
    elif last_close < orange["opening_low"]:
        posn = "Below range"
    else:
        posn = "Inside range"
    m4.metric("Last Close", f"{last_close:.2f}", posn)

    signals = state["signals"]
    rejections = state["rejections"]

    _orbc_signal_chart(session_df, orange, signals, rejections, config)

    st.markdown("---")

    if signals:
        for sig in signals:
            is_long = sig["direction"] == "long"
            box = st.success if is_long else st.error
            box(
                f"**{sig['action']} signal** at {sig['timestamp']:%H:%M ET} — "
                f"confirmed on close #{sig['confirmation_count']} outside the range · "
                f"Entry {sig['entry_price']:.2f} · Stop {sig['stop_price']:.2f} · "
                f"Target {sig['target_price']:.2f} · R:R {sig['rr_ratio']:.2f} · "
                f"Confidence {sig['confidence_score']:.0f}/100"
            )
            with st.expander("Confidence breakdown & filter readings", expanded=False):
                comp_df = pd.DataFrame([
                    {"Component": k.replace("_", " ").title(), "Score (0-1)": v}
                    for k, v in sig["score_components"].items()
                ])
                st.dataframe(comp_df, hide_index=True, width="stretch")
                st.json(sig["filters"])

            if st.button(f"Log this {ticker} ORBC signal", key=f"log_orbc_{sig['timestamp']:%H%M}"):
                logger.info(f"[strategy_lab] Logging ORBC signal for {ticker} at {sig['timestamp']}")
                log_activity("orbc_signal", ticker, sig)
                st.toast("ORBC signal logged.")
    else:
        st.info(
            "No confirmed ORBC signal for this session yet — "
            "waiting on a second consecutive close outside the opening range."
        )

    if rejections:
        with st.expander(f"{len(rejections)} breakout(s) reached the confirmation count but were filtered out", expanded=False):
            for rej in rejections:
                st.markdown(
                    f"**{rej['timestamp']:%H:%M ET}** · {rej['direction']} · "
                    f"close #{rej['confirmation_count']}"
                )
                for reason in rej["reasons"]:
                    st.caption(f"— {reason}")


def _render_orbc_backtest(ticker: str, config: ORBCConfig, interval: str):
    st.caption(
        "Intraday history is capped by the data provider at roughly the trailing 60 "
        "days, and ORBC fires at most once or twice per session — so expect a few "
        "dozen trades. Entries are the confirming bar's close, exits are evaluated "
        "close-to-close, and every position is flattened at the session close."
    )

    if not st.button(f"Run ORBC backtest on {ticker}", key="run_orbc_backtest_btn"):
        return

    logger.info(f"[strategy_lab] 'Run ORBC backtest' button pressed for {ticker}")
    with st.spinner(f"Scanning {ticker} sessions for ORBC signals..."):
        df = _load_orbc_intraday(ticker, interval)
        if df is None:
            st.warning(f"No {interval} intraday data available for {ticker}.")
            return
        result = backtest_orbc(ticker, config, interval=interval, df=df)

    if result.get("error"):
        logger.warning(f"[strategy_lab] ORBC backtest for {ticker} error: {result['error']}")
        st.warning(result["error"])
        return

    logger.info(
        f"[strategy_lab] ORBC backtest {ticker}: trades={result['num_trades']} "
        f"win_rate={result['win_rate']}% total_return={result['total_return_pct']}%"
    )

    st.caption(
        f"Window: {result['window_start']:%Y-%m-%d %H:%M} → {result['window_end']:%Y-%m-%d %H:%M} · "
        f"{result['num_sessions']} sessions ({result['sessions_with_range']} with a usable opening range)"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trades", result["num_trades"])
    c2.metric("Win Rate", f"{result['win_rate']:.1f}%",
              delta=f"{result['net_win_rate']:.1f}% net of costs")
    if result.get("avg_rr_is_configured"):
        c3.metric("Target R:R", f"{result['avg_rr']:.2f}",
                  help="Your configured target, not a measured outcome — under the "
                       "risk_reward target method every target is placed at exactly "
                       "this multiple of risk, so it is identical for every trade.")
    else:
        c3.metric("Avg R:R", f"{result['avg_rr']:.2f}", help="Measured across trades.")
    c4.metric("Total Return", f"{result['total_return_pct']:+.2f}%",
              delta=f"{result['net_total_return_pct']:+.2f}% net",
              help=f"Net figure charges {result['round_trip_cost_pct']:.2f}% round-trip "
                   "cost per closed trade. Gross returns overstate any strategy whose "
                   "average winner is a fraction of a percent.")

    if result["num_trades"] == 0:
        st.info("No qualifying ORBC signals fired in the available history. Try loosening the filters.")
        return

    if result["num_trades"] < 30:
        st.warning(
            f"Only {result['num_trades']} trades across {result['num_sessions']} sessions — "
            "too small a sample to read the win rate as predictive. Treat it as indicative only."
        )

    st.line_chart(result["equity_curve"])

    if result["by_direction"]:
        st.markdown("**By direction**")
        st.dataframe(
            pd.DataFrame([
                {"Direction": d.title(), "Trades": v["trades"],
                 "Win Rate %": v["win_rate"], "Avg Return %": v["avg_return_pct"]}
                for d, v in result["by_direction"].items()
            ]),
            hide_index=True, width="stretch",
        )

    st.markdown("**Exit reasons**")
    st.dataframe(
        pd.DataFrame([{"Exit Reason": k, "Count": v} for k, v in result["exit_breakdown"].items()]),
        hide_index=True, width="stretch",
    )

    st.markdown("**Trades**")
    trades_df = pd.DataFrame([
        {
            "Signal Time": t["timestamp"],
            "Dir": t["action"],
            "Conf #": t["confirmation_count"],
            "Score": t["confidence_score"],
            "Entry": t["entry_price"],
            "Stop": t["stop_price"],
            "Target": t["target_price"],
            "Exit": t["exit_price"],
            "Exit Reason": t["exit_reason"],
            "Return %": t["return_pct"],
            "Bars Held": t["holding_period_bars"],
        }
        for t in result["trades"]
    ])
    st.dataframe(trades_df, hide_index=True, width="stretch")


def _render_orbc(ticker: str):
    st.markdown(
        "Define the opening range from the first minutes after the 9:30 ET open, then "
        "require a **second consecutive close** outside that range before signalling — "
        "the confirmation step that filters most of the false breakouts right after the open."
    )
    config, interval = _orbc_config_controls("orbc")

    sub_scan, sub_backtest = st.tabs(["Live Scanner", "Backtest"])
    with sub_scan:
        _render_orbc_scanner(ticker, config, interval)
    with sub_backtest:
        _render_orbc_backtest(ticker, config, interval)


def render():
    page_header("Strategy Lab", "Intraday strategies, each with a live scanner and a mechanical backtest")

    ticker = st.text_input("Ticker", value=st.session_state.get("quick_lookup_ticker", "SPY")).upper().strip()
    if not ticker:
        st.info("Enter a ticker to get started.")
        return

    if st.session_state.get("_strategy_lab_last_ticker") != ticker:
        logger.info(f"[strategy_lab] Ticker changed to {ticker}; loading Strategy Lab data")
        st.session_state["_strategy_lab_last_ticker"] = ticker

    tab_orbc, tab_intraday = st.tabs(["ORBC (Opening Range)", "Intraday Predictions"])
    with tab_orbc:
        _render_orbc(ticker)
    with tab_intraday:
        _render_intraday_predictions_reference(ticker)

    st.markdown("---")
    st.caption("Aether • Data from yfinance • For personal use only. Not financial advice.")


render()
