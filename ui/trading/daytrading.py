"""
Trading Desk: Day Trading section.

Split out of pages/trading.py unchanged. Streamlit UI code; analysis logic stays in analysis/.
"""
import logging
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from data.price_data import drop_incomplete_bars, get_price_history, latest_session
from analysis.indicators import calculate_indicators
from data.macro_data import get_vix_data
from data.macro_data import get_sp500_regime
from analysis.risk import position_size_from_stop
from analysis.risk import regime_kelly_multiplier
from analysis.regime_markov import analyze_regime_markov
from ai.stock_brief import generate_daytrading_brief
from ai.stock_brief import format_ai_markdown
from ai.client import ai_available
from analysis.patterns import CandleFilters, detect_candlestick_pattern, filters_from_settings
from analysis.trendlines import detect_recent_trendlines
from analysis.trendlines import detect_swing_points
from analysis.flag_pennant_detection import detect_flag_pennant_patterns
from analysis.backtest import macd_bullish_cross_signal
from analysis.backtest import simulate_trades
from config.tz import now_et
from config.settings import DEFAULT_PORTFOLIO_SIZE, DEFAULT_RISK_PER_TRADE, DT_DEFAULT_STOP_PCT
from analysis.daytrading_signals import momentum_signal
from analysis.daytrading_signals import trend_alignment_signal
from analysis.daytrading_signals import volume_signal
from analysis.daytrading_signals import vwap_signal
from analysis.daytrading_signals import add_volume_baseline
from analysis.daytrading_signals import volume_ratio_for_card
from portfolio.activity_log import log_activity
from ui.trading.common import _market_status, _signal_html
from ui.trading.predictions_daily import _render_signal_weights, _today_key

logger = logging.getLogger(__name__)

def _last_sessions(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rows from the last `n` New York calendar dates in `df`."""
    if df is None or df.empty:
        return df
    dates = pd.DatetimeIndex(df.index).normalize()
    keep = sorted(set(dates))[-n:]
    return df[dates.isin(keep)]


@st.cache_data(ttl=60)
def _load_intraday(ticker: str, interval: str):
    # About a month of bars, for two reasons:
    # - Indicators warm up on prior sessions. Fetching only today's session
    #   left RSI-14, MACD and vol_sma_20 NaN until 14-20 bars into the day.
    # - The Volume card compares each bar with the same clock time over the
    #   previous 10 sessions (add_volume_baseline). Against the last 20 bars,
    #   the opening and closing bars always read as huge surges.
    # Then the frame is trimmed for display: today's session on 5m/15m (as
    # before), the last 5 sessions on 30m/1h (what period="5d" used to show).
    # ttl=60 to match this wrapper. get_price_history keeps its own 300s
    # module cache, so without it a 60s refresh kept returning 5-minute-old bars.
    df = get_price_history(ticker, period="1mo", interval=interval, ttl=60)
    if df is None or df.empty:
        logger.debug(f"[trading] Intraday load for {ticker} ({interval}) came back empty")
        return df
    df = add_volume_baseline(calculate_indicators(df))
    df = latest_session(df) if interval in ("5m", "15m") else _last_sessions(df, 5)
    logger.debug(f"[trading] Intraday load for {ticker} ({interval}) succeeded with {len(df)} rows")
    return df


@st.cache_data(ttl=60)
def _load_intraday_context(ticker: str, interval: str):
    """The untrimmed ~1 month frame _load_intraday starts from (same fetch, served from cache).
    The candlestick filters read swings/ATR from it, like the TradingView indicator on a full chart."""
    df = get_price_history(ticker, period="1mo", interval=interval, ttl=60)
    if df is None or df.empty:
        return df
    return add_volume_baseline(calculate_indicators(df))


@st.cache_data(ttl=300)
def _load_daily(ticker: str):
    df = get_price_history(ticker, period="1y", interval="1d")
    if df is None or df.empty:
        logger.debug(f"[trading] Daily load for {ticker} came back empty")
        return df
    df = calculate_indicators(df)
    logger.debug(f"[trading] Daily load for {ticker} succeeded with {len(df)} rows")
    return df


@st.cache_data(ttl=300)
def _load_backtest_df(ticker: str):
    df = get_price_history(ticker, period="2y", interval="1d")
    if df is None or df.empty:
        logger.debug(f"[trading] Backtest data load for {ticker} came back empty")
        return df
    df = calculate_indicators(df)
    logger.debug(f"[trading] Backtest data load for {ticker} succeeded with {len(df)} rows")
    return df


def _render_daytrading():
    st.subheader("Day Trading Dashboard")

    status = _market_status()
    status_class = "aeth-status-open" if status.startswith("MARKET OPEN") else "aeth-status-closed"
    try:
        vix_data = get_vix_data()
        vix_val = vix_data.get("current")
        # No "Normal" default. The failure dict carries no regime, so defaulting
        # produced the status strip "VIX 20.0 (Normal)" out of a failed fetch.
        vix_regime = vix_data.get("regime")
        sp_regime = get_sp500_regime().get("regime", "Unknown")
    except Exception:
        logger.warning("[trading] status strip: macro fetch failed", exc_info=True)
        vix_val, vix_regime, sp_regime = None, None, "Unknown"

    vix_display = (
        f"VIX {vix_val:.1f} ({vix_regime or 'N/A'})" if vix_val is not None
        else "VIX unavailable"
    )

    st.markdown(
        f'<div class="aeth-status-strip">'
        f'<span class="{status_class}">{status}</span> &nbsp;|&nbsp; '
        f'{vix_display} &nbsp;|&nbsp; '
        f'S&P Regime: {sp_regime} &nbsp;|&nbsp; '
        f'⏰ {now_et().strftime("%I:%M %p ET")}'
        f'</div>',
        unsafe_allow_html=True,
    )

    if "dt_lookup_ticker" in st.session_state:
        lookup = st.session_state.pop("dt_lookup_ticker")
        st.session_state["dt_ticker"] = lookup
        st.session_state[f"dt_{lookup}"] = True

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    ticker = c1.text_input("Ticker", value="SPY", placeholder="AAPL, SPY, QQQ…", key="dt_ticker").upper().strip()
    interval = c2.selectbox("Interval", ["5m", "15m", "30m", "1h"], index=1, key="dt_interval")
    analyze = c3.button("Analyze", type="primary", width="stretch", key="dt_analyze")
    st.caption("Data refreshes every 60s for intraday intervals.")

    if not ticker:
        st.info("Enter a ticker above and click Analyze.")
        return

    if not analyze and f"dt_{ticker}" not in st.session_state:
        st.info(f"Click **Analyze** to load {ticker}.")
        return

    if analyze:
        logger.info(f"[trading] 'Analyze' button pressed for {ticker} ({interval})")

    with st.spinner(f"Loading {ticker}…"):
        intraday = _load_intraday(ticker, interval)
        daily = _load_daily(ticker)

    if daily is None or daily.empty:
        logger.warning(f"[trading] Day Trading: no daily data for {ticker} — showing error to user")
        st.error(f"No data for {ticker}. Check ticker symbol.")
        return

    st.session_state[f"dt_{ticker}"] = True

    has_intraday = intraday is not None and not intraday.empty
    last_d = daily.iloc[-1]
    prev_d = daily.iloc[-2] if len(daily) > 1 else last_d
    # Signals read finished bars only, like every model path. The chart below
    # still shows the bar that is forming. Early in a session the only bar may
    # still be forming; then the cards fall back to the daily bar.
    finished = drop_incomplete_bars(intraday, interval) if has_intraday else None
    has_finished = finished is not None and not finished.empty
    sig_row = finished.iloc[-1] if has_finished else last_d
    signal_bar_label = (
        pd.Timestamp(finished.index[-1]).strftime("%I:%M %p ET") if has_finished else "the daily bar"
    )
    current_price = float(sig_row["Close"])

    st.markdown("### Signals")
    st.caption(
        f"VWAP / Momentum / Volume read from the last finished {interval} bar ({signal_bar_label}; "
        "session-anchored VWAP). The chart also shows the bar still forming."
        if has_finished else
        f"VWAP / Momentum / Volume read from the daily bar — the first {interval} bar of the session hasn't finished yet."
        if has_intraday else
        "VWAP / Momentum / Volume read from the daily bar — no intraday data available for this ticker/interval."
    )
    sig1, sig2, sig3, sig4, sig5 = st.columns(5)

    # Scoring lives in analysis/daytrading_signals.py; cutoffs in config/settings.py.
    cards = [
        (sig1, "VWAP Signal", vwap_signal(current_price, sig_row.get("VWAP"))),
        (sig2, "Momentum", momentum_signal(
            current_price, sig_row.get("RSI"), sig_row.get("MACD"),
            sig_row.get("MACD_signal"), sig_row.get("EMA_20"),
        )),
        (sig3, "Volume", volume_signal(
            volume_ratio_for_card(sig_row)["ratio"], sig_row.get("Open"), sig_row.get("Close"),
            volume_ratio_for_card(sig_row)["baseline"],
        )),
        (sig4, "Trend Alignment", trend_alignment_signal(
            current_price, last_d.get("SMA_20"), last_d.get("SMA_50"),
            last_d.get("SMA_200"), last_d.get("EMA_50"),
        )),
    ]
    for col, label, card in cards:
        col.markdown(
            _signal_html(label, card["value"], card["note"], card["direction"]),
            unsafe_allow_html=True,
        )
    vwap_card, mom_card, vol_card, ta_card = (c[2] for c in cards)
    vwap_dir, vwap_note, vwap_dev = vwap_card["direction"], vwap_card["note"], vwap_card["dev_pct"]
    mom_dir, mom_note = mom_card["direction"], mom_card["note"]
    vol_note = vol_card["note"]
    ta_dir, ta_note = ta_card["direction"], ta_card["note"]
    st.caption("Trend Alignment always compares against daily MAs — it's the swing-trend backdrop regardless of the intraday interval selected above.")

    # Optional engulfing filters; the same switches as the TradingView candlestick indicator
    # (tradingview/pine/indicators/candlestick_patterns.pine). Defaults: config/settings.py CANDLE_*.
    base = filters_from_settings()
    with st.expander("Candlestick filters (match the TradingView indicator)", expanded=False):
        fc1, fc2, fc3 = st.columns(3)
        strict = fc1.checkbox("Engulfing: strict, no ties", value=base.strict_engulfing, key="dt_candle_strict")
        prior = fc1.checkbox("Engulfing: require a prior move", value=base.require_prior_move, key="dt_candle_prior")
        prior_bars = fc2.number_input("Prior-move lookback (bars)", min_value=2, value=base.prior_move_bars, step=1, key="dt_candle_prior_bars")
        min_body = fc2.number_input("Minimum body (x ATR 14, 0 = off)", min_value=0.0, value=float(base.min_body_atr), step=0.1, key="dt_candle_min_body")
        at_level = fc3.checkbox("Engulfing only at a swing level", value=base.at_swing_level, key="dt_candle_at_level")
        level_atr = fc3.number_input("Distance to swing level (x ATR)", min_value=0.0, value=float(base.level_atr), step=0.1, key="dt_candle_level_atr")
        st.caption("All off = the original rules. Set these the same as the TradingView indicator's "
                   "Experimental and Location filters and the two will agree on the same bars.")
    candle_filters = CandleFilters(
        strict_engulfing=strict, require_prior_move=prior, prior_move_bars=int(prior_bars),
        min_body_atr=float(min_body), at_swing_level=at_level, level_atr=float(level_atr),
    )

    pattern_df = finished if has_finished else daily
    pattern_context = None
    if has_finished and candle_filters.active:
        ctx_full = _load_intraday_context(ticker, interval)
        pattern_context = drop_incomplete_bars(ctx_full, interval) if ctx_full is not None else None
    pattern = detect_candlestick_pattern(pattern_df, candle_filters, context=pattern_context)
    if pattern:
        sig5.markdown(_signal_html("Candlestick Pattern", pattern["name"], pattern["note"], pattern["direction"]), unsafe_allow_html=True)
    else:
        sig5.markdown(_signal_html("Candlestick Pattern", "No Clear Pattern", "No Doji/Engulfing/Inside Bar/NR4 on the last finished bar", "neutral"), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Intraday Chart")

    chart_df = intraday if has_intraday else daily.tail(60)
    # Lines, swings and patterns are detected on finished bars only; the forming
    # bar is drawn but never feeds a detection. Finished bars are a prefix of
    # chart_df, so positional indices (flag zones) still line up with the chart.
    detect_df = finished if has_finished else chart_df
    trendlines = detect_recent_trendlines(detect_df)
    swings = detect_swing_points(detect_df)

    st.markdown("### Chart Patterns")
    conf_col, _ = st.columns([1, 3])
    with conf_col:
        flag_confidence_threshold = st.slider(
            "Flag/Pennant confidence threshold", min_value=50, max_value=95, value=65, step=5,
            key="dt_flag_confidence_threshold",
            help="Minimum confidence score (0-100) for a detected continuation pattern to be shown.",
        )
    flag_result = detect_flag_pennant_patterns(detect_df, min_confidence=float(flag_confidence_threshold))
    flag_patterns = flag_result["patterns"]
    latest_flag_pattern = flag_result["latest_pattern"]

    if flag_patterns:
        shown_patterns = flag_patterns[-3:]
        chip_cols = st.columns(len(shown_patterns))
        for col, p in zip(chip_cols, shown_patterns):
            shape = "Pennant" if p["pennant"] else "Flag"
            label = f"{'Bull' if p['direction'] == 'bull' else 'Bear'} {shape}"
            rr = f"{p['reward'] / p['risk']:.1f}:1 R:R" if p.get("risk") else "breakout confirmed"
            col.markdown(
                _signal_html(label, f"{p['confidence_score']:.0f}/100", f"Breakout ${p['breakout_price']:.2f} · {rr}", p["direction"]),
                unsafe_allow_html=True,
            )
        if len(flag_patterns) > 3:
            with st.expander(f"{len(flag_patterns)} patterns detected — show all"):
                for p in flag_patterns:
                    shape = "Pennant" if p["pennant"] else "Flag"
                    st.write(f"{'Bull' if p['direction'] == 'bull' else 'Bear'} {shape} — confidence {p['confidence_score']:.0f}, breakout ${p['breakout_price']:.2f}")
    else:
        st.caption("No Flag/Pennant patterns detected above the confidence threshold in the current window.")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(
        x=chart_df.index, open=chart_df["Open"], high=chart_df["High"],
        low=chart_df["Low"], close=chart_df["Close"], name=ticker,
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    if "VWAP" in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["VWAP"], name="VWAP", line=dict(color="#ff9800", width=2)), row=1, col=1)
    if "EMA_20" in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["EMA_20"], name="EMA 20", line=dict(color="#5c6bc0", width=1.5)), row=1, col=1)
    if "BB_upper" in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["BB_upper"], name="BB Upper", line=dict(color="rgba(150,150,150,0.4)", width=1), showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["BB_lower"], name="BB Lower", fill="tonexty", fillcolor="rgba(150,150,150,0.07)", line=dict(color="rgba(150,150,150,0.4)", width=1), showlegend=False), row=1, col=1)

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

    for p in flag_patterns:
        shape = "Pennant" if p["pennant"] else "Flag"
        if p["pennant"]:
            zone_color = "rgba(255,193,7,{a})"
        elif p["direction"] == "bull":
            zone_color = "rgba(38,166,154,{a})"
        else:
            zone_color = "rgba(239,83,80,{a})"
        alpha = 0.06 + p["confidence_score"] / 100 * 0.14
        border_color = "#26a69a" if p["direction"] == "bull" else "#ef5350"

        flag_idx = list(range(p["flag_start_index"], p["flag_end_index"] + 1))
        flag_ts = [chart_df.index[i] for i in flag_idx if i < len(chart_df)]
        x_offsets = np.arange(len(flag_idx))
        upper_vals = np.exp(p["upper_slope"] * x_offsets + p["upper_intercept"])
        lower_vals = np.exp(p["lower_slope"] * x_offsets + p["lower_intercept"])

        fig.add_trace(go.Scatter(
            x=flag_ts + flag_ts[::-1], y=list(upper_vals) + list(lower_vals[::-1]),
            fill="toself", mode="lines", line=dict(width=0),
            fillcolor=zone_color.format(a=alpha), name=f"{shape} zone", showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=flag_ts, y=upper_vals, mode="lines", line=dict(color=border_color, width=1.5, dash="dash"),
            name=f"{shape} upper", showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=flag_ts, y=lower_vals, mode="lines", line=dict(color=border_color, width=1.5, dash="dash"),
            name=f"{shape} lower", showlegend=False,
        ), row=1, col=1)

        if p["pole_base_index"] < len(chart_df) and p["pole_tip_index"] < len(chart_df):
            fig.add_trace(go.Scatter(
                x=[chart_df.index[p["pole_base_index"]], chart_df.index[p["pole_tip_index"]]],
                y=[p["pole_base_price"], p["pole_tip_price"]],
                mode="lines", line=dict(color=border_color, width=2, dash="dot"), name="Pole", showlegend=False,
            ), row=1, col=1)

        if p["breakout_index"] < len(chart_df):
            fig.add_trace(go.Scatter(
                x=[chart_df.index[p["breakout_index"]]], y=[p["breakout_price"]],
                mode="markers", marker=dict(
                    symbol="star" if p["confidence_score"] >= 80 else "diamond",
                    size=12, color=border_color, line=dict(color="white", width=1),
                ), name=f"{shape} Breakout", showlegend=False,
            ), row=1, col=1)


    prev_close = float(prev_d["Close"])
    fig.add_hline(y=prev_close, row=1, col=1, line=dict(color="rgba(255,255,255,0.4)", width=1, dash="dot"),
                  annotation_text=f"Prev Close ${prev_close:.2f}", annotation_position="right")

    today_open = float(last_d["Open"]) if has_intraday else float(chart_df.iloc[0]["Open"])
    fig.add_hline(y=today_open, row=1, col=1, line=dict(color="rgba(255,235,59,0.5)", width=1, dash="dot"),
                  annotation_text=f"Open ${today_open:.2f}", annotation_position="right")

    colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(chart_df["Close"], chart_df["Open"])]
    fig.add_trace(go.Bar(x=chart_df.index, y=chart_df["Volume"], name="Volume", marker_color=colors, showlegend=False), row=2, col=1)

    fig.update_layout(template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=520, margin=dict(l=0, r=80, t=10, b=0),
                      xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.02))
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    kl_col, or_col = st.columns([1, 1])

    with kl_col:
        st.markdown("### Key Levels")
        pivot = (float(prev_d["High"]) + float(prev_d["Low"]) + float(prev_d["Close"])) / 3
        r1 = 2 * pivot - float(prev_d["Low"])
        r2 = pivot + (float(prev_d["High"]) - float(prev_d["Low"]))
        s1 = 2 * pivot - float(prev_d["High"])
        s2 = pivot - (float(prev_d["High"]) - float(prev_d["Low"]))

        atr = float(last_d.get("ATR", 0))
        day_range_pct = (float(last_d["High"]) - float(last_d["Low"])) / max(float(last_d["Low"]), 0.01) * 100
        range_pos = ((current_price - float(last_d["Low"])) / max(float(last_d["High"]) - float(last_d["Low"]), 0.01)) * 100

        levels_data = [
            ("R2", f"${r2:.2f}", "aeth-badge--bear"),
            ("R1", f"${r1:.2f}", "aeth-badge--warn"),
            ("Pivot", f"${pivot:.2f}", "aeth-badge--neutral"),
            ("S1", f"${s1:.2f}", "aeth-badge--warn"),
            ("S2", f"${s2:.2f}", "aeth-badge--bull"),
        ]
        for name, val, badge_class in levels_data:
            arrow = " ← price" if abs(float(val[1:]) - current_price) == min(
                abs(float(v[1:]) - current_price) for _, v, _ in levels_data
            ) else ""
            st.markdown(f'<span class="aeth-badge {badge_class}">{name}</span> &nbsp; {val}{arrow}', unsafe_allow_html=True)

        st.markdown("---")
        st.caption(f"Prev High: ${float(prev_d['High']):.2f} | Prev Low: ${float(prev_d['Low']):.2f} | Prev Close: ${float(prev_d['Close']):.2f}")
        st.caption(f"Today's Range: {day_range_pct:.1f}% | Price at {range_pos:.0f}% of range | ATR: ${atr:.2f}")

    or_note = "Opening range data not available."
    with or_col:
        st.markdown("### Opening Range")
        if has_intraday:
            open_time = intraday.index[0]
            cutoff = open_time + pd.Timedelta(minutes=30)
            or_bars = intraday[intraday.index <= cutoff]
            if not or_bars.empty:
                or_high = float(or_bars["High"].max())
                or_low = float(or_bars["Low"].min())
                or_size = (or_high - or_low) / or_low * 100

                st.metric("OR High", f"${or_high:.2f}")
                st.metric("OR Low", f"${or_low:.2f}")
                st.metric("OR Size", f"{or_size:.2f}%")

                if current_price > or_high:
                    st.success(f"✅ Price broke **ABOVE** OR High (+{(current_price - or_high) / or_high * 100:.1f}%) — bullish breakout")
                    or_note = f"Broke above OR High ${or_high:.2f} (+{(current_price - or_high) / or_high * 100:.1f}%) — bullish breakout"
                elif current_price < or_low:
                    st.error(f"🔴 Price broke **BELOW** OR Low ({(current_price - or_low) / or_low * 100:.1f}%) — bearish breakdown")
                    or_note = f"Broke below OR Low ${or_low:.2f} ({(current_price - or_low) / or_low * 100:.1f}%) — bearish breakdown"
                else:
                    pct_in_range = (current_price - or_low) / (or_high - or_low) * 100 if or_high > or_low else 50.0
                    st.info(f"Price inside OR at {pct_in_range:.0f}% of range — awaiting breakout")
                    or_note = f"Inside opening range at {pct_in_range:.0f}% of range — awaiting breakout"
            else:
                st.info("Opening range forms in first 30 minutes of trading.")
        else:
            st.info("Opening range requires intraday data (5m, 15m, 30m, or 1h interval).")
            gap_pct = (float(daily.iloc[-1]["Open"]) - float(prev_d["Close"])) / float(prev_d["Close"]) * 100
            gap_dir = "▲ Gap Up" if gap_pct > 0 else "▼ Gap Down"
            gap_badge_class = "aeth-badge--bull" if gap_pct > 0 else "aeth-badge--bear"
            st.markdown(f'<span class="aeth-badge {gap_badge_class}">{gap_dir} {gap_pct:+.2f}% today\'s open vs prev close</span>', unsafe_allow_html=True)
            if abs(gap_pct) > 2:
                st.caption("Large gap (>2%) — watch for gap-fill tendency in first hour.")
            or_note = f"{gap_dir} {gap_pct:+.2f}% today's open vs prev close (no intraday OR available)"

    st.markdown("---")
    st.markdown("### Suggested Entry / Stop / Target")
    st.caption("Rule-based read of the signals above — a starting point to sanity-check, not a trade alert.")

    directional_signals = [vwap_dir, mom_dir, ta_dir]
    if pattern:
        directional_signals.append(pattern["direction"])
    if latest_flag_pattern:
        directional_signals.append(latest_flag_pattern["direction"])
    bull_votes = directional_signals.count("bull")
    bear_votes = directional_signals.count("bear")

    sug_entry = sug_stop = sug_target = direction_label = None
    if atr <= 0 or bull_votes == bear_votes or max(bull_votes, bear_votes) < 2:
        st.info(f"Signals conflict ({bull_votes} bullish vs {bear_votes} bearish of {len(directional_signals)}) — no high-conviction setup right now.")
    else:
        stop_distance = 1.5 * atr
        sug_entry = current_price
        if bull_votes > bear_votes:
            direction_label, dir_badge_class = "LONG", "aeth-badge--bull"
            sug_stop = sug_entry - stop_distance
            rr_to_r1 = (r1 - sug_entry) / stop_distance if stop_distance > 0 else 0
            if rr_to_r1 >= 1.5:
                sug_target, target_source = r1, "R1 pivot resistance"
            else:
                sug_target, target_source = sug_entry + 2 * stop_distance, "2:1 R:R (R1 too close for a clean target)"
        else:
            direction_label, dir_badge_class = "SHORT", "aeth-badge--bear"
            sug_stop = sug_entry + stop_distance
            rr_to_s1 = (sug_entry - s1) / stop_distance if stop_distance > 0 else 0
            if rr_to_s1 >= 1.5:
                sug_target, target_source = s1, "S1 pivot support"
            else:
                sug_target, target_source = sug_entry - 2 * stop_distance, "2:1 R:R (S1 too close for a clean target)"

        rr = abs(sug_target - sug_entry) / stop_distance if stop_distance > 0 else 0
        stop_pct = abs(sug_stop - sug_entry) / sug_entry * 100

        flag_note = ""
        if latest_flag_pattern and latest_flag_pattern["direction"] == ("bull" if direction_label == "LONG" else "bear"):
            flag_stop = latest_flag_pattern["stop_price"]
            tighter_stop = max(sug_stop, flag_stop) if direction_label == "LONG" else min(sug_stop, flag_stop)
            if tighter_stop != sug_stop:
                sug_stop = tighter_stop
                stop_pct = abs(sug_stop - sug_entry) / sug_entry * 100
                flag_note = f" Stop tightened to the confirmed {'Bull' if direction_label == 'LONG' else 'Bear'} {'Pennant' if latest_flag_pattern['pennant'] else 'Flag'}'s boundary (confidence {latest_flag_pattern['confidence_score']:.0f})."
            measured_move_target = latest_flag_pattern["target_price"]
            better_target = measured_move_target > sug_target if direction_label == "LONG" else measured_move_target < sug_target
            if better_target:
                sug_target, target_source = measured_move_target, f"Flag/Pennant measured move (confidence {latest_flag_pattern['confidence_score']:.0f})"
                rr = abs(sug_target - sug_entry) / stop_distance if stop_distance > 0 else 0

        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.markdown(f'<span class="aeth-badge {dir_badge_class}">{direction_label}</span>', unsafe_allow_html=True)
        ec1.caption(f"{max(bull_votes, bear_votes)}/{len(directional_signals)} signals agree")
        ec2.metric("Entry", f"${sug_entry:.2f}")
        ec3.metric("Stop", f"${sug_stop:.2f}", f"-{stop_pct:.1f}%" if direction_label == "LONG" else f"+{stop_pct:.1f}%", delta_color="inverse")
        ec4.metric("Target", f"${sug_target:.2f}", f"{rr:.1f}:1 R:R")
        st.caption(f"Stop = 1.5× ATR (${atr:.2f}) from entry. Target = {target_source}. Position sizing not included — use the Quick Risk Calculator below.{flag_note}")
        if has_intraday:
            # The ATR here is the DAILY ATR, so this is a swing-scale stop. On a
            # 5m/15m read it will almost never be touched inside the window the
            # signals actually describe, which makes the R:R above optimistic.
            # The horizon-scaled version lives on the intraday prediction, where
            # a horizon exists to scale to. See Roadmap Item 2B.
            st.caption(
                f"Note: that stop is **{1.5 * atr / current_price * 100:.1f}%** away and is "
                f"derived from the *daily* ATR — a swing-scale stop, not a {interval} one. "
                "For a stop scaled to a specific intraday horizon, see Predictions → "
                "Intraday → Exit plan."
            )

    if analyze:
        log_key = (ticker, interval, direction_label, sug_entry, sug_stop, sug_target)
        if st.session_state.get("_last_logged_dt") != log_key:
            log_activity("day_trading_analyze", ticker, {
                "interval": interval,
                "vwap_dev_pct": round(vwap_dev, 2) if vwap_dev is not None else None,
                "vwap_direction": vwap_dir,
                "momentum_direction": mom_dir,
                "trend_direction": ta_dir,
                "suggested_direction": direction_label,
                "suggested_entry": sug_entry,
                "suggested_stop": sug_stop,
                "suggested_target": sug_target,
            })
            st.session_state["_last_logged_dt"] = log_key

    regime_markov = analyze_regime_markov(daily, ticker)

    st.markdown("---")
    # Sectioned rather than one continuous scroll (Roadmap Item 9). Streamlit
    # executes every tab body in order within this same function scope, so this
    # is purely a rendering change -- pivot/r1/s1/or_note still flow from Key
    # Levels above into the AI brief below exactly as before.
    tab_regime, tab_risk, tab_osc, tab_bt, tab_weights, tab_ai = st.tabs([
        "Market Regime", "Risk Calculator", "Oscillators", "Backtest",
        "Signal Weights", "AI Brief",
    ])

    with tab_regime:
        st.markdown("### Market Regime (Markov)")
        st.caption(f"{ticker}'s own trend history, discretized into Bear/Neutral/Bull and fit to a first-order transition matrix — a probabilistic read, not a rule-based one.")
        if not regime_markov["available"]:
            st.info(regime_markov["reason"])
        else:
            rm1, rm2, rm3 = st.columns(3)
            rm1.metric("Current State", regime_markov["current_state"])
            rm2.metric("Bull − Bear Signal", f"{regime_markov['signal']:+.2f}")
            rm3.metric("Confidence", f"{regime_markov['confidence'] * 100:.0f}%", help="Scales with how many times the current state has occurred historically (30+ = full confidence).")
            persist = regime_markov["persistence"]
            st.caption(
                f"Persistence — Bear: {persist['Bear'] * 100:.0f}% | Neutral: {persist['Neutral'] * 100:.0f}% | Bull: {persist['Bull'] * 100:.0f}% "
                f"(probability each regime repeats itself the next bar, from {regime_markov['n_bars']} bars of history)."
            )
            next_probs = regime_markov["next_step_probs"]
            st.caption(f"Next-bar odds from {regime_markov['current_state']}: Bear {next_probs['Bear'] * 100:.0f}% | Neutral {next_probs['Neutral'] * 100:.0f}% | Bull {next_probs['Bull'] * 100:.0f}%")

    with tab_risk:
        with st.expander("Quick Risk Calculator", expanded=True):
            if st.session_state.get("dt_risk_calc_ticker") != ticker:
                st.session_state["dt_entry"] = round(current_price, 2)
                st.session_state["dt_stop"] = round(current_price * (1 - DT_DEFAULT_STOP_PCT), 2)
                st.session_state["dt_risk_calc_ticker"] = ticker

            rc1, rc2 = st.columns(2)
            with rc1:
                port_val = st.number_input("Portfolio Size ($)", value=DEFAULT_PORTFOLIO_SIZE, step=5_000, min_value=1_000, key="dt_port_val")
                entry = st.number_input("Entry Price ($)", min_value=0.01, key="dt_entry")
                stop = st.number_input("Stop Price ($)", min_value=0.01, key="dt_stop")
                risk_pct = st.slider("Risk per Trade (%)", min_value=0.25, max_value=3.0, value=DEFAULT_RISK_PER_TRADE * 100, step=0.25, key="dt_risk_pct") / 100
                apply_regime = st.checkbox(
                    "Scale size by regime signal", value=False,
                    help="Multiplies the position size by the Bull-Bear regime signal above (0.5x-1.5x) — leans in when the regime favors the trade direction, pulls back when it doesn't.",
                    key="dt_apply_regime",
                )

            with rc2:
                if stop < entry:
                    result = position_size_from_stop(port_val, entry, stop, risk_pct)
                    if "error" not in result:
                        shares, position_value, position_pct = result["shares"], result["position_value"], result["position_pct"]
                        if apply_regime and regime_markov["available"]:
                            multiplier = regime_kelly_multiplier(regime_markov["signal"], regime_markov["confidence"])
                            shares = round(shares * multiplier)
                            position_value = round(position_value * multiplier, 2)
                            position_pct = round(position_pct * multiplier, 2)
                            st.caption(f"Regime multiplier: {multiplier:.2f}x (signal {regime_markov['signal']:+.2f} × confidence {regime_markov['confidence'] * 100:.0f}%)")
                        st.metric("Shares", shares)
                        st.metric("Position Value", f"${position_value:,.0f} ({position_pct:.1f}%)")
                        st.metric("Dollar Risk", f"${result['dollar_risk']:,.0f}")
                        if position_pct > result["max_position_pct"]:
                            st.warning(
                                f"Position is {position_pct:.1f}% of the portfolio, above the "
                                f"{result['max_position_pct']:.0f}% cap (MAX_POSITION_PCT). The stop is "
                                "probably too tight for this size; widen it or take fewer shares."
                            )
                        st.markdown(f"**2:1 Target:** ${result['risk_reward_2to1_target']:.2f}")
                        st.markdown(f"**3:1 Target:** ${result['risk_reward_3to1_target']:.2f}")
                        rr = (result['risk_reward_3to1_target'] - entry) / (entry - stop) if entry != stop else 0
                        if rr >= 3:
                            st.success(f"R:R = {rr:.1f}:1 — excellent setup")
                        elif rr >= 2:
                            st.info(f"R:R = {rr:.1f}:1 — acceptable")
                        else:
                            st.warning(f"R:R = {rr:.1f}:1 — poor risk/reward, skip or widen target")
                    else:
                        st.warning(result["error"])
                else:
                    st.warning("Stop must be below entry price.")

    with tab_osc:
        if has_intraday and "RSI" in intraday.columns:
            with st.expander("Intraday RSI & MACD", expanded=True):
                fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.05)
                fig2.add_trace(go.Scatter(x=intraday.index, y=intraday["RSI"], name="RSI", line=dict(color="#7c4dff", width=1.5)), row=1, col=1)
                fig2.add_hline(y=70, row=1, col=1, line=dict(color="#ef5350", width=1, dash="dot"))
                fig2.add_hline(y=30, row=1, col=1, line=dict(color="#26a69a", width=1, dash="dot"))
                fig2.add_hline(y=50, row=1, col=1, line=dict(color="#888", width=0.8, dash="dot"))

                if "MACD_hist" in intraday.columns:
                    hist = intraday["MACD_hist"]
                    fig2.add_trace(go.Bar(x=intraday.index, y=hist, name="MACD Histogram",
                                          marker_color=["#26a69a" if v >= 0 else "#ef5350" for v in hist.fillna(0)]), row=2, col=1)
                    fig2.add_trace(go.Scatter(x=intraday.index, y=intraday["MACD"], name="MACD", line=dict(color="#42a5f5", width=1.2)), row=2, col=1)
                    fig2.add_trace(go.Scatter(x=intraday.index, y=intraday["MACD_signal"], name="Signal", line=dict(color="#ff7043", width=1.2)), row=2, col=1)

                fig2.update_layout(template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=350, margin=dict(l=0, r=0, t=10, b=0))
                fig2.update_yaxes(range=[0, 100], row=1, col=1)
                st.plotly_chart(fig2, width="stretch")

    with tab_bt:
        with st.expander("Backtest: MACD Bullish Cross (2yr history)", expanded=True):
            st.caption(
                "Tests the momentum signal above against 2 years of history: buy when the MACD "
                "histogram turns up while MACD & Signal are still below zero and price is above "
                "the 200-day average, then exit on a 2% stop-loss or 3% take-profit — one trade "
                "at a time, long only. Close-to-close approximation, not a live-fill simulation."
            )
            if st.button("Run Backtest", key="dt_run_backtest"):
                logger.info(f"[trading] 'Run Backtest' button pressed for {ticker} (MACD bullish cross)")
                with st.spinner(f"Loading 2 years of {ticker} history…"):
                    bt_df = _load_backtest_df(ticker)
                if bt_df is None or bt_df.empty or "MACD_hist" not in bt_df.columns:
                    logger.warning(f"[trading] Backtest for {ticker} blocked: not enough history")
                    st.warning("Not enough history to backtest this ticker.")
                else:
                    signal = macd_bullish_cross_signal(bt_df)
                    result = simulate_trades(bt_df, signal)
                    logger.info(
                        f"[trading] Backtest for {ticker} completed: num_trades={result['num_trades']} "
                        f"win_rate={result['win_rate']:.1f}% total_return_pct={result['total_return_pct']:+.1f}%"
                    )
                    st.session_state[f"dt_backtest_{ticker}_{_today_key()}"] = result

            result = st.session_state.get(f"dt_backtest_{ticker}_{_today_key()}")
            if result:
                if result["num_trades"] == 0:
                    st.info("No MACD bullish-cross signals fired for this ticker over the last 2 years.")
                else:
                    if result["num_trades"] < 10:
                        st.warning(f"Only {result['num_trades']} trades in this window — too few to draw firm conclusions.")
                    bc1, bc2, bc3, bc4 = st.columns(4)
                    bc1.metric("Trades", result["num_trades"])
                    bc2.metric("Win Rate", f"{result['win_rate']:.1f}%")
                    bc3.metric("Total Return", f"{result['total_return_pct']:+.1f}%")
                    bc4.metric("Final Value", f"${result['final_value']:,.0f}", help="Starting from $1,000")

                    eq_fig = go.Figure()
                    eq_fig.add_trace(go.Scatter(
                        x=result["equity_curve"].index, y=result["equity_curve"].values,
                        line=dict(color="#9370DB", width=2), name="Equity",
                    ))
                    eq_fig.update_layout(template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=280, margin=dict(l=0, r=0, t=10, b=0),
                                          yaxis_title="Portfolio Value ($)")
                    st.plotly_chart(eq_fig, width="stretch")

                    with st.expander("Trade log", expanded=False):
                        st.dataframe(pd.DataFrame(result["trades"]), width="stretch", hide_index=True)

    with tab_weights:
        _render_signal_weights(
            ticker,
            {
                "vwap_direction": vwap_dir,
                "momentum_direction": mom_dir,
                "trend_direction": ta_dir,
            },
            bull_votes=bull_votes,
            bear_votes=bear_votes,
            n_signals=len(directional_signals),
        )

    with tab_ai:
        if ai_available():
            if st.button("Generate AI Day Trading Brief", key="dt_ai_brief"):
                logger.info(f"[trading] 'Generate AI Day Trading Brief' button pressed for {ticker}")
                signals = {
                    "market_status": status,
                    "vix": vix_val,
                    "vix_regime": vix_regime,
                    "sp_regime": sp_regime,
                    "vwap_dev": vwap_dev if vwap_dev is not None else 0.0,
                    "vwap_note": vwap_note,
                    "mom_note": mom_note,
                    "vol_note": vol_note,
                    "ta_note": ta_note,
                }
                key_levels = {"pivot": pivot, "r1": r1, "s1": s1, "or_note": or_note}
                with st.spinner("Generating AI day trading read..."):
                    brief = generate_daytrading_brief(ticker, current_price, signals, key_levels)
                if brief:
                    logger.info(f"[trading] AI day trading brief generated successfully for {ticker}")
                    st.markdown(format_ai_markdown(brief))
                else:
                    logger.warning(f"[trading] AI day trading brief generation failed for {ticker}")
                    st.error("AI generation failed — check logs (Ollama model may be unreachable or unable to answer within its token budget).")


    st.caption("Data from yfinance · Refreshes every 60s · Not financial advice.")
