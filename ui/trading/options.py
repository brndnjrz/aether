"""
Trading Desk: Options section.

Split out of pages/trading.py unchanged. Streamlit UI code; analysis logic stays in analysis/.
"""
import logging
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from data.price_data import get_price_history
from analysis.indicators import calculate_indicators
from data.options_data import get_options_chain
from data.options_data import calculate_iv_rank
from data.options_data import get_atm_greeks
from data.options_data import build_pnl_diagram
from analysis.regime import detect_regime
from ai.stock_brief import generate_options_brief
from ai.stock_brief import format_ai_markdown
from ai.client import ai_available
from config.settings import IVR_HIGH
from config.settings import IVR_LOW
from config.settings import IV_RV_PREMIUM_THRESHOLD
from portfolio.activity_log import log_activity

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════
# ── Options ──────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════

def _render_options_pnl_diagram(strategy: str, current_price: float):
    mid = round(current_price / 5) * 5
    premium = round(current_price * 0.03, 2)

    if strategy == "Long Call":
        result = build_pnl_diagram("Long Call", current_price, [mid], [premium], ["call"], [1])
    elif strategy == "Long Put":
        result = build_pnl_diagram("Long Put", current_price, [mid], [premium], ["put"], [1])
    elif strategy == "Covered Call":
        call_strike = mid + 5
        result = build_pnl_diagram("Covered Call", current_price, [call_strike], [premium * 0.5], ["call"], [-1])
    elif strategy == "Bull Put Spread":
        result = build_pnl_diagram("Bull Put Spread", current_price,
                                    [mid - 5, mid - 10], [premium * 0.7, premium * 0.3], ["put", "put"], [-1, 1])
    elif strategy == "Bear Call Spread":
        result = build_pnl_diagram("Bear Call Spread", current_price,
                                    [mid + 5, mid + 10], [premium * 0.7, premium * 0.3], ["call", "call"], [-1, 1])
    elif strategy == "Iron Condor":
        result = build_pnl_diagram("Iron Condor", current_price,
                                    [mid - 5, mid - 10, mid + 5, mid + 10],
                                    [premium * 0.6, premium * 0.3, premium * 0.6, premium * 0.3],
                                    ["put", "put", "call", "call"], [-1, 1, -1, 1])
    else:
        return

    fig = go.Figure()
    pnl = result["pnl"]
    prices = result["price_range"]

    fig.add_trace(go.Scatter(
        x=prices, y=pnl, fill="tozeroy", fillcolor="rgba(38,166,154,0.15)",
        line=dict(color="#26a69a", width=2), name="P&L at Expiry",
    ))
    fig.add_hline(y=0, line_color="white", line_dash="dash", line_width=1)
    fig.add_vline(x=current_price, line_color="yellow", line_dash="dot", annotation_text=f"Current ${current_price:.0f}")

    for be in result.get("breakevens", []):
        fig.add_vline(x=be, line_color="orange", line_dash="dot", annotation_text=f"BE ${be:.0f}")

    fig.update_layout(
        template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=350,
        title=f"{strategy} — Max Profit: ${result['max_profit']:.0f} | Max Loss: ${result['max_loss']:.0f}",
        xaxis_title="Stock Price at Expiry", yaxis_title="P&L ($)",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(3)
    cols[0].metric("Max Profit", f"${result['max_profit']:.0f}")
    cols[1].metric("Max Loss", f"${result['max_loss']:.0f}")
    cols[2].metric("Breakevens", ", ".join(f"${be:.2f}" for be in result["breakevens"]) or "N/A")
    st.caption("P&L shown per 1 contract (100 shares). Adjust for position size.")


def _render_options():
    st.subheader("Options Analysis")
    st.caption("Real options data from live market. No mock values.")

    col1, col2 = st.columns([3, 1])
    with col1:
        ticker = st.text_input("Ticker", value="SPY", placeholder="e.g. AAPL, SPY, QQQ", key="opt_ticker").upper().strip()

    if not ticker:
        return

    with st.spinner(f"Fetching live options data for {ticker}..."):
        iv_metrics = calculate_iv_rank(ticker)
        chain_data = get_options_chain(ticker)
        df_price = get_price_history(ticker, period="1y")
        atm_greeks = get_atm_greeks(ticker)

    if "error" in chain_data:
        logger.warning(f"[trading] Options tab: options not available for {ticker}: {chain_data.get('error', 'Unknown error')}")
        st.error(f"Options not available: {chain_data.get('error', 'Unknown error')}")
        st.info("Options data is only available for optionable stocks (not ETFs in some cases)")
        return

    current_price = chain_data.get("current_price", 0)
    expirations = chain_data.get("expirations", [])

    if st.session_state.get("_last_logged_opt_ticker") != ticker:
        logger.info(f"[trading] Options tab: ticker changed to {ticker}; logging options_view activity")
        log_activity("options_view", ticker, {
            "iv_rank": iv_metrics.get("iv_rank"),
            "iv_percentile": iv_metrics.get("iv_percentile"),
            "atm_iv": iv_metrics.get("atm_iv"),
            "term_structure": iv_metrics.get("term_structure"),
        })
        st.session_state["_last_logged_opt_ticker"] = ticker

    st.markdown("#### Implied Volatility Dashboard")
    with st.expander("How to read this", expanded=False):
        st.markdown(
            "- **IV Rank** — where current IV sits vs. its own 52-week range (0=lowest, "
            "100=highest). High (>60) means options are rich for *this* stock's own history — "
            "favors selling premium. Low (<30) means cheap — favors buying.\n"
            "- **IV/RV Ratio** — IV vs. realized (actual) volatility. >1.15x = rich, <0.85x = "
            "cheap. This and IV Rank can disagree (rich vs. its own history but still fair vs. "
            "recent realized moves) — that's a real signal, not a bug.\n"
            "- **IV/GARCH Ratio** — the same rich/cheap framing, but forward-looking: GARCH "
            "forecasts where volatility is *going*, not where it's already been. Agreement "
            "between IV/RV and IV/GARCH is a higher-conviction read than either alone.\n"
            "- **Term Structure** — Backwardation (near-term IV > far-term) often reflects an "
            "upcoming event (earnings); Contango (far-term > near-term) is the normal state."
        )
    c1, c2, c3, c4, c5 = st.columns(5)
    ivr = iv_metrics.get("iv_rank")
    if ivr is None:
        # Was iv_metrics.get("iv_rank", 50), so a failed options fetch rendered
        # "IV Rank 50 / 🟡 Neutral" and "HV 21-day 0.0%" as though real.
        logger.warning(
            "[trading] Options tab: IV metrics unavailable for %s: %s",
            ticker, iv_metrics.get("error", "unknown error"),
        )
        st.error(
            "IV metrics unavailable — the options data fetch failed. Showing no "
            "IV Rank rather than a placeholder value; retry in a moment."
        )
    else:
        # IVR_HIGH/IVR_LOW, not bare literals — this used to say 60, while
        # scripts/alert_sweep.py used IVR_HIGH=50, so an IV rank of 55 read
        # "Neutral" here and fired a sell-premium alert from cron on the same day.
        ivr_signal = (
            "🔴 Sell Premium" if ivr > IVR_HIGH
            else ("🟢 Buy Premium" if ivr < IVR_LOW else "🟡 Neutral")
        )
        iv_pctile = iv_metrics.get("iv_percentile")
        hv_21 = iv_metrics.get("hv_21")
        c1.metric("IV Rank", f"{ivr:.0f}", ivr_signal)
        c2.metric("IV Percentile", f"{iv_pctile:.0f}%" if iv_pctile is not None else "—")
        c3.metric("ATM IV (Live)", f"{iv_metrics.get('atm_iv', 0) or 0:.1f}%")
        c4.metric("HV 21-day", f"{hv_21:.1f}%" if hv_21 is not None else "—")
        c5.metric("Term Structure", iv_metrics.get("term_structure", "Flat"))

    iv_rv = iv_metrics.get("iv_rv_ratio")
    if iv_rv and iv_rv > IV_RV_PREMIUM_THRESHOLD:
        st.warning(f"IV/RV Ratio {iv_rv:.2f}x — options premium is elevated vs realized volatility. Systematic edge in selling premium.")
    elif iv_rv and iv_rv < (2 - IV_RV_PREMIUM_THRESHOLD):
        st.success(f"IV/RV Ratio {iv_rv:.2f}x — options are cheap vs realized volatility. Better to buy than sell.")

    garch_vol = iv_metrics.get("garch_forecast_vol")
    iv_garch_ratio = iv_metrics.get("iv_vs_garch_ratio")
    if garch_vol:
        st.caption(f"GARCH forward vol forecast (horizon-matched to nearest expiry): {garch_vol:.1f}%")
        if iv_garch_ratio and iv_garch_ratio > 1.15:
            st.warning(f"IV/GARCH Ratio {iv_garch_ratio:.2f}x — IV is rich vs. forward-looking vol forecast, not just trailing HV.")
        elif iv_garch_ratio and iv_garch_ratio < 0.85:
            st.success(f"IV/GARCH Ratio {iv_garch_ratio:.2f}x — IV is cheap vs. forward-looking vol forecast.")

    if df_price is not None and not df_price.empty:
        df = calculate_indicators(df_price)
        if "hv_21" in df.columns:
            st.markdown("---")
            st.markdown("#### Historical Volatility History")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df.index, y=df["hv_21"], name="HV 21-day", line=dict(color="#2196f3")))
            if "hv_63" in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df["hv_63"], name="HV 63-day", line=dict(color="#ff9800", dash="dash")))
            if iv_metrics.get("atm_iv"):
                fig.add_hline(y=iv_metrics["atm_iv"], line_color="red", line_dash="dot", annotation_text=f"Current IV {iv_metrics['atm_iv']:.1f}%")
            fig.update_layout(template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=300, yaxis_title="Volatility (%)", margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Options Chain")
    if expirations:
        selected_expiry = st.selectbox("Expiration Date", expirations, index=0, key="opt_expiry")
        chain_selected = get_options_chain(ticker, selected_expiry)
        calls = chain_selected.get("calls", pd.DataFrame())
        puts = chain_selected.get("puts", pd.DataFrame())

        expiry_log_key = (ticker, selected_expiry)
        if st.session_state.get("_last_logged_opt_expiry") != expiry_log_key:
            log_activity("options_expiry_view", ticker, {"expiry": selected_expiry})
            st.session_state["_last_logged_opt_expiry"] = expiry_log_key

        chain_col1, chain_col2 = st.columns(2)
        with chain_col1:
            st.markdown("**Calls**")
            if not calls.empty:
                display_cols = ["strike", "bid", "ask", "impliedVolatility", "volume", "openInterest"]
                display_cols = [c for c in display_cols if c in calls.columns]
                calls_display = calls[display_cols].copy()
                if "impliedVolatility" in calls_display.columns:
                    calls_display["impliedVolatility"] = (calls_display["impliedVolatility"] * 100).round(1)
                    calls_display = calls_display.rename(columns={"impliedVolatility": "IV%"})
                if current_price:
                    calls_display["ATM"] = (calls["strike"] - current_price).abs() < (calls["strike"].diff().abs().median() / 2)
                st.dataframe(calls_display.head(15), hide_index=True, width="stretch")

        with chain_col2:
            st.markdown("**Puts**")
            if not puts.empty:
                display_cols = ["strike", "bid", "ask", "impliedVolatility", "volume", "openInterest"]
                display_cols = [c for c in display_cols if c in puts.columns]
                puts_display = puts[display_cols].copy()
                if "impliedVolatility" in puts_display.columns:
                    puts_display["impliedVolatility"] = (puts_display["impliedVolatility"] * 100).round(1)
                    puts_display = puts_display.rename(columns={"impliedVolatility": "IV%"})
                st.dataframe(puts_display.head(15), hide_index=True, width="stretch")

    st.markdown("---")
    st.markdown("#### P&L Diagram Builder")
    strategy = st.selectbox("Strategy", [
        "Long Call", "Long Put", "Covered Call",
        "Bull Put Spread", "Bear Call Spread", "Iron Condor",
    ], key="opt_strategy")

    if current_price:
        _render_options_pnl_diagram(strategy, current_price)

    if atm_greeks:
        st.markdown("---")
        st.markdown("#### ATM Greeks")

        def _fmt(value, decimals=2, prefix=""):
            if value is None:
                return "N/A"
            return f"{prefix}{value:.{decimals}f}"

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**ATM Call**")
            atm_call = atm_greeks.get("atm_call", {})
            st.write(f"Strike: **${atm_call.get('strike', 0):.2f}** | IV: **{atm_call.get('iv', 0):.1f}%**")
            st.write(f"Bid/Ask: **${atm_call.get('bid', 0):.2f} / ${atm_call.get('ask', 0):.2f}**")
            st.write(f"Volume: **{atm_call.get('volume', 0):,}** | OI: **{atm_call.get('open_interest', 0):,}**")
            st.write(f"Delta: **{_fmt(atm_call.get('delta'), 3)}** | Gamma: **{_fmt(atm_call.get('gamma'), 3)}**")
            st.write(f"Theta: **{_fmt(atm_call.get('theta'), 2, '$')}** | Vega: **{_fmt(atm_call.get('vega'), 2, '$')}** | Rho: **{_fmt(atm_call.get('rho'), 2, '$')}**")
        with g2:
            st.markdown("**ATM Put**")
            atm_put = atm_greeks.get("atm_put", {})
            st.write(f"Strike: **${atm_put.get('strike', 0):.2f}** | IV: **{atm_put.get('iv', 0):.1f}%**")
            st.write(f"Bid/Ask: **${atm_put.get('bid', 0):.2f} / ${atm_put.get('ask', 0):.2f}**")
            st.write(f"Volume: **{atm_put.get('volume', 0):,}** | OI: **{atm_put.get('open_interest', 0):,}**")
            st.write(f"Delta: **{_fmt(atm_put.get('delta'), 3)}** | Gamma: **{_fmt(atm_put.get('gamma'), 3)}**")
            st.write(f"Theta: **{_fmt(atm_put.get('theta'), 2, '$')}** | Vega: **{_fmt(atm_put.get('vega'), 2, '$')}** | Rho: **{_fmt(atm_put.get('rho'), 2, '$')}**")
        st.caption("Greeks are estimated via Black-Scholes using each option's own implied volatility (or a solved fallback), not observed market sensitivities.")

    st.markdown("---")
    if ai_available():
        if st.button("Generate AI Options Strategy Brief", key="opt_ai_brief"):
            logger.info(f"[trading] 'Generate AI Options Strategy Brief' button pressed for {ticker}")
            df_regime = calculate_indicators(df_price) if df_price is not None else None
            regime = detect_regime(df_regime, ticker) if df_regime is not None else {}
            with st.spinner("Generating AI options analysis..."):
                brief = generate_options_brief(ticker, current_price, iv_metrics, regime)
            if brief:
                logger.info(f"[trading] AI options strategy brief generated successfully for {ticker}")
                st.markdown(format_ai_markdown(brief))
            else:
                logger.warning(f"[trading] AI options strategy brief generation failed for {ticker}")
                st.error("AI generation failed — check logs (Ollama model may be unreachable or unable to answer within its token budget).")
