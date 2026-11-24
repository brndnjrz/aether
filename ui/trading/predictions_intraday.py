"""
Trading Desk: intraday ML predictions.

Split out of pages/trading.py unchanged. Streamlit UI code; analysis logic stays in analysis/.
"""
import logging
import streamlit as st
import pandas as pd
from config.tz import utc_iso_to_et_str
from config.tz import MARKET_TZ
from portfolio.activity_log import log_activity
from ui.trading.predictions_daily import _format_correct_label, _format_outcome_label

logger = logging.getLogger(__name__)

def _render_all_intervals_summary(results: dict, mode: str):
    """
    One row per interval from a Train All / Predict All run. Errors (most
    commonly insufficient history for that interval, e.g. 1h needing more
    calendar days than the provider returns) are shown inline per row rather
    than raised, since one interval failing shouldn't hide the others that
    succeeded.
    """
    rows = []
    for interval, result in results.items():
        if result.get("error"):
            rows.append({"Interval": interval, "Status": "❌ Error", "Detail": result["error"]})
            continue
        if mode == "train":
            trade = result.get("tradeability", {})
            rows.append({
                "Interval": interval, "Status": "✅ Trained",
                "Detail": (
                    f"acc {result['directional_accuracy'] * 100:.1f}% ± {result['accuracy_std'] * 100:.1f}% · "
                    f"{'reliable' if result['is_reliable'] else 'unreliable'} · "
                    f"{'tradeable' if trade.get('is_tradeable') else 'not tradeable'} after costs"
                ),
            })
        else:
            rows.append({
                "Interval": interval, "Status": f"{'🟢' if result['direction'] == 'bullish' else '🔴' if result['direction'] == 'bearish' else '⚪'} {result['direction'].upper()}",
                "Detail": f"prob {result['probability'] * 100:.0f}% · confidence {result['confidence']} · acc {result['model_accuracy'] * 100:.1f}%",
                # Repeats from an already-logged bar are shown but not saved.
                "Logged": "no, bar already logged" if result.get("duplicate_of") else "yes",
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _render_intraday_predictions():
    """
    Intraday (15-min) direction model. Entirely separate from the daily model:
    its own module, its own feature set, its own {TICKER}_{interval}_* storage
    files. Nothing here reads or writes a daily model.
    """
    try:
        from analysis.intraday_prediction import (
            INTERVAL_SPECS,
            get_intraday_prediction_history,
            load_metadata,
            model_exists as intraday_model_exists,
            predict_intraday,
            train_intraday_model,
        )
    except Exception as exc:
        logger.warning(f"[trading] intraday prediction module unavailable: {exc}")
        st.info("Intraday predictions require the ML dependencies. Run `pip install -r requirements.txt`.")
        return

    st.caption(
        "Separate model from the daily predictor — intraday features (time of day, "
        "distance from session VWAP, position in the opening range), volatility-scaled "
        "labels, and forward returns that never cross the overnight gap."
    )
    st.warning("For research only. Not financial advice.", icon="⚠️")

    c_ticker, c_interval, c_train, c_predict = st.columns([2, 1, 1, 1])
    with c_ticker:
        ticker = st.text_input(
            "Ticker Symbol",
            value=st.session_state.get("intraday_pred_ticker", "SPY"),
            key="intraday_pred_ticker_input",
        ).upper().strip()
    with c_interval:
        intervals = list(INTERVAL_SPECS)
        interval = st.selectbox(
            "Bar interval", intervals, index=intervals.index("15m"),
            key="intraday_pred_interval",
        )
    with c_train:
        train_btn = st.button(
            "Train / Update", type="secondary", width="stretch", key="intraday_train_btn",
            help="Search label horizon and threshold, then validate with 10-fold walk-forward.",
        )
    with c_predict:
        predict_btn = st.button(
            "Generate Prediction", type="primary", width="stretch", key="intraday_predict_btn",
        )

    if not ticker:
        st.info("Enter a ticker symbol to get started.")
        return
    st.session_state["intraday_pred_ticker"] = ticker

    with st.expander(f"Train / predict all intervals for {ticker}", expanded=False):
        st.caption(
            f"Runs {', '.join(INTERVAL_SPECS)} one after another for {ticker} — useful before "
            "a session to refresh everything at once instead of switching the interval dropdown "
            "four times. Each interval is independent, so one failing (e.g. insufficient history) "
            "doesn't block the rest."
        )
        ca1, ca2 = st.columns(2)
        train_all_btn = ca1.button("Train / Update All", key="intraday_train_all_btn", width="stretch")
        predict_all_btn = ca2.button("Generate All Predictions", type="primary", key="intraday_predict_all_btn", width="stretch")

        if train_all_btn:
            logger.info(f"[trading] 'Train / Update All' pressed for {ticker}")
            results = {}
            progress = st.progress(0.0)
            for i, iv in enumerate(INTERVAL_SPECS):
                with st.spinner(f"Training {iv} model for {ticker}..."):
                    results[iv] = train_intraday_model(ticker, iv)
                progress.progress((i + 1) / len(INTERVAL_SPECS))
            progress.empty()
            _render_all_intervals_summary(results, mode="train")

        if predict_all_btn:
            logger.info(f"[trading] 'Generate All Predictions' pressed for {ticker}")
            results = {}
            progress = st.progress(0.0)
            for i, iv in enumerate(INTERVAL_SPECS):
                with st.spinner(f"Predicting {iv} direction for {ticker}..."):
                    results[iv] = predict_intraday(ticker, iv)
                    if not results[iv].get("error"):
                        log_activity("intraday_prediction_generated", ticker, results[iv])
                progress.progress((i + 1) / len(INTERVAL_SPECS))
            progress.empty()
            _render_all_intervals_summary(results, mode="predict")

    st.markdown("---")

    meta = load_metadata(ticker, interval)
    has_model = intraday_model_exists(ticker, interval)

    s1, s2 = st.columns(2)
    with s1:
        if has_model:
            st.markdown(f"✅ **Model status:** Trained ({interval})")
        else:
            st.markdown(f"❌ **Model status:** Not trained for {interval}")
    with s2:
        if meta.get("trained_at"):
            try:
                st.caption(f"Last trained: **{utc_iso_to_et_str(meta['trained_at'], '%Y-%m-%d %I:%M %p ET')}**")
            except Exception:
                pass
        if meta.get("horizon_minutes"):
            st.caption(f"Horizon: **{meta['horizon_bars']} bars ({meta['horizon_minutes']} min)**")

    st.info(
        f"Intraday history is capped at ~{INTERVAL_SPECS[interval]['max_period']} by the data "
        "provider, so this model sees far less regime variety than the daily one and goes "
        "stale faster. Retrain every few days.",
        icon="ℹ️",
    )
    st.markdown("---")

    if train_btn:
        logger.info(f"[trading] intraday train pressed for {ticker} {interval}")
        with st.spinner(f"Training {interval} model for {ticker}..."):
            result = train_intraday_model(ticker, interval)

        if result.get("error"):
            logger.warning(f"[trading] intraday training failed for {ticker} {interval}: {result['error']}")
            st.error(f"Training failed: {result['error']}")
            return

        acc = result["directional_accuracy"]
        trade = result["tradeability"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Directional Accuracy", f"{acc * 100:.1f}%", f"±{result['accuracy_std'] * 100:.1f}%")
        m2.metric("Horizon", f"{result['horizon_bars']} bars", f"{result['horizon_minutes']} min")
        m3.metric("Neutral Band", f"±{result['threshold_pct']:.3f}%")
        m4.metric("Training Samples", f"{result['n_train']:,}")

        if result["is_reliable"]:
            st.success(f"Walk-forward: {result['reliability_reason']}")
        else:
            st.warning(f"Walk-forward: {result['reliability_reason']}")

        # Accuracy alone is misleading at intraday horizons — show the cost math.
        if trade["is_tradeable"]:
            st.success(
                f"**After costs:** net edge {trade['net_edge_pct']:+.4f}% per trade "
                f"(avg move {trade['avg_move_pct']:.3f}%, breakeven accuracy "
                f"{trade['breakeven_accuracy'] * 100:.1f}%)."
            )
        else:
            st.error(
                f"**Not tradeable after costs.** Net edge {trade['net_edge_pct']:+.4f}% per trade. "
                f"This model needs {trade['breakeven_accuracy'] * 100:.1f}% accuracy to break even "
                f"against a {trade['round_trip_cost_pct']:.2f}% round trip, and it scores "
                f"{acc * 100:.1f}%. A statistically real edge can still lose money."
            )

        if result.get("session_mask_dropped"):
            st.caption(
                f"{result['session_mask_dropped']:,} bars excluded because their forward "
                "window crossed the session close."
            )
        with st.expander("Label search results", expanded=False):
            st.dataframe(pd.DataFrame(result["label_search"]), hide_index=True, width="stretch")

    if predict_btn:
        logger.info(f"[trading] intraday predict pressed for {ticker} {interval}")
        with st.spinner(f"Predicting {interval} direction for {ticker}..."):
            result = predict_intraday(ticker, interval)

        if result.get("error"):
            logger.warning(f"[trading] intraday predict failed for {ticker} {interval}: {result['error']}")
            st.error(result["error"])
            return

        if result.get("duplicate_of"):
            st.info(result.get("log_note", "Not logged: this bar already has a prediction."), icon="ℹ️")
        direction = result["direction"]
        icon = {"bullish": "🟢", "bearish": "🔴"}.get(direction, "⚪")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric(f"{icon} Direction", direction.upper(), f"Confidence: {result['confidence'].title()}")
        p2.metric("Bull Probability", f"{result['probability'] * 100:.0f}%", "Neutral zone: 45–55%")
        p3.metric("Horizon", f"{result['horizon_minutes']} min", f"{result['horizon_bars']} bars")
        p4.metric("Model Accuracy", f"{result['model_accuracy'] * 100:.1f}%")

        trade = result["tradeability"]
        if not trade["is_tradeable"]:
            st.warning(
                f"This model's edge does not survive costs (net {trade['net_edge_pct']:+.4f}% "
                f"per trade). Treat the signal as information, not a trade.",
                icon="⚠️",
            )
        st.caption(
            f"Signal from the {result['bar_timestamp']} bar at "
            f"{result['price_at_prediction']:.2f} · neutral band ±{result['threshold_pct']:.3f}%"
        )

        _render_intraday_exit_plan(result, interval)
        log_activity("intraday_prediction_generated", ticker, result)

    st.markdown("---")
    st.markdown(f"#### Prediction History — {ticker} ({interval})")
    hist = get_intraday_prediction_history(ticker, interval)
    if hist.empty:
        st.info("No intraday predictions logged yet for this ticker and interval.")
    else:
        resolved = hist[hist["correct"].notna()]
        if not resolved.empty:
            hit_rate = resolved["correct"].astype(bool).mean() * 100
            h1, h2 = st.columns(2)
            h1.metric("Logged Predictions", len(hist))
            h2.metric("Resolved Hit Rate", f"{hit_rate:.1f}%", f"{len(resolved)} resolved")
        else:
            st.caption(
                f"{len(hist)} logged · none resolved yet — a prediction resolves once its "
                "horizon elapses within the same session."
            )
        display = hist.copy()
        display["date"] = display["date"].dt.tz_convert(MARKET_TZ).dt.strftime("%Y-%m-%d %I:%M %p ET")
        # Rendered as a raw boolean, "correct" shows as a checkbox, and a
        # still-pending prediction (None) has no glyph of its own — it would
        # render as an empty box indistinguishable from an incorrect call.
        # Explicit text instead: pending, correct, and incorrect are three
        # different states and should look like three different things.
        display["actual_outcome"] = display["actual_outcome"].map(_format_outcome_label)
        neutral_col = (
            display["neutral_outcome"] if "neutral_outcome" in display.columns
            else pd.Series([False] * len(display), index=display.index)
        )
        display["correct"] = [
            _format_correct_label(d, c, has_price=pd.notna(p), neutral_outcome=bool(nf) if pd.notna(nf) else False)
            for d, c, p, nf in zip(
                display["direction"], display["correct"],
                display["price_at_prediction"], neutral_col,
            )
        ]
        if "neutral_outcome" in display.columns:
            display = display.drop(columns=["neutral_outcome"])
        display = display.drop(columns=["price_at_prediction"])
        display = display.rename(columns={
            "date": "Date", "direction": "Direction", "probability": "Probability",
            "confidence": "Confidence", "horizon_minutes": "Horizon (min)",
            "actual_outcome": "Actual Outcome", "correct": "Correct",
        })
        st.dataframe(display, hide_index=True, width="stretch")


def _render_intraday_exit_plan(result: dict, interval: str):
    """
    The exit half of an intraday signal (Roadmap Items 2A + 2B).

    Two things the app used to leave implicit:

    1. **When the signal expires.** resolve_intraday_predictions() grades this
       call against the close exactly `horizon_bars` bars later. The model has
       validated evidence about that window and none about the bar after it, so
       the horizon is not a suggestion — it is the edge of the evidence.
    2. **A stop scaled to that window.** The Day Trading card's 1.5 x daily ATR
       stop is a swing-scale stop; against a 75-minute horizon it would never be
       touched, making any R:R computed from it meaningless.
    """
    from analysis.horizon_clock import describe_remaining, intraday_expiry
    from analysis.intraday_prediction import INTERVAL_SPECS
    from analysis.risk import horizon_stop

    st.markdown("##### Exit plan")

    interval_minutes = INTERVAL_SPECS[interval]["minutes"]
    clock = intraday_expiry(
        result.get("bar_timestamp"), result.get("horizon_minutes") or 0, interval_minutes,
    )

    price = result.get("price_at_prediction")
    direction = result.get("direction", "neutral")
    avg_move_pct = (result.get("tradeability") or {}).get("avg_move_pct")
    stop = horizon_stop(price, avg_move_pct, direction=direction) if price and avg_move_pct else {}

    e1, e2, e3 = st.columns(3)
    if clock["expires_at_str"]:
        e1.metric(
            "Signal expires", clock["expires_at_str"].split(" ", 1)[1],
            describe_remaining(clock["minutes_remaining"]),
            delta_color="off",
        )
    else:
        e1.metric("Signal expires", "—", "no bar timestamp")

    if stop:
        e2.metric(
            "Horizon stop", f"${stop['stop_price']:.2f}",
            f"{stop['stop_pct']:.2f}% away", delta_color="off",
        )
        # Target at 1R against the horizon stop. Deliberately not a bigger
        # multiple: the model predicts direction over a fixed window, so there is
        # no evidence supporting a target the horizon cannot reach.
        target = (
            price + stop["distance"] if direction in ("bullish",) else price - stop["distance"]
        )
        e3.metric("1R target", f"${target:.2f}", "1:1 within the horizon", delta_color="off")
    else:
        e2.metric("Horizon stop", "—", "no volatility anchor")

    if clock["crosses_session_close"]:
        st.error(
            "This signal's horizon runs past the 4:00 PM close. It will never be graded — "
            "forward returns that span the overnight gap were excluded from training, so "
            "resolve_intraday_predictions() skips it permanently. Not a tradeable signal.",
            icon="🚫",
        )
    elif clock["is_expired"]:
        st.warning(
            f"Already past its horizon ({describe_remaining(clock['minutes_remaining'])}). "
            "Generate a fresh prediction rather than acting on this one.",
            icon="⌛",
        )

    if stop:
        st.caption(
            f"Stop basis: {stop['basis']} — not the daily ATR, which is a swing-scale "
            f"stop and would sit far outside a {result.get('horizon_minutes')}-minute window. "
            f"Flat by {clock['expires_at_str'] or 'the horizon'} either way: past that point "
            "the model has no validated edge."
        )
