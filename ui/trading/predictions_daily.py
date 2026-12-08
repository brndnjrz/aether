"""
Trading Desk: daily ML predictions (prediction card, history, model performance).

Split out of pages/trading.py unchanged. Streamlit UI code; analysis logic stays in analysis/.
"""
import logging
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime
from data.price_data import get_price_history
from analysis.indicators import calculate_indicators
from analysis.price_projection import simulate_price_path
from config.tz import now_et
from config.tz import utc_iso_to_et_str
from config.tz import MARKET_TZ
from portfolio.activity_log import log_activity
from ui.trading.common import (
    FEATURE_DISPLAY_NAMES,
    SIGNAL_CONFIG,
    _ML_AVAILABLE,
    check_all_retrain_triggers,
    evaluate_model,
    get_prediction_history,
    predict,
    train_model,
)

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════
# ── ML Predictions ───────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════

def _model_exists(ticker: str) -> bool:
    from analysis.ml_prediction import _rf_path, _xgb_path

    return _xgb_path(ticker).exists() and _rf_path(ticker).exists()


def _trained_at_str(ticker: str) -> str | None:
    import analysis.ml_prediction as mp

    # Read the storage dir at call time (not import time) so it follows mp's setting.
    acc_path = mp._STORAGE_DIR / f"{ticker.upper()}_accuracy.json"
    if not acc_path.exists():
        xgb_path = mp._xgb_path(ticker)
        if not xgb_path.exists():
            return None
        try:
            mtime = xgb_path.stat().st_mtime
            dt = datetime.fromtimestamp(mtime, tz=MARKET_TZ)
            return dt.strftime("%Y-%m-%d %I:%M %p ET")
        except Exception:
            return None
    try:
        import json as _json
        with open(acc_path) as f:
            data = _json.load(f)
        ts = data.get("trained_at")
        if ts:
            return utc_iso_to_et_str(ts, "%Y-%m-%d %I:%M %p ET")
    except Exception:
        pass
    return None


def _load_pred_df(ticker: str, period: str = "2y") -> pd.DataFrame | None:
    raw = get_price_history(ticker, period=period)
    if raw is None or raw.empty:
        return None
    return calculate_indicators(raw)


# Every session_state key for a computed result carries the ET date. Without
# it, a browser tab left open overnight kept showing yesterday's prediction
# card, evaluation and backtest as if they were current.
def _today_key() -> str:
    return now_et().date().isoformat()


def _cache_key(ticker: str) -> str:
    return f"ml_prediction_{ticker.upper()}_{_today_key()}"


def _eval_cache_key(ticker: str) -> str:
    return f"ml_eval_{ticker.upper()}_{_today_key()}"


def _price_path_cache_key(ticker: str) -> str:
    return f"ml_price_path_{ticker.upper()}_{_today_key()}"


def _render_prediction_card(result: dict):
    # A repeat prediction from an already-logged bar is shown but not saved.
    if result.get("duplicate_of"):
        st.info(result.get("log_note", "Not logged: this bar already has a prediction."), icon="ℹ️")
    direction = result.get("direction", "neutral").upper()
    bull_prob = result.get("probability", 0.50)
    confidence = result.get("confidence", "low").upper()
    val_acc = result.get("model_accuracy") or 0.0
    exp_move = result.get("expected_move_pct")
    horizon_days = result.get("horizon_days") or 5
    retrain = result.get("retrain_overdue", False)

    if confidence == "MEDIUM":
        confidence = "MODERATE"

    cfg = SIGNAL_CONFIG.get(direction, SIGNAL_CONFIG["NEUTRAL"])
    icon = cfg["icon"]

    if retrain:
        st.warning("Model is more than 30 days old. Click **Train / Update Model** to refresh.", icon="⏰")

    # Meta filter verdict, above the gauge. It does not alter the direction or
    # probability below — a second model judges whether this primary call is one
    # the primary is historically reliable on, given the same market state. Only
    # rendered when a filter is actually deployed; the common case is that the
    # filter failed to beat take-every-signal and none exists.
    meta_prob = result.get("meta_probability")
    if meta_prob is not None:
        if result.get("meta_take"):
            st.success(
                f"**Meta filter: take this one.** Rates it {meta_prob:.0%} likely to be "
                "a correct call.",
                icon="✅",
            )
        else:
            st.warning(
                f"**Meta filter: skip this one.** Rates it only {meta_prob:.0%} likely "
                "to be a correct call — the primary model is historically unreliable in "
                "conditions like these. The direction below is unchanged; this is a "
                "judgement about whether to act on it.",
                icon="🚫",
            )

    gauge_pct = bull_prob * 100

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(gauge_pct, 1),
        number={"suffix": "%", "font": {"size": 40, "color": cfg["color"]}},
        delta={"reference": 50, "relative": False, "increasing": {"color": "#26a69a"}, "decreasing": {"color": "#ef5350"}, "font": {"size": 18}},
        gauge={
            "axis": {
                "range": [35, 65],
                "tickvals": [35, 40, 45, 50, 55, 60, 65],
                "ticktext": ["35%", "40%", "45%", "50%", "55%", "60%", "65%"],
                "tickfont": {"size": 11, "color": "#aaa"},
            },
            "bar": {"color": cfg["gauge_color"], "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            # Shaded bands must match predict()'s actual dead-band of
            # [0.45, 0.55] (ml_prediction.py). They previously showed 47-53,
            # so a 46% reading rendered inside a red "bearish" band while the
            # model itself was calling it NEUTRAL.
            "steps": [
                {"range": [35, 40], "color": "rgba(239,83,80,0.35)"},
                {"range": [40, 45], "color": "rgba(239,83,80,0.15)"},
                {"range": [45, 55], "color": "rgba(158,158,158,0.15)"},
                {"range": [55, 60], "color": "rgba(38,166,154,0.15)"},
                {"range": [60, 65], "color": "rgba(38,166,154,0.35)"},
            ],
            "threshold": {"line": {"color": "#ffffff", "width": 3}, "thickness": 0.75, "value": gauge_pct},
        },
        title={
            "text": f"<b>{icon} {direction}</b><br><span style='font-size:14px;color:#aaa'>Bullish Probability</span>",
            "font": {"size": 22, "color": cfg["color"]},
        },
    ))
    fig_gauge.update_layout(template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=320, margin=dict(l=20, r=20, t=20, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")

    col_gauge, col_stats = st.columns([1, 1])

    with col_gauge:
        st.plotly_chart(fig_gauge, width="stretch")
        st.caption("Neutral zone: 45–55% — no directional call issued. Shown on a 35–65% axis so the display never implies more precision than the model supports.")

    with col_stats:
        st.markdown("#### Signal Details")
        conf_badge_class = {"HIGH": "aeth-badge--bull", "MODERATE": "aeth-badge--warn", "LOW": "aeth-badge--neutral"}.get(confidence, "aeth-badge--neutral")
        st.markdown(
            f'<span class="aeth-badge {conf_badge_class}">Confidence: {confidence}</span>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        if exp_move is not None:
            move_sign = "+" if exp_move >= 0 else ""
            st.metric(label=f"Expected {horizon_days}-Day Move", value=f"{move_sign}{exp_move:.1f}%",
                     help=f"Median {horizon_days}-day return observed in historical setups where model also predicted this direction. Not a price target.")
        else:
            st.metric(f"Expected {horizon_days}-Day Move", "N/A", help="Requires sufficient validation data.")

        st.markdown("---")
        st.metric(label="Walk-Forward Accuracy", value=f"{val_acc * 100:.1f}%",
                 delta=f"{(val_acc - 0.50) * 100:+.1f}% vs coin flip",
                 help="Mean directional accuracy across out-of-sample walk-forward folds.")

        trained_at = result.get("last_trained")
        if trained_at:
            try:
                st.caption(f"Model trained: {utc_iso_to_et_str(trained_at, '%Y-%m-%d %I:%M %p ET')}")
            except Exception:
                st.caption(f"Model trained: {trained_at}")

    edge_pct = (val_acc - 0.50) * 100
    st.info(
        f"Model edge: **+{edge_pct:.1f}%** above the coin-flip baseline "
        f"({val_acc * 100:.1f}% accuracy vs 50.0% random). "
        "This signal has a small, real edge — not a certainty. "
        "Do not size this position larger than your standard allocation.",
        icon="📊",
    )


def _render_price_path(price_path: dict):
    days = price_path["days"]
    current_price = price_path["current_price"]
    daily_vol = price_path["daily_volatility_pct"]
    n_sims = price_path["n_sims"]

    x_days = [0] + [d["day"] for d in days]
    close_median = [current_price] + [d["close_median"] for d in days]
    close_p25 = [current_price] + [d["close_p25"] for d in days]
    close_p75 = [current_price] + [d["close_p75"] for d in days]
    open_median = [None] + [d["open_median"] for d in days]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_days + x_days[::-1], y=close_p75 + close_p25[::-1],
        fill="toself", fillcolor="rgba(38,166,154,0.15)",
        line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip",
        name="25th–75th percentile (Close)",
    ))
    fig.add_trace(go.Scatter(
        x=x_days, y=close_median, mode="lines+markers", name="Median Close",
        line=dict(color="#26a69a", width=2), marker=dict(size=6),
        hovertemplate="Day %{x}<br>Median close: $%{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x_days, y=open_median, mode="markers", name="Median Open",
        marker=dict(size=8, symbol="diamond", color="#ffb74d"),
        hovertemplate="Day %{x}<br>Median open: $%{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=340, margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="Trading days ahead", dtick=1, gridcolor="rgba(255,255,255,0.07)"),
        yaxis=dict(title="Price ($)", gridcolor="rgba(255,255,255,0.04)"),
        legend=dict(orientation="h", y=1.15, font=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,17,27,0.6)" if st.context.theme.type == "dark" else "rgba(255,255,255,0.6)",
    )
    st.plotly_chart(fig, width="stretch")

    table_df = pd.DataFrame([
        {
            "Day": f"+{d['day']}",
            "Open (25–75%)": f"${d['open_p25']:.2f} – ${d['open_p75']:.2f}",
            "Open (median)": f"${d['open_median']:.2f}",
            "Close (25–75%)": f"${d['close_p25']:.2f} – ${d['close_p75']:.2f}",
            "Close (median)": f"${d['close_median']:.2f}",
        }
        for d in days
    ])
    st.dataframe(table_df, hide_index=True, width="stretch")

    st.caption(
        f"Simulated via {n_sims:,} Monte Carlo paths seeded with this stock's own 21-day "
        f"realized volatility ({daily_vol:.2f}% daily) and the direction model's own bias as "
        "drift. This is a probability band, not a price forecast — a meaningful share of actual "
        "outcomes should land outside the shown 25th–75th percentile range. Overnight opens use "
        "a simplified reduced-volatility gap assumption, not a fitted gap distribution."
    )


def _render_feature_importance(top_features):
    if not top_features:
        st.caption("Feature importance not available for this prediction.")
        return

    if isinstance(top_features, dict):
        df_feat = pd.DataFrame([{"feature": k, "importance": v} for k, v in top_features.items()])
    else:
        df_feat = pd.DataFrame(top_features)

    if "feature" not in df_feat.columns or "importance" not in df_feat.columns:
        st.caption("Feature importance data format unexpected.")
        return

    df_feat["display_name"] = df_feat["feature"].map(FEATURE_DISPLAY_NAMES).fillna(df_feat["feature"])
    df_feat = df_feat.sort_values("importance", ascending=True)

    max_imp = df_feat["importance"].max()
    bar_colors = [
        "#26a69a" if v >= max_imp * 0.7 else ("#2196f3" if v >= max_imp * 0.4 else "#78909c")
        for v in df_feat["importance"]
    ]

    fig = go.Figure(go.Bar(
        x=df_feat["importance"], y=df_feat["display_name"], orientation="h",
        marker_color=bar_colors,
        text=[f"{v:.4f}" for v in df_feat["importance"]],
        textposition="outside", textfont={"size": 11, "color": "#ccc"},
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="What Drove This Prediction", font=dict(size=16, color="#e0e0e0")),
        template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=max(280, len(df_feat) * 44),
        margin=dict(l=10, r=80, t=50, b=10),
        xaxis=dict(title="Importance Score (XGBoost Gain)", title_font=dict(size=12), gridcolor="rgba(255,255,255,0.07)"),
        yaxis=dict(title="", tickfont=dict(size=12), gridcolor="rgba(255,255,255,0.04)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,17,27,0.6)" if st.context.theme.type == "dark" else "rgba(255,255,255,0.6)",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Importance = average gain when a feature is used in a split. "
        "Higher means that feature contributed more decision weight to this prediction. "
        "Feature rankings can shift across training runs — large changes indicate regime sensitivity."
    )


def _render_model_performance(eval_result: dict, ticker: str):
    if not eval_result or eval_result.get("error"):
        err = eval_result.get("error", "Evaluation not available.") if eval_result else "Evaluation not available."
        st.warning(f"Model evaluation unavailable: {err}")
        return

    dir_acc = eval_result.get("directional_accuracy") or 0.0
    acc_std = eval_result.get("accuracy_std") or 0.0
    auc = eval_result.get("mean_auc") or 0.0
    sharpe = eval_result.get("sharpe_of_signals")
    n_preds = eval_result.get("n_validation_samples") or 0
    n_samples = eval_result.get("n_training_samples") or 0
    reliable = eval_result.get("is_reliable", False)
    reason = eval_result.get("reliability_reason", "")
    balance = eval_result.get("class_balance", {})

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### Performance Metrics")
        rel_icon = "✅" if reliable else "⚠️"
        rel_badge_class = "aeth-badge--bull" if reliable else "aeth-badge--warn"
        st.markdown(
            f'<span class="aeth-badge {rel_badge_class}">{rel_icon} {"Reliable" if reliable else "Unreliable"}</span>',
            unsafe_allow_html=True,
        )
        if reason:
            st.caption(reason)
        st.markdown("")

        m1, m2 = st.columns(2)
        # Edge is measured against the naive always-one-way baseline, not a flat
        # 50%. After the neutral band drops small moves, drift puts the majority
        # class at 54-60% on a trending ticker, so "accuracy - 50%" reported a
        # healthy edge for models that were losing to a constant guess.
        baseline = eval_result.get("baseline_accuracy")
        if baseline:
            m1.metric(
                "Directional Accuracy", f"{dir_acc * 100:.1f}%",
                delta=f"{(dir_acc - baseline) * 100:+.1f}% vs baseline",
                help=(
                    f"Baseline {baseline * 100:.1f}% = always predicting the more common "
                    "direction on this ticker's labels. That, not 50%, is what the model "
                    "has to beat to be worth trading."
                ),
            )
        else:
            m1.metric(
                "Directional Accuracy", f"{dir_acc * 100:.1f}%",
                help="Retrain this model to record its naive baseline for comparison.",
            )
        m2.metric("ROC-AUC", f"{auc:.3f}", delta=f"{(auc - 0.5):.3f} above random")
        m3, m4 = st.columns(2)
        m3.metric("Total Predictions", f"{n_preds:,}", help="Out-of-sample events across all WF folds")
        m4.metric("Training Samples", f"{n_samples:,}", help="Labelled rows after neutral zone removal")
        if sharpe is not None:
            m5, m6 = st.columns(2)
            m5.metric("Signal Sharpe (IS)", f"{sharpe:.2f}",
                     delta=(f"{sharpe:+.2f}" if abs(sharpe) < 5 else "capped"),
                     help="In-sample Sharpe — optimistic. Use for sanity check only, not for live sizing.")
            m6.metric("Accuracy Std", f"{acc_std * 100:.1f}%", help="< 8% = stable across regimes")

        if balance:
            st.markdown("---")
            st.markdown("**Class Balance**")
            bull_pct = balance.get("bull_pct", 50)
            bear_pct = balance.get("bear_pct", 50)
            n_bull = balance.get("n_bullish", 0)
            n_bear = balance.get("n_bearish", 0)
            if balance.get("imbalance_flag", False):
                st.warning(f"Imbalanced classes detected: {bull_pct:.0f}% bullish / {bear_pct:.0f}% bearish. scale_pos_weight has been adjusted.")
            else:
                st.caption(f"Balanced: {bull_pct:.0f}% bullish ({n_bull:,}) / {bear_pct:.0f}% bearish ({n_bear:,})")

    with col2:
        st.markdown("#### Forward Verification")
        st.caption(
            "Walk-forward accuracy (left) is measured on held-out historical data. "
            "This is measured on live predictions actually logged for this ticker, "
            "graded once each one's horizon has elapsed — the real-world check."
        )
        total_preds = eval_result.get("total_predictions") or 0
        last_n_acc = eval_result.get("last_n_accuracy")
        by_conf = eval_result.get("win_rate_by_confidence") or {}

        if last_n_acc is None and not by_conf:
            st.info(
                f"{total_preds} prediction(s) logged for {ticker} so far — need at least 5 "
                "resolved (horizon elapsed) before a forward-verified hit rate shows here."
            )
        else:
            if last_n_acc is not None:
                st.metric(
                    "Recent Hit Rate", f"{last_n_acc * 100:.1f}%",
                    help="Directional hit rate over the most recently resolved predictions (up to the last 20).",
                )
            if by_conf:
                st.markdown("**Hit rate by confidence**")
                conf_df = pd.DataFrame([
                    {"Confidence": lvl.title(), "Hit Rate": f"{v * 100:.1f}%"}
                    for lvl, v in by_conf.items()
                ])
                st.dataframe(conf_df, hide_index=True, width="stretch")


def _format_correct_label(
    direction: str,
    correct,
    has_price: bool = True,
    neutral_outcome=False,
) -> str:
    """
    `correct` is True/False/None. Rendered as a raw boolean, Streamlit shows
    it as a checkbox — and a still-pending prediction (None) has no glyph of
    its own, so it renders as an empty box indistinguishable from an
    incorrect call. Explicit text removes that ambiguity.

    Six states, six distinct labels:
    - not graded: neutral predictions are never resolved by design
      (resolve_predictions() excludes them, matching how training excludes
      the neutral class)
    - flat outcome: the prediction had a direction and the horizon elapsed, but
      the realized move landed inside the model's neutral band. Training drops
      those rows before validation, so scoring them here would measure a
      different population than trained accuracy claims. Excluded, never
      graded — and crucially NOT pending: no amount of waiting changes it.
      This is the majority of intraday rows at 5m/15m, where the band is wider
      than the typical move, so labelling them "Pending" implied 20-24 results
      per interval were still coming when none were.
    - no baseline price: resolve_predictions() requires price_at_prediction
      to compute a real outcome — some predictions logged before that field
      existed have none, and can never resolve no matter how much time
      passes. Without this check they'd show "Pending" forever, which
      wrongly implies a result is still coming.
    - pending: still within its horizon — will resolve once enough trading
      days/bars have elapsed
    - correct / incorrect: resolved
    """
    if pd.isna(correct):
        if str(direction).lower() == "neutral":
            return "— (not graded)"
        if bool(neutral_outcome) is True:
            return "➖ Flat (excluded)"
        if not has_price:
            return "— (no baseline price)"
        return "⏳ Pending"
    return "✅ Correct" if bool(correct) else "❌ Incorrect"


def _format_outcome_label(actual_outcome) -> str:
    if pd.isna(actual_outcome):
        return "—"
    return f"{float(actual_outcome):+.2f}%"



def _render_prediction_history(ticker: str):
    hist_df = get_prediction_history(ticker)

    if hist_df.empty:
        st.info("No prediction history yet for this ticker. Generate a prediction to start tracking.")
        return

    hist_df = hist_df.dropna(subset=["date"])
    if hist_df.empty:
        st.info("No prediction history yet for this ticker. Generate a prediction to start tracking.")
        return

    # Forward-verified hit rate — over the FULL history, not the month/year
    # window below, so it reads as "does this model actually work" rather
    # than resetting to nothing whenever the filter lands on a quiet month.
    resolved = hist_df[hist_df["correct"].notna()]
    if not resolved.empty:
        hit_rate = resolved["correct"].astype(bool).mean() * 100
        h1, h2 = st.columns(2)
        h1.metric("Logged Predictions", len(hist_df))
        h2.metric("Resolved Hit Rate", f"{hit_rate:.1f}%", f"{len(resolved)} resolved")
    else:
        st.caption(
            f"{len(hist_df)} logged · none resolved yet — a prediction resolves once its "
            "horizon (in trading days) has elapsed."
        )

    # Year/month filter — defaults to the current month. Plotly's autorange on
    # a date axis with sparse/clustered points (a new ticker with only a
    # handful of logged predictions) can blow out to a multi-decade span, so
    # we always pick an explicit window rather than relying on autorange.
    dates_et = hist_df["date"].dt.tz_convert(MARKET_TZ)
    today_et = now_et()
    years_available = sorted(set(dates_et.dt.year.tolist()) | {today_et.year}, reverse=True)
    month_names = ["All Months", "January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]

    col_year, col_month = st.columns(2)
    with col_year:
        year_sel = st.selectbox(
            "Year", years_available, index=years_available.index(today_et.year), key=f"pred_hist_year_{ticker}"
        )
    with col_month:
        month_sel = st.selectbox(
            "Month", month_names, index=today_et.month, key=f"pred_hist_month_{ticker}"
        )

    mask = dates_et.dt.year == year_sel
    if month_sel != "All Months":
        mask &= dates_et.dt.month == month_names.index(month_sel)
    window_df = hist_df[mask].sort_values("date", ascending=False)
    window_label = f"{month_sel} {year_sel}" if month_sel != "All Months" else str(year_sel)

    if window_df.empty:
        st.caption(f"No predictions logged in {window_label}.")
        return

    st.markdown("#### Prediction Signal History")
    if len(window_df) >= 2:
        plot_df = window_df.sort_values("date")
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(
            x=plot_df["date"], y=(plot_df["probability"] * 100).round(1),
            mode="lines+markers", name="Bull Probability %",
            line=dict(color="#2196f3", width=2), marker=dict(size=5),
            hovertemplate="<b>%{x|%Y-%m-%d %H:%M}</b><br>Bull prob: %{y:.1f}%<extra></extra>",
        ))

        signal_colors = {"bullish": "#26a69a", "bearish": "#ef5350", "neutral": "#9e9e9e"}
        for sig, grp in plot_df.groupby("direction"):
            fig_hist.add_trace(go.Scatter(
                x=grp["date"], y=(grp["probability"] * 100).round(1), mode="markers", name=sig.upper(),
                marker=dict(size=10, color=signal_colors.get(sig, "#9e9e9e"), symbol="circle", line=dict(width=1, color="white")),
                hovertemplate=f"<b>{sig.upper()}</b><br>%{{x|%Y-%m-%d %H:%M}}<br>Prob: %{{y:.1f}}%<extra></extra>",
                showlegend=True,
            ))

        fig_hist.add_hline(y=50, line_dash="dot", line_color="rgba(158,158,158,0.5)")
        fig_hist.add_hrect(y0=45, y1=55, fillcolor="rgba(158,158,158,0.08)", line_width=0, annotation_text="Neutral zone")

        if month_sel != "All Months":
            range_start = pd.Timestamp(year=year_sel, month=month_names.index(month_sel), day=1, tz=MARKET_TZ)
        else:
            range_start = pd.Timestamp(year=year_sel, month=1, day=1, tz=MARKET_TZ)
        range_end = range_start + pd.DateOffset(months=1 if month_sel != "All Months" else 12) - pd.Timedelta(seconds=1)

        fig_hist.update_layout(
            template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", height=260, margin=dict(l=0, r=0, t=10, b=0),
            yaxis=dict(title="Bull Probability %", range=[33, 67], gridcolor="rgba(255,255,255,0.07)"),
            xaxis=dict(title="", gridcolor="rgba(255,255,255,0.04)", range=[range_start, range_end]),
            legend=dict(orientation="h", y=1.1, font=dict(size=11)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,17,27,0.6)" if st.context.theme.type == "dark" else "rgba(255,255,255,0.6)",
        )
        st.plotly_chart(fig_hist, width="stretch")
    else:
        st.caption(f"Only 1 prediction logged in {window_label} — not enough points yet to chart.")

    st.markdown(f"#### Predictions — {window_label}")

    display_df = window_df.head(15).copy()

    if "date" in display_df.columns:
        display_df["Date"] = (
            pd.to_datetime(display_df["date"], utc=True)
            .dt.tz_convert(MARKET_TZ)
            .dt.strftime("%Y-%m-%d %I:%M %p ET")
        )
    else:
        display_df["Date"] = "N/A"

    if "probability" in display_df.columns:
        display_df["Probability"] = (display_df["probability"] * 100).map("{:.1f}%".format)
    else:
        display_df["Probability"] = "N/A"

    if "model_accuracy" in display_df.columns:
        display_df["Model Acc"] = display_df["model_accuracy"].map(lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "N/A")
    else:
        display_df["Model Acc"] = "N/A"

    if "expected_move_pct" in display_df.columns:
        display_df["Exp Move"] = display_df["expected_move_pct"].map(lambda v: f"{v:+.1f}%" if pd.notna(v) and v is not None else "—")
    else:
        display_df["Exp Move"] = "—"

    if "direction" in display_df.columns:
        display_df["direction_display"] = display_df["direction"].str.upper()
    else:
        display_df["direction_display"] = "N/A"

    if "actual_outcome" in display_df.columns:
        display_df["Actual Outcome"] = display_df["actual_outcome"].map(_format_outcome_label)
    else:
        display_df["Actual Outcome"] = "—"

    if "correct" in display_df.columns:
        has_price_col = display_df["price_at_prediction"] if "price_at_prediction" in display_df.columns else pd.Series([True] * len(display_df), index=display_df.index)
        neutral_col = (
            display_df["neutral_outcome"] if "neutral_outcome" in display_df.columns
            else pd.Series([False] * len(display_df), index=display_df.index)
        )
        display_df["Correct"] = [
            _format_correct_label(d, c, has_price=pd.notna(p), neutral_outcome=bool(nf) if pd.notna(nf) else False)
            for d, c, p, nf in zip(
                display_df["direction"], display_df["correct"], has_price_col, neutral_col,
            )
        ]
    else:
        display_df["Correct"] = "—"

    cols_to_show = ["Date", "direction_display", "Probability", "confidence", "Exp Move", "Model Acc", "Actual Outcome", "Correct"]
    available_cols = [c for c in cols_to_show if c in display_df.columns]
    table_df = display_df[available_cols].rename(columns={"direction_display": "Direction", "confidence": "Confidence"})

    def _style_signal_row(row):
        direction = row.get("Direction", "NEUTRAL")
        if direction == "BULLISH":
            bg = "background-color: rgba(38, 166, 154, 0.10)"
        elif direction == "BEARISH":
            bg = "background-color: rgba(239, 83, 80, 0.10)"
        else:
            bg = "background-color: rgba(158, 158, 158, 0.06)"
        return [bg] * len(row)

    styled = table_df.style.apply(_style_signal_row, axis=1)
    st.dataframe(styled, width="stretch", hide_index=True)

    total = len(window_df)
    bull_count = (window_df["direction"].str.lower() == "bullish").sum() if "direction" in window_df else 0
    bear_count = (window_df["direction"].str.lower() == "bearish").sum() if "direction" in window_df else 0
    neut_count = total - bull_count - bear_count
    st.caption(
        f"Predictions logged in {window_label}: **{total}** — "
        f"Bullish: **{bull_count}** | Bearish: **{bear_count}** | Neutral: **{neut_count}**"
    )


def _render_predictions_disclaimer():
    st.markdown("---")
    st.markdown(
        """
        <div class="aeth-disclaimer">
        <strong class="aeth-disclaimer__title">Important Disclaimer</strong>
        This ML signal predicts price direction over an automatically-selected horizon
        (3, 5, or 10 trading days, chosen per ticker for the best walk-forward accuracy) with a
        modest edge (typically 52–58% accuracy).
        It cannot predict news events, earnings surprises, or macro regime changes.
        Past walk-forward accuracy is <b>not</b> a guarantee of future performance.
        The probability gauge is drawn on a 35–65% axis so the display never implies
        more precision than the model supports — the underlying probability itself is
        not clipped, and a reading outside that range is what the HIGH confidence
        tier is defined by.<br><br>
        <b>This output is for research purposes only.</b>
        Position sizing decisions should use the Risk page — not this signal alone.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _acc_with_n(h: dict) -> str:
    """Live accuracy is meaningless without its sample size, so they render together."""
    acc, n = h["live_accuracy"], h["n_resolved"] or 0
    if acc is None:
        return f"— ({n})"
    return f"{acc * 100:.1f}% ({n})"


_SIGNAL_LABELS = {
    "vwap_direction": "VWAP",
    "momentum_direction": "Momentum",
    "trend_direction": "Trend Alignment",
}


def _render_signal_weights(ticker: str, signal_state: dict, *,
                           bull_votes: int, bear_votes: int, n_signals: int):
    """
    Which signals have actually predicted direction, fitted from logged history
    (Roadmap Item 10).

    Deliberately refuses to show anything weight-shaped until there are enough
    resolved events to fit — below that it shows the vote count the trade card
    already computes, and says why. Inventing a weighting like
    "Trend 35% / Momentum 20%" would read as measured when nothing produced it.
    """
    from analysis.signal_attribution import (
        MIN_EVENTS_TO_FIT,
        SIGNAL_EVENT_TYPE,
        fit_signal_weights,
        parse_signal_events,
        resolve_signal_events,
        signal_contributions,
    )
    from portfolio.activity_log import get_events_by_type

    st.markdown("### Signal Weights")
    st.caption(
        "Fitted from your own logged Day Trading history — which signals actually "
        "led price, not a hand-assigned weighting."
    )

    vote_total = max(bull_votes, bear_votes)
    st.markdown(
        f"**Current vote:** {bull_votes} bullish / {bear_votes} bearish of "
        f"{n_signals} directional signals."
    )

    horizon_days = st.selectbox(
        "Label horizon (trading days)", [1, 2, 3], index=0, key="dt_weights_horizon",
        help=(
            "The activity log records what the signals said but never what happened, "
            "so the outcome is reconstructed from price action this many days out. "
            "Changing it changes what the weights mean."
        ),
    )

    if not st.button("Fit weights from logged history", key="dt_fit_weights"):
        st.caption(
            f"Needs at least {MIN_EVENTS_TO_FIT} logged **Analyze** clicks that have since "
            "resolved. Fitting reads the activity log and fetches price history to derive "
            "outcomes, so it runs on demand."
        )
        return

    with st.spinner("Reading logged signals and deriving outcomes…"):
        rows = get_events_by_type(SIGNAL_EVENT_TYPE, ticker=ticker)
        events = parse_signal_events(rows)
        resolved = resolve_signal_events(
            events,
            lambda t: _load_pred_df(t, period="2y"),
            horizon_days=int(horizon_days),
        )
        weights = fit_signal_weights(resolved)

    st.caption(
        f"{len(events)} logged Analyze click(s) for {ticker}; {len(resolved)} with an "
        f"elapsed {horizon_days}-day outcome."
    )

    if not weights["fitted"]:
        st.info(weights["reason"], icon="ℹ️")
        st.caption(
            "Until then the trade card's vote count above is the honest version — it is a "
            "count, and it does not pretend to be a weighting."
        )
        return

    coef_rows = [
        {
            "Signal": _SIGNAL_LABELS.get(f, f),
            "Fitted weight": f"{c:+.3f}",
            "Reads as": (
                "predicts direction" if c > 0.05
                else ("predicts the opposite" if c < -0.05 else "no information")
            ),
        }
        for f, c in sorted(
            weights["coefficients"].items(), key=lambda kv: abs(kv[1]), reverse=True,
        )
    ]
    st.dataframe(pd.DataFrame(coef_rows), hide_index=True, width="stretch")

    contrib = signal_contributions(weights, signal_state)
    if contrib and contrib["total_abs"] > 0:
        st.markdown("**What is driving the current read**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Signal": _SIGNAL_LABELS.get(f, f),
                    "Now": (signal_state.get(f) or "neutral").title(),
                    "Contribution": f"{v:+.3f}",
                    "Share": f"{contrib['shares_pct'][f]:.0f}%",
                }
                for f, v in sorted(
                    contrib["contributions"].items(), key=lambda kv: abs(kv[1]), reverse=True,
                )
            ]),
            hide_index=True, width="stretch",
        )
        st.caption(
            "Contributions are in log-odds; Share is each signal's fraction of the total "
            "**absolute** movement, so a signal pointing the other way shows a real share "
            "instead of silently cancelling out."
        )
    elif contrib:
        st.caption("Every signal currently reads neutral, so there is no contribution to split.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Events fitted", weights["n"])
    m2.metric("Base rate (up days)", f"{(weights['base_rate'] or 0) * 100:.0f}%")
    m3.metric("In-sample accuracy", f"{(weights['train_accuracy'] or 0) * 100:.0f}%")
    st.caption(
        f"**In-sample, and small.** {weights['n']} events over 3 features — treat the "
        "ordering of these weights as directional, not their magnitudes as precise. The "
        "outcome is reconstructed from price action rather than from trades you actually "
        "took, so this measures which signals led price on the days you happened to look. "
        "Linking real fills (Roadmap Item 12) is what would fix that."
    )


def _render_similar_setups(setups: dict, horizon_days: int, direction: str):
    """
    Every historical bar where this model made the same call, and what happened
    next (Roadmap Item 6).

    The search itself was already running inside `predict()` — `predicted_mask`
    finds exactly these bars in order to compute `expected_move_pct`, then
    discarded everything except the median. This shows the rest.

    In-sample: the model is scoring bars from its own training history, so the
    win rate is optimistic in the same way "Signal Sharpe (IS)" is. Said plainly
    below rather than buried.
    """
    st.markdown("## Similar Historical Setups")
    n = setups["n"]
    st.caption(
        f"{n} past bar(s) where this model also called **{direction.upper()}**, and the "
        f"{horizon_days}-day return that followed each one."
    )

    c1, c2, c3, c4 = st.columns(4)
    if setups["win_rate"] is not None:
        c1.metric("Win Rate", f"{setups['win_rate'] * 100:.1f}%", f"{n} setups")
    else:
        c1.metric("Win Rate", "—", f"only {n} setups")
    c2.metric("Median Return", f"{setups['median_pct']:+.2f}%")
    c3.metric("Mean Return", f"{setups['mean_pct']:+.2f}%")
    c4.metric("Middle 50%", f"{setups['p25_pct']:+.2f}% … {setups['p75_pct']:+.2f}%")

    w1, w2 = st.columns(2)
    w1.metric("Worst", f"{setups['worst_pct']:+.2f}%")
    w2.metric("Best", f"{setups['best_pct']:+.2f}%")

    returns = setups.get("returns_pct") or []
    if len(returns) >= 5:
        fig = go.Figure(go.Histogram(
            x=returns, nbinsx=min(30, max(8, len(returns) // 3)),
            marker_color="#42a5f5", opacity=0.85,
        ))
        fig.add_vline(x=0, line_color="#9e9e9e", line_dash="dash", line_width=1)
        fig.add_vline(
            x=setups["median_pct"], line_color="#26a69a", line_dash="dot",
            annotation_text=f"median {setups['median_pct']:+.2f}%",
        )
        fig.update_layout(
            template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white",
            height=260, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
            xaxis_title=f"{horizon_days}-day forward return (%)", yaxis_title="Setups",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")

    if setups["is_thin"]:
        st.warning(
            f"Only {n} comparable setups — too few for a win rate to mean anything. "
            f"The distribution is shown for shape, not as a probability.",
            icon="⚠️",
        )
    st.caption(
        "**In-sample.** These bars come from the model's own training history, so this "
        "win rate is optimistic — the same caveat as the in-sample Signal Sharpe above. "
        "For an out-of-sample track record use Model Lab, which grades only predictions "
        "that were logged live and then resolved."
    )


def _render_daily_predictions():
    if not _ML_AVAILABLE:
        return
    st.caption("ML ensemble model — XGBoost + Random Forest — trained on 18 technical features derived from historical price action.")
    st.warning("For research only. Not financial advice. Accuracy varies by market conditions.", icon="⚠️")
    st.markdown("")

    col_ticker, col_train, col_predict = st.columns([2, 1, 1])

    with col_ticker:
        ticker = st.text_input(
            "Ticker Symbol",
            value=st.session_state.get("predictions_ticker", "SPY"),
            placeholder="e.g. AAPL, NVDA, MSFT",
            key="predictions_ticker_input",
        ).upper().strip()

    with col_train:
        train_btn = st.button("Train / Update Model", type="secondary", width="stretch",
                              help="Train or refresh the XGBoost + RF ensemble for this ticker, searching for the best label horizon and hyperparameters. Takes 20–45 seconds.",
                              key="pred_train_btn")

    with col_predict:
        predict_btn = st.button("Generate Prediction", type="primary", width="stretch",
                                help="Run the trained model on the latest bar and output a direction signal over its auto-selected horizon.",
                                key="pred_predict_btn")

    if not ticker:
        st.info("Enter a ticker symbol above to get started.")
        return

    st.session_state["predictions_ticker"] = ticker

    status_col1, status_col2, status_col3 = st.columns(3)
    model_exists = _model_exists(ticker)
    trained_at = _trained_at_str(ticker) if model_exists else None
    retrain_check = check_all_retrain_triggers(ticker) if model_exists else None
    should_retrain = bool(retrain_check and retrain_check["should_retrain"])

    with status_col1:
        if model_exists:
            icon = "✅" if not should_retrain else "⏰"
            st.markdown(f"{icon} **Model status:** {'Trained' if not should_retrain else 'Overdue for refresh'}")
        else:
            st.markdown("❌ **Model status:** Not trained")

    with status_col2:
        if trained_at:
            st.caption(f"Last trained: **{trained_at}**")
        else:
            st.caption("No model on disk for this ticker.")

    with status_col3:
        cache_key = _cache_key(ticker)
        if cache_key in st.session_state:
            # predicted_at, not last_trained: the latter is the model file's
            # training time, so a prediction made just now was labelled with a
            # time from days ago.
            cached = st.session_state[cache_key]
            pred_ts = cached.get("predicted_at", "")
            if pred_ts:
                try:
                    bar_note = (
                        f" from the {cached['bar_date']} close" if cached.get("bar_date") else ""
                    )
                    st.caption(
                        f"Last prediction: **{utc_iso_to_et_str(pred_ts, '%I:%M %p ET')}**"
                        f"{bar_note} (this session)"
                    )
                except Exception:
                    logger.debug("[trading] could not format prediction time %r", pred_ts)

    if should_retrain:
        fired = [
            t["reason"] for t in retrain_check["triggers"].values() if t["triggered"]
        ]
        st.warning(
            "Retrain recommended — " + " ".join(fired) + " Use **Train / Update Model** below.",
        )

    st.markdown("---")

    if train_btn:
        logger.info(f"[trading] 'Train / Update Model' button pressed for {ticker}")
        with st.spinner(f"Loading price data for {ticker}..."):
            df = _load_pred_df(ticker, period="2y")

        if df is None or df.empty:
            logger.warning(f"[trading] ML training for {ticker} blocked: could not load price data")
            st.error(f"Could not load price data for **{ticker}**. Check the ticker symbol.")
            return

        n_bars = len(df)
        if n_bars < 60:
            logger.warning(f"[trading] ML training for {ticker} blocked: only {n_bars} bars of history (need 60+)")
            st.error(f"Only {n_bars} bars of history found for {ticker}. ML training requires at least 60 bars (2+ years recommended).")
            return

        st.info(f"Training on **{n_bars} bars** of {ticker} daily data. Running 10-fold walk-forward validation — this takes ~10–20 seconds...", icon="⚙️")

        try:
            with st.spinner("Training XGBoost + Random Forest ensemble..."):
                train_result = train_model(ticker, df)

            if train_result.get("error"):
                logger.warning(f"[trading] ML training failed for {ticker}: {train_result['error']}")
                st.error(f"Training failed: {train_result['error']}")
                return

            mean_acc = train_result.get("directional_accuracy") or 0.0
            acc_std = train_result.get("accuracy_std") or 0.0
            reliable = train_result.get("is_reliable", False)
            reliable_icon = "✅" if reliable else "⚠️"
            holdout_acc = train_result.get("holdout_accuracy")
            holdout_n = train_result.get("holdout_n") or 0
            logger.info(
                f"[trading] ML model trained for {ticker}: in-search={mean_acc * 100:.1f}% "
                f"± {acc_std * 100:.1f}% holdout={holdout_acc} (n={holdout_n}) reliable={reliable}"
            )

            # Lead with the holdout figure. The walk-forward number is the winner
            # of three stacked searches scored on their own data, so it is an
            # upper bound; the holdout is the only number no search stage touched.
            if holdout_acc is not None:
                ci = train_result.get("holdout_ci95_halfwidth") or 0.0
                base = train_result.get("holdout_baseline_accuracy")
                msg = (
                    f"Model trained for **{ticker}**. {reliable_icon} "
                    f"**Out-of-sample accuracy: {holdout_acc * 100:.1f}%** "
                    f"(±{ci * 100:.1f}%, n={holdout_n})"
                )
                if base:
                    msg += f" vs a {base * 100:.1f}% always-one-way baseline"
                if reliable:
                    st.success(msg)
                else:
                    st.warning(msg)
                st.caption(
                    f"In-search walk-forward reads {mean_acc * 100:.1f}% ± {acc_std * 100:.1f}%. "
                    "That figure is the best of three searches scored on the same history, so "
                    "treat it as a ceiling — the out-of-sample number above is the estimate to "
                    "size on. Its error bar is wide because the holdout is small."
                )
            else:
                st.success(
                    f"Model trained for **{ticker}**. {reliable_icon} Walk-forward accuracy: "
                    f"**{mean_acc * 100:.1f}% ± {acc_std * 100:.1f}%**"
                )
                note = train_result.get("holdout_note")
                st.caption(
                    "No out-of-sample estimate available"
                    + (f" — {note}" if note else "")
                    + " In-search accuracy is selection-biased upward; treat it as a ceiling."
                )
            if train_result.get("reliability_reason"):
                st.caption(train_result["reliability_reason"])
            if train_result.get("meta_reason"):
                icon = "✅" if train_result.get("meta_usable") else "○"
                st.caption(f"{icon} Meta filter — {train_result['meta_reason']}")

            st.session_state.pop(_cache_key(ticker), None)
            st.session_state.pop(_eval_cache_key(ticker), None)
            st.session_state.pop(_price_path_cache_key(ticker), None)

        except ValueError as exc:
            logger.warning(f"[trading] ML training for {ticker} failed — insufficient data: {exc}")
            st.error(f"Training failed — insufficient data: {exc}")
            return
        except Exception as exc:
            logger.error(f"[trading] ML training for {ticker} raised an unexpected error: {exc}", exc_info=True)
            st.error(f"Training error: {exc}")
            return

    if predict_btn:
        logger.info(f"[trading] 'Generate Prediction' button pressed for {ticker}")
        if not _model_exists(ticker):
            logger.warning(f"[trading] Prediction blocked for {ticker}: no trained model found")
            st.warning(f"No trained model found for **{ticker}**. Click **Train / Update Model** first.", icon="⚠️")
        else:
            with st.spinner(f"Loading price data and running inference for {ticker}..."):
                df = _load_pred_df(ticker, period="2y")

            if df is None or df.empty:
                logger.warning(f"[trading] Prediction for {ticker} blocked: could not load price data")
                st.error(f"Could not load price data for **{ticker}**.")
            else:
                try:
                    with st.spinner("Running ML inference..."):
                        result = predict(ticker, df)

                    if result.get("error"):
                        logger.warning(f"[trading] Prediction failed for {ticker}: {result['error']}")
                        st.error(f"Prediction failed: {result['error']}")
                    else:
                        logger.info(
                            f"[trading] Prediction generated for {ticker}: direction={result.get('direction')} "
                            f"probability={result.get('probability')} confidence={result.get('confidence')}"
                        )
                        st.session_state[_cache_key(ticker)] = result
                        log_activity("prediction_generated", ticker, {
                            "direction": result.get("direction"),
                            "probability": result.get("probability"),
                            "confidence": result.get("confidence"),
                            "horizon_days": result.get("horizon_days"),
                            "expected_move_pct": result.get("expected_move_pct"),
                        })
                        with st.spinner("Running model evaluation..."):
                            eval_result = evaluate_model(ticker, df)
                        st.session_state[_eval_cache_key(ticker)] = eval_result

                        price_path = simulate_price_path(
                            df,
                            bull_probability=result.get("probability", 0.5),
                            expected_move_pct=result.get("expected_move_pct"),
                            n_days=result.get("horizon_days") or 5,
                        )
                        st.session_state[_price_path_cache_key(ticker)] = price_path

                except Exception as exc:
                    logger.error(f"[trading] Unexpected prediction error for {ticker}: {exc}", exc_info=True)
                    st.error(f"Unexpected prediction error: {exc}")

    cached_result = st.session_state.get(_cache_key(ticker))
    cached_eval = st.session_state.get(_eval_cache_key(ticker))
    cached_price_path = st.session_state.get(_price_path_cache_key(ticker))

    if cached_result and not cached_result.get("error"):
        with st.expander("How to read this", expanded=False):
            st.markdown(
                "- **Gauge** — bull probability, drawn on a 35–65% axis so it never "
                "implies more confidence than the walk-forward accuracy supports. 45–55% is the "
                "neutral dead-band — no directional call there.\n"
                "- **Confidence badge** — HIGH/MODERATE/LOW reflects how far the probability sits "
                "from neutral, not how *right* the model tends to be — check Model Lab's "
                "confidence calibration table for whether HIGH actually means more accurate for "
                "this ticker.\n"
                "- **Expected Move** — a historical look-back (median past return in similar "
                "setups), not a forecast — a rough magnitude reference only.\n"
                "- **Feature Importance** — *why* the model leans this way (e.g. trend features "
                "dominating vs. volatility features), not a ranking of what to trust more.\n"
                "- **Model Performance / Walk-Forward Accuracy** — the honest, out-of-sample "
                "estimate from training. The accuracy delta is the edge over a 50% coin flip; "
                "52–58% is the normal, real range — don't expect much higher without suspecting "
                "overfit.\n\n"
                "Full writeup: `docs/ML_PREDICTION.md`. Live track record across all past "
                "predictions (not just this one): **Model Lab**."
            )

        st.markdown("## Direction Signal")
        _render_prediction_card(cached_result)

        st.markdown("---")
        st.markdown(f"## {cached_result.get('horizon_days') or 5}-Day Price Path (Simulated)")
        if cached_price_path:
            _render_price_path(cached_price_path)
        else:
            st.info("Run **Generate Prediction** to load the simulated price path.")

        st.markdown("---")
        st.markdown("## Feature Importance")
        top_features = cached_result.get("top_features", [])
        if top_features:
            _render_feature_importance(top_features)
        else:
            st.caption("No feature importance data available for this prediction.")

        similar = cached_result.get("similar_setups")
        if similar and similar.get("n"):
            st.markdown("---")
            _render_similar_setups(
                similar,
                cached_result.get("horizon_days") or 5,
                cached_result.get("direction", "neutral"),
            )

        st.markdown("---")
        st.markdown("## Model Performance")
        if cached_eval:
            _render_model_performance(cached_eval, ticker)
        else:
            st.info("Run **Generate Prediction** to load model performance metrics.")

        with st.expander("Model Details — Walk-Forward Configuration", expanded=False):
            _horizon = cached_result.get("horizon_days") or 5
            _neutral_pct = cached_result.get("neutral_threshold_pct")
            _neutral_str = f"{_neutral_pct}%" if _neutral_pct is not None else "0.5%"
            _hp_overrides = cached_result.get("hyperparam_overrides") or {}
            _hp_str = ", ".join(f"`{k}={v}`" for k, v in _hp_overrides.items()) or "defaults (`max_depth=4`, `learning_rate=0.05`, `n_estimators=200`)"
            st.markdown(
                f"""
                **Training configuration:**
                - Model: XGBoost (`binary:logistic`) + Random Forest (calibration ensemble)
                - Ensemble weights: 65% XGBoost + 35% RF
                - Label horizon: **{_horizon} trading days** — auto-selected per ticker from a
                  {{3, 5, 10}}-day grid by comparing reduced-fold walk-forward accuracy
                - XGBoost hyperparameters: {_hp_str} — auto-tuned per ticker via the same
                  reduced-fold walk-forward search
                - Walk-forward splits: `TimeSeriesSplit(n_splits=10, gap={_horizon})`
                - Gap = {_horizon} bars: prevents the {_horizon}-day forward return from bleeding
                  into training features
                - Reliability threshold: mean accuracy ≥ 52% AND std ≤ 8% across folds
                - Neutral dead-band: bull probability in [0.45, 0.55] → signal = NEUTRAL
                - Probability display axis: [35%, 65%] — the gauge's axis only; the
                  probability itself is never clipped (HIGH confidence is *defined* as
                  falling outside that range)

                **Feature engineering:**
                - 18 features derived from `calculate_indicators()` output (no external data sources)
                - Neutral zone removed from training: |{_horizon}-day forward return| < {_neutral_str} rows dropped
                - Minimum bars required: 60 (60–250 bars produces low accuracy; 500+ recommended)

                **Retrain policy:**
                - Bundle expires 30 days after training
                - Retrain when `retrain_overdue = True` to capture recent price action
                """
            )

        st.markdown("---")
        st.markdown("## Prediction History")
        _render_prediction_history(ticker)

    elif _model_exists(ticker):
        st.info(f"Model exists for **{ticker}**. Click **Generate Prediction** to produce a signal.", icon="ℹ️")
        hist_df = get_prediction_history(ticker)
        if not hist_df.empty:
            st.markdown("---")
            st.markdown("## Prediction History")
            _render_prediction_history(ticker)

    else:
        st.markdown("---")
        st.markdown(
            """
            ### Getting Started

            1. Enter a ticker symbol (e.g. **AAPL**, **NVDA**, **SPY**)
            2. Click **Train / Update Model** to train the XGBoost + RF ensemble on 2 years of daily data
            3. Click **Generate Prediction** to see the directional signal

            **What the model predicts:**
            - Direction: BULLISH / NEUTRAL / BEARISH over an automatically-selected horizon
              (3, 5, or 10 trading days — whichever the ensemble is most consistently accurate
              at for this ticker)
            - Probability: Calibrated bull probability, capped to 35–65% to prevent false precision
            - A simulated open/close price band over that same horizon (Monte Carlo, seeded from
              the stock's own volatility and the model's bias) — a probability range, not a point forecast
            - Feature importance: Which technical indicators drove this prediction
            - Walk-forward accuracy: Out-of-sample performance across 10 validation folds

            **What the model does not predict:**
            - A single exact price target — the classifier itself only outputs direction/probability;
              the price band shown is a separate volatility simulation, not a regression output
            - News events, earnings surprises, or macro regime changes
            - Intraday moves (use the Day Trading tab for intraday signals)
            """
        )

    _render_predictions_disclaimer()
