"""
Trading Desk: Horizon Cockpit (cross-horizon consensus).

Split out of pages/trading.py unchanged. Streamlit UI code; analysis logic stays in analysis/.
"""
import logging
import streamlit as st

from config.settings import OPTIONS_COST_MODEL_DEFAULT
import pandas as pd
from ai.stock_brief import format_ai_markdown
from ai.client import ai_available
from portfolio.activity_log import log_activity
from ui.trading.predictions_daily import _acc_with_n

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════
# ── Horizon Cockpit (Roadmap Item 1) ─────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════

_DIRECTION_ICONS = {"bullish": "🟢", "bearish": "🔴", "neutral": "⚪"}


@st.cache_data(ttl=600)
def _load_ladder_quotes(ticker: str):
    """
    Expiry-ladder ATM quotes for the options cost model.

    TTL matches OPTIONS_CACHE_TTL (600s) and `get_expiry_ladder_quotes` fetches
    one chain per distinct expiry — four rungs is four fetches that then serve
    every horizon, so this must be called once per render, never once per row.
    """
    from data.options_data import get_expiry_ladder_quotes

    return get_expiry_ladder_quotes(ticker)


def _render_horizon_cockpit():
    """
    Every horizon's current read in one table: direction, live accuracy, when the
    signal expires, and whether it can pay for itself.

    Read-only. `build_consensus()` never predicts or writes — see its module
    docstring on why auto-generating predictions would corrupt the live win rate
    that Model Lab and the retrain triggers depend on. Refreshing is the explicit
    button below.
    """
    from analysis.interval_consensus import build_consensus

    ticker = (st.session_state.get("predictions_ticker") or "SPY").upper().strip()

    st.markdown("#### Horizon Cockpit")
    st.caption(
        f"Every model's current read on **{ticker}**, side by side — reads saved "
        "predictions only, and never generates one on its own. Change the ticker in "
        "either mode below and this follows."
    )

    ctl1, ctl2 = st.columns([2, 1])
    with ctl1:
        # Defaults ON. The shares cost model ignores delta leverage and has no
        # theta term, so for anyone actually trading contracts its verdict is not
        # conservative — it is wrong in the optimistic direction. On a 30 DTE ATM
        # SPY option theta alone runs ~6% of premium over five days against a
        # modelled net near -5.5%, so "tradeable" under the shares model and
        # "loses money as an option" routinely coincide. Four chain fetches cached
        # ten minutes is a cheap price for not being misled about that.
        price_with_options = st.checkbox(
            "Price with live options quotes",
            value=st.session_state.get("cockpit_use_options", OPTIONS_COST_MODEL_DEFAULT == "options"),
            key="cockpit_use_options",
            help=(
                "On (default): fetches an ATM expiry ladder and prices each horizon as "
                "an actual option, sweeping 0/2/7/30 DTE. Costs four chain fetches, "
                "cached 10 min. Off: costs come from the stored shares model (2 bps "
                "round trip), which ignores delta leverage and has no theta term — "
                "optimistic for contracts, not conservative."
            ),
        )
    with ctl2:
        refresh = st.button(
            "Refresh all horizons", key="cockpit_refresh", width="stretch",
            help=(
                "Regenerates the intraday prediction for every interval and logs each "
                "one. Deliberately manual: an automatic refresh would append to the "
                "prediction log on every page view and distort the live win rate."
            ),
        )

    if refresh:
        logger.info(f"[trading] cockpit 'Refresh all horizons' pressed for {ticker}")
        from analysis.intraday_prediction import INTERVAL_SPECS, predict_intraday

        progress = st.progress(0.0)
        repeats = []
        for i, iv in enumerate(INTERVAL_SPECS):
            with st.spinner(f"Predicting {iv} direction for {ticker}…"):
                result = predict_intraday(ticker, iv)
            if result.get("error"):
                st.caption(f"{iv}: {result['error']}")
            else:
                log_activity("intraday_prediction_generated", ticker, result)
                if result.get("duplicate_of"):
                    repeats.append(iv)
            progress.progress((i + 1) / len(INTERVAL_SPECS))
        progress.empty()
        if repeats:
            st.caption(
                f"Not logged again ({', '.join(repeats)}): those bars already have a "
                "prediction in the log. The first call for each bar stands."
            )

    ladder_quotes = None
    underlying_price = None
    if price_with_options:
        with st.spinner("Fetching ATM expiry ladder…"):
            ladder = _load_ladder_quotes(ticker)
        if ladder.get("error"):
            st.warning(f"Options quotes unavailable ({ladder['error']}) — falling back to the shares cost model.")
        else:
            ladder_quotes = ladder.get("quotes") or None
            underlying_price = ladder.get("underlying_price")
            if ladder_quotes:
                rungs = ", ".join(
                    f"{q['requested_dte']:g}d→{q['expiry_date']}" for q in ladder_quotes.values()
                )
                sources = {q["quote_source"] for q in ladder_quotes.values()}
                st.caption(
                    f"Ladder: {rungs}. Quote source: {', '.join(sorted(sources))}."
                    + ("  Model prices used where the book was empty." if "model_price" in sources else "")
                )
            for skip in ladder.get("skipped", []):
                st.caption(f"Skipped {skip['requested_dte']:g}d rung — {skip['reason']}")

    consensus = build_consensus(
        ticker, ladder_quotes=ladder_quotes, underlying_price=underlying_price,
    )

    from analysis.horizon_clock import describe_remaining

    rows = []
    for h in consensus["horizons"]:
        if not h["has_model"]:
            rows.append({
                "Horizon": h["horizon"], "Signal": "— not trained", "Prob": "—",
                "Conf": "—", "Live acc (n)": "—", "Expires": "—",
                "Net edge": "—", "Cost": "—", "Age": "—",
            })
            continue
        if not h["has_prediction"]:
            rows.append({
                "Horizon": h["horizon"], "Signal": "— no prediction", "Prob": "—",
                "Conf": "—",
                "Live acc (n)": _acc_with_n(h), "Expires": "—",
                "Net edge": "—", "Cost": "—", "Age": "—",
            })
            continue

        direction = (h["direction"] or "neutral").lower()
        icon = _DIRECTION_ICONS.get(direction, "⚪")
        signal = f"{icon} {direction.upper()}"
        if h["is_expired"]:
            signal = f"⌛ {direction.upper()} (expired)"
        elif h["crosses_session_close"]:
            signal = f"{icon} {direction.upper()} (never graded)"

        if h["crosses_session_close"]:
            expires = "past the close"
        elif h["expires_at_str"]:
            expires = f"{h['expires_at_str'].split(' ', 1)[1] if h['horizon'] != 'daily' else h['expires_at_str']}"
        else:
            expires = "—"

        net = h["net_edge_pct"]
        rows.append({
            "Horizon": h["horizon"],
            "Signal": signal,
            "Prob": f"{h['probability'] * 100:.0f}%" if h["probability"] is not None else "—",
            "Conf": (h["confidence"] or "—").title(),
            "Live acc (n)": _acc_with_n(h),
            "Expires": expires,
            "Net edge": f"{net:+.3f}%" if net is not None else "—",
            "Cost": (
                ("options" if h["cost_model"] == "options" else "shares")
                + (f" · {h['dominant_cost']}" if h["dominant_cost"] else "")
                + (f" · best {h['best_dte']:g}d" if h["best_dte"] is not None else "")
                if h["cost_model"] else "—"
            ),
            "Age": describe_remaining(-(h["prediction_age_minutes"] or 0)).replace("expired ", "").replace(" ago", "")
                   if h["prediction_age_minutes"] is not None else "—",
        })

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    a = consensus["alignment"]
    live_total = a["n_bullish"] + a["n_bearish"] + a["n_neutral"]
    if live_total == 0:
        st.info("No live predictions across any horizon — press **Refresh all horizons** to generate them.")
    else:
        verdict = {
            "bullish": "All live horizons point bullish",
            "bearish": "All live horizons point bearish",
            "mixed": "Horizons disagree",
            "none": "No directional call on any live horizon",
        }[a["net_direction"]]
        st.markdown(
            f"**{verdict}** — {a['n_bullish']} bullish / {a['n_bearish']} bearish / "
            f"{a['n_neutral']} neutral across {live_total} live horizon(s)."
        )
        if a["tightest_tradeable"]:
            tight = next(h for h in consensus["horizons"] if h["horizon"] == a["tightest_tradeable"])
            st.success(
                f"Tightest tradeable horizon: **{a['tightest_tradeable']}** — expires "
                f"{tight['expires_at_str']} ({describe_remaining(tight['minutes_remaining'])})."
            )
        elif a["net_direction"] in ("bullish", "bearish"):
            st.warning(
                "No horizon both agrees with the net direction and clears its costs.",
                icon="⚠️",
            )
        if a["agree_but_uneconomic"]:
            # The point of the whole panel: the horizon you are most likely to
            # act on is often the one least able to pay for itself.
            st.error(
                f"Agree directionally but do **not** clear costs: "
                f"**{', '.join(a['agree_but_uneconomic'])}**. Treat these as information, "
                f"not trades — a statistically real edge can still lose money.",
                icon="💸",
            )

    if consensus["warnings"]:
        with st.expander(f"{len(consensus['warnings'])} note(s)", expanded=False):
            for w in consensus["warnings"]:
                st.caption(f"— {w}")

    _render_consensus_chat(ticker, consensus)


def _render_consensus_chat(ticker: str, consensus: dict):
    """
    Ask questions about the horizon readings (Roadmap Item 13).

    Grounded strictly on the consensus dict already rendered above — the model gets
    that payload and nothing else. No chart, no news, no price history. That
    constraint is the whole design: ungrounded, an LLM will narrate a VWAP reclaim
    that never happened, which is worse than no answer at all.
    """
    if not ai_available():
        return

    from ai.stock_brief import generate_consensus_answer

    with st.expander("Ask about these readings", expanded=False):
        st.caption(
            "Answers come only from the table above — the model is given the consensus "
            "numbers and explicitly told to say what is missing rather than fill gaps. "
            "It has no chart and no news feed."
        )
        question = st.text_input(
            "Question",
            placeholder="e.g. Why is 15m bullish but not tradeable?",
            key="cockpit_chat_q",
        )
        if st.button("Ask", key="cockpit_chat_btn") and question.strip():
            logger.info(f"[trading] cockpit chat asked for {ticker}: {question[:80]}")
            with st.spinner("Reading the consensus…"):
                answer = generate_consensus_answer(ticker, question.strip(), consensus)
            if answer:
                st.markdown(format_ai_markdown(answer))
            else:
                st.error(
                    "AI generation failed — check logs (the provider may be unreachable "
                    "or unable to answer within its token budget)."
                )
