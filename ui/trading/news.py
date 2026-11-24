"""
Trading Desk: News and sentiment section.

Split out of pages/trading.py unchanged. Streamlit UI code; analysis logic stays in analysis/.
"""
import logging
import streamlit as st
import plotly.express as px
from ui.trading.common import (
    _NEWS_AVAILABLE,
    _signal_html,
    analyze_ticker_sentiment,
    fetch_ticker_news,
)

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════
# ── News & Sentiment ──────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════

def _render_news():
    st.subheader("News & Sentiment")
    st.caption("Headline-level VADER sentiment from Google News. Display-only — not a trading signal on its own.")

    if not _NEWS_AVAILABLE:
        st.info("News sentiment requires the `feedparser` and `vaderSentiment` packages. Run `pip install -r requirements.txt`.")
        return

    ticker = st.text_input("Ticker", value="SPY", placeholder="e.g. AAPL, SPY, QQQ", key="news_ticker").upper().strip()
    if not ticker:
        return

    with st.spinner(f"Fetching recent headlines for {ticker}..."):
        articles = fetch_ticker_news(ticker)
        sentiment = analyze_ticker_sentiment(articles)

    if sentiment["n_articles"] == 0:
        logger.warning(f"[trading] News tab: no recent headlines found for {ticker}")
        st.warning("No recent headlines found for this ticker.")
        return

    overall = sentiment["overall_label"]
    direction = "bull" if overall == "Bullish" else ("bear" if overall == "Bearish" else "neutral")

    st.markdown(
        _signal_html(
            "Overall Sentiment",
            overall,
            f"Mean compound score {sentiment['mean_compound']:+.3f} across {sentiment['n_articles']} headlines",
            direction,
        ),
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("🟢 Positive", f"{sentiment['positive_pct']:.0f}%")
    col2.metric("⚪ Neutral", f"{sentiment['neutral_pct']:.0f}%")
    col3.metric("🔴 Negative", f"{sentiment['negative_pct']:.0f}%")

    fig = px.bar(
        x=["Positive", "Neutral", "Negative"],
        y=[sentiment["positive_pct"], sentiment["neutral_pct"], sentiment["negative_pct"]],
        color=["Positive", "Neutral", "Negative"],
        color_discrete_map={"Positive": "#26a69a", "Neutral": "#9e9e9e", "Negative": "#ef5350"},
        labels={"x": "", "y": "% of headlines"},
    )
    fig.update_layout(template="plotly_dark" if st.context.theme.type == "dark" else "plotly_white", showlegend=False, height=280, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("**Recent Headlines**")
    for article in sentiment["articles"]:
        label = article["label"]
        icon = "🟢" if label == "Positive" else ("🔴" if label == "Negative" else "⚪")
        st.markdown(f"{icon} [{article['title']}]({article['link']})")
        st.caption(f"{article.get('source', '')} · {article.get('published', '')} · compound {article['compound']:+.3f}")
