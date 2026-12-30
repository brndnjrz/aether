"""
Price data fetcher — wraps yfinance with a lightweight in-memory cache.
"""
import time
import logging
import pandas as pd
import yfinance as yf
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

_cache: Dict[str, Dict] = {}


def _is_fresh(entry: dict, ttl: int) -> bool:
    return (time.time() - entry["ts"]) < ttl


def _drop_empty_rows(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """
    Drop rows with no Close. Yahoo sometimes returns a row for a session with
    no prices (seen for SPY daily on 2026-12-29, after the close, later filled
    in). Every caller read df.iloc[-1] as the latest bar, so one empty row
    turned the Day Trading stop and target into "$nan" and broke chart headers.
    A bar with no Close is not a bar; nothing can use it.
    """
    if df is None or df.empty or "Close" not in df.columns:
        return df
    keep = df["Close"].notna()
    if not keep.all():
        logger.info(f"Dropped {int((~keep).sum())} row(s) with no Close for {ticker}: "
                    f"{list(df.index[~keep].astype(str))}")
    return df[keep]


def get_price_history(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
    ttl: int = 300,
) -> Optional[pd.DataFrame]:
    key = f"{ticker}_{period}_{interval}"
    # Hand out copies. Callers that add columns (calculate_iv_rank did) were
    # otherwise writing into the cached frame every other caller then read.
    if key in _cache and _is_fresh(_cache[key], ttl):
        return _cache[key]["data"].copy()

    try:
        t = yf.Ticker(ticker)
        df = _drop_empty_rows(t.history(period=period, interval=interval, auto_adjust=True), ticker)
        if df.empty:
            logger.warning(f"No price data for {ticker}")
            return None
        df.index = pd.to_datetime(df.index)
        _cache[key] = {"data": df, "ts": time.time()}
        logger.debug(f"Fetched {ticker} ({interval}, {period}): {len(df)} rows.")
        return df.copy()
    except Exception as e:
        logger.error(f"Error fetching price history for {ticker}: {e}")
        return None


def _interval_duration(interval: str) -> Optional[pd.Timedelta]:
    """Bar length for an intraday interval string ("5m", "1h", "90m"); None otherwise."""
    if interval.endswith("m") and interval[:-1].isdigit():
        return pd.Timedelta(minutes=int(interval[:-1]))
    if interval.endswith("h") and interval[:-1].isdigit():
        return pd.Timedelta(hours=int(interval[:-1]))
    return None


def drop_incomplete_bars(
    df: Optional[pd.DataFrame],
    interval: str = "1d",
    now: Optional[pd.Timestamp] = None,
) -> Optional[pd.DataFrame]:
    """
    Remove trailing bars that have not finished yet.

    The provider includes the bar that is still forming: today's daily bar before
    the close, or the current intraday bar. Its Close is a live price, and its
    Volume and High/Low cover only part of the bar, so it is out of distribution
    for a model trained on finished bars, and it is the wrong price to grade a
    prediction against.

    - Intraday ("5m", "15m", "1h", ...): a bar is complete once
      `start + interval <= now`. A naive index is treated as market-local ET,
      which is what the provider returns for intraday data.
    - Daily ("1d"): the bar for date D is complete at D 16:00 ET plus
      DAILY_BAR_SETTLE_MINUTES.
    - Anything else (weekly, monthly) is returned unchanged.
    """
    from config.settings import DAILY_BAR_SETTLE_MINUTES, MARKET_CLOSE_HOUR_ET
    from config.tz import MARKET_TZ, now_et

    if df is None or df.empty:
        return df

    now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp(now_et())
    if now_ts.tz is None:
        now_ts = now_ts.tz_localize(MARKET_TZ)
    else:
        now_ts = now_ts.tz_convert(MARKET_TZ)

    idx = pd.DatetimeIndex(df.index)
    idx_et = idx.tz_localize(MARKET_TZ) if idx.tz is None else idx.tz_convert(MARKET_TZ)

    duration = _interval_duration(interval)
    if duration is not None:
        complete = (idx_et + duration) <= now_ts
    elif interval == "1d":
        final_at = (
            idx_et.normalize()
            + pd.Timedelta(hours=MARKET_CLOSE_HOUR_ET, minutes=DAILY_BAR_SETTLE_MINUTES)
        )
        complete = final_at <= now_ts
    else:
        return df

    if complete.all():
        return df
    return df.loc[complete]


def latest_session(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    Rows of `df` from its most recent New York calendar date.

    For intraday frames fetched over several days so that rolling indicators
    (RSI 14, vol_sma_20, EMA 20, MACD) are warmed up at the open, then
    trimmed to the current session for display. A naive index is treated as
    exchange-local ET, matching yfinance's intraday timestamps.
    """
    if df is None or df.empty:
        return df
    from config.tz import MARKET_TZ

    idx = pd.DatetimeIndex(df.index)
    local = idx.tz_localize(MARKET_TZ) if idx.tz is None else idx.tz_convert(MARKET_TZ)
    dates = local.date
    return df.loc[dates == dates[-1]]


def get_current_price(ticker: str) -> Optional[float]:
    df = get_price_history(ticker, period="5d", interval="1d")
    if df is not None and not df.empty:
        return float(df["Close"].iloc[-1])
    return None


def get_multi_price_history(
    tickers: list,
    period: str = "1y",
    interval: str = "1d",
) -> Dict[str, pd.DataFrame]:
    """Fetch multiple tickers efficiently using yfinance download."""
    key = f"multi_{'_'.join(sorted(tickers))}_{period}_{interval}"
    if key in _cache and _is_fresh(_cache[key], 300):
        return _cache[key]["data"]

    try:
        raw = yf.download(
            tickers,
            period=period,
            interval=interval,
            auto_adjust=True,
            group_by="ticker",
            progress=False,
        )
        result: Dict[str, pd.DataFrame] = {}
        if len(tickers) == 1:
            t = tickers[0]
            # group_by="ticker" still returns MultiIndex columns for a
            # single-element list — slice it the same way the multi-ticker
            # branch does so callers always get flat OHLCV columns.
            result[t] = _drop_empty_rows(raw[t].dropna(how="all"), t) if t in raw.columns.get_level_values(0) else raw
        else:
            for t in tickers:
                if t in raw.columns.get_level_values(0):
                    result[t] = _drop_empty_rows(raw[t].dropna(how="all"), t)
        _cache[key] = {"data": result, "ts": time.time()}
        return result
    except Exception as e:
        logger.error(f"Error fetching multi-price data: {e}")
        return {}


def get_ticker_info(ticker: str, ttl: int = 3600) -> Dict[str, Any]:
    key = f"info_{ticker}"
    if key in _cache and _is_fresh(_cache[key], ttl):
        return _cache[key]["data"]

    try:
        info = yf.Ticker(ticker).info
        _cache[key] = {"data": info, "ts": time.time()}
        return info
    except Exception as e:
        logger.error(f"Error fetching ticker info for {ticker}: {e}")
        return {}
