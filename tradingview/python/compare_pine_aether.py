"""Compare Pine ORBC trades against Aether's ORBC on the same window (runbook step 3).

Usage, from the aether folder:
    .venv/bin/python -I tradingview/python/compare_pine_aether.py <pine_trades.csv> <yf_60d_cache.csv> [--full]

--full compares against ORBCConfig() defaults (all filters on, 2R); otherwise the plain 1:1 config.

If the yfinance cache does not exist it is fetched (period=60d, 5m, regular hours) and
saved, so this must be run once outside the Claude sandbox. Reruns are offline.

Entries are compared first (sessions with a trade, entry time, direction). Outcomes are
compared as win/loss and exit reason only, since exit pricing rules differ.
"""
import sys
from pathlib import Path

import pandas as pd

# This file lives in aether/tradingview/python/, so parents[2] is the aether repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.indicators import calculate_indicators  # noqa: E402
from analysis.orbc_strategy import ORBCConfig, backtest_orbc  # noqa: E402

ET = "America/New_York"
CFG_PLAIN = ORBCConfig(require_volume=False, require_vwap=False, require_atr=False,
                       confirmation_closes=2, max_confirmation_closes=2, target_rr=1.0)
CFG = ORBCConfig() if "--full" in sys.argv else CFG_PLAIN


def load_yf(cache: Path) -> pd.DataFrame:
    if cache.exists():
        df = pd.read_csv(cache, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True)
        return df
    import yfinance as yf

    df = yf.Ticker("SPY").history(period="60d", interval="5m", prepost=False, auto_adjust=False)
    if df.empty:
        raise SystemExit("yfinance returned no rows (network blocked?) - run outside the sandbox")
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = df.index.tz_convert("UTC")
    df.index.name = "timestamp"
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df


def drop_partial_last_session(df: pd.DataFrame) -> pd.DataFrame:
    et = df.index.tz_convert(ET)
    last_day = et.date[-1]
    if et[-1].strftime("%H:%M") < "15:55":
        print(f"dropping partial last session {last_day} (ends {et[-1].strftime('%H:%M')})")
        return df[et.date != last_day]
    return df


def main(pine_path: Path, cache: Path) -> None:
    yf_df = drop_partial_last_session(load_yf(cache))
    et_idx = yf_df.index.tz_convert(ET)
    sessions = sorted(set(et_idx.date))
    bars_per_day = pd.Series(et_idx.date).value_counts()
    short_days = sorted(d for d, n in bars_per_day.items() if n < 78)
    print(f"yfinance window: {sessions[0]} to {sessions[-1]}, {len(sessions)} sessions")
    if short_days:
        print(f"  sessions with fewer than 78 bars (early close or gaps): {short_days}")

    res = backtest_orbc("SPY", CFG, df=calculate_indicators(yf_df))
    a = pd.DataFrame([
        {
            "date": pd.Timestamp(t["timestamp"]).tz_convert(ET).date(),
            "a_time": pd.Timestamp(t["timestamp"]).tz_convert(ET).strftime("%H:%M"),
            "a_side": t["direction"],
            "a_entry": t["entry_price"],
            "a_exit": t["exit_reason"],
            "a_win": t["exit_price"] is not None
            and (t["exit_price"] - t["entry_price"]) * (1 if t["direction"] == "long" else -1) > 0,
            "or_high": t["opening_high"],
            "or_low": t["opening_low"],
        }
        for t in res["trades"]
    ])

    p = pd.read_csv(pine_path)
    p_et = pd.to_datetime(p["entry_t"], unit="s", utc=True).dt.tz_convert(ET)
    p = pd.DataFrame({
        "date": p_et.dt.date,
        "p_time": p_et.dt.strftime("%H:%M"),
        "p_side": p["side"],
        "p_entry": p["entry_price"],
        "p_exit": p["exit_reason"],
        "p_win": p["profit"] > 0,
    })
    p = p[p["date"].isin(sessions)]

    m = a.merge(p, on="date", how="outer").sort_values("date")
    both = m.dropna(subset=["a_time", "p_time"])
    only_a = m[m["p_time"].isna()]
    only_p = m[m["a_time"].isna()]
    same_entry = both[(both["a_time"] == both["p_time"]) & (both["a_side"] == both["p_side"])]

    print("\n== Entries ==")
    print(f"sessions with a trade: Aether {len(a)}, Pine {len(p)}, both {len(both)}")
    print(f"only Aether: {len(only_a)}, only Pine: {len(only_p)}")
    print(f"same entry time and direction: {len(same_entry)} of {len(both)}")
    print(f"entry price |diff| (same entries): max {(same_entry.a_entry - same_entry.p_entry).abs().max():.3f}")

    mism = m[~m.index.isin(same_entry.index)]
    if len(mism):
        print("\nentry mismatches (check how close the deciding close was to the range edge):")
        print(mism[["date", "a_time", "a_side", "a_entry", "p_time", "p_side", "p_entry",
                    "or_high", "or_low"]].to_string(index=False))

    print("\n== Outcomes (same entries only) ==")
    win_agree = (same_entry["a_win"] == same_entry["p_win"]).sum()
    exit_agree = (same_entry["a_exit"] == same_entry["p_exit"]).sum()
    print(f"win/loss agree: {win_agree} of {len(same_entry)}")
    print(f"exit reason agree: {exit_agree} of {len(same_entry)}")
    print(f"Aether win rate {a['a_win'].mean():.1%} (n={len(a)}), Pine win rate {p['p_win'].mean():.1%} (n={len(p)})")
    dis = same_entry[(same_entry["a_win"] != same_entry["p_win"]) | (same_entry["a_exit"] != same_entry["p_exit"])]
    if len(dis):
        print("\noutcome disagreements:")
        print(dis[["date", "a_time", "a_side", "a_entry", "a_exit", "a_win", "p_entry", "p_exit", "p_win"]]
              .to_string(index=False))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(Path(args[0]), Path(args[1]))
