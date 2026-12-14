"""Compare TradingView 5m bars (CSV from tv_to_csv.py) against yfinance, row by row.

Usage: python -I compare_yf.py <tv.csv> [yf_cache.csv]

If yf_cache.csv exists it is used instead of the network; otherwise yfinance is
fetched and saved there so reruns are offline.
"""
import sys
from pathlib import Path

import pandas as pd

ET = "America/New_York"
COLS = ["Open", "High", "Low", "Close", "Volume"]


def load_yf(tv: pd.DataFrame, cache: Path | None) -> pd.DataFrame:
    if cache and cache.exists():
        yf_df = pd.read_csv(cache, index_col=0)
        yf_df.index = pd.to_datetime(yf_df.index, utc=True)
        return yf_df
    import yfinance as yf

    start = tv.index.tz_convert(ET)[0].date()
    end = tv.index.tz_convert(ET)[-1].date() + pd.Timedelta(days=1)
    yf_df = yf.Ticker("SPY").history(
        start=str(start), end=str(end), interval="5m", prepost=False, auto_adjust=False
    )
    if yf_df.empty:
        raise SystemExit("yfinance returned no rows (network blocked or outside the 60-day window)")
    yf_df = yf_df[COLS]
    yf_df.index = yf_df.index.tz_convert("UTC")
    yf_df.index.name = "timestamp"
    if cache:
        yf_df.to_csv(cache)
    return yf_df


def main(tv_path: Path, cache: Path | None) -> None:
    tv = pd.read_csv(tv_path, index_col=0)
    tv.index = pd.to_datetime(tv.index, utc=True)
    yf_df = load_yf(tv, cache)

    yf_et = yf_df.index.tz_convert(ET)
    yf_df = yf_df[(yf_et.strftime("%H:%M") >= "09:30") & (yf_et.strftime("%H:%M") <= "15:55")]

    print(f"TV rows {len(tv)}, yfinance rows {len(yf_df)}")
    for name, d in (("TV", tv), ("yf", yf_df)):
        et = d.index.tz_convert(ET)
        firsts = pd.Series(et).groupby(et.date).min().dt.strftime("%Y-%m-%d %H:%M").tolist()
        counts = pd.Series(et).groupby(et.date).size().tolist()
        print(f"  {name} first bar per day: {firsts}  bars per day: {counts}")

    only_tv = tv.index.difference(yf_df.index)
    only_yf = yf_df.index.difference(tv.index)
    print(f"timestamps only in TV: {len(only_tv)}, only in yf: {len(only_yf)}")
    if len(only_tv) or len(only_yf):
        print("  sample only-TV:", list(only_tv[:5].tz_convert(ET)))
        print("  sample only-yf:", list(only_yf[:5].tz_convert(ET)))

    j = tv.add_suffix("_tv").join(yf_df.add_suffix("_yf"), how="inner")
    print(f"\nmatched rows: {len(j)}")
    for c in ["Open", "High", "Low", "Close"]:
        diff = (j[f"{c}_tv"] - j[f"{c}_yf"]).abs()
        print(
            f"  {c:5s} |diff| max {diff.max():.4f}  mean {diff.mean():.4f}  "
            f"exact(<=0.005) {(diff <= 0.005).mean():.1%}  >0.05: {(diff > 0.05).sum()}"
        )
    ratio = j["Volume_tv"] / j["Volume_yf"].replace(0, pd.NA)
    print(
        f"  Volume TV/yf ratio median {ratio.median():.3f}  "
        f"p10 {ratio.quantile(0.1):.3f}  p90 {ratio.quantile(0.9):.3f}"
    )

    close_diff = (j["Close_tv"] - j["Close_yf"]).abs()
    worst = j.assign(close_diff=close_diff).nlargest(5, "close_diff")
    worst.index = worst.index.tz_convert(ET)
    print("\nlargest Close differences (ET):")
    print(worst[["Close_tv", "Close_yf", "close_diff", "Volume_tv", "Volume_yf"]].to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
