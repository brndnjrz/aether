"""Convert a saved TradingView get_ohlcv columns response into an Aether-ready CSV.

Usage: python -I tv_to_csv.py <raw.json> <out.csv>

Output: index = tz-aware UTC timestamp (bar open time), columns Open,High,Low,Close,Volume.
Fails loudly if any session is not exactly 78 bars starting at 09:30 ET.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ET = "America/New_York"
SESSION_STARTS_ET = ["2026-12-02 09:30", "2026-12-03 09:30", "2026-12-04 09:30"]
BARS_PER_SESSION = 78


def main(raw_path: Path, out_path: Path) -> None:
    raw = json.loads(raw_path.read_text())
    n = len(raw["c"])
    assert all(len(raw[k]) == n for k in "ohlcv"), "column length mismatch"
    assert n == BARS_PER_SESSION * len(SESSION_STARTS_ET), f"expected 234 bars, got {n}"

    idx = pd.DatetimeIndex(
        [
            ts
            for start in SESSION_STARTS_ET
            for ts in pd.date_range(pd.Timestamp(start, tz=ET), periods=BARS_PER_SESSION, freq="5min")
        ]
    ).tz_convert("UTC")
    assert int(idx[0].timestamp()) == raw["t_first"], "first timestamp mismatch"
    assert int(idx[-1].timestamp()) == raw["t_last"], "last timestamp mismatch"

    df = pd.DataFrame(
        {"Open": raw["o"], "High": raw["h"], "Low": raw["l"], "Close": raw["c"], "Volume": raw["v"]},
        index=idx,
    )
    df.index.name = "timestamp"

    et = df.index.tz_convert(ET)
    assert (et.strftime("%H:%M") >= "09:30").all() and (et.strftime("%H:%M") <= "15:55").all()
    assert (df["High"] >= df[["Open", "Close"]].max(axis=1)).all(), "High below Open/Close"
    assert (df["Low"] <= df[["Open", "Close"]].min(axis=1)).all(), "Low above Open/Close"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)
    print(f"wrote {len(df)} bars to {out_path}")
    print(f"first {df.index[0]} ({et[0]}), last {df.index[-1]} ({et[-1]})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
