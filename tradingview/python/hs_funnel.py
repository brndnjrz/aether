"""Harry Sharp v1 setup funnel, independent Python re-implementation of the locked spec.

Counts how many candidate W bars pass each rule, cumulatively, to tell "rules too strict"
apart from "Pine bug". Uses only bars before --end (tune segment). No outcomes computed.

Usage: python -I hs_funnel.py <bars.csv> [--end 2026-10-01]
"""
import sys
import pandas as pd

ET = "America/New_York"
N, RANGE_ATR, MIN_CTR, B_MAX, B_BODY, WICK_ATR = 4, 1.5, 2, 0.5, 0.5, 0.25

path = sys.argv[1]
end = sys.argv[sys.argv.index("--end") + 1] if "--end" in sys.argv else "2026-10-01"
df = pd.read_csv(path, index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert(ET)
df = df[df.index < pd.Timestamp(end, tz=ET)]

pc = df["Close"].shift()
tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()   # Wilder RMA, as ta.atr
df["mins"] = (df.index.hour - 9) * 60 + df.index.minute - 30
df["date"] = df.index.date

# Bias inputs from regular-session bars: daily candle, and the 13:30-16:00 "4H" candle
day = df.groupby("date").agg(o=("Open", "first"), c=("Close", "last"))
pm = df[df.mins >= 240].groupby("date").agg(o=("Open", "first"), c=("Close", "last"))
prev = pd.DataFrame({"d_up": (day.c > day.o), "d_dn": (day.c < day.o),
                     "h_up": (pm.c > pm.o), "h_dn": (pm.c < pm.o)}).shift()

steps = ["W slot 09:55-10:20", "range tight", "2+ counter bars", "B closes beyond edge",
         "B candle direction", "B size <= 50% range", "B body >= 50%", "W wick >= 0.25 ATR",
         "W closes beyond edge", "W inside B", "bias"]
counts = {s: {"long": 0, "short": 0} for s in steps}
sessions = sorted(set(df.date))
hits = []
for d in sessions:
    g = df[df.date == d]
    if d not in prev.index or prev.loc[d].isna().any():
        continue
    bias = prev.loc[d]
    for w in range(len(g)):
        if not (25 <= g.mins.iloc[w] <= 50) or w < N + 1:
            continue
        W, B, R = g.iloc[w], g.iloc[w - 1], g.iloc[w - 1 - N:w - 1]
        top = R[["Open", "Close"]].max(axis=1).max()
        bot = R[["Open", "Close"]].min(axis=1).min()
        rh, a, bsz = top - bot, B.atr, B.High - B.Low
        for side in ("long", "short"):
            L = side == "long"
            checks = [
                True,
                0 < rh <= RANGE_ATR * a,
                ((R.Close < R.Open) if L else (R.Close > R.Open)).sum() >= MIN_CTR,
                B.Close > top if L else B.Close < bot,
                B.Close > B.Open if L else B.Close < B.Open,
                bsz <= B_MAX * rh,
                abs(B.Close - B.Open) >= B_BODY * bsz,
                ((min(W.Open, W.Close) - W.Low) if L else (W.High - max(W.Open, W.Close))) >= WICK_ATR * a,
                W.Close > top if L else W.Close < bot,
                W.High <= B.High and W.Low >= B.Low,
                (bias.d_up and bias.h_up) if L else (bias.d_dn and bias.h_dn),
            ]
            for s, ok in zip(steps, checks):
                if not ok:
                    break
                counts[s][side] += 1
            else:
                hits.append((g.index[w], side))

print(f"bars {df.index[0]} to {df.index[-1]}, {len(sessions)} sessions")
print(f"{'rule (cumulative)':28s} {'long':>6s} {'short':>6s}")
for s in steps:
    print(f"{s:28s} {counts[s]['long']:6d} {counts[s]['short']:6d}")
print("full setups:", hits if hits else "none")
