"""Count Harry Sharp setups (no outcomes) under spec-listed rule alternatives.

Usage: python -I hs_setup_counts.py <bars.csv> [--end 2026-10-01]
"""
import sys
import pandas as pd

ET = "America/New_York"
path = sys.argv[1]
end = sys.argv[sys.argv.index("--end") + 1] if "--end" in sys.argv else "2026-10-01"
df = pd.read_csv(path, index_col=0)
df.index = pd.to_datetime(df.index, utc=True).tz_convert(ET)
df = df[df.index < pd.Timestamp(end, tz=ET)]
pc = df["Close"].shift()
tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
df["mins"] = (df.index.hour - 9) * 60 + df.index.minute - 30
df["date"] = df.index.date
day = df.groupby("date").agg(o=("Open", "first"), c=("Close", "last"))
pm = df[df.mins >= 240].groupby("date").agg(o=("Open", "first"), c=("Close", "last"))
prev = pd.DataFrame({"d_up": day.c > day.o, "d_dn": day.c < day.o,
                     "h_up": pm.c > pm.o, "h_dn": pm.c < pm.o}).shift()


def count(N=4, b_body_based=False, last_w=50, inside=True, bias=True, wick=0.25):
    n_sessions, setups = 0, 0
    for d in sorted(set(df.date)):
        g = df[df.date == d]
        if d not in prev.index or prev.loc[d].isna().any():
            continue
        n_sessions += 1
        bz = prev.loc[d]
        for w in range(N + 1, len(g)):
            m = g.mins.iloc[w]
            if not ((N + 1) * 5 <= m <= last_w):
                continue
            W, B, R = g.iloc[w], g.iloc[w - 1], g.iloc[w - 1 - N:w - 1]
            top = R[["Open", "Close"]].max(axis=1).max()
            bot = R[["Open", "Close"]].min(axis=1).min()
            rh, a = top - bot, B.atr
            bsz = abs(B.Close - B.Open) if b_body_based else B.High - B.Low
            if not (0 < rh <= 1.5 * a) or bsz > 0.5 * rh:
                continue
            if abs(B.Close - B.Open) < 0.5 * (B.High - B.Low):
                continue
            if inside and not (W.High <= B.High and W.Low >= B.Low):
                continue
            hit = False
            if ((R.Close < R.Open).sum() >= 2 and B.Close > top and B.Close > B.Open
                    and min(W.Open, W.Close) - W.Low >= wick * a and W.Close > top
                    and (not bias or (bz.d_up and bz.h_up))):
                hit = True
            if ((R.Close > R.Open).sum() >= 2 and B.Close < bot and B.Close < B.Open
                    and W.High - max(W.Open, W.Close) >= wick * a and W.Close < bot
                    and (not bias or (bz.d_dn and bz.h_dn))):
                hit = True
            if hit:
                setups += 1
                break   # first setup per session
    return n_sessions, setups


variants = [
    ("v1 as locked", {}),
    ("rule 6 on B body, not high-low", {"b_body_based": True}),
    ("+ window to 11:00", {"b_body_based": True, "last_w": 85}),
    ("+ drop W-inside-B (rule 9 high/low)", {"b_body_based": True, "last_w": 85, "inside": False}),
    ("+ no bias", {"b_body_based": True, "last_w": 85, "inside": False, "bias": False}),
    ("+ N=6 range", {"b_body_based": True, "last_w": 85, "inside": False, "bias": False, "N": 6}),
]
print(f"bars {df.index[0].date()} to {df.index[-1].date()}")
for name, kw in variants:
    s, n = count(**kw)
    print(f"{name:40s} sessions {s:3d}  sessions with a setup {n:3d}  -> per 45 sessions ~{n / s * 45:4.1f}")
