"""Plain 1:1 ORBC in Aether on a TradingView CSV (runbook step 3, Aether side).

Usage, from the aether folder: .venv/bin/python -I tradingview/python/aether_orbc_plain.py <tv.csv>
"""
import sys
from pathlib import Path

import pandas as pd

# This file lives in aether/tradingview/python/, so parents[2] is the aether repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.indicators import calculate_indicators  # noqa: E402
from analysis.orbc_strategy import ORBCConfig, backtest_orbc  # noqa: E402

df = pd.read_csv(sys.argv[1], index_col=0)
df.index = pd.to_datetime(df.index, utc=True)
cfg = ORBCConfig(require_volume=False, require_vwap=False, require_atr=False,
                 confirmation_closes=2, max_confirmation_closes=2, target_rr=1.0)
res = backtest_orbc("SPY", cfg, df=calculate_indicators(df))
print(f"sessions {res.get('num_sessions')}  trades {res.get('num_trades')}")
for t in res["trades"]:
    ts = pd.Timestamp(t["timestamp"]).tz_convert("America/New_York")
    print(ts, t["direction"], t["entry_price"], t["exit_reason"], t["return_pct"])
