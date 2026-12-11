"""
SPY strategy modules, one per strategy, all scored by analysis/strategy_harness.py.
Specs: docs/strategies/. Streamlit-free.

    orb_5m.py          SPY-ORB-01   5-minute ORB, first-candle direction
    trend_breakout.py  SPY-TREND-01 / SPY-TREND-02  intraday trend breakout
    orbc_adapter.py    SPY-ORBC-v1  Aether's ORBC, converted to harness trades
    common.py          session splitting shared by the modules
"""
