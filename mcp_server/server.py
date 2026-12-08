"""
Aether MCP server (stdio). Read-only tools over Aether's analysis layer.

Register from the aether/ folder:
    claude mcp add -s local aether -- "$PWD/.venv/bin/python" "$PWD/mcp_server/server.py"

stdout carries the MCP protocol, so all logging goes to stderr.
"""
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Make `analysis`, `data`, `config`, `portfolio` importable however the server is launched.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logging.basicConfig(
    stream=sys.stderr,
    level=os.getenv("AETHER_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
for _noisy in ("yfinance", "urllib3", "peewee"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

from mcp_server import tools  # noqa: E402

INSTRUCTIONS = """\
Aether: a personal trading-research app. These tools are READ-ONLY: they never place trades,
train models, generate or log predictions, or write to Aether's storage.

How to use them like a disciplined analyst:
1. Start with market_context (regime and VIX set position size before any ticker).
2. Before trusting any model output, call model_track_record and report n_resolved and the verdict.
   Small samples are weak evidence; say so.
3. Treat a setup as real only with 2+ independent confirmations (e.g. orbc_scan + mtf_setup + daytrading_signals).
4. Always state sample sizes, which bars were used (finished vs forming), and any tool notes.
5. Not financial advice. The user decides and executes every trade.
"""

server = MCPServer(name="aether", instructions=INSTRUCTIONS, version="0.1.0")

_RO = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=True)


@server.tool(description="Market tape: index prices, VIX (with 1-week change), S&P 500 regime vs its 200-day MA, "
             "S&P Markov regime, and 1M/3M sector performance. Call first in any session.", annotations=_RO)
def market_context() -> Dict[str, Any]:
    return tools.market_context()


@server.tool(description="Daily snapshot for one ticker: price and change, day range, ATR %, RSI, volume vs 20-day, "
             "52-week position, moving averages, regime, and signal summary.", annotations=_RO)
def ticker_snapshot(ticker: str) -> Dict[str, Any]:
    return tools.ticker_snapshot(ticker)


@server.tool(description="Aether's four Day Trading cards (VWAP, momentum, volume, trend alignment) for an intraday "
             "interval (1m, 5m, 15m, 30m, 1h). Finished bars by default.", annotations=_RO)
def daytrading_signals(ticker: str, interval: str = "5m", use_forming_bar: bool = False) -> Dict[str, Any]:
    return tools.daytrading_signals(ticker, interval, use_forming_bar)


@server.tool(description="Opening Range Breakout Confirmation (ORBC) state for the latest session with Aether's "
             "default rules: opening range, confirmed signals, and filter rejections.", annotations=_RO)
def orbc_scan(ticker: str = "SPY", interval: str = "5m") -> Dict[str, Any]:
    return tools.orbc_scan(ticker, interval)


@server.tool(description="Multi-timeframe long setup: 4H trend, 30m pullback to support, 5m structure shift, and tape "
             "check. Finished bars only. Returns entry/stop/target when all four stages pass.", annotations=_RO)
def mtf_setup(ticker: str = "SPY") -> Dict[str, Any]:
    return tools.mtf_setup(ticker)


@server.tool(description="Flag and pennant continuation patterns with Aether's 0-100 confidence score "
             "(daily by default; intraday intervals use 60 days).", annotations=_RO)
def flag_pennant(ticker: str, interval: str = "1d", min_confidence: float = 60.0) -> Dict[str, Any]:
    return tools.flag_pennant(ticker, interval, min_confidence)


@server.tool(description="Horizon Cockpit: the latest SAVED prediction for each model (5m, 15m, 30m, 1h, daily), "
             "whether they agree, expiry, staleness, and cost check. Never generates a prediction.", annotations=_RO)
def horizon_consensus(ticker: str = "SPY") -> Dict[str, Any]:
    return tools.horizon_consensus(ticker)


@server.tool(description="Horizon Scoreboard: trained vs live accuracy, graded sample size (n_resolved), net edge "
             "after costs, and a verdict per model. Use before trusting any model output.", annotations=_RO)
def model_track_record(ticker: str = "SPY") -> Dict[str, Any]:
    return tools.model_track_record(ticker)


@server.tool(description="The user's options trade journal: round trips, win rate, P&L, by option type, hold time "
             "and ticker. Opens the database read-only.", annotations=_RO)
def journal_stats(ticker: Optional[str] = None) -> Dict[str, Any]:
    return tools.journal_stats(ticker)


if __name__ == "__main__":
    server.run("stdio")
