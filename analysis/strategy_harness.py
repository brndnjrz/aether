"""
Strategy test harness: one scoring engine for every SPY strategy.

Streamlit-free. Strategies (analysis/strategies/) produce trade records in a
shared shape; this module simulates exits, measures results in R, runs the
random-direction control, cost sweeps, parameter sensitivity, and agreement
between strategies. Specs and the shared rules: docs/strategies/README.md.

Fill model (Aether convention, matches orbc_strategy.evaluate_orbc_trade):
- Entry at the signal bar's close; the walk starts at the next bar.
- Stops, targets and trailing stops are checked on closes. A crossed level
  books at the level (exit_price); the crossing close is kept as exit_close
  so metrics can also be run conservatively (fill="close").

Trade record keys (all strategies):
    strategy, session, direction ("long"/"short"), entry_time, entry_pos,
    entry_price, initial_stop, risk (per share), exit_time, exit_pos,
    exit_price, exit_close, exit_reason, r (gross, level fill),
    r_close (gross, close fill), r_long, r_short (gross R this entry would
    have made in each direction under the same rules; for the control).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_COST_BPS = 2.0
COST_SWEEP_BPS = (0.0, 1.0, 2.0, 5.0, 10.0)


# ── Exit simulation ───────────────────────────────────────────────────────

def simulate_exit(
    session: pd.DataFrame,
    entry_pos: int,
    direction: str,
    entry_price: float,
    stop_distance: float,
    *,
    target_r: Optional[float] = None,
    trail_distance: Optional[float] = None,
    exit_pos: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Walk one trade from the bar after `entry_pos` to `exit_pos` (default: the
    session's last bar), on closes.

    Order on each bar: target, then stop (same order as ORBC), then the
    trailing stop is tightened using that bar's close. The trail only ever
    tightens and never sits looser than the initial stop.
    """
    if stop_distance is None or not stop_distance > 0:
        raise ValueError("stop_distance must be positive")
    sign = 1.0 if direction == "long" else -1.0
    closes = session["Close"].to_numpy(dtype=float)
    last = len(closes) - 1 if exit_pos is None else min(exit_pos, len(closes) - 1)
    stop = entry_price - sign * stop_distance
    target = entry_price + sign * target_r * stop_distance if target_r else None
    best = entry_price

    exit_at, exit_price, reason = last, closes[last] if last > entry_pos else entry_price, "time_exit"
    for pos in range(entry_pos + 1, last + 1):
        close = closes[pos]
        if target is not None and (close - target) * sign >= 0:
            exit_at, exit_price, reason = pos, target, "target"
            break
        if (close - stop) * sign <= 0:
            exit_at, exit_price, reason = pos, stop, ("trail_stop" if stop != entry_price - sign * stop_distance else "stop")
            break
        if trail_distance:
            if (close - best) * sign > 0:
                best = close
            trailed = best - sign * trail_distance
            if (trailed - stop) * sign > 0:
                stop = trailed
    if entry_pos >= last:
        exit_at, exit_price, reason = entry_pos, entry_price, "no_bars"

    exit_close = closes[exit_at]
    return {
        "exit_pos": int(exit_at),
        "exit_time": session.index[exit_at],
        "exit_price": float(exit_price),
        "exit_close": float(exit_close),
        "exit_reason": reason,
        "r": float((exit_price - entry_price) * sign / stop_distance),
        "r_close": float((exit_close - entry_price) * sign / stop_distance),
    }


def both_direction_r(session, entry_pos, entry_price, stop_distance, **exit_rules) -> Dict[str, float]:
    """Gross R for this entry as a long and as a short, same rules mirrored (for the control)."""
    return {
        "r_long": simulate_exit(session, entry_pos, "long", entry_price, stop_distance, **exit_rules)["r"],
        "r_short": simulate_exit(session, entry_pos, "short", entry_price, stop_distance, **exit_rules)["r"],
    }


# ── Metrics ───────────────────────────────────────────────────────────────

def cost_in_r(trade: Dict[str, Any], cost_bps: float) -> float:
    """Round-trip cost, in R, for one trade."""
    risk = trade.get("risk") or 0.0
    if not risk > 0:
        return 0.0
    return trade["entry_price"] * cost_bps / 10_000.0 / risk


def net_r(trade: Dict[str, Any], cost_bps: float = DEFAULT_COST_BPS, fill: str = "level") -> float:
    gross = trade["r_close"] if fill == "close" else trade["r"]
    return gross - cost_in_r(trade, cost_bps)


def _drawdown_and_flat(r: np.ndarray) -> Dict[str, Any]:
    equity = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    dd = peak - equity
    # Longest run of trades without a new equity high.
    longest = run = 0
    high = 0.0
    for e in equity:
        if e > high + 1e-12:
            high, run = e, 0
        else:
            run += 1
            longest = max(longest, run)
    return {"max_drawdown_r": float(dd.max()) if len(dd) else 0.0, "longest_flat_trades": int(longest)}


def _losing_streak(r: np.ndarray) -> int:
    longest = run = 0
    for x in r:
        run = run + 1 if x <= 0 else 0
        longest = max(longest, run)
    return int(longest)


def _best_share(r: np.ndarray, top: float = 0.05) -> Optional[float]:
    total = float(r.sum())
    if len(r) == 0 or total <= 0:
        return None
    k = max(1, int(math.ceil(len(r) * top)))
    return float(np.sort(r)[::-1][:k].sum() / total)


def _daily_ratios(trades: List[Dict[str, Any]], r: np.ndarray, sessions: Optional[Sequence] = None) -> Dict[str, Any]:
    by_day: Dict[Any, float] = {}
    for t, x in zip(trades, r):
        by_day[t["session"]] = by_day.get(t["session"], 0.0) + float(x)
    days = list(sessions) if sessions is not None else sorted(by_day)
    daily = np.array([by_day.get(d, 0.0) for d in days], dtype=float)
    if len(daily) < 2 or daily.std(ddof=1) == 0:
        return {"sharpe_daily_r": None, "sortino_daily_r": None, "sessions": len(daily)}
    sharpe = daily.mean() / daily.std(ddof=1) * math.sqrt(252)
    downside = daily[daily < 0]
    sortino = (daily.mean() / downside.std(ddof=1) * math.sqrt(252)) if len(downside) > 1 and downside.std(ddof=1) > 0 else None
    # Longest stretch of sessions between equity highs.
    eq, high, run, longest = 0.0, 0.0, 0, 0
    for x in daily:
        eq += x
        if eq > high + 1e-12:
            high, run = eq, 0
        else:
            run += 1
            longest = max(longest, run)
    return {"sharpe_daily_r": float(sharpe), "sortino_daily_r": float(sortino) if sortino is not None else None,
            "sessions": len(daily), "longest_flat_sessions": int(longest)}


def _core(trades: List[Dict[str, Any]], cost_bps: float, fill: str) -> Dict[str, Any]:
    r = np.array([net_r(t, cost_bps, fill) for t in trades], dtype=float)
    if len(r) == 0:
        return {"trades": 0}
    wins, losses = r[r > 0], r[r <= 0]
    gross_loss = -losses.sum()
    return {
        "trades": int(len(r)),
        "win_rate": float(len(wins) / len(r)),
        "total_r": float(r.sum()),
        "avg_r": float(r.mean()),
        "profit_factor": float(wins.sum() / gross_loss) if gross_loss > 0 else None,
        "max_losing_streak": _losing_streak(r),
        "best_5pct_share": _best_share(r),
        **_drawdown_and_flat(r),
    }


def metrics(
    trades: List[Dict[str, Any]],
    cost_bps: float = DEFAULT_COST_BPS,
    fill: str = "level",
    sessions: Optional[Sequence] = None,
) -> Dict[str, Any]:
    """
    Every shared measurement for one strategy's trades, in time order.
    `sessions`: all eligible sessions (so days with no trade count as 0R in
    Sharpe/Sortino); defaults to sessions that had a trade.
    """
    trades = sorted(trades, key=lambda t: pd.Timestamp(t["entry_time"]))
    out = {"cost_bps": cost_bps, "fill": fill, **_core(trades, cost_bps, fill)}
    if not trades:
        return out
    r = np.array([net_r(t, cost_bps, fill) for t in trades], dtype=float)
    out.update(_daily_ratios(trades, r, sessions))
    out["trades_per_session"] = out["trades"] / out["sessions"] if out.get("sessions") else None
    out["by_direction"] = {
        d: _core([t for t in trades if t["direction"] == d], cost_bps, fill) for d in ("long", "short")
    }
    out["exit_reasons"] = pd.Series([t["exit_reason"] for t in trades]).value_counts().to_dict()
    return out


def cost_sweep(trades: List[Dict[str, Any]], bps_values: Iterable[float] = COST_SWEEP_BPS, fill: str = "level") -> List[Dict[str, Any]]:
    """Total and average R at each cost level."""
    rows = []
    for bps in bps_values:
        m = _core(trades, bps, fill)
        rows.append({"cost_bps": bps, "trades": m.get("trades", 0), "total_r": m.get("total_r"),
                     "avg_r": m.get("avg_r"), "profit_factor": m.get("profit_factor")})
    return rows


# ── Random-direction control ──────────────────────────────────────────────

def random_direction_control(
    trades: List[Dict[str, Any]],
    n_runs: int = 10_000,
    seed: int = 0,
    cost_bps: float = DEFAULT_COST_BPS,
) -> Dict[str, Any]:
    """
    Does the strategy's choice of direction add anything beyond its exits?

    Keeps every trade's entry bar, stop distance and exit rules, and assigns a
    random direction (50/50) per trade, n_runs times. Each trade's R in both
    directions is precomputed (r_long / r_short), so this is a vectorized draw.
    Caveat: the entry set is held fixed, so it ignores how a different
    direction would have changed later entries.

    p_value = share of random runs whose total R is >= the actual total.
    """
    if not trades:
        return {"trades": 0}
    costs = np.array([cost_in_r(t, cost_bps) for t in trades])
    long_r = np.array([t["r_long"] for t in trades]) - costs
    short_r = np.array([t["r_short"] for t in trades]) - costs
    actual = float(sum(net_r(t, cost_bps) for t in trades))
    rng = np.random.default_rng(seed)
    picks = rng.random((n_runs, len(trades))) < 0.5
    totals = np.where(picks, long_r, short_r).sum(axis=1)
    return {
        "trades": len(trades),
        "n_runs": n_runs,
        "cost_bps": cost_bps,
        "actual_total_r": actual,
        "random_mean_total_r": float(totals.mean()),
        "random_p05": float(np.percentile(totals, 5)),
        "random_p95": float(np.percentile(totals, 95)),
        "percentile_of_actual": float((totals < actual).mean() * 100),
        "p_value": float(((totals >= actual).sum() + 1) / (n_runs + 1)),
    }


# ── Parameter sensitivity ─────────────────────────────────────────────────

def sensitivity(run_fn: Callable[..., List[Dict[str, Any]]], grid: List[Dict[str, Any]],
                cost_bps: float = DEFAULT_COST_BPS) -> List[Dict[str, Any]]:
    """
    Run `run_fn(**params)` for each params dict and tabulate the core metrics.
    For showing robustness after a strategy passes, never for choosing settings.
    """
    rows = []
    for params in grid:
        m = _core(run_fn(**params), cost_bps, "level")
        rows.append({"params": params, **{k: m.get(k) for k in ("trades", "total_r", "avg_r", "profit_factor", "max_drawdown_r")}})
    return rows


# ── Agreement between strategies ──────────────────────────────────────────

def agreement(
    trades_by_strategy: Dict[str, List[Dict[str, Any]]],
    window_minutes: int = 30,
    cost_bps: float = DEFAULT_COST_BPS,
) -> Dict[str, Any]:
    """
    For each strategy: results on trades where another strategy entered the
    same direction, same session, within `window_minutes`, vs trades where
    none did. Each strategy's own trades and results are unchanged.
    """
    window = pd.Timedelta(minutes=window_minutes)
    out: Dict[str, Any] = {"window_minutes": window_minutes, "by_strategy": {}}
    for name, trades in trades_by_strategy.items():
        agreed, alone = [], []
        for t in trades:
            t_time = pd.Timestamp(t["entry_time"])
            partners = sorted({
                other for other, others in trades_by_strategy.items() if other != name
                for o in others
                if o["session"] == t["session"] and o["direction"] == t["direction"]
                and abs(pd.Timestamp(o["entry_time"]) - t_time) <= window
            })
            (agreed if partners else alone).append({**t, "agreed_with": partners})
        out["by_strategy"][name] = {
            "with_agreement": _core(agreed, cost_bps, "level"),
            "without_agreement": _core(alone, cost_bps, "level"),
        }
    return out


# ── Report helper ─────────────────────────────────────────────────────────

def full_report(name: str, trades: List[Dict[str, Any]], sessions: Optional[Sequence] = None,
                n_runs: int = 10_000, seed: int = 0) -> Dict[str, Any]:
    """Everything the registry asks for, for one strategy."""
    return {
        "strategy": name,
        "metrics_level_fill": metrics(trades, sessions=sessions),
        "metrics_close_fill": metrics(trades, fill="close", sessions=sessions),
        "cost_sweep": cost_sweep(trades),
        "random_direction_control": random_direction_control(trades, n_runs=n_runs, seed=seed),
    }
