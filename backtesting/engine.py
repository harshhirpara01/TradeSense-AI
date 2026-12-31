"""Core historical trade simulator and risk/return metrics calculator.

Features:
- Non-overlapping sequential trade execution on unseen out-of-sample signals.
- Explicit round-turn spread (in pips) and commission deductions on every trade.
- Computes Win Rate, Total PnL, Return %, Max Drawdown %, Profit Factor,
  and an equity curve safe for JSON serialization (never emits NaN/Infinity).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from config.instruments import InstrumentConfig
from training.labeling import SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT


@dataclass(frozen=True)
class TradeRecord:
    """Single simulated round-turn trade."""

    entry_timestamp: str
    exit_timestamp: str
    direction: str  # "BUY" or "SELL"
    entry_price: float
    exit_price: float
    gross_price_diff: float
    spread_cost_price: float
    net_price_diff: float
    gross_pnl: float
    commission_cost: float
    net_pnl: float
    equity_after: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BacktestConfig:
    """Configurable simulation and transaction-cost parameters."""

    initial_balance: float = 10000.0
    horizon_candles: int = 3
    spread_pips: Optional[float] = None  # Defaults to instrument.default_spread_pips
    commission_per_trade: float = 0.0
    # When None, uses 1.0 unit (troy oz) for metals (XAU/USD) and 10,000 units (mini lot) for Forex
    units_per_trade: Optional[float] = None


@dataclass
class BacktestResult:
    """Complete performance summary for one strategy on unseen historical data."""

    symbol: str
    timeframe: str
    strategy_name: str
    start_timestamp: Optional[str]
    end_timestamp: Optional[str]
    initial_balance: float
    final_balance: float
    total_pnl: float
    return_pct: float
    win_rate: float
    max_drawdown_pct: float
    profit_factor: Optional[float]
    total_trades: int
    winning_trades: int
    losing_trades: int
    spread_pips: float
    commission_per_trade: float
    equity_curve: List[Dict[str, Any]] = field(default_factory=list)
    trades: List[TradeRecord] = field(default_factory=list)
    notes: str = (
        "Historical walk-forward simulation with spread/cost deductions. "
        "Past simulation results do not guarantee future trading profitability."
    )

    def to_dict(self, include_trades: bool = False) -> Dict[str, Any]:
        data = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "strategy_name": self.strategy_name,
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "initial_balance": self.initial_balance,
            "final_balance": self.final_balance,
            "total_pnl": self.total_pnl,
            "return_pct": self.return_pct,
            "win_rate": self.win_rate,
            "max_drawdown_pct": self.max_drawdown_pct,
            "profit_factor": self.profit_factor,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "spread_pips": self.spread_pips,
            "commission_per_trade": self.commission_per_trade,
            "equity_curve": self.equity_curve,
            "notes": self.notes,
        }
        if include_trades:
            data["trades"] = [t.to_dict() for t in self.trades]
        return data


def compute_max_drawdown_pct(equities: Sequence[float]) -> float:
    """Compute maximum peak-to-trough percentage drawdown across an equity curve."""
    if len(equities) < 2:
        return 0.0
    peak = float(equities[0])
    max_dd = 0.0
    for val in equities:
        eq = float(val)
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 4)


def combine_classifier_signals(
    rf_signals: Sequence[int],
    xgb_signals: Sequence[int],
) -> List[int]:
    """Return agreed BUY/SELL signals; force WAIT (0) whenever models disagree."""
    if len(rf_signals) != len(xgb_signals):
        raise ValueError("rf_signals and xgb_signals must have equal length.")
    combined: List[int] = []
    for rf_s, xgb_s in zip(rf_signals, xgb_signals):
        if int(rf_s) == int(xgb_s) and int(rf_s) in (SIGNAL_BUY, SIGNAL_SELL):
            combined.append(int(rf_s))
        else:
            combined.append(SIGNAL_WAIT)
    return combined


def simulate_signals(
    instrument: InstrumentConfig,
    timeframe: str,
    strategy_name: str,
    timestamps: Sequence[str],
    closes: Sequence[float],
    signals: Sequence[int],
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """Simulate non-overlapping trades from out-of-sample signals with real costs.

    Each ``BUY`` (1) or ``SELL`` (-1) at index ``t`` opens a trade at ``closes[t]``
    and closes it at ``closes[t + horizon_candles]``. The simulator skips signals
    occurring while a trade is already open.
    """
    cfg = config or BacktestConfig()
    n = len(closes)
    if not (n == len(timestamps) == len(signals)):
        raise ValueError("timestamps, closes, and signals must have equal length.")
    if cfg.horizon_candles < 1:
        raise ValueError("horizon_candles must be >= 1.")

    spread_pips = (
        cfg.spread_pips if cfg.spread_pips is not None else instrument.default_spread_pips
    )
    spread_price = max(0.0, float(spread_pips)) * instrument.pip_size
    commission = max(0.0, float(cfg.commission_per_trade))
    if cfg.units_per_trade is not None:
        units = float(cfg.units_per_trade)
    else:
        units = 1.0 if instrument.asset_class == "metal" else 10000.0

    equity = float(cfg.initial_balance)
    equity_curve: List[Dict[str, Any]] = []
    if n > 0:
        equity_curve.append({"timestamp": str(timestamps[0]), "equity": round(equity, 2)})

    trades: List[TradeRecord] = []
    gross_profit = 0.0
    gross_loss = 0.0
    winning_trades = 0
    losing_trades = 0

    idx = 0
    while idx < n - cfg.horizon_candles:
        sig = int(signals[idx])
        if sig not in (SIGNAL_BUY, SIGNAL_SELL):
            idx += 1
            continue

        exit_idx = idx + cfg.horizon_candles
        entry_price = float(closes[idx])
        exit_price = float(closes[exit_idx])

        # Price movement in favor of position direction
        gross_diff = (exit_price - entry_price) if sig == SIGNAL_BUY else (entry_price - exit_price)
        net_diff = gross_diff - spread_price

        # Convert quote-currency PnL accurately to USD account currency
        quote_gross_pnl = gross_diff * units
        quote_spread_cost = spread_price * units
        if instrument.quote_currency == "USD":
            gross_pnl = quote_gross_pnl
            spread_cost_currency = quote_spread_cost
        elif instrument.base_currency == "USD" and exit_price > 0:
            gross_pnl = quote_gross_pnl / exit_price
            spread_cost_currency = quote_spread_cost / exit_price
        else:
            gross_pnl = quote_gross_pnl
            spread_cost_currency = quote_spread_cost
        net_pnl = gross_pnl - spread_cost_currency - commission
        equity += net_pnl

        if net_pnl > 0:
            winning_trades += 1
            gross_profit += net_pnl
        elif net_pnl < 0:
            losing_trades += 1
            gross_loss += abs(net_pnl)

        trades.append(
            TradeRecord(
                entry_timestamp=str(timestamps[idx]),
                exit_timestamp=str(timestamps[exit_idx]),
                direction="BUY" if sig == SIGNAL_BUY else "SELL",
                entry_price=round(entry_price, instrument.price_decimals + 1),
                exit_price=round(exit_price, instrument.price_decimals + 1),
                gross_price_diff=round(gross_diff, instrument.price_decimals + 2),
                spread_cost_price=round(spread_price, instrument.price_decimals + 2),
                net_price_diff=round(net_diff, instrument.price_decimals + 2),
                gross_pnl=round(gross_pnl, 2),
                commission_cost=round(commission, 2),
                net_pnl=round(net_pnl, 2),
                equity_after=round(equity, 2),
            )
        )
        equity_curve.append({"timestamp": str(timestamps[exit_idx]), "equity": round(equity, 2)})
        # Advance to exit_idx (non-overlapping trades)
        idx = exit_idx

    total_trades = len(trades)
    total_pnl = equity - cfg.initial_balance
    return_pct = (total_pnl / cfg.initial_balance * 100.0) if cfg.initial_balance > 0 else 0.0
    win_rate = (winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0
    profit_factor = (
        round(gross_profit / gross_loss, 4)
        if gross_loss > 0
        else None
    )
    max_dd = compute_max_drawdown_pct([pt["equity"] for pt in equity_curve])

    return BacktestResult(
        symbol=instrument.symbol,
        timeframe=timeframe,
        strategy_name=strategy_name,
        start_timestamp=str(timestamps[0]) if n > 0 else None,
        end_timestamp=str(timestamps[-1]) if n > 0 else None,
        initial_balance=round(cfg.initial_balance, 2),
        final_balance=round(equity, 2),
        total_pnl=round(total_pnl, 2),
        return_pct=round(return_pct, 4),
        win_rate=round(win_rate, 2),
        max_drawdown_pct=max_dd,
        profit_factor=profit_factor,
        total_trades=total_trades,
        winning_trades=winning_trades,
        losing_trades=losing_trades,
        spread_pips=round(float(spread_pips), 3),
        commission_per_trade=round(commission, 2),
        equity_curve=equity_curve,
        trades=trades,
    )
