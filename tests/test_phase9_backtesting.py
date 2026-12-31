"""Phase 9 verification tests for trade simulator, cost accounting, and walk-forward folds."""

from __future__ import annotations

import unittest

from backtesting.engine import (
    BacktestConfig,
    combine_classifier_signals,
    compute_max_drawdown_pct,
    simulate_signals,
)
from backtesting.walk_forward import generate_walk_forward_folds
from config.instruments import get_instrument
from training.labeling import SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT


class TestBacktestEngine(unittest.TestCase):
    def test_simulate_signals_deducts_spread_and_commission(self) -> None:
        eur = get_instrument("EUR/USD")
        timestamps = [f"2026-01-01T0{i}:00:00+00:00" for i in range(6)]
        # Trade 1 (idx 0->2): BUY at 1.08000, exit at 1.08100 (+0.00100 gross = +$10 on 10,000 units)
        # Spread = 1.0 pip = 0.00010 (-$1), commission = $0.50 => net = +$8.50
        # Trade 2 (idx 2->4): SELL at 1.08100, exit at 1.08150 (-0.00050 gross = -$5)
        # Spread = -$1, commission = -$0.50 => net = -$6.50
        closes = [1.08000, 1.08040, 1.08100, 1.08120, 1.08150, 1.08160]
        signals = [SIGNAL_BUY, SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT, SIGNAL_WAIT, SIGNAL_WAIT]

        cfg = BacktestConfig(
            initial_balance=1000.0,
            horizon_candles=2,
            spread_pips=1.0,
            commission_per_trade=0.50,
            units_per_trade=10000.0,
        )
        res = simulate_signals(eur, "1h", "test_strat", timestamps, closes, signals, cfg)
        # Signal at idx 1 is skipped because trade 1 is open from idx 0..2
        self.assertEqual(res.total_trades, 2)
        self.assertEqual(res.winning_trades, 1)
        self.assertEqual(res.losing_trades, 1)
        self.assertAlmostEqual(res.win_rate, 50.0, places=2)
        self.assertAlmostEqual(res.total_pnl, 2.0, places=2)
        self.assertAlmostEqual(res.final_balance, 1002.0, places=2)
        self.assertAlmostEqual(res.profit_factor or 0.0, 8.5 / 6.5, places=3)
        self.assertGreater(res.max_drawdown_pct, 0.0)

    def test_zero_trades_and_all_wins_handle_profit_factor_safely(self) -> None:
        eur = get_instrument("EUR/USD")
        timestamps = [f"2026-01-01T0{i}:00:00+00:00" for i in range(4)]
        closes = [1.08, 1.09, 1.10, 1.11]

        no_trades = simulate_signals(eur, "1h", "idle", timestamps, closes, [SIGNAL_WAIT] * 4)
        self.assertEqual(no_trades.total_trades, 0)
        self.assertIsNone(no_trades.profit_factor)
        self.assertEqual(no_trades.win_rate, 0.0)

        all_wins = simulate_signals(
            eur,
            "1h",
            "winner",
            timestamps,
            closes,
            [SIGNAL_BUY, SIGNAL_WAIT, SIGNAL_WAIT, SIGNAL_WAIT],
            BacktestConfig(horizon_candles=2, spread_pips=0.0, units_per_trade=1000.0),
        )
        self.assertEqual(all_wins.winning_trades, 1)
        self.assertIsNone(all_wins.profit_factor)  # Avoid JSON-invalid Infinity

    def test_combine_classifier_signals_forces_wait_on_disagreement(self) -> None:
        rf = [SIGNAL_BUY, SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT]
        xgb = [SIGNAL_BUY, SIGNAL_SELL, SIGNAL_SELL, SIGNAL_BUY]
        self.assertEqual(
            combine_classifier_signals(rf, xgb),
            [SIGNAL_BUY, SIGNAL_WAIT, SIGNAL_SELL, SIGNAL_WAIT],
        )

    def test_max_drawdown_pct_calculation(self) -> None:
        # Peak 1200 -> trough 900 => 25.0% drawdown
        self.assertAlmostEqual(compute_max_drawdown_pct([1000, 1200, 900, 1100]), 25.0, places=4)

    def test_walk_forward_folds_are_purged_and_non_overlapping(self) -> None:
        folds = generate_walk_forward_folds(
            total_rows=400, n_folds=4, min_train_ratio=0.5, purge_gap=3
        )
        self.assertEqual(len(folds), 4)
        prev_test_end = -1
        for fold in folds:
            self.assertEqual(fold.train_start, 0)
            self.assertEqual(fold.test_start - fold.train_end, 3)
            self.assertGreater(fold.test_end, fold.test_start)
            self.assertGreaterEqual(fold.test_start, prev_test_end)
            prev_test_end = fold.test_end
        self.assertEqual(folds[-1].test_end, 400)


if __name__ == "__main__":
    unittest.main()
