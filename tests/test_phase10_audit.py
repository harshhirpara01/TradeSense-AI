"""Phase 10 final audit tests: AST integrity, FX PnL conversion, and metal sizing."""

from __future__ import annotations

import ast
import unittest

from backtesting.engine import BacktestConfig, simulate_signals
from config.instruments import get_instrument
from config.settings import BASE_DIR
from training.labeling import SIGNAL_BUY, SIGNAL_WAIT

SOURCE_PACKAGES = (
    "backend",
    "backtesting",
    "config",
    "database",
    "frontend",
    "services",
    "training",
    "utils",
)


class TestPhase10FinalAudit(unittest.TestCase):
    def test_all_source_files_parse_cleanly(self) -> None:
        parsed_count = 0
        for pkg in SOURCE_PACKAGES:
            for py_file in (BASE_DIR / pkg).rglob("*.py"):
                source = py_file.read_text(encoding="utf-8")
                ast.parse(source, filename=str(py_file))
                parsed_count += 1
        self.assertGreaterEqual(parsed_count, 20)

    def test_usd_jpy_pnl_converts_jpy_to_usd(self) -> None:
        usdjpy = get_instrument("USD/JPY")
        timestamps = ["2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00"]
        closes = [150.000, 151.000]
        res = simulate_signals(
            usdjpy,
            "1h",
            "fx_conv",
            timestamps,
            closes,
            [SIGNAL_BUY, SIGNAL_WAIT],
            BacktestConfig(horizon_candles=1, spread_pips=0.0, units_per_trade=10000.0),
        )
        # 1.00 JPY * 10,000 = 10,000 JPY / 151.00 = $66.23 (NOT $10,000!)
        self.assertAlmostEqual(res.total_pnl, 10000.0 / 151.0, places=2)

    def test_xau_usd_uses_metal_default_sizing(self) -> None:
        gold = get_instrument("XAU/USD")
        timestamps = ["2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00"]
        closes = [2650.00, 2660.00]
        res = simulate_signals(
            gold,
            "1h",
            "metal_default",
            timestamps,
            closes,
            [SIGNAL_BUY, SIGNAL_WAIT],
            BacktestConfig(horizon_candles=1, spread_pips=0.0),
        )
        # Default 1.0 troy oz -> $10 profit on a $10 move
        self.assertAlmostEqual(res.total_pnl, 10.0, places=2)

    def test_no_secret_env_file_exists_with_real_token_in_example(self) -> None:
        env_example = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
        self.assertIn("your_twelve_data_api_key_here", env_example)


if __name__ == "__main__":
    unittest.main()
