"""Phase 1 verification tests for project structure, config, and instrument registry."""

from __future__ import annotations

import unittest
from pathlib import Path

from config.instruments import (
    DEFAULT_TIMEFRAME,
    SUPPORTED_INSTRUMENTS,
    SUPPORTED_TIMEFRAMES,
    get_instrument,
    get_timeframe,
    list_instruments,
)
from config.settings import BASE_DIR, get_settings
from utils.logger import get_logger


REQUIRED_DIRECTORIES = (
    "backend",
    "frontend",
    "models",
    "dataset",
    "dataset/raw",
    "dataset/processed",
    "database",
    "services",
    "utils",
    "config",
    "training",
    "backtesting",
    "reports",
    "tests",
)

REQUIRED_FILES = (
    "requirements.txt",
    ".env.example",
    ".gitignore",
    "README.md",
    "config/instruments.py",
    "config/settings.py",
    "utils/logger.py",
)

EXPECTED_SYMBOLS = (
    "XAU/USD",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/CHF",
)


class TestPhase1Setup(unittest.TestCase):
    """Verify the Phase 1 foundation is complete and consistent."""

    def test_required_directories_exist(self) -> None:
        for rel_path in REQUIRED_DIRECTORIES:
            target = BASE_DIR / rel_path
            self.assertTrue(target.is_dir(), f"Missing directory: {target}")

    def test_required_files_exist(self) -> None:
        for rel_path in REQUIRED_FILES:
            target = BASE_DIR / rel_path
            self.assertTrue(target.is_file(), f"Missing file: {target}")

    def test_supported_instruments_match_spec(self) -> None:
        self.assertEqual(tuple(SUPPORTED_INSTRUMENTS.keys()), EXPECTED_SYMBOLS)
        self.assertEqual(len(list_instruments()), 6)

        for symbol in EXPECTED_SYMBOLS:
            cfg = get_instrument(symbol.lower().replace("/", ""))
            self.assertEqual(cfg.symbol, symbol)
            self.assertGreater(cfg.pip_size, 0)
            self.assertGreater(cfg.default_spread_price, 0)
            self.assertTrue(cfg.slug.islower())
            self.assertNotIn("/", cfg.slug)

    def test_unsupported_instrument_raises(self) -> None:
        with self.assertRaises(KeyError):
            get_instrument("BTC/USD")

    def test_supported_timeframes_match_spec(self) -> None:
        self.assertEqual(set(SUPPORTED_TIMEFRAMES.keys()), {"5min", "15min", "1h", "4h"})
        self.assertIn(DEFAULT_TIMEFRAME, SUPPORTED_TIMEFRAMES)
        self.assertEqual(get_timeframe("1h").minutes, 60)
        with self.assertRaises(KeyError):
            get_timeframe("1d")

    def test_settings_and_logger_initialize(self) -> None:
        settings = get_settings()
        self.assertEqual(settings.app_name, "TradeSense AI")
        self.assertEqual(settings.lstm_sequence_length, 50)
        self.assertIsInstance(settings.base_dir, Path)
        self.assertIsInstance(settings.has_twelve_data_key, bool)

        logger = get_logger("tradesense.phase1_test")
        self.assertEqual(logger.name, "tradesense.phase1_test")

    def test_env_example_contains_required_keys(self) -> None:
        env_text = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
        for key in (
            "TWELVE_DATA_API_KEY",
            "TWELVE_DATA_RATE_LIMIT_PER_MIN",
            "TWELVE_DATA_DAILY_LIMIT",
            "DATABASE_URL",
            "API_HOST",
            "API_PORT",
            "BACKEND_URL",
            "LSTM_SEQUENCE_LENGTH",
        ):
            self.assertIn(f"{key}=", env_text, f"Missing key in .env.example: {key}")

    def test_env_file_not_hardcoded_with_secret(self) -> None:
        env_example = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
        self.assertIn("your_twelve_data_api_key_here", env_example)


if __name__ == "__main__":
    unittest.main()
