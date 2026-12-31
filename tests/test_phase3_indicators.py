"""Phase 3 verification tests for data cleaning and technical indicators."""

from __future__ import annotations

import importlib.util
import unittest

from services.data_cleaning import clean_candles
from services.indicators import (
    BASE_MODEL_FEATURE_COLUMNS,
    INDICATOR_COLUMNS,
    MIN_WARMUP_CANDLES,
    calculate_indicators,
    get_model_feature_columns,
)
from services.market_data.base import Candle

HAS_PANDAS_AND_TA = bool(
    importlib.util.find_spec("pandas") and importlib.util.find_spec("ta")
)


class TestDataCleaningPurePython(unittest.TestCase):
    """Tests that run without external dependencies."""

    def test_clean_candles_deduplicates_sorts_and_filters_invalid(self) -> None:
        raw = [
            # Valid later candle
            Candle("2026-12-30T08:00:00+00:00", 1.09, 1.10, 1.08, 1.095, 10.0),
            # Duplicate earlier candle (latest overwrites)
            Candle("2026-12-30T07:00:00+00:00", 1.08, 1.09, 1.07, 1.085, None),
            Candle("2026-12-30T07:00:00+00:00", 1.08, 1.092, 1.075, 1.09, None),
            # Invalid negative price
            Candle("2026-12-30T06:00:00+00:00", -1.0, 1.0, 0.5, 0.8, None),
            # Inconsistent OHLC (high < close)
            Candle("2026-12-30T05:00:00+00:00", 1.05, 1.05, 1.04, 1.07, None),
        ]
        cleaned, report = clean_candles(raw)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0].timestamp, "2026-12-30T07:00:00+00:00")
        self.assertAlmostEqual(cleaned[0].close, 1.09)
        self.assertEqual(report.duplicates_removed, 1)
        self.assertEqual(report.invalid_price_rows_removed, 1)
        self.assertEqual(report.ohlc_inconsistent_rows_removed, 1)
        self.assertEqual(report.missing_volume_rows, 1)
        self.assertTrue(report.volume_available)

    def test_clean_candles_can_fix_minor_wick_errors(self) -> None:
        raw = [
            Candle("2026-12-30T05:00:00+00:00", 1.05, 1.05, 1.04, 1.07, None),
        ]
        cleaned, report = clean_candles(raw, fix_minor_wick_errors=True)
        self.assertEqual(len(cleaned), 1)
        self.assertAlmostEqual(cleaned[0].high, 1.07)
        self.assertEqual(report.ohlc_inconsistent_rows_removed, 0)
        self.assertFalse(report.volume_available)

    def test_indicator_and_feature_schema(self) -> None:
        expected = {
            "rsi_14",
            "ema_20",
            "ema_50",
            "ema_200",
            "macd",
            "macd_signal",
            "macd_hist",
            "sma_20",
            "bb_upper",
            "bb_middle",
            "bb_lower",
            "bb_width",
            "atr_14",
            "stoch_k",
            "stoch_d",
        }
        self.assertEqual(set(INDICATOR_COLUMNS), expected)
        self.assertEqual(MIN_WARMUP_CANDLES, 200)
        cols_no_vol = get_model_feature_columns(include_volume=False)
        cols_with_vol = get_model_feature_columns(include_volume=True)
        self.assertEqual(len(cols_no_vol), len(BASE_MODEL_FEATURE_COLUMNS))
        self.assertNotIn("volume", cols_no_vol)
        self.assertIn("volume", cols_with_vol)


@unittest.skipUnless(HAS_PANDAS_AND_TA, "pandas and ta are not installed in this environment")
class TestTechnicalIndicatorsWithTa(unittest.TestCase):
    """Full indicator computation and no-lookahead verification tests."""

    def _sample_df(self, rows: int = 260):
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(42)
        base = 1.0800 + np.cumsum(rng.normal(0, 0.001, size=rows))
        opens = np.roll(base, 1)
        opens[0] = base[0]
        highs = np.maximum(opens, base) + np.abs(rng.normal(0.0005, 0.0002, size=rows))
        lows = np.minimum(opens, base) - np.abs(rng.normal(0.0005, 0.0002, size=rows))
        ts = pd.date_range("2026-01-01", periods=rows, freq="1h", tz="UTC")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": base,
                "volume": np.nan,
            }
        )

    def test_all_indicators_calculated_and_bounded(self) -> None:
        df = self._sample_df(260)
        out = calculate_indicators(df, drop_warmup=True)
        self.assertGreater(len(out), 40)
        for col in INDICATOR_COLUMNS:
            self.assertIn(col, out.columns)
            self.assertFalse(out[col].isna().any(), f"Unexpected NaN in {col}")
        self.assertTrue(((out["rsi_14"] >= 0) & (out["rsi_14"] <= 100)).all())
        self.assertTrue((out["bb_upper"] >= out["bb_middle"]).all())
        self.assertTrue((out["bb_middle"] >= out["bb_lower"]).all())
        self.assertTrue((out["atr_14"] > 0).all())

    def test_indicators_are_strictly_causal_no_future_leakage(self) -> None:
        import pandas as pd

        df1 = self._sample_df(260)
        df2 = df1.copy()
        # Shock the final candle drastically while keeping OHLC consistent
        df2.loc[df2.index[-1], ["open", "high", "low", "close"]] = [1.22, 1.30, 1.20, 1.25]

        out1 = calculate_indicators(df1, drop_warmup=False).iloc[:-1]
        out2 = calculate_indicators(df2, drop_warmup=False).iloc[:-1]

        for col in INDICATOR_COLUMNS:
            pd.testing.assert_series_equal(
                out1[col], out2[col], check_names=False, rtol=1e-12, atol=1e-12
            )


if __name__ == "__main__":
    unittest.main()
