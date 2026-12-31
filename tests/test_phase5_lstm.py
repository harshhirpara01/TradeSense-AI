"""Phase 5 verification tests for LSTM sequence building, metrics, and Keras training."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from config.settings import Settings
from training.lstm_sequences import (
    build_sequences,
    chronological_train_val_test_bounds,
    compute_regression_metrics,
)
from training.train_lstm import train_instrument_lstm

HAS_DL_STACK = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("tensorflow", "sklearn", "joblib", "pandas", "numpy")
)


class TestLSTMSequencesAndMetrics(unittest.TestCase):
    def test_compute_regression_metrics_exact(self) -> None:
        metrics = compute_regression_metrics([1.0, 2.0, 3.0], [1.5, 2.0, 2.0])
        # abs errors: 0.5, 0.0, 1.0 -> MAE = 0.5
        # sq errors: 0.25, 0.0, 1.0 -> MSE = 1.25 / 3
        self.assertAlmostEqual(metrics["mae"], 0.5, places=6)
        self.assertAlmostEqual(metrics["mse"], 1.25 / 3.0, places=6)
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(1.25 / 3.0), places=6)

    def test_build_sequences_is_strictly_causal(self) -> None:
        rows = 70
        features = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4)
        targets = np.arange(rows, dtype=np.float32)

        X, y, idxs = build_sequences(
            features, targets, sequence_length=50, start_target_index=50, end_target_index=60
        )
        self.assertEqual(X.shape, (10, 50, 4))
        self.assertEqual(y.shape, (10, 1))
        self.assertEqual(idxs[0], 50)
        self.assertEqual(idxs[-1], 59)
        # First window covers rows [0..49] and predicts row 50 (never includes row 50!)
        np.testing.assert_array_equal(X[0], features[0:50])
        self.assertEqual(float(y[0, 0]), 50.0)

        # Mutating future row 60 must not change X or y for indices < 60
        features_shocked = features.copy()
        features_shocked[60:] = 99999.0
        X2, y2, _ = build_sequences(
            features_shocked, targets, sequence_length=50, start_target_index=50, end_target_index=60
        )
        np.testing.assert_array_equal(X, X2)
        np.testing.assert_array_equal(y, y2)

    def test_chronological_bounds_split(self) -> None:
        fit_end, val_end, total = chronological_train_val_test_bounds(
            total_rows=300, sequence_length=50, train_ratio=0.8
        )
        self.assertEqual(val_end, 240)
        self.assertEqual(total, 300)
        self.assertGreater(fit_end, 50)
        self.assertLess(fit_end, val_end)
        with self.assertRaises(ValueError):
            chronological_train_val_test_bounds(total_rows=60, sequence_length=50)


@unittest.skipUnless(
    HAS_DL_STACK,
    "tensorflow, scikit-learn, joblib, or pandas not installed in this environment",
)
class TestLSTMTrainingPipeline(unittest.TestCase):
    def test_train_lstm_saves_model_scalers_and_metrics(self) -> None:
        import pandas as pd

        rng = np.random.default_rng(123)
        rows = 140
        close = 2600.0 + np.cumsum(rng.normal(0, 1.5, size=rows))
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=rows, freq="1h", tz="UTC"),
                "open": close - 0.5,
                "high": close + 1.2,
                "low": close - 1.2,
                "close": close,
                "volume": np.nan,
            }
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = Settings(models_dir=tmp / "models", reports_dir=tmp / "reports")
            meta = train_instrument_lstm(
                symbol="XAU/USD",
                df=df,
                timeframe="1h",
                settings=settings,
                sequence_length=20,
                epochs=2,
                batch_size=16,
                save_artifacts=True,
            )
            self.assertIn("mae", meta["metrics"])
            self.assertIn("mse", meta["metrics"])
            self.assertIn("rmse", meta["metrics"])
            self.assertTrue(Path(meta["artifacts"]["lstm_model"]).is_file())
            self.assertTrue(Path(meta["artifacts"]["scaler_x"]).is_file())
            self.assertTrue(Path(meta["artifacts"]["scaler_y"]).is_file())


if __name__ == "__main__":
    unittest.main()
