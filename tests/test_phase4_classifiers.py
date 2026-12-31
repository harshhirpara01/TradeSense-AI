"""Phase 4 verification tests for cost-aware labeling, artifacts, RF, and XGBoost."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from config.instruments import get_instrument
from config.settings import Settings
from training.artifacts import get_model_paths
from training.labeling import (
    CLASS_TO_XGB,
    SIGNAL_BUY,
    SIGNAL_SELL,
    SIGNAL_WAIT,
    XGB_TO_CLASS,
    LabelingConfig,
    class_distribution,
    compute_signal_labels_from_closes,
    purged_chronological_split_indices,
)
from training.train_classifiers import train_instrument_classifiers

HAS_ML_STACK = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("pandas", "numpy", "sklearn", "xgboost", "joblib")
)


class TestLabelingAndArtifactsPurePython(unittest.TestCase):
    def test_cost_aware_labeling_respects_spread_threshold_and_horizon(self) -> None:
        inst = get_instrument("EUR/USD")
        cfg = LabelingConfig.from_instrument(inst, horizon_candles=2, cost_multiplier=2.0)
        # spread=0.00012, threshold=0.00024
        self.assertAlmostEqual(cfg.threshold_price, 0.00024, places=8)

        closes = [1.08000, 1.08010, 1.08030, 1.08015, 1.07990]
        labels = compute_signal_labels_from_closes(
            closes, horizon_candles=cfg.horizon_candles, threshold_price=cfg.threshold_price
        )
        # idx 0 -> 1.08030 - 1.08000 = +0.00030 > 0.00024 => BUY (1)
        # idx 1 -> 1.08015 - 1.08010 = +0.00005 within threshold => WAIT (0)
        # idx 2 -> 1.07990 - 1.08030 = -0.00040 < -0.00024 => SELL (-1)
        # idx 3, 4 -> None (no future data)
        self.assertEqual(labels, [SIGNAL_BUY, SIGNAL_WAIT, SIGNAL_SELL, None, None])

        dist = class_distribution([SIGNAL_BUY, SIGNAL_WAIT, SIGNAL_SELL, SIGNAL_BUY])
        self.assertEqual(dist, {"SELL": 1, "WAIT": 1, "BUY": 2})

    def test_class_mappings_are_bijective(self) -> None:
        for canonical, xgb_id in CLASS_TO_XGB.items():
            self.assertEqual(XGB_TO_CLASS[xgb_id], canonical)

    def test_purged_chronological_split(self) -> None:
        train_end, test_start = purged_chronological_split_indices(
            total_rows=100, train_ratio=0.8, purge_gap=3
        )
        self.assertEqual(train_end, 80)
        self.assertEqual(test_start, 83)
        with self.assertRaises(ValueError):
            purged_chronological_split_indices(total_rows=10, train_ratio=0.8, purge_gap=3)

    def test_per_instrument_artifact_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = Settings(models_dir=tmp / "models", reports_dir=tmp / "reports")
            xau = get_model_paths("XAU/USD", "1h", settings=settings)
            eur = get_model_paths("EUR/USD", "1h", settings=settings)
            self.assertNotEqual(xau.rf_model, eur.rf_model)
            self.assertNotEqual(xau.xgb_model, eur.xgb_model)
            self.assertIn("xau_usd", str(xau.rf_model))
            self.assertIn("eur_usd", str(eur.xgb_model))


@unittest.skipUnless(
    HAS_ML_STACK,
    "pandas, scikit-learn, xgboost, or joblib not installed in this environment",
)
class TestClassifierTrainingPipeline(unittest.TestCase):
    def test_train_rf_and_xgb_and_persist_artifacts(self) -> None:
        import numpy as np
        import pandas as pd
        from services.indicators import INDICATOR_COLUMNS

        rng = np.random.default_rng(7)
        rows = 240
        close = 1.08 + np.cumsum(rng.normal(0, 0.0008, size=rows))
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=rows, freq="1h", tz="UTC"),
                "open": close - 0.0001,
                "high": close + 0.0004,
                "low": close - 0.0004,
                "close": close,
                "volume": np.nan,
            }
        )
        for col in INDICATOR_COLUMNS:
            df[col] = rng.normal(50.0 if "rsi" in col or "stoch" in col else 1.08, 1.0, size=rows)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = Settings(models_dir=tmp / "models", reports_dir=tmp / "reports")
            summary = train_instrument_classifiers(
                symbol="EUR/USD",
                df=df,
                timeframe="1h",
                settings=settings,
                horizon_candles=3,
                cost_multiplier=1.0,
                save_artifacts=True,
            )
            self.assertIn("accuracy", summary["random_forest"]["metrics"])
            self.assertIn("accuracy", summary["xgboost"]["metrics"])
            self.assertEqual(len(summary["random_forest"]["metrics"]["confusion_matrix"]), 3)
            self.assertTrue(Path(summary["artifacts"]["rf_model"]).is_file())
            self.assertTrue(Path(summary["artifacts"]["xgb_model"]).is_file())
            self.assertTrue(Path(summary["artifacts"]["report"]).is_file())


if __name__ == "__main__":
    unittest.main()
