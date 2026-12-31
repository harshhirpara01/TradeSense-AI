"""Phase 6 verification tests for multi-pair prediction engine consensus & error handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from config.instruments import get_instrument
from config.settings import Settings
from services.market_data.base import DataStatus, MarketDataResult
from services.prediction_engine import (
    CONFIDENCE_DISCLAIMER,
    AgreementStatus,
    ClassifierPrediction,
    LSTMForecast,
    PredictionEngine,
    combine_model_signals,
    compute_lstm_implied_signal,
)
from training.labeling import SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT


def _cls(model_type: str, code: int, label: str, conf: float) -> ClassifierPrediction:
    probs = {"SELL": 0.1, "WAIT": 0.1, "BUY": 0.1}
    probs[label] = conf
    return ClassifierPrediction(
        model_type=model_type,
        signal_code=code,
        signal_label=label,
        confidence=conf,
        probabilities=probs,
    )


def _lstm(code: int, label: str, current: float = 1.0800, pred: float = 1.0810) -> LSTMForecast:
    return LSTMForecast(
        predicted_close=pred,
        current_price=current,
        price_diff=pred - current,
        price_diff_pct=(pred - current) / current * 100.0,
        price_diff_pips=(pred - current) / 0.0001,
        implied_signal_code=code,
        implied_signal_label=label,
        sequence_length=50,
    )


class _EmptyMarketDataService:
    def get_historical_candles(self, symbol: str, timeframe: str, outputsize: int, force_refresh: bool):
        return MarketDataResult(
            symbol=symbol,
            timeframe=timeframe,
            candles=[],
            data_status=DataStatus.QUOTA_EXHAUSTED,
            is_live=False,
            is_stale=True,
            warning="Quota exhausted — feed is NOT live.",
        )


class TestPredictionEngineConsensus(unittest.TestCase):
    def test_full_agreement_buy(self) -> None:
        rf = _cls("random_forest", SIGNAL_BUY, "BUY", 0.72)
        xgb = _cls("xgboost", SIGNAL_BUY, "BUY", 0.68)
        lstm = _lstm(SIGNAL_BUY, "BUY")
        code, label, conf, status = combine_model_signals(rf, xgb, lstm)
        self.assertEqual(code, SIGNAL_BUY)
        self.assertEqual(label, "BUY")
        self.assertAlmostEqual(conf or 0.0, 0.70, places=4)
        self.assertEqual(status, AgreementStatus.FULL_AGREEMENT)

    def test_conflicting_classifiers_force_wait(self) -> None:
        rf = _cls("random_forest", SIGNAL_BUY, "BUY", 0.75)
        xgb = _cls("xgboost", SIGNAL_SELL, "SELL", 0.70)
        lstm = _lstm(SIGNAL_BUY, "BUY")
        code, label, conf, status = combine_model_signals(rf, xgb, lstm)
        self.assertEqual(code, SIGNAL_WAIT)
        self.assertEqual(label, "WAIT")
        self.assertIsNone(conf)
        self.assertEqual(status, AgreementStatus.CONFLICTING_SIGNALS)

    def test_classifiers_vs_lstm_conflict_forces_wait(self) -> None:
        rf = _cls("random_forest", SIGNAL_SELL, "SELL", 0.65)
        xgb = _cls("xgboost", SIGNAL_SELL, "SELL", 0.67)
        lstm = _lstm(SIGNAL_BUY, "BUY")
        code, label, conf, status = combine_model_signals(rf, xgb, lstm)
        self.assertEqual(code, SIGNAL_WAIT)
        self.assertEqual(label, "WAIT")
        self.assertEqual(status, AgreementStatus.CONFLICTING_SIGNALS)

    def test_classifiers_agree_without_lstm(self) -> None:
        rf = _cls("random_forest", SIGNAL_BUY, "BUY", 0.60)
        xgb = _cls("xgboost", SIGNAL_BUY, "BUY", 0.64)
        code, label, conf, status = combine_model_signals(rf, xgb, None)
        self.assertEqual(code, SIGNAL_BUY)
        self.assertEqual(label, "BUY")
        self.assertAlmostEqual(conf or 0.0, 0.62, places=4)
        self.assertEqual(status, AgreementStatus.CLASSIFIERS_AGREE_NO_LSTM)

    def test_neutral_wait_and_untrained_models(self) -> None:
        rf = _cls("random_forest", SIGNAL_WAIT, "WAIT", 0.58)
        xgb = _cls("xgboost", SIGNAL_WAIT, "WAIT", 0.62)
        code, label, conf, status = combine_model_signals(rf, xgb, _lstm(SIGNAL_WAIT, "WAIT"))
        self.assertEqual(code, SIGNAL_WAIT)
        self.assertEqual(status, AgreementStatus.NEUTRAL_WAIT)

        code2, label2, conf2, status2 = combine_model_signals(None, None, None)
        self.assertEqual(code2, SIGNAL_WAIT)
        self.assertIsNone(conf2)
        self.assertEqual(status2, AgreementStatus.MODELS_NOT_TRAINED)

    def test_lstm_implied_signal_uses_spread_threshold(self) -> None:
        eur = get_instrument("EUR/USD")  # default_spread_price = 0.00012
        self.assertEqual(compute_lstm_implied_signal(1.08000, 1.08005, eur), SIGNAL_WAIT)
        self.assertEqual(compute_lstm_implied_signal(1.08000, 1.08030, eur), SIGNAL_BUY)
        self.assertEqual(compute_lstm_implied_signal(1.08000, 1.07970, eur), SIGNAL_SELL)

    def test_engine_handles_no_market_data_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            settings = Settings(models_dir=tmp / "models", reports_dir=tmp / "reports")
            engine = PredictionEngine(
                settings=settings, market_data_service=_EmptyMarketDataService()  # type: ignore[arg-type]
            )
            res = engine.predict("XAU/USD", "1h")
            self.assertEqual(res.final_signal_label, "WAIT")
            self.assertEqual(res.data_status, DataStatus.QUOTA_EXHAUSTED)
            self.assertFalse(res.is_live_data)
            self.assertTrue(res.is_stale_data)
            self.assertEqual(res.disclaimer, CONFIDENCE_DISCLAIMER)
            self.assertEqual(res.agreement_status, AgreementStatus.MODELS_NOT_TRAINED)


if __name__ == "__main__":
    unittest.main()
