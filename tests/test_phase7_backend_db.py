"""Phase 7 verification tests for SQLAlchemy models, repository, and FastAPI backend."""

from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

from config.settings import BASE_DIR
from database import EXPECTED_TABLES

HAS_SQLALCHEMY = importlib.util.find_spec("sqlalchemy") is not None
HAS_FASTAPI = bool(
    importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx")
)


class TestDatabaseAndBackendSchemaPurePython(unittest.TestCase):
    def test_models_define_all_six_required_tables(self) -> None:
        source = (BASE_DIR / "database" / "models.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        table_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__tablename__":
                        if isinstance(node.value, ast.Constant):
                            table_names.add(node.value.value)
        self.assertEqual(table_names, set(EXPECTED_TABLES))

    def test_backend_defines_core_endpoints(self) -> None:
        source = (BASE_DIR / "backend" / "main.py").read_text(encoding="utf-8")
        for route in (
            "/api/v1/health",
            "/api/v1/instruments",
            "/api/v1/market/quote/{symbol:path}",
            "/api/v1/market/candles/{symbol:path}",
            "/api/v1/predictions/{symbol:path}",
            "/api/v1/predictions/run/{symbol:path}",
            "/api/v1/predictions/history/{symbol:path}",
            "/api/v1/models/metrics/{symbol:path}",
            "/api/v1/backtest/{symbol:path}",
        ):
            self.assertIn(route, source, f"Missing FastAPI route: {route}")


@unittest.skipUnless(HAS_SQLALCHEMY, "sqlalchemy is not installed in this environment")
class TestDatabaseRepositoryRoundtrip(unittest.TestCase):
    def test_all_tables_create_and_roundtrip_in_sqlite(self) -> None:
        from sqlalchemy.orm import sessionmaker

        from database.connection import create_db_engine, init_db
        from database.models import Base
        from database.repository import (
            get_latest_backtests,
            get_latest_model_metrics,
            list_prediction_history,
            save_backtest_result,
            save_model_metrics,
            save_prediction,
            upsert_market_candles,
        )
        from services.market_data.base import Candle, DataStatus
        from services.prediction_engine import (
            AgreementStatus,
            ClassifierPrediction,
            LSTMForecast,
            PredictionResult,
        )

        engine = create_db_engine("sqlite:///:memory:")
        init_db(engine)
        self.assertEqual(set(Base.metadata.tables.keys()), set(EXPECTED_TABLES))

        Session = sessionmaker(bind=engine)
        with Session() as session:
            saved = upsert_market_candles(
                session,
                "EUR/USD",
                "1h",
                [Candle("2026-12-30T08:00:00+00:00", 1.08, 1.09, 1.07, 1.085, None)],
            )
            self.assertEqual(saved, 1)

            pred = PredictionResult(
                symbol="EUR/USD",
                timeframe="1h",
                prediction_timestamp="2026-12-30T08:05:00+00:00",
                current_price=1.085,
                final_signal_code=1,
                final_signal_label="BUY",
                combined_confidence=0.71,
                agreement_status=AgreementStatus.FULL_AGREEMENT,
                random_forest=ClassifierPrediction("random_forest", 1, "BUY", 0.72, {"SELL": 0.1, "WAIT": 0.18, "BUY": 0.72}),
                xgboost=ClassifierPrediction("xgboost", 1, "BUY", 0.70, {"SELL": 0.1, "WAIT": 0.2, "BUY": 0.70}),
                lstm=LSTMForecast(1.0865, 1.085, 0.0015, 0.138, 15.0, 1, "BUY", 50),
                predicted_price_diff=0.0015,
                predicted_price_diff_pips=15.0,
                data_status=DataStatus.LIVE,
                is_live_data=True,
                is_stale_data=False,
                last_candle_timestamp="2026-12-30T08:00:00+00:00",
            )
            pred_rec, forecast_rec = save_prediction(session, pred)
            self.assertIsNotNone(pred_rec.id)
            self.assertIsNotNone(forecast_rec)
            self.assertEqual(len(list_prediction_history(session, "EUR/USD")), 1)

            save_model_metrics(session, {"symbol": "EUR/USD", "timeframe": "1h", "model_name": "random_forest", "accuracy": 0.56})
            self.assertIn("random_forest", get_latest_model_metrics(session, "EUR/USD", "1h"))

            save_backtest_result(
                session,
                {
                    "symbol": "EUR/USD",
                    "timeframe": "1h",
                    "strategy_name": "combined",
                    "initial_balance": 10000.0,
                    "final_balance": 10250.0,
                    "total_pnl": 250.0,
                    "return_pct": 2.5,
                    "win_rate": 55.0,
                    "max_drawdown_pct": 1.8,
                    "profit_factor": 1.35,
                    "total_trades": 20,
                    "winning_trades": 11,
                    "losing_trades": 9,
                    "spread_pips": 1.2,
                },
            )
            self.assertEqual(len(get_latest_backtests(session, "EUR/USD", "1h")), 1)


@unittest.skipUnless(HAS_FASTAPI, "fastapi and httpx are not installed in this environment")
class TestFastAPIEndpoints(unittest.TestCase):
    def test_health_and_instruments_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)
        health = client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["app_name"], "TradeSense AI")

        instruments = client.get("/api/v1/instruments")
        self.assertEqual(instruments.status_code, 200)
        self.assertEqual(len(instruments.json()["instruments"]), 6)


if __name__ == "__main__":
    unittest.main()
