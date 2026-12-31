"""Phase 8 verification tests for dashboard API client, chart builders, and app layout."""

from __future__ import annotations

import importlib.util
import json
import unittest
from typing import Tuple

from config.settings import BASE_DIR
from frontend.api_client import BackendAPIClient

HAS_PLOTLY_PANDAS = bool(
    importlib.util.find_spec("plotly") and importlib.util.find_spec("pandas")
)


class TestDashboardApiClientAndStructure(unittest.TestCase):
    def test_api_client_success_and_error_handling(self) -> None:
        captured = []

        def fake_get(url: str, timeout: float) -> Tuple[int, str]:
            captured.append(url)
            if "/health" in url:
                return 200, json.dumps({"app_name": "TradeSense AI", "status": "ok"})
            if "/market/quote/" in url:
                return 404, json.dumps({"detail": "Unsupported instrument"})
            return 200, json.dumps({"symbol": "EUR/USD", "candles": []})

        client = BackendAPIClient(base_url="http://localhost:8000", http_get=fake_get)
        health = client.get_health()
        self.assertTrue(health.ok)
        self.assertEqual((health.data or {})["app_name"], "TradeSense AI")

        err = client.get_quote("BAD/PAIR")
        self.assertFalse(err.ok)
        self.assertEqual(err.status_code, 404)
        self.assertIn("Unsupported instrument", err.error or "")

        candles = client.get_candles("EUR/USD", timeframe="1h", outputsize=100)
        self.assertTrue(candles.ok)
        self.assertTrue(any("timeframe=1h" in u for u in captured))

    def test_api_client_handles_unreachable_backend(self) -> None:
        def down_get(url: str, timeout: float) -> Tuple[int, str]:
            raise ConnectionError("Connection refused")

        client = BackendAPIClient(base_url="http://127.0.0.1:9999", http_get=down_get)
        res = client.get_health()
        self.assertFalse(res.ok)
        self.assertIn("Connection refused", res.error or "")

    def test_api_client_post_run_prediction(self) -> None:
        captured = []

        def fake_post(url: str, body: dict, timeout: float) -> Tuple[int, str]:
            captured.append((url, body, timeout))
            return 200, json.dumps(
                {
                    "symbol": "XAU/USD",
                    "timeframe": "5min",
                    "final_signal_label": "BUY",
                    "auto_trained": True,
                    "training_steps": ["Loaded 1000 candles"],
                    "training_duration_seconds": 18.5,
                }
            )

        client = BackendAPIClient(base_url="http://localhost:8000", http_post=fake_post)
        res = client.run_prediction("XAU/USD", timeframe="5min", lstm_epochs=20)
        self.assertTrue(res.ok)
        self.assertTrue((res.data or {})["auto_trained"])
        self.assertEqual(captured[0][1]["timeframe"], "5min")
        self.assertGreaterEqual(captured[0][2], 120.0)

    def test_app_contains_all_required_dashboard_sections(self) -> None:
        text = (BASE_DIR / "frontend" / "app.py").read_text(encoding="utf-8")
        for label in (
            "Market Overview & Chart",
            "AI Prediction Panel",
            "Model Performance",
            "Prediction History",
            "Backtesting",
            "EMA 20 / 50 / 200",
            "Bollinger Bands",
            "build_confusion_matrix_figure",
            "build_trading_chart",
        ):
            self.assertIn(label, text, f"Missing dashboard section/control: {label}")


@unittest.skipUnless(HAS_PLOTLY_PANDAS, "plotly and pandas are not installed in this environment")
class TestPlotlyCharts(unittest.TestCase):
    def test_build_trading_chart_and_probability_bars(self) -> None:
        import pandas as pd
        from frontend.charts import build_probability_bar_figure, build_trading_chart

        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=30, freq="1h", tz="UTC"),
                "open": [1.08 + i * 0.0002 for i in range(30)],
                "high": [1.081 + i * 0.0002 for i in range(30)],
                "low": [1.079 + i * 0.0002 for i in range(30)],
                "close": [1.0805 + i * 0.0002 for i in range(30)],
                "ema_20": [1.080 + i * 0.00018 for i in range(30)],
                "rsi_14": [55.0] * 30,
                "macd": [0.0001] * 30,
                "macd_signal": [0.00005] * 30,
                "macd_hist": [0.00005] * 30,
            }
        )
        fig = build_trading_chart(df, "EUR/USD", "1h")
        self.assertGreaterEqual(len(fig.data), 4)
        prob_fig = build_probability_bar_figure({"SELL": 0.1, "WAIT": 0.2, "BUY": 0.7}, "RF")
        self.assertEqual(len(prob_fig.data), 1)


if __name__ == "__main__":
    unittest.main()
