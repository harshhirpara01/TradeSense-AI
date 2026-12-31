"""TradeSense AI - Database package (SQLAlchemy ORM & PostgreSQL repository)."""

EXPECTED_TABLES = (
    "market_data",
    "technical_indicators",
    "trading_predictions",
    "price_forecasts",
    "model_metrics",
    "backtest_results",
)

__all__ = ["EXPECTED_TABLES"]
