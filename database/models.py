"""SQLAlchemy 2.0 ORM models for TradeSense AI PostgreSQL database.

Defines all 6 core tables:
    1. market_data
    2. technical_indicators
    3. trading_predictions
    4. price_forecasts
    5. model_metrics
    6. backtest_results
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base for all TradeSense AI tables."""


class MarketDataRecord(Base):
    """Historical OHLC(V) market candles per instrument and timeframe."""

    __tablename__ = "market_data"
    __table_args__ = (
        UniqueConstraint("symbol", "timeframe", "timestamp", name="uq_market_data_key"),
        Index("ix_market_data_lookup", "symbol", "timeframe", "timestamp"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(16), nullable=False)
    timeframe = Column(String(16), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=True)
    provider = Column(String(32), nullable=False, default="twelvedata")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utc_now)


class TechnicalIndicatorRecord(Base):
    """Calculated technical indicators aligned with OHLCV candle timestamps."""

    __tablename__ = "technical_indicators"
    __table_args__ = (
        UniqueConstraint("symbol", "timeframe", "timestamp", name="uq_indicators_key"),
        Index("ix_indicators_lookup", "symbol", "timeframe", "timestamp"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(16), nullable=False)
    timeframe = Column(String(16), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)

    rsi_14 = Column(Float, nullable=True)
    ema_20 = Column(Float, nullable=True)
    ema_50 = Column(Float, nullable=True)
    ema_200 = Column(Float, nullable=True)
    sma_20 = Column(Float, nullable=True)
    macd = Column(Float, nullable=True)
    macd_signal = Column(Float, nullable=True)
    macd_hist = Column(Float, nullable=True)
    bb_upper = Column(Float, nullable=True)
    bb_middle = Column(Float, nullable=True)
    bb_lower = Column(Float, nullable=True)
    bb_width = Column(Float, nullable=True)
    atr_14 = Column(Float, nullable=True)
    stoch_k = Column(Float, nullable=True)
    stoch_d = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utc_now)


class TradingPredictionRecord(Base):
    """Historical directional predictions and subsequent outcome tracking."""

    __tablename__ = "trading_predictions"
    __table_args__ = (
        Index("ix_predictions_lookup", "symbol", "timeframe", "prediction_timestamp"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(16), nullable=False)
    timeframe = Column(String(16), nullable=False)
    prediction_timestamp = Column(DateTime(timezone=True), nullable=False, default=_utc_now)
    candle_timestamp = Column(DateTime(timezone=True), nullable=True)
    current_price = Column(Float, nullable=True)

    rf_signal = Column(String(16), nullable=True)
    rf_signal_code = Column(Integer, nullable=True)
    rf_confidence = Column(Float, nullable=True)
    rf_probabilities = Column(JSON, nullable=True)

    xgb_signal = Column(String(16), nullable=True)
    xgb_signal_code = Column(Integer, nullable=True)
    xgb_confidence = Column(Float, nullable=True)
    xgb_probabilities = Column(JSON, nullable=True)

    final_signal = Column(String(16), nullable=False)
    final_signal_code = Column(Integer, nullable=False)
    combined_confidence = Column(Float, nullable=True)
    agreement_status = Column(String(40), nullable=False)

    data_status = Column(String(32), nullable=False)
    is_live_data = Column(Boolean, nullable=False, default=False)
    is_stale_data = Column(Boolean, nullable=False, default=True)
    warnings = Column(JSON, nullable=True)

    # Filled retrospectively once subsequent closing price arrives
    actual_close = Column(Float, nullable=True)
    is_correct = Column(Boolean, nullable=True)
    evaluated_at = Column(DateTime(timezone=True), nullable=True)


class PriceForecastRecord(Base):
    """LSTM next-candle closing price forecasts and realized error tracking."""

    __tablename__ = "price_forecasts"
    __table_args__ = (
        Index("ix_forecasts_lookup", "symbol", "timeframe", "forecast_timestamp"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(16), nullable=False)
    timeframe = Column(String(16), nullable=False)
    forecast_timestamp = Column(DateTime(timezone=True), nullable=False, default=_utc_now)
    base_candle_timestamp = Column(DateTime(timezone=True), nullable=True)
    current_price = Column(Float, nullable=False)
    predicted_close = Column(Float, nullable=False)
    price_diff = Column(Float, nullable=False)
    price_diff_pct = Column(Float, nullable=False)
    price_diff_pips = Column(Float, nullable=False)
    implied_signal = Column(String(16), nullable=False)
    sequence_length = Column(Integer, nullable=False)
    model_trained_at = Column(String(64), nullable=True)

    actual_close = Column(Float, nullable=True)
    abs_error = Column(Float, nullable=True)
    evaluated_at = Column(DateTime(timezone=True), nullable=True)


class ModelMetricRecord(Base):
    """Persisted training/evaluation metrics for RF, XGBoost, and LSTM models."""

    __tablename__ = "model_metrics"
    __table_args__ = (
        Index("ix_model_metrics_lookup", "symbol", "timeframe", "model_name", "recorded_at"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(16), nullable=False)
    timeframe = Column(String(16), nullable=False)
    model_name = Column(String(32), nullable=False)  # random_forest, xgboost, lstm
    trained_at = Column(String(64), nullable=True)
    recorded_at = Column(DateTime(timezone=True), nullable=False, default=_utc_now)

    # Classification metrics (RF / XGBoost)
    accuracy = Column(Float, nullable=True)
    precision_macro = Column(Float, nullable=True)
    recall_macro = Column(Float, nullable=True)
    f1_macro = Column(Float, nullable=True)
    precision_weighted = Column(Float, nullable=True)
    recall_weighted = Column(Float, nullable=True)
    f1_weighted = Column(Float, nullable=True)
    confusion_matrix = Column(JSON, nullable=True)
    feature_importance = Column(JSON, nullable=True)

    # Regression metrics (LSTM)
    mae = Column(Float, nullable=True)
    mse = Column(Float, nullable=True)
    rmse = Column(Float, nullable=True)

    extra_metadata = Column(JSON, nullable=True)


class BacktestResultRecord(Base):
    """Persisted walk-forward backtest runs per instrument, timeframe, and strategy."""

    __tablename__ = "backtest_results"
    __table_args__ = (
        Index("ix_backtest_lookup", "symbol", "timeframe", "strategy_name", "run_timestamp"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(16), nullable=False)
    timeframe = Column(String(16), nullable=False)
    strategy_name = Column(String(48), nullable=False)  # random_forest, xgboost, combined
    run_timestamp = Column(DateTime(timezone=True), nullable=False, default=_utc_now)
    start_timestamp = Column(DateTime(timezone=True), nullable=True)
    end_timestamp = Column(DateTime(timezone=True), nullable=True)

    initial_balance = Column(Float, nullable=False)
    final_balance = Column(Float, nullable=False)
    total_pnl = Column(Float, nullable=False)
    return_pct = Column(Float, nullable=False)
    win_rate = Column(Float, nullable=False)
    max_drawdown_pct = Column(Float, nullable=False)
    profit_factor = Column(Float, nullable=True)
    total_trades = Column(Integer, nullable=False)
    winning_trades = Column(Integer, nullable=False)
    losing_trades = Column(Integer, nullable=False)

    spread_pips = Column(Float, nullable=False)
    commission_per_lot = Column(Float, nullable=False, default=0.0)
    notes = Column(Text, nullable=True)
    equity_curve = Column(JSON, nullable=True)
    config = Column(JSON, nullable=True)
