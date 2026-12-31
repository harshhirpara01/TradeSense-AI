"""Pydantic response schemas for TradeSense AI FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    app_name: str
    status: str
    environment: str
    market_data_provider: str
    has_twelve_data_key: bool
    database_connected: bool
    database_error: Optional[str] = None
    rate_limit_remaining_minute: int
    rate_limit_remaining_day: int


class InstrumentItem(BaseModel):
    symbol: str
    slug: str
    display_name: str
    asset_class: str
    pip_size: float
    price_decimals: int
    default_spread_pips: float


class TimeframeItem(BaseModel):
    code: str
    label: str
    minutes: int


class InstrumentsResponse(BaseModel):
    instruments: List[InstrumentItem]
    timeframes: List[TimeframeItem]
    default_timeframe: str


class QuoteResponse(BaseModel):
    symbol: str
    provider: str
    source: str
    data_status: str
    is_live: bool
    is_stale: bool
    fetched_at: Optional[str] = None
    warning: Optional[str] = None
    quote: Optional[Dict[str, Any]] = None
    rate_limit_remaining_minute: Optional[int] = None
    rate_limit_remaining_day: Optional[int] = None


class CandlesResponse(BaseModel):
    symbol: str
    timeframe: str
    provider: str
    source: str
    data_status: str
    is_live: bool
    is_stale: bool
    row_count: int
    fetched_at: Optional[str] = None
    last_candle_timestamp: Optional[str] = None
    warning: Optional[str] = None
    include_indicators: bool = False
    candles: List[Dict[str, Any]] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    symbol: str
    timeframe: str
    prediction_timestamp: str
    current_price: Optional[float] = None
    final_signal_code: int
    final_signal_label: str
    combined_confidence: Optional[float] = None
    agreement_status: str
    random_forest: Optional[Dict[str, Any]] = None
    xgboost: Optional[Dict[str, Any]] = None
    lstm: Optional[Dict[str, Any]] = None
    predicted_price_diff: Optional[float] = None
    predicted_price_diff_pips: Optional[float] = None
    data_status: str
    is_live_data: bool
    is_stale_data: bool
    last_candle_timestamp: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    disclaimer: str
    persisted_to_db: bool = False


class PredictionHistoryResponse(BaseModel):
    symbol: str
    timeframe: Optional[str] = None
    source: str
    total_records: int
    evaluated_records: int
    correct_predictions: int
    accuracy_rate: Optional[float] = None
    records: List[Dict[str, Any]] = Field(default_factory=list)
    warning: Optional[str] = None


class ModelMetricsResponse(BaseModel):
    symbol: str
    timeframe: str
    source: str
    classifiers: Optional[Dict[str, Any]] = None
    lstm: Optional[Dict[str, Any]] = None
    warning: Optional[str] = None


class BacktestResponse(BaseModel):
    symbol: str
    timeframe: str
    source: str
    results: List[Dict[str, Any]] = Field(default_factory=list)
    warning: Optional[str] = None


class PredictAndTrainRequest(BaseModel):
    timeframe: str = "1h"
    outputsize: int = Field(default=1000, ge=300, le=5000)
    lstm_epochs: int = Field(default=25, ge=5, le=100)
    force_retrain: bool = False
    force_refresh_data: bool = False
    run_backtest: bool = False


class PredictAndTrainResponse(PredictionResponse):
    auto_trained: bool = False
    training_steps: List[str] = Field(default_factory=list)
    training_duration_seconds: float = 0.0
