"""Database repository helpers for storing and querying TradeSense AI records."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from database.models import (
    BacktestResultRecord,
    MarketDataRecord,
    ModelMetricRecord,
    PriceForecastRecord,
    TechnicalIndicatorRecord,
    TradingPredictionRecord,
)
from services.indicators import INDICATOR_COLUMNS
from services.market_data.base import Candle, parse_utc_timestamp
from services.prediction_engine import PredictionResult


def _maybe_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return parse_utc_timestamp(value)
    except ValueError:
        return None


def upsert_market_candles(
    session: Session,
    symbol: str,
    timeframe: str,
    candles: Sequence[Candle],
    provider: str = "twelvedata",
) -> int:
    """Insert or update historical OHLCV candles without duplicating timestamps."""
    if not candles:
        return 0
    timestamps = [parse_utc_timestamp(c.timestamp) for c in candles]
    existing_rows = session.execute(
        select(MarketDataRecord).where(
            MarketDataRecord.symbol == symbol,
            MarketDataRecord.timeframe == timeframe,
            MarketDataRecord.timestamp.in_(timestamps),
        )
    ).scalars().all()
    existing_map = {row.timestamp: row for row in existing_rows}

    count = 0
    for candle, ts in zip(candles, timestamps):
        row = existing_map.get(ts)
        if row is not None:
            row.open = candle.open
            row.high = candle.high
            row.low = candle.low
            row.close = candle.close
            row.volume = candle.volume
            row.provider = provider
        else:
            session.add(
                MarketDataRecord(
                    symbol=symbol,
                    timeframe=timeframe,
                    timestamp=ts,
                    open=candle.open,
                    high=candle.high,
                    low=candle.low,
                    close=candle.close,
                    volume=candle.volume,
                    provider=provider,
                )
            )
        count += 1
    session.commit()
    return count


def upsert_technical_indicators(
    session: Session,
    symbol: str,
    timeframe: str,
    rows: Sequence[Dict[str, Any]],
) -> int:
    """Insert or update calculated indicator rows keyed by (symbol, timeframe, timestamp)."""
    if not rows:
        return 0
    parsed_pairs = []
    for item in rows:
        ts = _maybe_dt(str(item.get("timestamp", "")))
        if ts is not None:
            parsed_pairs.append((ts, item))
    if not parsed_pairs:
        return 0

    existing_rows = session.execute(
        select(TechnicalIndicatorRecord).where(
            TechnicalIndicatorRecord.symbol == symbol,
            TechnicalIndicatorRecord.timeframe == timeframe,
            TechnicalIndicatorRecord.timestamp.in_([p[0] for p in parsed_pairs]),
        )
    ).scalars().all()
    existing_map = {row.timestamp: row for row in existing_rows}

    count = 0
    for ts, item in parsed_pairs:
        row = existing_map.get(ts)
        if row is None:
            row = TechnicalIndicatorRecord(symbol=symbol, timeframe=timeframe, timestamp=ts)
            session.add(row)
        for col in INDICATOR_COLUMNS:
            val = item.get(col)
            setattr(row, col, float(val) if val is not None else None)
        count += 1
    session.commit()
    return count


def save_prediction(
    session: Session,
    result: PredictionResult,
) -> tuple[TradingPredictionRecord, Optional[PriceForecastRecord]]:
    """Persist a ``PredictionResult`` and (if present) its LSTM price forecast."""
    pred_ts = _maybe_dt(result.prediction_timestamp) or datetime.now(timezone.utc)
    candle_ts = _maybe_dt(result.last_candle_timestamp)

    pred_record = TradingPredictionRecord(
        symbol=result.symbol,
        timeframe=result.timeframe,
        prediction_timestamp=pred_ts,
        candle_timestamp=candle_ts,
        current_price=result.current_price,
        rf_signal=result.random_forest.signal_label if result.random_forest else None,
        rf_signal_code=result.random_forest.signal_code if result.random_forest else None,
        rf_confidence=result.random_forest.confidence if result.random_forest else None,
        rf_probabilities=result.random_forest.probabilities if result.random_forest else None,
        xgb_signal=result.xgboost.signal_label if result.xgboost else None,
        xgb_signal_code=result.xgboost.signal_code if result.xgboost else None,
        xgb_confidence=result.xgboost.confidence if result.xgboost else None,
        xgb_probabilities=result.xgboost.probabilities if result.xgboost else None,
        final_signal=result.final_signal_label,
        final_signal_code=result.final_signal_code,
        combined_confidence=result.combined_confidence,
        agreement_status=result.agreement_status.value,
        data_status=result.data_status.value,
        is_live_data=result.is_live_data,
        is_stale_data=result.is_stale_data,
        warnings=result.warnings,
    )
    session.add(pred_record)

    forecast_record: Optional[PriceForecastRecord] = None
    if result.lstm is not None:
        forecast_record = PriceForecastRecord(
            symbol=result.symbol,
            timeframe=result.timeframe,
            forecast_timestamp=pred_ts,
            base_candle_timestamp=candle_ts,
            current_price=result.lstm.current_price,
            predicted_close=result.lstm.predicted_close,
            price_diff=result.lstm.price_diff,
            price_diff_pct=result.lstm.price_diff_pct,
            price_diff_pips=result.lstm.price_diff_pips,
            implied_signal=result.lstm.implied_signal_label,
            sequence_length=result.lstm.sequence_length,
            model_trained_at=result.lstm.trained_at,
        )
        session.add(forecast_record)

    session.commit()
    session.refresh(pred_record)
    if forecast_record is not None:
        session.refresh(forecast_record)
    return pred_record, forecast_record


def list_prediction_history(
    session: Session,
    symbol: str,
    timeframe: Optional[str] = None,
    limit: int = 100,
) -> List[TradingPredictionRecord]:
    stmt = select(TradingPredictionRecord).where(TradingPredictionRecord.symbol == symbol)
    if timeframe:
        stmt = stmt.where(TradingPredictionRecord.timeframe == timeframe)
    stmt = stmt.order_by(desc(TradingPredictionRecord.prediction_timestamp)).limit(limit)
    return list(session.execute(stmt).scalars().all())


def save_model_metrics(session: Session, payload: Dict[str, Any]) -> ModelMetricRecord:
    record = ModelMetricRecord(
        symbol=payload["symbol"],
        timeframe=payload["timeframe"],
        model_name=payload["model_name"],
        trained_at=payload.get("trained_at"),
        accuracy=payload.get("accuracy"),
        precision_macro=payload.get("precision_macro"),
        recall_macro=payload.get("recall_macro"),
        f1_macro=payload.get("f1_macro"),
        precision_weighted=payload.get("precision_weighted"),
        recall_weighted=payload.get("recall_weighted"),
        f1_weighted=payload.get("f1_weighted"),
        confusion_matrix=payload.get("confusion_matrix"),
        feature_importance=payload.get("feature_importance"),
        mae=payload.get("mae"),
        mse=payload.get("mse"),
        rmse=payload.get("rmse"),
        extra_metadata=payload.get("extra_metadata"),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def get_latest_model_metrics(
    session: Session,
    symbol: str,
    timeframe: str,
) -> Dict[str, ModelMetricRecord]:
    """Return latest stored metrics keyed by model_name."""
    stmt = (
        select(ModelMetricRecord)
        .where(ModelMetricRecord.symbol == symbol, ModelMetricRecord.timeframe == timeframe)
        .order_by(desc(ModelMetricRecord.recorded_at))
    )
    latest: Dict[str, ModelMetricRecord] = {}
    for row in session.execute(stmt).scalars().all():
        if row.model_name not in latest:
            latest[row.model_name] = row
    return latest


def save_backtest_result(session: Session, payload: Dict[str, Any]) -> BacktestResultRecord:
    record = BacktestResultRecord(
        symbol=payload["symbol"],
        timeframe=payload["timeframe"],
        strategy_name=payload["strategy_name"],
        start_timestamp=_maybe_dt(payload.get("start_timestamp")),
        end_timestamp=_maybe_dt(payload.get("end_timestamp")),
        initial_balance=float(payload["initial_balance"]),
        final_balance=float(payload["final_balance"]),
        total_pnl=float(payload["total_pnl"]),
        return_pct=float(payload["return_pct"]),
        win_rate=float(payload["win_rate"]),
        max_drawdown_pct=float(payload["max_drawdown_pct"]),
        profit_factor=payload.get("profit_factor"),
        total_trades=int(payload["total_trades"]),
        winning_trades=int(payload["winning_trades"]),
        losing_trades=int(payload["losing_trades"]),
        spread_pips=float(payload["spread_pips"]),
        commission_per_lot=float(payload.get("commission_per_lot", 0.0)),
        notes=payload.get("notes"),
        equity_curve=payload.get("equity_curve"),
        config=payload.get("config"),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def get_latest_backtests(
    session: Session,
    symbol: str,
    timeframe: str,
) -> List[BacktestResultRecord]:
    stmt = (
        select(BacktestResultRecord)
        .where(
            BacktestResultRecord.symbol == symbol,
            BacktestResultRecord.timeframe == timeframe,
        )
        .order_by(desc(BacktestResultRecord.run_timestamp))
    )
    latest: Dict[str, BacktestResultRecord] = {}
    for row in session.execute(stmt).scalars().all():
        if row.strategy_name not in latest:
            latest[row.strategy_name] = row
    return list(latest.values())
