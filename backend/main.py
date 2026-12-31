"""FastAPI backend entrypoint for TradeSense AI.

Run with:
    uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import json
import math
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import (
    BacktestResponse,
    CandlesResponse,
    HealthResponse,
    InstrumentItem,
    InstrumentsResponse,
    ModelMetricsResponse,
    PredictAndTrainRequest,
    PredictAndTrainResponse,
    PredictionHistoryResponse,
    PredictionResponse,
    QuoteResponse,
    TimeframeItem,
)
from config.instruments import (
    DEFAULT_TIMEFRAME,
    SUPPORTED_TIMEFRAMES,
    get_instrument,
    get_timeframe,
    list_instruments,
)
from config.settings import get_settings
from services.indicators import calculate_indicators
from services.market_data.service import MarketDataService
from services.prediction_engine import PredictionEngine
from training.artifacts import get_model_paths
from utils.logger import get_logger

logger = get_logger(__name__)

_settings = get_settings()
_market_data_service = MarketDataService(settings=_settings)
_prediction_engine = PredictionEngine(
    settings=_settings, market_data_service=_market_data_service
)
_training_locks_guard = threading.Lock()
_training_locks: Dict[str, threading.Lock] = {}


def _get_training_lock(symbol: str, timeframe: str) -> threading.Lock:
    key = f"{symbol}:{timeframe}"
    with _training_locks_guard:
        if key not in _training_locks:
            _training_locks[key] = threading.Lock()
        return _training_locks[key]


def _safe_json_value(val: Any) -> Any:
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return val


def _try_check_db() -> tuple[bool, Optional[str]]:
    try:
        from database.connection import check_db_connection  # noqa: PLC0415

        return check_db_connection()
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        from database.connection import check_db_connection, init_db  # noqa: PLC0415

        connected, err = check_db_connection()
        if connected:
            init_db()
            logger.info("PostgreSQL connected and schema initialized.")
        else:
            logger.warning(
                "PostgreSQL unavailable at startup (%s). API will run with local cache/reports.",
                err,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Skipping DB initialization: %s", exc)
    yield


app = FastAPI(
    title="TradeSense AI API",
    description="Multi-Pair Forex & Gold Prediction and Analysis Platform Backend",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_symbol_and_tf(symbol: str, timeframe: str):
    try:
        inst = get_instrument(symbol)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        tf = get_timeframe(timeframe)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return inst, tf


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    db_ok, db_err = _try_check_db()
    snap = _market_data_service.get_rate_limit_status()
    return HealthResponse(
        app_name=_settings.app_name,
        status="ok",
        environment=_settings.environment,
        market_data_provider=_market_data_service.provider_name,
        has_twelve_data_key=_settings.has_twelve_data_key,
        database_connected=db_ok,
        database_error=db_err,
        rate_limit_remaining_minute=snap.remaining_minute,
        rate_limit_remaining_day=snap.remaining_day,
    )


@app.get("/api/v1/instruments", response_model=InstrumentsResponse, tags=["Market"])
def get_instruments() -> InstrumentsResponse:
    return InstrumentsResponse(
        instruments=[
            InstrumentItem(
                symbol=i.symbol,
                slug=i.slug,
                display_name=i.display_name,
                asset_class=i.asset_class,
                pip_size=i.pip_size,
                price_decimals=i.price_decimals,
                default_spread_pips=i.default_spread_pips,
            )
            for i in list_instruments()
        ],
        timeframes=[
            TimeframeItem(code=tf.code, label=tf.label, minutes=tf.minutes)
            for tf in SUPPORTED_TIMEFRAMES.values()
        ],
        default_timeframe=DEFAULT_TIMEFRAME,
    )


@app.get("/api/v1/market/quote/{symbol:path}", response_model=QuoteResponse, tags=["Market"])
def get_market_quote(
    symbol: str,
    force_refresh: bool = Query(default=False),
) -> QuoteResponse:
    inst, _ = _validate_symbol_and_tf(symbol, DEFAULT_TIMEFRAME)
    res = _market_data_service.get_latest_quote(inst.symbol, force_refresh=force_refresh)
    return QuoteResponse(
        symbol=res.symbol,
        provider=res.provider,
        source=res.source,
        data_status=res.data_status.value,
        is_live=res.is_live,
        is_stale=res.is_stale,
        fetched_at=res.fetched_at,
        warning=res.warning,
        quote=res.quote.to_dict() if res.quote else None,
        rate_limit_remaining_minute=res.rate_limit_remaining_minute,
        rate_limit_remaining_day=res.rate_limit_remaining_day,
    )


@app.get("/api/v1/market/candles/{symbol:path}", response_model=CandlesResponse, tags=["Market"])
def get_market_candles(
    symbol: str,
    timeframe: str = Query(default=DEFAULT_TIMEFRAME),
    outputsize: int = Query(default=300, ge=1, le=5000),
    include_indicators: bool = Query(default=True),
    force_refresh: bool = Query(default=False),
) -> CandlesResponse:
    inst, tf = _validate_symbol_and_tf(symbol, timeframe)
    res = _market_data_service.get_historical_candles(
        symbol=inst.symbol,
        timeframe=tf.code,
        outputsize=outputsize,
        force_refresh=force_refresh,
    )

    rows: List[Dict[str, Any]] = []
    warning = res.warning
    computed_indicators = False
    if res.candles:
        if include_indicators:
            try:
                df = res.to_dataframe()
                featured = calculate_indicators(df, drop_warmup=False, clean_input=True)
                rows = [
                    {k: _safe_json_value(v) for k, v in rec.items()}
                    for rec in featured.to_dict(orient="records")
                ]
                computed_indicators = True
            except ImportError as exc:
                rows = [c.to_dict() for c in res.candles]
                msg = f"Indicators unavailable ({exc}). Returning OHLCV candles only."
                warning = f"{warning} {msg}".strip() if warning else msg
        else:
            rows = [c.to_dict() for c in res.candles]

    # Persist candles to PostgreSQL when available (best-effort, non-blocking failure)
    if res.candles and res.source == "api":
        try:
            from database.connection import get_session_factory  # noqa: PLC0415
            from database.repository import upsert_market_candles  # noqa: PLC0415

            with get_session_factory()() as db:
                upsert_market_candles(db, inst.symbol, tf.code, res.candles, provider=res.provider)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipped DB candle persistence: %s", exc)

    return CandlesResponse(
        symbol=res.symbol,
        timeframe=res.timeframe,
        provider=res.provider,
        source=res.source,
        data_status=res.data_status.value,
        is_live=res.is_live,
        is_stale=res.is_stale,
        row_count=len(rows),
        fetched_at=res.fetched_at,
        last_candle_timestamp=res.last_candle_timestamp,
        warning=warning,
        include_indicators=computed_indicators,
        candles=rows,
    )


@app.get("/api/v1/predictions/history/{symbol:path}", response_model=PredictionHistoryResponse, tags=["Predictions"])
def get_prediction_history(
    symbol: str,
    timeframe: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> PredictionHistoryResponse:
    inst, tf = _validate_symbol_and_tf(symbol, timeframe or DEFAULT_TIMEFRAME)
    selected_tf = tf.code if timeframe else None
    try:
        from database.connection import get_session_factory  # noqa: PLC0415
        from database.repository import list_prediction_history  # noqa: PLC0415

        with get_session_factory()() as db:
            records = list_prediction_history(db, inst.symbol, timeframe=selected_tf, limit=limit)
    except Exception as exc:  # noqa: BLE001
        return PredictionHistoryResponse(
            symbol=inst.symbol,
            timeframe=selected_tf,
            source="none",
            total_records=0,
            evaluated_records=0,
            correct_predictions=0,
            accuracy_rate=None,
            records=[],
            warning=f"Database unavailable: {exc}",
        )

    evaluated = [r for r in records if r.is_correct is not None]
    correct = sum(1 for r in evaluated if r.is_correct is True)
    accuracy = round(correct / len(evaluated), 4) if evaluated else None

    return PredictionHistoryResponse(
        symbol=inst.symbol,
        timeframe=selected_tf,
        source="database",
        total_records=len(records),
        evaluated_records=len(evaluated),
        correct_predictions=correct,
        accuracy_rate=accuracy,
        records=[
            {
                "id": r.id,
                "symbol": r.symbol,
                "timeframe": r.timeframe,
                "prediction_timestamp": r.prediction_timestamp.isoformat(),
                "candle_timestamp": r.candle_timestamp.isoformat() if r.candle_timestamp else None,
                "current_price": r.current_price,
                "rf_signal": r.rf_signal,
                "rf_confidence": r.rf_confidence,
                "xgb_signal": r.xgb_signal,
                "xgb_confidence": r.xgb_confidence,
                "final_signal": r.final_signal,
                "combined_confidence": r.combined_confidence,
                "agreement_status": r.agreement_status,
                "data_status": r.data_status,
                "is_live_data": r.is_live_data,
                "actual_close": r.actual_close,
                "is_correct": r.is_correct,
            }
            for r in records
        ],
    )


@app.get("/api/v1/predictions/{symbol:path}", response_model=PredictionResponse, tags=["Predictions"])
def get_prediction(
    symbol: str,
    timeframe: str = Query(default=DEFAULT_TIMEFRAME),
    force_refresh: bool = Query(default=False),
) -> PredictionResponse:
    inst, tf = _validate_symbol_and_tf(symbol, timeframe)
    result = _prediction_engine.predict(
        symbol=inst.symbol,
        timeframe=tf.code,
        outputsize=300,
        force_refresh=force_refresh,
    )
    payload = result.to_dict()
    persisted = False
    try:
        from database.connection import get_session_factory  # noqa: PLC0415
        from database.repository import save_prediction  # noqa: PLC0415

        with get_session_factory()() as db:
            save_prediction(db, result)
        persisted = True
    except Exception as exc:  # noqa: BLE001
        logger.debug("Skipped DB prediction persistence: %s", exc)
        payload["warnings"].append("Database unavailable — prediction was not persisted.")

    payload["persisted_to_db"] = persisted
    return PredictionResponse(**payload)


@app.post(
    "/api/v1/predictions/run/{symbol:path}",
    response_model=PredictAndTrainResponse,
    tags=["Predictions"],
)
def run_prediction_with_auto_train(
    symbol: str,
    body: PredictAndTrainRequest,
) -> PredictAndTrainResponse:
    """Ensure models exist for ``(symbol, timeframe)``, auto-training if needed, then predict.

    Existing models are reused unless ``force_retrain=True``. Uses a per-pair lock so
    repeated clicks do not corrupt saved model artifacts.
    """
    inst, tf = _validate_symbol_and_tf(symbol, body.timeframe)
    lock = _get_training_lock(inst.symbol, tf.code)
    start_time = time.perf_counter()
    training_steps: List[str] = []
    auto_trained = False

    with lock:
        paths = get_model_paths(inst.symbol, tf.code, settings=_settings)
        need_classifiers = body.force_retrain or not (
            paths.rf_model.is_file() and paths.xgb_model.is_file()
        )
        need_lstm = body.force_retrain or not (
            paths.lstm_model.is_file()
            and paths.lstm_scaler_x.is_file()
            and paths.lstm_scaler_y.is_file()
        )

        if need_classifiers or need_lstm or body.run_backtest:
            # Step 1: Ensure historical data is available (uses cache first to save API credits)
            market_res = _market_data_service.get_historical_candles(
                symbol=inst.symbol,
                timeframe=tf.code,
                outputsize=body.outputsize,
                force_refresh=body.force_refresh_data,
            )
            if market_res.row_count < 260:
                reason = market_res.warning or "Not enough historical candles available."
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"Cannot auto-train {inst.symbol} ({tf.code}): need at least 260 candles "
                        f"(got {market_res.row_count}). {reason}"
                    ),
                )
            training_steps.append(
                f"Loaded {market_res.row_count} candles ({market_res.data_status.value})"
            )

            # Step 2: Build cleaned feature dataset with indicators
            from services.build_features import build_feature_dataset  # noqa: PLC0415

            feat_summary = build_feature_dataset(
                symbol=inst.symbol,
                timeframe=tf.code,
                settings=_settings,
                drop_warmup=True,
            )
            training_steps.append(
                f"Built {feat_summary['processed_rows']} indicator feature rows"
            )

            # Step 3: Train Random Forest & XGBoost if missing or requested
            if need_classifiers:
                from training.train_classifiers import train_from_processed_csv  # noqa: PLC0415

                cls_res = train_from_processed_csv(
                    symbol=inst.symbol,
                    timeframe=tf.code,
                    settings=_settings,
                )
                rf_acc = cls_res["random_forest"]["metrics"]["accuracy"] * 100
                xgb_acc = cls_res["xgboost"]["metrics"]["accuracy"] * 100
                training_steps.append(
                    f"Trained RF (acc={rf_acc:.1f}%) & XGBoost (acc={xgb_acc:.1f}%)"
                )
                auto_trained = True

            # Step 4: Train LSTM if missing or requested
            if need_lstm:
                from training.train_lstm import train_lstm_from_csv  # noqa: PLC0415

                lstm_res = train_lstm_from_csv(
                    symbol=inst.symbol,
                    timeframe=tf.code,
                    settings=_settings,
                    epochs=body.lstm_epochs,
                )
                training_steps.append(
                    f"Trained LSTM ({lstm_res['epochs_completed']} epochs, RMSE={lstm_res['metrics']['rmse']:.6f})"
                )
                auto_trained = True

            # Step 5: Optional walk-forward backtest
            if body.run_backtest:
                import pandas as pd  # noqa: PLC0415
                from backtesting.walk_forward import run_walk_forward_backtest  # noqa: PLC0415

                proc_csv = _settings.processed_dataset_dir / f"{inst.slug}_{tf.code}.csv"
                bt_df = pd.read_csv(proc_csv)
                run_walk_forward_backtest(
                    symbol=inst.symbol,
                    df=bt_df,
                    timeframe=tf.code,
                    settings=_settings,
                    n_folds=3,
                    save_report=True,
                )
                training_steps.append("Completed 3-fold walk-forward backtest")

        # Step 6: Run prediction (PredictionEngine reloads newly trained models automatically via mtime)
        result = _prediction_engine.predict(
            symbol=inst.symbol,
            timeframe=tf.code,
            outputsize=max(300, body.outputsize if body.force_refresh_data else 300),
            force_refresh=False,
        )

    payload = result.to_dict()
    persisted = False
    try:
        from database.connection import get_session_factory  # noqa: PLC0415
        from database.repository import save_prediction  # noqa: PLC0415

        with get_session_factory()() as db:
            save_prediction(db, result)
        persisted = True
    except Exception as exc:  # noqa: BLE001
        logger.debug("Skipped DB prediction persistence: %s", exc)
        payload["warnings"].append("Database unavailable — prediction was not persisted.")

    duration = round(time.perf_counter() - start_time, 2)
    payload["persisted_to_db"] = persisted
    payload["auto_trained"] = auto_trained
    payload["training_steps"] = training_steps
    payload["training_duration_seconds"] = duration
    return PredictAndTrainResponse(**payload)


@app.get("/api/v1/models/metrics/{symbol:path}", response_model=ModelMetricsResponse, tags=["Models"])
def get_model_metrics(
    symbol: str,
    timeframe: str = Query(default=DEFAULT_TIMEFRAME),
) -> ModelMetricsResponse:
    inst, tf = _validate_symbol_and_tf(symbol, timeframe)
    # Try local saved training reports first or DB if populated
    paths = get_model_paths(inst.symbol, tf.code, settings=_settings)
    classifiers = None
    lstm = None

    if paths.classifiers_report.is_file():
        classifiers = json.loads(paths.classifiers_report.read_text(encoding="utf-8"))
    if paths.lstm_report.is_file():
        lstm = json.loads(paths.lstm_report.read_text(encoding="utf-8"))

    if classifiers is not None or lstm is not None:
        return ModelMetricsResponse(
            symbol=inst.symbol,
            timeframe=tf.code,
            source="reports",
            classifiers=classifiers,
            lstm=lstm,
        )

    try:
        from database.connection import get_session_factory  # noqa: PLC0415
        from database.repository import get_latest_model_metrics  # noqa: PLC0415

        with get_session_factory()() as db:
            db_metrics = get_latest_model_metrics(db, inst.symbol, tf.code)
        if db_metrics:
            return ModelMetricsResponse(
                symbol=inst.symbol,
                timeframe=tf.code,
                source="database",
                classifiers={
                    name: {
                        "accuracy": m.accuracy,
                        "precision_macro": m.precision_macro,
                        "recall_macro": m.recall_macro,
                        "f1_macro": m.f1_macro,
                        "confusion_matrix": m.confusion_matrix,
                        "feature_importance": m.feature_importance,
                    }
                    for name, m in db_metrics.items()
                    if name in {"random_forest", "xgboost"}
                }
                or None,
                lstm=(
                    {
                        "metrics": {
                            "mae": db_metrics["lstm"].mae,
                            "mse": db_metrics["lstm"].mse,
                            "rmse": db_metrics["lstm"].rmse,
                        }
                    }
                    if "lstm" in db_metrics
                    else None
                ),
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("DB metrics lookup skipped: %s", exc)

    return ModelMetricsResponse(
        symbol=inst.symbol,
        timeframe=tf.code,
        source="none",
        warning=f"No trained model metrics found for {inst.symbol} ({tf.code}).",
    )


@app.get("/api/v1/backtest/{symbol:path}", response_model=BacktestResponse, tags=["Backtesting"])
def get_backtest_results(
    symbol: str,
    timeframe: str = Query(default=DEFAULT_TIMEFRAME),
) -> BacktestResponse:
    inst, tf = _validate_symbol_and_tf(symbol, timeframe)
    report_path = _settings.reports_dir / inst.slug / tf.code / "backtest_results.json"
    if report_path.is_file():
        data = json.loads(report_path.read_text(encoding="utf-8"))
        strategies = data.get("strategies", []) if isinstance(data, dict) else []
        return BacktestResponse(
            symbol=inst.symbol,
            timeframe=tf.code,
            source="reports",
            results=strategies,
        )

    try:
        from database.connection import get_session_factory  # noqa: PLC0415
        from database.repository import get_latest_backtests  # noqa: PLC0415

        with get_session_factory()() as db:
            rows = get_latest_backtests(db, inst.symbol, tf.code)
        if rows:
            return BacktestResponse(
                symbol=inst.symbol,
                timeframe=tf.code,
                source="database",
                results=[
                    {
                        "strategy_name": r.strategy_name,
                        "initial_balance": r.initial_balance,
                        "final_balance": r.final_balance,
                        "total_pnl": r.total_pnl,
                        "return_pct": r.return_pct,
                        "win_rate": r.win_rate,
                        "max_drawdown_pct": r.max_drawdown_pct,
                        "profit_factor": r.profit_factor,
                        "total_trades": r.total_trades,
                        "winning_trades": r.winning_trades,
                        "losing_trades": r.losing_trades,
                        "spread_pips": r.spread_pips,
                        "equity_curve": r.equity_curve,
                    }
                    for r in rows
                ],
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("DB backtest lookup skipped: %s", exc)

    return BacktestResponse(
        symbol=inst.symbol,
        timeframe=tf.code,
        source="none",
        warning=f"No backtest results found for {inst.symbol} ({tf.code}). Run Phase 9 backtester first.",
    )
