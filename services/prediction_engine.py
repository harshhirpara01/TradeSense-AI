"""Multi-pair AI prediction engine combining Random Forest, XGBoost, and LSTM outputs.

Key guarantees:
- Loads saved per-instrument artifacts (never retrains during inference).
- Automatically reloads an artifact when its file modification timestamp changes.
- Forces ``WAIT`` with ``CONFLICTING_SIGNALS`` whenever models disagree.
- Never fabricates predictions when models or market data are unavailable.
- Clearly marks model confidence as an analytical score, not a win guarantee.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.instruments import DEFAULT_TIMEFRAME, InstrumentConfig, get_instrument, get_timeframe
from config.settings import Settings, get_settings
from services.indicators import calculate_indicators
from services.market_data.base import DataStatus, MarketDataResult
from services.market_data.service import MarketDataService
from training.artifacts import get_model_paths
from training.labeling import CLASS_NAMES, ORDERED_CLASSES, SIGNAL_BUY, SIGNAL_SELL, SIGNAL_WAIT
from utils.logger import get_logger

logger = get_logger(__name__)

CONFIDENCE_DISCLAIMER = (
    "Model confidence reflects historical class-probability estimates, "
    "NOT a guaranteed probability of trading profit."
)


class AgreementStatus(str, Enum):
    """Consensus state across Random Forest, XGBoost, and LSTM models."""

    FULL_AGREEMENT = "FULL_AGREEMENT"
    CLASSIFIERS_AGREE_NO_LSTM = "CLASSIFIERS_AGREE_NO_LSTM"
    NEUTRAL_WAIT = "NEUTRAL_WAIT"
    CONFLICTING_SIGNALS = "CONFLICTING_SIGNALS"
    PARTIAL_MODELS = "PARTIAL_MODELS"
    MODELS_NOT_TRAINED = "MODELS_NOT_TRAINED"


@dataclass(frozen=True)
class ClassifierPrediction:
    """Single classifier inference output."""

    model_type: str  # "random_forest" or "xgboost"
    signal_code: int  # -1, 0, 1
    signal_label: str  # "SELL", "WAIT", "BUY"
    confidence: float  # Highest class probability (0..1)
    probabilities: Dict[str, float]  # {"SELL": ..., "WAIT": ..., "BUY": ...}
    trained_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LSTMForecast:
    """Next-candle closing price forecast from the LSTM model."""

    predicted_close: float
    current_price: float
    price_diff: float
    price_diff_pct: float
    price_diff_pips: float
    implied_signal_code: int  # -1, 0, 1 (using spread threshold)
    implied_signal_label: str
    sequence_length: int
    trained_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionResult:
    """Combined multi-model prediction snapshot for one instrument/timeframe."""

    symbol: str
    timeframe: str
    prediction_timestamp: str
    current_price: Optional[float]
    final_signal_code: int
    final_signal_label: str
    combined_confidence: Optional[float]
    agreement_status: AgreementStatus
    random_forest: Optional[ClassifierPrediction] = None
    xgboost: Optional[ClassifierPrediction] = None
    lstm: Optional[LSTMForecast] = None
    predicted_price_diff: Optional[float] = None
    predicted_price_diff_pips: Optional[float] = None
    data_status: DataStatus = DataStatus.NO_DATA
    is_live_data: bool = False
    is_stale_data: bool = True
    last_candle_timestamp: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    disclaimer: str = CONFIDENCE_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "prediction_timestamp": self.prediction_timestamp,
            "current_price": self.current_price,
            "final_signal_code": self.final_signal_code,
            "final_signal_label": self.final_signal_label,
            "combined_confidence": self.combined_confidence,
            "agreement_status": self.agreement_status.value,
            "random_forest": self.random_forest.to_dict() if self.random_forest else None,
            "xgboost": self.xgboost.to_dict() if self.xgboost else None,
            "lstm": self.lstm.to_dict() if self.lstm else None,
            "predicted_price_diff": self.predicted_price_diff,
            "predicted_price_diff_pips": self.predicted_price_diff_pips,
            "data_status": self.data_status.value,
            "is_live_data": self.is_live_data,
            "is_stale_data": self.is_stale_data,
            "last_candle_timestamp": self.last_candle_timestamp,
            "warnings": list(self.warnings),
            "disclaimer": self.disclaimer,
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def compute_lstm_implied_signal(
    current_price: float,
    predicted_close: float,
    instrument: InstrumentConfig,
    cost_multiplier: float = 1.0,
) -> int:
    """Convert an LSTM price delta into SELL (-1), WAIT (0), or BUY (1)."""
    diff = predicted_close - current_price
    threshold = instrument.default_spread_price * max(0.0, cost_multiplier)
    if diff > threshold:
        return SIGNAL_BUY
    if diff < -threshold:
        return SIGNAL_SELL
    return SIGNAL_WAIT


def combine_model_signals(
    rf: Optional[ClassifierPrediction],
    xgb: Optional[ClassifierPrediction],
    lstm: Optional[LSTMForecast],
) -> Tuple[int, str, Optional[float], AgreementStatus]:
    """Combine RF, XGBoost, and LSTM directional signals safely.

    If models disagree, ALWAYS returns ``WAIT (0)`` with ``CONFLICTING_SIGNALS``.
    """
    if rf is None and xgb is None and lstm is None:
        return SIGNAL_WAIT, CLASS_NAMES[SIGNAL_WAIT], None, AgreementStatus.MODELS_NOT_TRAINED

    if rf is None or xgb is None:
        available = [m for m in (rf, xgb) if m is not None]
        if available:
            only = available[0]
            if lstm is not None and lstm.implied_signal_code != only.signal_code:
                return SIGNAL_WAIT, CLASS_NAMES[SIGNAL_WAIT], None, AgreementStatus.CONFLICTING_SIGNALS
            return (
                only.signal_code,
                only.signal_label,
                round(only.confidence, 4),
                AgreementStatus.PARTIAL_MODELS,
            )
        assert lstm is not None
        return (
            lstm.implied_signal_code,
            lstm.implied_signal_label,
            None,
            AgreementStatus.PARTIAL_MODELS,
        )

    # Both classifiers present
    if rf.signal_code != xgb.signal_code:
        return SIGNAL_WAIT, CLASS_NAMES[SIGNAL_WAIT], None, AgreementStatus.CONFLICTING_SIGNALS

    cls_signal = rf.signal_code
    avg_conf = round((rf.confidence + xgb.confidence) / 2.0, 4)

    if cls_signal == SIGNAL_WAIT:
        if lstm is not None and lstm.implied_signal_code != SIGNAL_WAIT:
            return SIGNAL_WAIT, CLASS_NAMES[SIGNAL_WAIT], avg_conf, AgreementStatus.CONFLICTING_SIGNALS
        return SIGNAL_WAIT, CLASS_NAMES[SIGNAL_WAIT], avg_conf, AgreementStatus.NEUTRAL_WAIT

    # Both classifiers agree on BUY or SELL
    if lstm is None:
        return (
            cls_signal,
            CLASS_NAMES[cls_signal],
            avg_conf,
            AgreementStatus.CLASSIFIERS_AGREE_NO_LSTM,
        )

    if lstm.implied_signal_code == cls_signal:
        return (
            cls_signal,
            CLASS_NAMES[cls_signal],
            avg_conf,
            AgreementStatus.FULL_AGREEMENT,
        )

    # Classifiers say BUY/SELL while LSTM disagrees (WAIT or opposite direction)
    return SIGNAL_WAIT, CLASS_NAMES[SIGNAL_WAIT], None, AgreementStatus.CONFLICTING_SIGNALS


class _CachedArtifact:
    """Thread-safe mtime-aware cached model artifact entry."""

    def __init__(self, mtime: float, obj: Any, metadata: Dict[str, Any]) -> None:
        self.mtime = mtime
        self.obj = obj
        self.metadata = metadata


class PredictionEngine:
    """Loads saved per-instrument models and generates combined live predictions."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        market_data_service: Optional[MarketDataService] = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._market_data = market_data_service
        self._cache: Dict[str, _CachedArtifact] = {}
        self._lock = threading.Lock()

    def _get_market_data_service(self) -> MarketDataService:
        if self._market_data is None:
            self._market_data = MarketDataService(settings=self._settings)
        return self._market_data

    def _load_metadata(self, path: Path) -> Dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _load_joblib_cached(self, cache_key: str, model_path: Path, meta_path: Path) -> Optional[_CachedArtifact]:
        if not model_path.is_file():
            return None
        mtime = model_path.stat().st_mtime
        with self._lock:
            existing = self._cache.get(cache_key)
            if existing is not None and existing.mtime == mtime:
                return existing
        import joblib  # noqa: PLC0415

        obj = joblib.load(model_path)
        meta = self._load_metadata(meta_path)
        entry = _CachedArtifact(mtime=mtime, obj=obj, metadata=meta)
        with self._lock:
            self._cache[cache_key] = entry
        return entry

    def _load_lstm_cached(
        self, cache_key: str, model_path: Path, sx_path: Path, sy_path: Path, meta_path: Path
    ) -> Optional[_CachedArtifact]:
        if not (model_path.is_file() and sx_path.is_file() and sy_path.is_file()):
            return None
        mtime = model_path.stat().st_mtime
        with self._lock:
            existing = self._cache.get(cache_key)
            if existing is not None and existing.mtime == mtime:
                return existing
        import joblib  # noqa: PLC0415
        from tensorflow.keras.models import load_model  # noqa: PLC0415

        bundle = {
            "model": load_model(model_path),
            "scaler_x": joblib.load(sx_path),
            "scaler_y": joblib.load(sy_path),
        }
        meta = self._load_metadata(meta_path)
        entry = _CachedArtifact(mtime=mtime, obj=bundle, metadata=meta)
        with self._lock:
            self._cache[cache_key] = entry
        return entry

    def _run_classifier(
        self,
        entry: _CachedArtifact,
        featured_df,
        model_type: str,
    ) -> ClassifierPrediction:
        feature_cols: List[str] = list(entry.metadata.get("feature_columns") or [])
        if not feature_cols:
            raise ValueError(f"Missing 'feature_columns' in {model_type} metadata.")
        latest_row = featured_df[feature_cols].dropna().tail(1)
        if latest_row.empty:
            raise ValueError(f"Insufficient non-NaN indicator rows for {model_type} inference.")

        raw_proba = entry.obj.predict_proba(latest_row.astype(float))[0]
        named = {CLASS_NAMES[c]: 0.0 for c in ORDERED_CLASSES}

        if model_type == "xgboost":
            local_map = entry.metadata.get("xgb_local_to_canonical") or {}
            for local_idx, prob in enumerate(raw_proba):
                canonical = int(local_map.get(str(local_idx), local_idx - 1))
                named[CLASS_NAMES[canonical]] = round(float(prob), 6)
        else:
            for cls_val, prob in zip(entry.obj.classes_, raw_proba):
                named[CLASS_NAMES[int(cls_val)]] = round(float(prob), 6)

        best_code = max(ORDERED_CLASSES, key=lambda c: named[CLASS_NAMES[c]])
        return ClassifierPrediction(
            model_type=model_type,
            signal_code=best_code,
            signal_label=CLASS_NAMES[best_code],
            confidence=round(named[CLASS_NAMES[best_code]], 4),
            probabilities=named,
            trained_at=entry.metadata.get("trained_at"),
        )

    def _run_lstm(
        self,
        entry: _CachedArtifact,
        clean_df,
        instrument: InstrumentConfig,
        current_price: float,
    ) -> LSTMForecast:
        import numpy as np  # noqa: PLC0415

        meta = entry.metadata
        seq_len = int(meta.get("sequence_length", self._settings.lstm_sequence_length))
        feature_cols: List[str] = list(meta.get("feature_columns") or ["open", "high", "low", "close"])
        window_df = clean_df[feature_cols].dropna().tail(seq_len)
        if len(window_df) < seq_len:
            raise ValueError(
                f"Need at least {seq_len} OHLCV candles for LSTM inference, got {len(window_df)}."
            )

        scaled = entry.obj["scaler_x"].transform(window_df.astype(float).values)
        seq_input = np.expand_dims(scaled.astype(np.float32), axis=0)
        pred_scaled = entry.obj["model"].predict(seq_input, verbose=0)
        pred_close = float(entry.obj["scaler_y"].inverse_transform(pred_scaled)[0, 0])

        diff = pred_close - current_price
        diff_pct = (diff / current_price * 100.0) if current_price else 0.0
        diff_pips = diff / instrument.pip_size if instrument.pip_size else 0.0
        implied = compute_lstm_implied_signal(
            current_price=current_price,
            predicted_close=pred_close,
            instrument=instrument,
            cost_multiplier=1.0,
        )
        return LSTMForecast(
            predicted_close=round(pred_close, instrument.price_decimals + 1),
            current_price=round(current_price, instrument.price_decimals + 1),
            price_diff=round(diff, instrument.price_decimals + 1),
            price_diff_pct=round(diff_pct, 4),
            price_diff_pips=round(diff_pips, 2),
            implied_signal_code=implied,
            implied_signal_label=CLASS_NAMES[implied],
            sequence_length=seq_len,
            trained_at=meta.get("trained_at"),
        )

    def predict_from_dataframe(
        self,
        symbol: str,
        df,
        timeframe: str = DEFAULT_TIMEFRAME,
        data_status: DataStatus = DataStatus.LIVE,
        is_live_data: bool = True,
        is_stale_data: bool = False,
        last_candle_timestamp: Optional[str] = None,
        initial_warnings: Optional[List[str]] = None,
    ) -> PredictionResult:
        """Run all available trained models for ``symbol`` on an OHLCV DataFrame."""
        inst = get_instrument(symbol)
        tf = get_timeframe(timeframe)
        warnings: List[str] = list(initial_warnings or [])

        if df is None or len(df) == 0:
            return PredictionResult(
                symbol=inst.symbol,
                timeframe=tf.code,
                prediction_timestamp=_utc_now_iso(),
                current_price=None,
                final_signal_code=SIGNAL_WAIT,
                final_signal_label=CLASS_NAMES[SIGNAL_WAIT],
                combined_confidence=None,
                agreement_status=AgreementStatus.MODELS_NOT_TRAINED,
                data_status=DataStatus.NO_DATA,
                is_live_data=False,
                is_stale_data=True,
                warnings=warnings or [f"No market data available for {inst.symbol} ({tf.code})."],
            )

        featured_df = calculate_indicators(df, drop_warmup=False, clean_input=True)
        current_price = float(featured_df["close"].iloc[-1])
        latest_ts = last_candle_timestamp or (
            str(featured_df["timestamp"].iloc[-1]) if "timestamp" in featured_df.columns else None
        )

        paths = get_model_paths(inst.symbol, tf.code, settings=self._settings)
        rf_pred: Optional[ClassifierPrediction] = None
        xgb_pred: Optional[ClassifierPrediction] = None
        lstm_pred: Optional[LSTMForecast] = None

        try:
            rf_entry = self._load_joblib_cached(
                f"{inst.slug}:{tf.code}:rf", paths.rf_model, paths.rf_metadata
            )
            if rf_entry is not None:
                rf_pred = self._run_classifier(rf_entry, featured_df, "random_forest")
            else:
                warnings.append(f"Random Forest model not trained for {inst.symbol} ({tf.code}).")
        except Exception as exc:  # noqa: BLE001
            logger.warning("RF inference failed for %s (%s): %s", inst.symbol, tf.code, exc)
            warnings.append(f"Random Forest inference failed: {exc}")

        try:
            xgb_entry = self._load_joblib_cached(
                f"{inst.slug}:{tf.code}:xgb", paths.xgb_model, paths.xgb_metadata
            )
            if xgb_entry is not None:
                xgb_pred = self._run_classifier(xgb_entry, featured_df, "xgboost")
            else:
                warnings.append(f"XGBoost model not trained for {inst.symbol} ({tf.code}).")
        except Exception as exc:  # noqa: BLE001
            logger.warning("XGBoost inference failed for %s (%s): %s", inst.symbol, tf.code, exc)
            warnings.append(f"XGBoost inference failed: {exc}")

        try:
            lstm_entry = self._load_lstm_cached(
                f"{inst.slug}:{tf.code}:lstm",
                paths.lstm_model,
                paths.lstm_scaler_x,
                paths.lstm_scaler_y,
                paths.lstm_metadata,
            )
            if lstm_entry is not None:
                lstm_pred = self._run_lstm(lstm_entry, featured_df, inst, current_price)
            else:
                warnings.append(f"LSTM model not trained for {inst.symbol} ({tf.code}).")
        except Exception as exc:  # noqa: BLE001
            logger.warning("LSTM inference failed for %s (%s): %s", inst.symbol, tf.code, exc)
            warnings.append(f"LSTM inference failed: {exc}")

        signal_code, signal_label, combined_conf, agreement = combine_model_signals(
            rf_pred, xgb_pred, lstm_pred
        )
        if agreement == AgreementStatus.CONFLICTING_SIGNALS:
            warnings.append("Models disagree on market direction — returning WAIT.")

        return PredictionResult(
            symbol=inst.symbol,
            timeframe=tf.code,
            prediction_timestamp=_utc_now_iso(),
            current_price=round(current_price, inst.price_decimals + 1),
            final_signal_code=signal_code,
            final_signal_label=signal_label,
            combined_confidence=combined_conf,
            agreement_status=agreement,
            random_forest=rf_pred,
            xgboost=xgb_pred,
            lstm=lstm_pred,
            predicted_price_diff=lstm_pred.price_diff if lstm_pred else None,
            predicted_price_diff_pips=lstm_pred.price_diff_pips if lstm_pred else None,
            data_status=data_status,
            is_live_data=is_live_data,
            is_stale_data=is_stale_data,
            last_candle_timestamp=latest_ts,
            warnings=warnings,
        )

    def predict(
        self,
        symbol: str,
        timeframe: str = DEFAULT_TIMEFRAME,
        outputsize: int = 300,
        force_refresh: bool = False,
    ) -> PredictionResult:
        """Fetch latest/cached market data and produce a combined multi-model prediction."""
        md_service = self._get_market_data_service()
        market_res: MarketDataResult = md_service.get_historical_candles(
            symbol=symbol,
            timeframe=timeframe,
            outputsize=outputsize,
            force_refresh=force_refresh,
        )
        warnings = [market_res.warning] if market_res.warning else []
        if market_res.row_count == 0:
            inst = get_instrument(symbol)
            tf = get_timeframe(timeframe)
            return PredictionResult(
                symbol=inst.symbol,
                timeframe=tf.code,
                prediction_timestamp=_utc_now_iso(),
                current_price=None,
                final_signal_code=SIGNAL_WAIT,
                final_signal_label=CLASS_NAMES[SIGNAL_WAIT],
                combined_confidence=None,
                agreement_status=AgreementStatus.MODELS_NOT_TRAINED,
                data_status=market_res.data_status,
                is_live_data=False,
                is_stale_data=True,
                last_candle_timestamp=market_res.last_candle_timestamp,
                warnings=warnings or [f"No candles available for {inst.symbol} ({tf.code})."],
            )

        df = market_res.to_dataframe()
        return self.predict_from_dataframe(
            symbol=symbol,
            df=df,
            timeframe=timeframe,
            data_status=market_res.data_status,
            is_live_data=market_res.is_live,
            is_stale_data=market_res.is_stale,
            last_candle_timestamp=market_res.last_candle_timestamp,
            initial_warnings=warnings,
        )
