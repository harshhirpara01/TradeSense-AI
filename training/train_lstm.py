"""Per-instrument LSTM deep learning training & evaluation pipeline (TensorFlow/Keras).

Uses the previous ``LSTM_SEQUENCE_LENGTH`` (default 50) candles of OHLC(V) data to
forecast the next candle's closing price. Scalers are fit exclusively on the
chronological training slice to prevent data leakage.

Usage:
    python -m training.train_lstm --symbols XAU/USD EUR/USD --timeframe 1h --epochs 40
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.instruments import (
    DEFAULT_TIMEFRAME,
    SUPPORTED_TIMEFRAMES,
    get_instrument,
    get_timeframe,
    list_instruments,
)
from config.settings import Settings, get_settings
from training.artifacts import get_model_paths
from training.lstm_sequences import (
    build_sequences,
    chronological_train_val_test_bounds,
    compute_regression_metrics,
)
from utils.logger import get_logger

logger = get_logger(__name__)

BASE_OHLC_COLUMNS = ("open", "high", "low", "close")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _detect_ohlcv_columns(df) -> List[str]:
    cols = list(BASE_OHLC_COLUMNS)
    if "volume" in df.columns:
        non_null = df["volume"].dropna()
        if len(non_null) > 0 and non_null.nunique() > 1:
            cols.append("volume")
    return cols


def build_lstm_model(input_shape: tuple[int, int], learning_rate: float = 1e-3):
    """Build a stacked Keras LSTM regression model for next-close prediction."""
    from tensorflow.keras.layers import Dense, Dropout, Input, LSTM  # noqa: PLC0415
    from tensorflow.keras.models import Sequential  # noqa: PLC0415
    from tensorflow.keras.optimizers import Adam  # noqa: PLC0415

    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss="mse", metrics=["mae"])
    return model


def train_instrument_lstm(
    symbol: str,
    df,
    timeframe: str = DEFAULT_TIMEFRAME,
    settings: Optional[Settings] = None,
    sequence_length: Optional[int] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    train_ratio: Optional[float] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train, validate, evaluate, and persist an LSTM price forecaster for one instrument."""
    try:
        import joblib  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        import tensorflow as tf_lib  # noqa: PLC0415
        from sklearn.preprocessing import MinMaxScaler  # noqa: PLC0415
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "LSTM training requires `tensorflow`, `scikit-learn`, `joblib`, `pandas`, and `numpy`. "
            "Install dependencies with `pip install -r requirements.txt` (Python 3.11 or 3.12 recommended)."
        ) from exc

    cfg = settings or get_settings()
    inst = get_instrument(symbol)
    tf = get_timeframe(timeframe)

    seq_len = sequence_length if sequence_length is not None else cfg.lstm_sequence_length
    num_epochs = epochs if epochs is not None else cfg.lstm_epochs
    b_size = batch_size if batch_size is not None else cfg.lstm_batch_size
    split_ratio = train_ratio if train_ratio is not None else cfg.train_split_ratio

    tf_lib.keras.utils.set_random_seed(cfg.random_seed)

    feature_cols = _detect_ohlcv_columns(df)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"LSTM dataset for {inst.symbol} ({tf.code}) missing columns: {missing}")

    work = df.dropna(subset=feature_cols).reset_index(drop=True)
    raw_features = work[feature_cols].astype(float).values
    raw_close = work["close"].astype(float).values.reshape(-1, 1)

    fit_end, val_end, total_rows = chronological_train_val_test_bounds(
        total_rows=len(work),
        sequence_length=seq_len,
        train_ratio=split_ratio,
    )

    # Fit MinMaxScalers STRICTLY on training slice [0:fit_end] (no leakage!)
    scaler_x = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler_y = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler_x.fit(raw_features[:fit_end])
    scaler_y.fit(raw_close[:fit_end])

    scaled_x = scaler_x.transform(raw_features)
    scaled_y = scaler_y.transform(raw_close)

    X_train, y_train, _ = build_sequences(
        scaled_x, scaled_y, sequence_length=seq_len, start_target_index=seq_len, end_target_index=fit_end
    )
    X_val, y_val, _ = build_sequences(
        scaled_x, scaled_y, sequence_length=seq_len, start_target_index=fit_end, end_target_index=val_end
    )
    X_test, y_test_scaled, test_indices = build_sequences(
        scaled_x, scaled_y, sequence_length=seq_len, start_target_index=val_end, end_target_index=total_rows
    )

    model = build_lstm_model(input_shape=(seq_len, len(feature_cols)))
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
        ),
    ]
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=num_epochs,
        batch_size=b_size,
        shuffle=False,  # Preserve chronological order
        callbacks=callbacks,
        verbose=0,
    )

    # Inverse-transform test predictions and ground truth back to real price units
    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred_price = scaler_y.inverse_transform(y_pred_scaled).reshape(-1)
    y_true_price = scaler_y.inverse_transform(y_test_scaled).reshape(-1)
    lstm_metrics = compute_regression_metrics(y_true_price.tolist(), y_pred_price.tolist())

    # Honest baseline: predicting the immediately preceding candle's close
    naive_prev_close = raw_close[[idx - 1 for idx in test_indices]].reshape(-1)
    baseline_metrics = compute_regression_metrics(
        y_true_price.tolist(), naive_prev_close.tolist()
    )

    trained_at = _utc_now_iso()
    metadata: Dict[str, Any] = {
        "symbol": inst.symbol,
        "timeframe": tf.code,
        "model_type": "lstm",
        "trained_at": trained_at,
        "sequence_length": int(seq_len),
        "feature_columns": feature_cols,
        "include_volume": "volume" in feature_cols,
        "epochs_configured": int(num_epochs),
        "epochs_completed": int(len(history.history.get("loss", []))),
        "batch_size": int(b_size),
        "train_sequences": int(len(X_train)),
        "val_sequences": int(len(X_val)),
        "test_sequences": int(len(X_test)),
        "train_start": str(work["timestamp"].iloc[0]) if "timestamp" in work.columns else None,
        "train_end": str(work["timestamp"].iloc[fit_end - 1]) if "timestamp" in work.columns else None,
        "val_end": str(work["timestamp"].iloc[val_end - 1]) if "timestamp" in work.columns else None,
        "test_start": str(work["timestamp"].iloc[val_end]) if "timestamp" in work.columns else None,
        "test_end": str(work["timestamp"].iloc[-1]) if "timestamp" in work.columns else None,
        "metrics": lstm_metrics,
        "naive_baseline_metrics": baseline_metrics,
        "final_train_loss": round(float(history.history["loss"][-1]), 8)
        if history.history.get("loss")
        else None,
        "best_val_loss": round(float(min(history.history["val_loss"])), 8)
        if history.history.get("val_loss")
        else None,
        "recent_predictions_sample": [
            {
                "timestamp": str(work["timestamp"].iloc[idx]) if "timestamp" in work.columns else None,
                "actual_close": round(float(actual), inst.price_decimals + 1),
                "predicted_close": round(float(pred), inst.price_decimals + 1),
            }
            for idx, actual, pred in zip(
                test_indices[-10:], y_true_price[-10:], y_pred_price[-10:]
            )
        ],
    }

    if save_artifacts:
        paths = get_model_paths(inst.symbol, tf.code, settings=cfg, create_dirs=True)
        model.save(paths.lstm_model)
        joblib.dump(scaler_x, paths.lstm_scaler_x)
        joblib.dump(scaler_y, paths.lstm_scaler_y)
        paths.lstm_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        paths.lstm_report.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        metadata["artifacts"] = {
            "lstm_model": str(paths.lstm_model),
            "scaler_x": str(paths.lstm_scaler_x),
            "scaler_y": str(paths.lstm_scaler_y),
            "report": str(paths.lstm_report),
        }

    return metadata


def train_lstm_from_csv(
    symbol: str,
    timeframe: str = DEFAULT_TIMEFRAME,
    settings: Optional[Settings] = None,
    sequence_length: Optional[int] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Load raw or processed CSV for an instrument and train its LSTM model."""
    try:
        import pandas as pd  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("pandas is required to load OHLCV datasets for LSTM training.") from exc

    cfg = settings or get_settings()
    inst = get_instrument(symbol)
    tf = get_timeframe(timeframe)

    processed_path: Path = cfg.processed_dataset_dir / f"{inst.slug}_{tf.code}.csv"
    raw_path: Path = cfg.raw_dataset_dir / f"{inst.slug}_{tf.code}.csv"
    data_path = processed_path if processed_path.is_file() else raw_path
    if not data_path.is_file():
        raise FileNotFoundError(
            f"No dataset found for {inst.symbol} ({tf.code}). "
            "Run `python -m services.collect_historical_data` first."
        )

    df = pd.read_csv(data_path)
    return train_instrument_lstm(
        symbol=inst.symbol,
        df=df,
        timeframe=tf.code,
        settings=cfg,
        sequence_length=sequence_length,
        epochs=epochs,
        batch_size=batch_size,
        save_artifacts=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train per-instrument TensorFlow/Keras LSTM price forecasting models."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Instrument symbols (defaults to all 6 supported pairs).",
    )
    parser.add_argument(
        "--timeframe",
        choices=list(SUPPORTED_TIMEFRAMES.keys()),
        default=DEFAULT_TIMEFRAME,
        help="Candle timeframe to train on.",
    )
    parser.add_argument("--sequence-length", type=int, default=None, help="Lookback window size.")
    parser.add_argument("--epochs", type=int, default=None, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size.")
    args = parser.parse_args()

    target_symbols = args.symbols or [inst.symbol for inst in list_instruments()]
    failures = 0
    for symbol in target_symbols:
        try:
            meta = train_lstm_from_csv(
                symbol=symbol,
                timeframe=args.timeframe,
                sequence_length=args.sequence_length,
                epochs=args.epochs,
                batch_size=args.batch_size,
            )
            logger.info(
                "%s [%s] LSTM trained -> MAE=%.6f MSE=%.8f RMSE=%.6f (epochs=%d)",
                symbol,
                args.timeframe,
                meta["metrics"]["mae"],
                meta["metrics"]["mse"],
                meta["metrics"]["rmse"],
                meta["epochs_completed"],
            )
        except (FileNotFoundError, ImportError, ValueError) as exc:
            logger.warning("%s [%s] skipped: %s", symbol, args.timeframe, exc)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
