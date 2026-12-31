"""Leak-free sequence generation and regression evaluation metrics for LSTM models."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


def compute_regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> Dict[str, float]:
    """Compute MAE, MSE, and RMSE between actual and predicted closing prices."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length.")

    n = len(y_true)
    abs_errors = [abs(float(t) - float(p)) for t, p in zip(y_true, y_pred)]
    sq_errors = [(float(t) - float(p)) ** 2 for t, p in zip(y_true, y_pred)]
    mae = sum(abs_errors) / n
    mse = sum(sq_errors) / n
    rmse = math.sqrt(mse)
    return {
        "mae": round(mae, 8),
        "mse": round(mse, 10),
        "rmse": round(rmse, 8),
    }


def build_sequences(
    feature_matrix,
    target_vector,
    sequence_length: int = 50,
    start_target_index: int = 0,
    end_target_index: int | None = None,
):
    """Build supervised ``(X, y)`` windows strictly using past candles.

    For each target index ``t`` in ``[max(sequence_length, start_target_index), end_target_index)``:
        - ``X[k] = feature_matrix[t - sequence_length : t]`` (strictly prior candles)
        - ``y[k] = target_vector[t]`` (next candle closing price to forecast)

    Returns ``(X, y, target_indices)``.
    """
    import numpy as np  # noqa: PLC0415

    if sequence_length < 1:
        raise ValueError("sequence_length must be >= 1.")

    x_arr = np.asarray(feature_matrix, dtype=np.float32)
    y_arr = np.asarray(target_vector, dtype=np.float32).reshape(-1)
    if x_arr.ndim != 2:
        raise ValueError(f"feature_matrix must be 2D, got shape {x_arr.shape}.")
    if len(x_arr) != len(y_arr):
        raise ValueError("feature_matrix and target_vector must have the same length.")

    total = len(y_arr)
    stop = total if end_target_index is None else min(total, int(end_target_index))
    start = max(sequence_length, int(start_target_index))
    if start >= stop:
        raise ValueError(
            f"No sequences can be built for sequence_length={sequence_length}, "
            f"start={start}, stop={stop}."
        )

    xs = []
    ys = []
    indices: List[int] = []
    for t in range(start, stop):
        xs.append(x_arr[t - sequence_length : t])
        ys.append(y_arr[t])
        indices.append(t)

    return (
        np.stack(xs, axis=0),
        np.asarray(ys, dtype=np.float32).reshape(-1, 1),
        indices,
    )


def chronological_train_val_test_bounds(
    total_rows: int,
    sequence_length: int = 50,
    train_ratio: float = 0.8,
    val_fraction_of_train: float = 0.15,
) -> Tuple[int, int, int]:
    """Return ``(fit_end, val_end, total_rows)`` for strict chronological splitting.

    - Scalers are fit ONLY on ``[0 : fit_end]`` (never validation or test!).
    - Training targets live in ``[sequence_length : fit_end]``.
    - Validation targets live in ``[fit_end : val_end]`` (inputs may look back into train).
    - Test targets live in ``[val_end : total_rows]`` (inputs may look back into val).
    """
    if not 0.5 <= train_ratio <= 0.95:
        raise ValueError("train_ratio must be between 0.5 and 0.95.")
    if not 0.05 <= val_fraction_of_train <= 0.35:
        raise ValueError("val_fraction_of_train must be between 0.05 and 0.35.")

    val_end = int(total_rows * train_ratio)
    train_span = val_end - sequence_length
    if train_span < 20:
        raise ValueError(
            f"Insufficient rows ({total_rows}) for sequence_length={sequence_length}."
        )
    val_size = max(10, int(train_span * val_fraction_of_train))
    fit_end = val_end - val_size
    if (fit_end - sequence_length) < 10 or (total_rows - val_end) < 5:
        raise ValueError(
            f"Insufficient rows ({total_rows}) for train/val/test split "
            f"(fit_end={fit_end}, val_end={val_end}, seq={sequence_length})."
        )
    return fit_end, val_end, total_rows
