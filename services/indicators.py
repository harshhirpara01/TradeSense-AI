"""Technical indicator calculation service powered by Pandas, NumPy, and `ta`.

All indicators are strictly causal (computed using only current and historical bars
up to index ``t``) to prevent look-ahead bias during model training and backtesting.
"""

from __future__ import annotations

from typing import List, Tuple

from services.data_cleaning import clean_ohlcv_dataframe

# Canonical column names shared across training, prediction, DB, and dashboard layers
INDICATOR_COLUMNS: Tuple[str, ...] = (
    "rsi_14",
    "ema_20",
    "ema_50",
    "ema_200",
    "macd",
    "macd_signal",
    "macd_hist",
    "sma_20",
    "bb_upper",
    "bb_middle",
    "bb_lower",
    "bb_width",
    "atr_14",
    "stoch_k",
    "stoch_d",
)

# Base ML feature columns (tick volume appended dynamically when available)
BASE_MODEL_FEATURE_COLUMNS: Tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    *INDICATOR_COLUMNS,
)

# Minimum recommended candles to produce valid non-NaN rows including EMA 200
MIN_WARMUP_CANDLES: int = 200


def get_model_feature_columns(include_volume: bool = False) -> List[str]:
    """Return ordered feature column list for ML classification models."""
    cols = list(BASE_MODEL_FEATURE_COLUMNS)
    if include_volume:
        cols.append("volume")
    return cols


def calculate_indicators(
    df,
    drop_warmup: bool = False,
    clean_input: bool = True,
):
    """Calculate all TradeSense AI technical indicators on an OHLCV DataFrame.

    Computed indicators:
        - RSI (14)
        - EMA 20, EMA 50, EMA 200
        - MACD (12, 26, 9): line, signal, histogram
        - SMA 20
        - Bollinger Bands (20, 2): upper, middle, lower, width
        - ATR (14)
        - Stochastic Oscillator (14, 3): %K, %D

    Args:
        df: Input pandas DataFrame containing ``timestamp``, ``open``, ``high``,
            ``low``, ``close`` (and optional ``volume``).
        drop_warmup: When True, drop leading warmup rows with NaN indicator values
            (recommended for model training, keep False for chart display).
        clean_input: When True, run ``clean_ohlcv_dataframe`` first.

    Returns:
        DataFrame with indicator columns appended in chronological order.
    """
    try:
        import numpy as np  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415
        from ta.momentum import RSIIndicator, StochasticOscillator  # noqa: PLC0415
        from ta.trend import EMAIndicator, MACD, SMAIndicator  # noqa: PLC0415
        from ta.volatility import AverageTrueRange, BollingerBands  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Technical indicator calculation requires `numpy`, `pandas`, and `ta`. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    work = clean_ohlcv_dataframe(df)[0] if clean_input else df.copy()
    if work.empty:
        for col in INDICATOR_COLUMNS:
            work[col] = pd.Series(dtype="float64")
        return work

    close = work["close"].astype(float)
    high = work["high"].astype(float)
    low = work["low"].astype(float)

    # Momentum: RSI (14)
    work["rsi_14"] = RSIIndicator(close=close, window=14, fillna=False).rsi()

    # Trend: EMAs & SMA
    work["ema_20"] = EMAIndicator(close=close, window=20, fillna=False).ema_indicator()
    work["ema_50"] = EMAIndicator(close=close, window=50, fillna=False).ema_indicator()
    work["ema_200"] = EMAIndicator(close=close, window=200, fillna=False).ema_indicator()
    work["sma_20"] = SMAIndicator(close=close, window=20, fillna=False).sma_indicator()

    # Trend / Momentum: MACD (12, 26, 9)
    macd_ind = MACD(
        close=close, window_slow=26, window_fast=12, window_sign=9, fillna=False
    )
    work["macd"] = macd_ind.macd()
    work["macd_signal"] = macd_ind.macd_signal()
    work["macd_hist"] = macd_ind.macd_diff()

    # Volatility: Bollinger Bands (20, 2)
    bb_ind = BollingerBands(close=close, window=20, window_dev=2, fillna=False)
    work["bb_upper"] = bb_ind.bollinger_hband()
    work["bb_middle"] = bb_ind.bollinger_mavg()
    work["bb_lower"] = bb_ind.bollinger_lband()
    work["bb_width"] = bb_ind.bollinger_wband()

    # Volatility: ATR (14)
    if len(work) >= 14:
        work["atr_14"] = AverageTrueRange(
            high=high, low=low, close=close, window=14, fillna=False
        ).average_true_range()
    else:
        work["atr_14"] = np.nan

    # Momentum: Stochastic Oscillator (14, 3)
    stoch_ind = StochasticOscillator(
        high=high,
        low=low,
        close=close,
        window=14,
        smooth_window=3,
        fillna=False,
    )
    work["stoch_k"] = stoch_ind.stoch()
    work["stoch_d"] = stoch_ind.stoch_signal()

    # Normalize any +/- inf (e.g., flat zero-range series) to NaN
    ind_cols = list(INDICATOR_COLUMNS)
    work[ind_cols] = work[ind_cols].replace([np.inf, -np.inf], np.nan)

    if drop_warmup:
        work = work.dropna(subset=ind_cols).reset_index(drop=True)

    return work
