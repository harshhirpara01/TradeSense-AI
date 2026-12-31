"""OHLCV data cleaning, validation, and anomaly filtering utilities.

All transformations are strictly causal (row-wise or chronological) to prevent
any future data leakage into ML/DL models or backtests.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from services.market_data.base import Candle, format_utc_timestamp

REQUIRED_OHLC_COLUMNS = ("timestamp", "open", "high", "low", "close")


@dataclass(frozen=True)
class CleaningReport:
    """Audit summary describing how raw candle data was cleaned."""

    input_rows: int
    output_rows: int
    duplicates_removed: int
    invalid_price_rows_removed: int
    ohlc_inconsistent_rows_removed: int
    missing_volume_rows: int
    volume_available: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _is_valid_positive(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value) and value > 0.0


def clean_candles(
    candles: List[Candle],
    fix_minor_wick_errors: bool = False,
) -> Tuple[List[Candle], CleaningReport]:
    """Validate, deduplicate, and chronologically sort a list of ``Candle`` objects.

    Args:
        candles: Raw candles from provider or cache.
        fix_minor_wick_errors: When True, clamp ``high``/``low`` to enclose ``open``/``close``
            instead of dropping inconsistent rows. Defaults to False (strict rejection).
    """
    input_rows = len(candles)
    deduped: Dict[str, Candle] = {}
    duplicates_removed = 0

    for candle in candles:
        try:
            norm_ts = format_utc_timestamp(candle.timestamp)
        except ValueError:
            continue
        if norm_ts in deduped:
            duplicates_removed += 1
        deduped[norm_ts] = Candle(
            timestamp=norm_ts,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            volume=candle.volume,
        )

    cleaned: List[Candle] = []
    invalid_price_rows = 0
    ohlc_inconsistent_rows = 0
    missing_volume_rows = 0

    for ts in sorted(deduped.keys()):
        c = deduped[ts]
        if not all(_is_valid_positive(v) for v in (c.open, c.high, c.low, c.close)):
            invalid_price_rows += 1
            continue

        max_body = max(c.open, c.close)
        min_body = min(c.open, c.close)
        high_p, low_p = c.high, c.low

        if high_p < low_p or high_p < max_body or low_p > min_body:
            if fix_minor_wick_errors:
                high_p = max(high_p, max_body)
                low_p = min(low_p, min_body)
            else:
                ohlc_inconsistent_rows += 1
                continue

        vol = c.volume
        if vol is None or not math.isfinite(vol) or vol < 0.0:
            vol = None
            missing_volume_rows += 1

        cleaned.append(
            Candle(
                timestamp=c.timestamp,
                open=float(c.open),
                high=float(high_p),
                low=float(low_p),
                close=float(c.close),
                volume=None if vol is None else float(vol),
            )
        )

    volume_available = bool(cleaned) and missing_volume_rows < len(cleaned)
    report = CleaningReport(
        input_rows=input_rows,
        output_rows=len(cleaned),
        duplicates_removed=duplicates_removed,
        invalid_price_rows_removed=invalid_price_rows,
        ohlc_inconsistent_rows_removed=ohlc_inconsistent_rows,
        missing_volume_rows=missing_volume_rows,
        volume_available=volume_available,
    )
    return cleaned, report


def clean_ohlcv_dataframe(df, fix_minor_wick_errors: bool = False):
    """Clean and validate an OHLCV pandas DataFrame.

    Returns ``(cleaned_df, CleaningReport)``.
    """
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    missing = [col for col in REQUIRED_OHLC_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"OHLCV DataFrame missing required columns: {missing}")

    work = df.copy()
    input_rows = len(work)

    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work = work.dropna(subset=["timestamp"])

    for col in ("open", "high", "low", "close"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if "volume" in work.columns:
        work["volume"] = pd.to_numeric(work["volume"], errors="coerce")
        work.loc[work["volume"] < 0, "volume"] = np.nan
    else:
        work["volume"] = np.nan

    before_dedup = len(work)
    work = work.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    duplicates_removed = before_dedup - len(work)

    # Validate finite positive OHLC values
    ohlc_cols = ["open", "high", "low", "close"]
    valid_price_mask = np.isfinite(work[ohlc_cols]).all(axis=1) & (work[ohlc_cols] > 0).all(axis=1)
    invalid_price_rows = int((~valid_price_mask).sum())
    work = work.loc[valid_price_mask].copy()

    # Validate OHLC wick relationships
    max_body = work[["open", "close"]].max(axis=1)
    min_body = work[["open", "close"]].min(axis=1)
    consistent_mask = (
        (work["high"] >= work["low"])
        & (work["high"] >= max_body)
        & (work["low"] <= min_body)
    )
    if fix_minor_wick_errors:
        ohlc_inconsistent_rows = 0
        work["high"] = np.maximum(work["high"], max_body)
        work["low"] = np.minimum(work["low"], min_body)
    else:
        ohlc_inconsistent_rows = int((~consistent_mask).sum())
        work = work.loc[consistent_mask].copy()

    work = work.sort_values("timestamp").reset_index(drop=True)
    missing_volume_rows = int(work["volume"].isna().sum())
    volume_available = bool(len(work) > 0 and missing_volume_rows < len(work))

    report = CleaningReport(
        input_rows=input_rows,
        output_rows=len(work),
        duplicates_removed=duplicates_removed,
        invalid_price_rows_removed=invalid_price_rows,
        ohlc_inconsistent_rows_removed=ohlc_inconsistent_rows,
        missing_volume_rows=missing_volume_rows,
        volume_available=volume_available,
    )
    return work, report
