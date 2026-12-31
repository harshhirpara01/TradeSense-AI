"""CLI utility to clean raw cached candles and build processed indicator datasets.

Usage:
    python -m services.build_features --symbols XAU/USD EUR/USD --timeframes 1h
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from config.instruments import (
    DEFAULT_TIMEFRAME,
    SUPPORTED_TIMEFRAMES,
    get_instrument,
    get_timeframe,
    list_instruments,
)
from config.settings import Settings, get_settings
from services.data_cleaning import clean_ohlcv_dataframe
from services.indicators import INDICATOR_COLUMNS, calculate_indicators
from utils.logger import get_logger

logger = get_logger(__name__)


def build_feature_dataset(
    symbol: str,
    timeframe: str = DEFAULT_TIMEFRAME,
    settings: Optional[Settings] = None,
    drop_warmup: bool = True,
) -> Dict[str, object]:
    """Load raw CSV, clean OHLCV rows, compute indicators, and write processed CSV."""
    try:
        import pandas as pd  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Building processed datasets requires `pandas` and `ta`. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    cfg = settings or get_settings()
    inst = get_instrument(symbol)
    tf = get_timeframe(timeframe)

    raw_path = cfg.raw_dataset_dir / f"{inst.slug}_{tf.code}.csv"
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found for {inst.symbol} ({tf.code}) at {raw_path}. "
            "Run `python -m services.collect_historical_data` first."
        )

    raw_df = pd.read_csv(raw_path)
    cleaned_df, report = clean_ohlcv_dataframe(raw_df)
    featured_df = calculate_indicators(
        cleaned_df, drop_warmup=drop_warmup, clean_input=False
    )

    out_csv: Path = cfg.processed_dataset_dir / f"{inst.slug}_{tf.code}.csv"
    out_meta: Path = cfg.processed_dataset_dir / f"{inst.slug}_{tf.code}.meta.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(out_csv, index=False)

    summary: Dict[str, object] = {
        "symbol": inst.symbol,
        "timeframe": tf.code,
        "raw_path": str(raw_path),
        "processed_path": str(out_csv),
        "drop_warmup": drop_warmup,
        "indicator_columns": list(INDICATOR_COLUMNS),
        "processed_rows": int(len(featured_df)),
        "first_timestamp": (
            str(featured_df["timestamp"].iloc[0]) if not featured_df.empty else None
        ),
        "last_timestamp": (
            str(featured_df["timestamp"].iloc[-1]) if not featured_df.empty else None
        ),
        "cleaning_report": report.to_dict(),
    }
    out_meta.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean raw Forex/Gold OHLCV files and calculate technical indicators."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Instrument symbols (defaults to all 6 supported pairs).",
    )
    parser.add_argument(
        "--timeframes",
        nargs="+",
        choices=list(SUPPORTED_TIMEFRAMES.keys()),
        default=[DEFAULT_TIMEFRAME],
        help="Candle timeframes to process.",
    )
    parser.add_argument(
        "--keep-warmup",
        action="store_true",
        help="Keep leading warmup rows containing NaN indicator values.",
    )
    args = parser.parse_args()

    target_symbols = args.symbols or [inst.symbol for inst in list_instruments()]
    failures = 0
    for symbol in target_symbols:
        for tf in args.timeframes:
            try:
                summary = build_feature_dataset(
                    symbol=symbol,
                    timeframe=tf,
                    drop_warmup=not args.keep_warmup,
                )
                logger.info(
                    "%s [%s] -> processed_rows=%s volume_available=%s saved=%s",
                    summary["symbol"],
                    summary["timeframe"],
                    summary["processed_rows"],
                    summary["cleaning_report"]["volume_available"],  # type: ignore[index]
                    summary["processed_path"],
                )
            except (FileNotFoundError, ImportError, ValueError) as exc:
                logger.warning("%s [%s] skipped: %s", symbol, tf, exc)
                failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
