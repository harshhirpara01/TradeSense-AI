"""CLI utility to download and cache historical OHLCV data for supported pairs.

Usage:
    python -m services.collect_historical_data --timeframe 1h --outputsize 1000
    python -m services.collect_historical_data --symbols XAU/USD EUR/USD --timeframes 15min 1h
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from config.instruments import DEFAULT_TIMEFRAME, SUPPORTED_TIMEFRAMES, list_instruments
from config.settings import get_settings
from services.market_data.service import MarketDataService
from utils.logger import get_logger

logger = get_logger(__name__)


def collect_historical_data(
    symbols: Optional[List[str]] = None,
    timeframes: Optional[List[str]] = None,
    outputsize: Optional[int] = None,
    force_refresh: bool = False,
) -> int:
    """Fetch and locally cache historical candles for requested instruments/timeframes."""
    settings = get_settings()
    target_symbols = symbols or [inst.symbol for inst in list_instruments()]
    target_timeframes = timeframes or [DEFAULT_TIMEFRAME]
    size = outputsize or settings.historical_output_size

    service = MarketDataService(settings=settings)
    logger.info(
        "Starting historical data collection: provider=%s symbols=%s timeframes=%s outputsize=%d",
        service.provider_name,
        ", ".join(target_symbols),
        ", ".join(target_timeframes),
        size,
    )

    failures = 0
    for symbol in target_symbols:
        for tf in target_timeframes:
            result = service.get_historical_candles(
                symbol=symbol,
                timeframe=tf,
                outputsize=size,
                force_refresh=force_refresh,
            )
            logger.info(
                "%s [%s] -> status=%s source=%s rows=%d last=%s remaining_min=%s remaining_day=%s",
                result.symbol,
                result.timeframe,
                result.data_status.value,
                result.source,
                result.row_count,
                result.last_candle_timestamp,
                result.rate_limit_remaining_minute,
                result.rate_limit_remaining_day,
            )
            if result.warning:
                logger.warning("  %s", result.warning)
            if result.row_count == 0:
                failures += 1

    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect and cache historical Forex/Gold candles from Twelve Data."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Instrument symbols (e.g. XAU/USD EUR/USD). Defaults to all 6 supported pairs.",
    )
    parser.add_argument(
        "--timeframes",
        nargs="+",
        choices=list(SUPPORTED_TIMEFRAMES.keys()),
        default=[DEFAULT_TIMEFRAME],
        help="Candle timeframes to collect.",
    )
    parser.add_argument(
        "--outputsize",
        type=int,
        default=None,
        help="Number of candles per instrument/timeframe (max 5000).",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass cache TTL and request fresh candles from the API.",
    )
    args = parser.parse_args()
    return collect_historical_data(
        symbols=args.symbols,
        timeframes=args.timeframes,
        outputsize=args.outputsize,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    raise SystemExit(main())
