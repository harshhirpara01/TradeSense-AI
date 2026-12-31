"""Modular market data service package (Twelve Data primary, MT5 extensible)."""

from services.market_data.base import (
    Candle,
    DataStatus,
    MarketDataError,
    MarketDataProvider,
    MarketDataResult,
    MissingApiKeyError,
    PriceQuote,
    ProviderRequestError,
    QuotaExceededError,
    QuoteResult,
    RateLimitError,
)
from services.market_data.cache import MarketDataCache, merge_candles
from services.market_data.factory import create_provider
from services.market_data.mt5_provider import MetaTrader5Provider
from services.market_data.rate_limiter import PersistentRateLimiter, RateLimitSnapshot
from services.market_data.service import MarketDataService
from services.market_data.twelvedata_provider import TwelveDataProvider

__all__ = [
    "Candle",
    "DataStatus",
    "MarketDataCache",
    "MarketDataError",
    "MarketDataProvider",
    "MarketDataResult",
    "MarketDataService",
    "MetaTrader5Provider",
    "MissingApiKeyError",
    "PersistentRateLimiter",
    "PriceQuote",
    "ProviderRequestError",
    "QuotaExceededError",
    "QuoteResult",
    "RateLimitError",
    "RateLimitSnapshot",
    "TwelveDataProvider",
    "create_provider",
    "merge_candles",
]
