"""Abstract market data provider interface, shared models, and exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class DataStatus(str, Enum):
    """Explicit freshness and availability state of returned market data."""

    LIVE = "LIVE"
    CACHED_FRESH = "CACHED_FRESH"
    STALE = "STALE"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    NO_DATA = "NO_DATA"


class MarketDataError(Exception):
    """Base exception for all market data provider errors."""


class MissingApiKeyError(MarketDataError):
    """Raised when required provider API credentials are not configured."""


class RateLimitError(MarketDataError):
    """Raised when the per-minute API rate limit is reached."""

    def __init__(self, message: str, retry_after_seconds: Optional[int] = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class QuotaExceededError(MarketDataError):
    """Raised when the daily (or account) API credit quota is exhausted."""


class ProviderRequestError(MarketDataError):
    """Raised on network, HTTP, or malformed payload errors from a provider."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_utc_timestamp(value: str) -> datetime:
    """Parse common ISO-8601 or 'YYYY-MM-DD HH:MM:SS' strings into aware UTC datetime."""
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(value: str | datetime) -> str:
    """Normalize a timestamp value to canonical UTC ISO-8601 string."""
    dt = parse_utc_timestamp(value) if isinstance(value, str) else value.astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class Candle:
    """Single OHLC(V) market candle ordered by UTC timestamp."""

    timestamp: str  # UTC ISO-8601 string
    open: float
    high: float
    low: float
    close: float
    volume: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PriceQuote:
    """Latest quote snapshot for a single trading instrument."""

    symbol: str
    price: float
    timestamp: str  # UTC ISO-8601 string from provider
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    previous_close: Optional[float] = None
    change: Optional[float] = None
    percent_change: Optional[float] = None
    provider: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MarketDataResult:
    """Historical candle payload paired with explicit freshness metadata."""

    symbol: str
    timeframe: str
    candles: List[Candle] = field(default_factory=list)
    provider: str = ""
    source: str = "none"  # "api", "cache", or "none"
    data_status: DataStatus = DataStatus.NO_DATA
    is_live: bool = False
    is_stale: bool = True
    fetched_at: Optional[str] = None
    last_candle_timestamp: Optional[str] = None
    warning: Optional[str] = None
    rate_limit_remaining_minute: Optional[int] = None
    rate_limit_remaining_day: Optional[int] = None

    @property
    def row_count(self) -> int:
        return len(self.candles)

    def to_dataframe(self):
        """Convert candles to a sorted pandas DataFrame (lazy import)."""
        import pandas as pd  # noqa: PLC0415

        if not self.candles:
            return pd.DataFrame(
                columns=["timestamp", "open", "high", "low", "close", "volume"]
            )
        df = pd.DataFrame([c.to_dict() for c in self.candles])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values("timestamp").reset_index(drop=True)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "provider": self.provider,
            "source": self.source,
            "data_status": self.data_status.value,
            "is_live": self.is_live,
            "is_stale": self.is_stale,
            "row_count": self.row_count,
            "fetched_at": self.fetched_at,
            "last_candle_timestamp": self.last_candle_timestamp,
            "warning": self.warning,
            "rate_limit_remaining_minute": self.rate_limit_remaining_minute,
            "rate_limit_remaining_day": self.rate_limit_remaining_day,
        }


@dataclass
class QuoteResult:
    """Latest quote payload paired with explicit freshness metadata."""

    symbol: str
    quote: Optional[PriceQuote] = None
    provider: str = ""
    source: str = "none"  # "api", "cache", or "none"
    data_status: DataStatus = DataStatus.NO_DATA
    is_live: bool = False
    is_stale: bool = True
    fetched_at: Optional[str] = None
    warning: Optional[str] = None
    rate_limit_remaining_minute: Optional[int] = None
    rate_limit_remaining_day: Optional[int] = None


class MarketDataProvider(ABC):
    """Contract implemented by all market data backends (Twelve Data, MT5, etc.)."""

    provider_name: str = "unknown"

    @abstractmethod
    def get_latest_price(self, symbol: str) -> PriceQuote:
        """Fetch the latest live spot price for ``symbol``."""

    @abstractmethod
    def get_quote(self, symbol: str) -> PriceQuote:
        """Fetch the latest quote snapshot (OHLC + price) for ``symbol``."""

    @abstractmethod
    def get_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        outputsize: int = 500,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Candle]:
        """Fetch historical OHLC(V) candles ordered oldest-to-newest."""
