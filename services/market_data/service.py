"""High-level market data service combining provider, rate limiting, and caching."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Optional

from config.instruments import DEFAULT_TIMEFRAME, get_instrument, get_timeframe
from config.settings import Settings, get_settings
from services.market_data.base import (
    DataStatus,
    MarketDataProvider,
    MarketDataResult,
    MissingApiKeyError,
    ProviderRequestError,
    QuotaExceededError,
    QuoteResult,
    RateLimitError,
    parse_utc_timestamp,
)
from services.market_data.cache import MarketDataCache
from services.market_data.factory import create_provider
from services.market_data.rate_limiter import PersistentRateLimiter, RateLimitSnapshot
from utils.logger import get_logger

logger = get_logger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_start_date(iso_ts: str) -> str:
    dt = parse_utc_timestamp(iso_ts)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


class MarketDataService:
    """Orchestrates live and cached market data fetches without hiding stale feeds."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        provider: Optional[MarketDataProvider] = None,
        cache: Optional[MarketDataCache] = None,
        rate_limiter: Optional[PersistentRateLimiter] = None,
        now_fn: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._settings = settings or get_settings()
        self._provider = provider or create_provider(settings=self._settings)
        self._cache = cache or MarketDataCache(self._settings.raw_dataset_dir)
        self._rate_limiter = rate_limiter or PersistentRateLimiter(
            state_path=self._settings.dataset_dir / ".api_rate_state.json",
            per_minute_limit=self._settings.twelve_data_rate_limit_per_min,
            daily_limit=self._settings.twelve_data_daily_limit,
            clock=lambda: now_fn().timestamp(),
        )
        self._now_fn = now_fn

    @property
    def provider_name(self) -> str:
        return self._provider.provider_name

    def get_rate_limit_status(self) -> RateLimitSnapshot:
        return self._rate_limiter.get_snapshot()

    def _age_seconds(self, iso_ts: Optional[str]) -> Optional[float]:
        if not iso_ts:
            return None
        try:
            dt = parse_utc_timestamp(iso_ts)
            return max(0.0, (self._now_fn() - dt).total_seconds())
        except ValueError:
            return None

    def _is_candle_stale(self, last_candle_ts: Optional[str], stale_after_minutes: int) -> bool:
        age = self._age_seconds(last_candle_ts)
        if age is None:
            return True
        return age > (stale_after_minutes * 60)

    def get_historical_candles(
        self,
        symbol: str,
        timeframe: str = DEFAULT_TIMEFRAME,
        outputsize: int = 500,
        force_refresh: bool = False,
    ) -> MarketDataResult:
        """Return historical OHLCV candles with explicit live/cached/stale status."""
        inst = get_instrument(symbol)
        tf = get_timeframe(timeframe)
        cached = self._cache.load_candles(inst.symbol, tf.code)
        snapshot = self._rate_limiter.get_snapshot()

        if cached is not None and not force_refresh:
            fetched_at = str(cached.metadata.get("fetched_at") or "")
            cache_age = self._age_seconds(fetched_at)
            has_enough = len(cached.candles) >= outputsize
            if (
                has_enough
                and cache_age is not None
                and cache_age < self._settings.market_data_cache_ttl_seconds
            ):
                last_ts = cached.candles[-1].timestamp
                candle_stale = self._is_candle_stale(last_ts, tf.stale_after_minutes)
                status = DataStatus.STALE if candle_stale else DataStatus.CACHED_FRESH
                warning = (
                    f"Feed is not live. Latest candle ({last_ts}) is older than "
                    f"{tf.stale_after_minutes}m (market may be closed or delayed)."
                    if candle_stale
                    else None
                )
                return MarketDataResult(
                    symbol=inst.symbol,
                    timeframe=tf.code,
                    candles=cached.candles[-outputsize:],
                    provider=str(cached.metadata.get("provider") or self.provider_name),
                    source="cache",
                    data_status=status,
                    is_live=False,
                    is_stale=candle_stale,
                    fetched_at=fetched_at,
                    last_candle_timestamp=last_ts,
                    warning=warning,
                    rate_limit_remaining_minute=snapshot.remaining_minute,
                    rate_limit_remaining_day=snapshot.remaining_day,
                )

        # Fetch from provider (incremental sync when cache already holds full history)
        start_date: Optional[str] = None
        fetch_size = outputsize
        if cached is not None and len(cached.candles) >= outputsize:
            overlap_idx = max(0, len(cached.candles) - 2)
            start_date = _format_start_date(cached.candles[overlap_idx].timestamp)
            fetch_size = min(outputsize, 500)

        try:
            snapshot = self._rate_limiter.check_and_reserve(1)
            incoming = self._provider.get_historical_candles(
                symbol=inst.symbol,
                timeframe=tf.code,
                outputsize=fetch_size,
                start_date=start_date,
            )
            now_iso = self._now_fn().replace(microsecond=0).isoformat()
            if not incoming and cached is None:
                return MarketDataResult(
                    symbol=inst.symbol,
                    timeframe=tf.code,
                    candles=[],
                    provider=self.provider_name,
                    source="api",
                    data_status=DataStatus.NO_DATA,
                    is_live=False,
                    is_stale=True,
                    fetched_at=now_iso,
                    warning=f"No historical candles returned by {self.provider_name} for {inst.symbol} ({tf.code}).",
                    rate_limit_remaining_minute=snapshot.remaining_minute,
                    rate_limit_remaining_day=snapshot.remaining_day,
                )

            saved = self._cache.save_candles(
                symbol=inst.symbol,
                timeframe=tf.code,
                candles=incoming,
                provider=self.provider_name,
                fetched_at=now_iso,
                merge_with_existing=True,
            )
            last_ts = saved.candles[-1].timestamp
            candle_stale = self._is_candle_stale(last_ts, tf.stale_after_minutes)
            status = DataStatus.STALE if candle_stale else DataStatus.LIVE
            warning = (
                f"Latest candle ({last_ts}) is older than {tf.stale_after_minutes}m. "
                "Data is not currently live (market may be closed or delayed)."
                if candle_stale
                else None
            )
            return MarketDataResult(
                symbol=inst.symbol,
                timeframe=tf.code,
                candles=saved.candles[-outputsize:],
                provider=self.provider_name,
                source="api",
                data_status=status,
                is_live=not candle_stale,
                is_stale=candle_stale,
                fetched_at=now_iso,
                last_candle_timestamp=last_ts,
                warning=warning,
                rate_limit_remaining_minute=snapshot.remaining_minute,
                rate_limit_remaining_day=snapshot.remaining_day,
            )

        except QuotaExceededError as exc:
            self._rate_limiter.mark_daily_exhausted()
            logger.warning("Quota exhausted for %s (%s): %s", inst.symbol, tf.code, exc)
            return self._fallback_candle_result(
                inst.symbol,
                tf.code,
                outputsize,
                cached,
                DataStatus.QUOTA_EXHAUSTED,
                f"API quota exhausted — feed is NOT live. {exc}",
            )
        except RateLimitError as exc:
            if exc.retry_after_seconds and "Per-minute" not in str(exc):
                self._rate_limiter.mark_minute_limited(exc.retry_after_seconds)
            logger.warning("Rate limit reached for %s (%s): %s", inst.symbol, tf.code, exc)
            return self._fallback_candle_result(
                inst.symbol,
                tf.code,
                outputsize,
                cached,
                DataStatus.STALE,
                f"API rate limit reached — showing last cached data (NOT live). {exc}",
            )
        except MissingApiKeyError as exc:
            self._rate_limiter.refund(1)
            logger.warning("Provider error for %s (%s): %s", inst.symbol, tf.code, exc)
            return self._fallback_candle_result(
                inst.symbol,
                tf.code,
                outputsize,
                cached,
                DataStatus.PROVIDER_ERROR,
                f"Market data provider unavailable — feed is NOT live. {exc}",
            )
        except (ProviderRequestError, NotImplementedError) as exc:
            logger.warning("Provider error for %s (%s): %s", inst.symbol, tf.code, exc)
            return self._fallback_candle_result(
                inst.symbol,
                tf.code,
                outputsize,
                cached,
                DataStatus.PROVIDER_ERROR,
                f"Market data provider unavailable — feed is NOT live. {exc}",
            )

    def _fallback_candle_result(
        self,
        symbol: str,
        timeframe: str,
        outputsize: int,
        cached,
        status: DataStatus,
        reason: str,
    ) -> MarketDataResult:
        snapshot = self._rate_limiter.get_snapshot()
        if cached is not None and cached.candles:
            last_ts = cached.candles[-1].timestamp
            return MarketDataResult(
                symbol=symbol,
                timeframe=timeframe,
                candles=cached.candles[-outputsize:],
                provider=str(cached.metadata.get("provider") or self.provider_name),
                source="cache",
                data_status=status,
                is_live=False,
                is_stale=True,
                fetched_at=str(cached.metadata.get("fetched_at") or ""),
                last_candle_timestamp=last_ts,
                warning=f"{reason} Last available candle timestamp: {last_ts}.",
                rate_limit_remaining_minute=snapshot.remaining_minute,
                rate_limit_remaining_day=snapshot.remaining_day,
            )
        return MarketDataResult(
            symbol=symbol,
            timeframe=timeframe,
            candles=[],
            provider=self.provider_name,
            source="none",
            data_status=status if status == DataStatus.QUOTA_EXHAUSTED else DataStatus.NO_DATA,
            is_live=False,
            is_stale=True,
            warning=f"{reason} No local cached data is available for {symbol} ({timeframe}).",
            rate_limit_remaining_minute=snapshot.remaining_minute,
            rate_limit_remaining_day=snapshot.remaining_day,
        )

    def get_latest_quote(
        self,
        symbol: str,
        force_refresh: bool = False,
        stale_after_seconds: int = 900,
    ) -> QuoteResult:
        """Return latest spot quote with explicit live/cached/stale status."""
        inst = get_instrument(symbol)
        cached = self._cache.load_quote(inst.symbol)
        snapshot = self._rate_limiter.get_snapshot()

        if cached is not None and not force_refresh:
            cache_age = self._age_seconds(cached.fetched_at)
            if cache_age is not None and cache_age < self._settings.market_data_cache_ttl_seconds:
                quote_age = self._age_seconds(cached.quote.timestamp)
                is_stale = quote_age is None or quote_age > stale_after_seconds
                return QuoteResult(
                    symbol=inst.symbol,
                    quote=cached.quote,
                    provider=cached.quote.provider or self.provider_name,
                    source="cache",
                    data_status=DataStatus.STALE if is_stale else DataStatus.CACHED_FRESH,
                    is_live=False,
                    is_stale=is_stale,
                    fetched_at=cached.fetched_at,
                    warning=(
                        f"Cached quote ({cached.quote.timestamp}) is stale — feed is not live."
                        if is_stale
                        else None
                    ),
                    rate_limit_remaining_minute=snapshot.remaining_minute,
                    rate_limit_remaining_day=snapshot.remaining_day,
                )

        try:
            snapshot = self._rate_limiter.check_and_reserve(1)
            quote = self._provider.get_quote(inst.symbol)
            now_iso = self._now_fn().replace(microsecond=0).isoformat()
            self._cache.save_quote(quote, fetched_at=now_iso)
            quote_age = self._age_seconds(quote.timestamp)
            is_stale = quote_age is None or quote_age > stale_after_seconds
            return QuoteResult(
                symbol=inst.symbol,
                quote=quote,
                provider=quote.provider or self.provider_name,
                source="api",
                data_status=DataStatus.STALE if is_stale else DataStatus.LIVE,
                is_live=not is_stale,
                is_stale=is_stale,
                fetched_at=now_iso,
                warning=(
                    f"Latest quote ({quote.timestamp}) is older than {stale_after_seconds}s "
                    "(market may be closed or delayed)."
                    if is_stale
                    else None
                ),
                rate_limit_remaining_minute=snapshot.remaining_minute,
                rate_limit_remaining_day=snapshot.remaining_day,
            )

        except QuotaExceededError as exc:
            self._rate_limiter.mark_daily_exhausted()
            return self._fallback_quote_result(
                inst.symbol,
                cached,
                DataStatus.QUOTA_EXHAUSTED,
                f"API quota exhausted — feed is NOT live. {exc}",
            )
        except RateLimitError as exc:
            if exc.retry_after_seconds and "Per-minute" not in str(exc):
                self._rate_limiter.mark_minute_limited(exc.retry_after_seconds)
            return self._fallback_quote_result(
                inst.symbol,
                cached,
                DataStatus.STALE,
                f"API rate limit reached — showing last cached quote (NOT live). {exc}",
            )
        except MissingApiKeyError as exc:
            self._rate_limiter.refund(1)
            return self._fallback_quote_result(
                inst.symbol,
                cached,
                DataStatus.PROVIDER_ERROR,
                f"Market data provider unavailable — feed is NOT live. {exc}",
            )
        except (ProviderRequestError, NotImplementedError) as exc:
            return self._fallback_quote_result(
                inst.symbol,
                cached,
                DataStatus.PROVIDER_ERROR,
                f"Market data provider unavailable — feed is NOT live. {exc}",
            )

    def _fallback_quote_result(
        self,
        symbol: str,
        cached,
        status: DataStatus,
        reason: str,
    ) -> QuoteResult:
        snapshot = self._rate_limiter.get_snapshot()
        if cached is not None:
            return QuoteResult(
                symbol=symbol,
                quote=cached.quote,
                provider=cached.quote.provider or self.provider_name,
                source="cache",
                data_status=status,
                is_live=False,
                is_stale=True,
                fetched_at=cached.fetched_at,
                warning=f"{reason} Last available quote timestamp: {cached.quote.timestamp}.",
                rate_limit_remaining_minute=snapshot.remaining_minute,
                rate_limit_remaining_day=snapshot.remaining_day,
            )
        return QuoteResult(
            symbol=symbol,
            quote=None,
            provider=self.provider_name,
            source="none",
            data_status=status if status == DataStatus.QUOTA_EXHAUSTED else DataStatus.NO_DATA,
            is_live=False,
            is_stale=True,
            warning=f"{reason} No local cached quote is available for {symbol}.",
            rate_limit_remaining_minute=snapshot.remaining_minute,
            rate_limit_remaining_day=snapshot.remaining_day,
        )
