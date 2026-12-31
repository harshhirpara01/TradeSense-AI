"""Phase 2 verification tests for Twelve Data provider, rate limiter, cache, and service."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

from config.settings import Settings
from services.market_data import (
    Candle,
    DataStatus,
    MarketDataCache,
    MarketDataProvider,
    MarketDataService,
    MetaTrader5Provider,
    MissingApiKeyError,
    PersistentRateLimiter,
    PriceQuote,
    QuotaExceededError,
    RateLimitError,
    TwelveDataProvider,
    create_provider,
    merge_candles,
)


def _make_settings(tmp_dir: Path, api_key: str = "test_secret_key_123") -> Settings:
    return Settings(
        dataset_dir=tmp_dir / "dataset",
        raw_dataset_dir=tmp_dir / "dataset" / "raw",
        processed_dataset_dir=tmp_dir / "dataset" / "processed",
        models_dir=tmp_dir / "models",
        reports_dir=tmp_dir / "reports",
        twelve_data_api_key=api_key,
        twelve_data_rate_limit_per_min=8,
        twelve_data_daily_limit=800,
        market_data_cache_ttl_seconds=300,
    )


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)


class StubProvider(MarketDataProvider):
    provider_name = "stub"

    def __init__(self) -> None:
        self.candle_calls: List[Tuple[str, str, int, Optional[str]]] = []
        self.quote_calls: List[str] = []
        self.candles_to_return: List[Candle] = []
        self.quote_to_return: Optional[PriceQuote] = None
        self.error_to_raise: Optional[Exception] = None

    def get_latest_price(self, symbol: str) -> PriceQuote:
        return self.get_quote(symbol)

    def get_quote(self, symbol: str) -> PriceQuote:
        self.quote_calls.append(symbol)
        if self.error_to_raise is not None:
            raise self.error_to_raise
        assert self.quote_to_return is not None
        return self.quote_to_return

    def get_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        outputsize: int = 500,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Candle]:
        self.candle_calls.append((symbol, timeframe, outputsize, start_date))
        if self.error_to_raise is not None:
            raise self.error_to_raise
        return list(self.candles_to_return)


class TestTwelveDataProvider(unittest.TestCase):
    def test_missing_api_key_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            settings = _make_settings(Path(td), api_key="your_twelve_data_api_key_here")
            provider = TwelveDataProvider(settings=settings)
            with self.assertRaises(MissingApiKeyError):
                provider.get_latest_price("EUR/USD")

    def test_parse_time_series_handles_missing_volume_and_sorts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            settings = _make_settings(Path(td))
            captured_urls: List[str] = []

            def fake_get(url: str, timeout: float) -> Tuple[int, str]:
                captured_urls.append(url)
                payload = {
                    "meta": {"symbol": "XAU/USD", "interval": "1h"},
                    "values": [
                        {
                            "datetime": "2026-12-30 07:00:00",
                            "open": "2651.20",
                            "high": "2655.40",
                            "low": "2649.80",
                            "close": "2654.10",
                        },
                        {
                            "datetime": "2026-12-30 06:00:00",
                            "open": "2648.00",
                            "high": "2652.00",
                            "low": "2647.50",
                            "close": "2651.20",
                        },
                    ],
                    "status": "ok",
                }
                return 200, json.dumps(payload)

            provider = TwelveDataProvider(settings=settings, http_get=fake_get)
            candles = provider.get_historical_candles("XAU/USD", "1h", outputsize=2)
            self.assertEqual(len(candles), 2)
            self.assertEqual(candles[0].timestamp, "2026-12-30T06:00:00+00:00")
            self.assertEqual(candles[1].timestamp, "2026-12-30T07:00:00+00:00")
            self.assertIsNone(candles[0].volume)
            self.assertIn("symbol=XAU%2FUSD", captured_urls[0])
            self.assertIn("interval=1h", captured_urls[0])

    def test_parse_quote_and_price(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            settings = _make_settings(Path(td))

            def fake_get(url: str, timeout: float) -> Tuple[int, str]:
                if "/price" in url:
                    return 200, json.dumps({"price": "1.08495"})
                return 200, json.dumps(
                    {
                        "symbol": "EUR/USD",
                        "datetime": "2026-12-30 07:30:00",
                        "open": "1.08300",
                        "high": "1.08550",
                        "low": "1.08250",
                        "close": "1.08495",
                        "previous_close": "1.08310",
                        "change": "0.00185",
                        "percent_change": "0.17080",
                    }
                )

            provider = TwelveDataProvider(settings=settings, http_get=fake_get)
            price = provider.get_latest_price("EUR/USD")
            self.assertAlmostEqual(price.price, 1.08495)
            quote = provider.get_quote("EUR/USD")
            self.assertEqual(quote.symbol, "EUR/USD")
            self.assertEqual(quote.timestamp, "2026-12-30T07:30:00+00:00")
            self.assertAlmostEqual(quote.high or 0.0, 1.08550)

    def test_429_rate_limit_and_daily_quota_and_key_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            secret = "super_secret_token_xyz"
            settings = _make_settings(Path(td), api_key=secret)

            def minute_limit_get(url: str, timeout: float) -> Tuple[int, str]:
                return 200, json.dumps(
                    {
                        "code": 429,
                        "status": "error",
                        "message": f"You have run out of API credits for the current minute ({secret}).",
                    }
                )

            provider = TwelveDataProvider(settings=settings, http_get=minute_limit_get)
            with self.assertRaises(RateLimitError) as ctx:
                provider.get_quote("EUR/USD")
            self.assertNotIn(secret, str(ctx.exception))

            def daily_limit_get(url: str, timeout: float) -> Tuple[int, str]:
                return 429, json.dumps(
                    {
                        "code": 429,
                        "status": "error",
                        "message": "Daily API credit limit reached for your plan.",
                    }
                )

            provider_daily = TwelveDataProvider(settings=settings, http_get=daily_limit_get)
            with self.assertRaises(QuotaExceededError):
                provider_daily.get_quote("EUR/USD")


class TestRateLimiterAndCache(unittest.TestCase):
    def test_rate_limiter_persists_and_enforces_minute_and_day_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock(datetime(2026, 12, 30, 8, 0, 0, tzinfo=timezone.utc))
            state_path = Path(td) / ".api_rate_state.json"

            limiter = PersistentRateLimiter(
                state_path=state_path,
                per_minute_limit=2,
                daily_limit=3,
                clock=lambda: clock.now().timestamp(),
            )
            limiter.check_and_reserve(1)
            limiter.check_and_reserve(1)
            with self.assertRaises(RateLimitError):
                limiter.check_and_reserve(1)

            # Reload from disk to verify persistence across restarts
            reloaded = PersistentRateLimiter(
                state_path=state_path,
                per_minute_limit=2,
                daily_limit=3,
                clock=lambda: clock.now().timestamp(),
            )
            clock.advance(61)
            snap = reloaded.check_and_reserve(1)
            self.assertEqual(snap.daily_used, 3)
            with self.assertRaises(QuotaExceededError):
                reloaded.check_and_reserve(1)

            # Advances to next UTC day -> resets daily counter
            clock.advance(24 * 3600)
            self.assertEqual(reloaded.get_snapshot().daily_used, 0)

    def test_cache_merges_and_deduplicates_candles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = MarketDataCache(Path(td))
            c1 = Candle("2026-12-30T06:00:00+00:00", 1.10, 1.11, 1.09, 1.105, None)
            c2 = Candle("2026-12-30T07:00:00+00:00", 1.105, 1.12, 1.10, 1.11, 100.0)
            c2_updated = Candle("2026-12-30T07:00:00+00:00", 1.105, 1.125, 1.10, 1.118, 120.0)
            c3 = Candle("2026-12-30T08:00:00+00:00", 1.118, 1.13, 1.115, 1.122, None)

            cache.save_candles("EUR/USD", "1h", [c1, c2], provider="stub")
            cache.save_candles("EUR/USD", "1h", [c2_updated, c3], provider="stub")
            loaded = cache.load_candles("EUR/USD", "1h")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(len(loaded.candles), 3)
            self.assertAlmostEqual(loaded.candles[1].close, 1.118)
            self.assertIsNone(loaded.candles[0].volume)
            self.assertAlmostEqual(loaded.candles[1].volume or 0.0, 120.0)

            merged = merge_candles([c2, c1], [c2_updated])
            self.assertEqual([c.timestamp for c in merged], [c1.timestamp, c2.timestamp])


class TestMarketDataService(unittest.TestCase):
    def test_live_fetch_then_cache_hit_then_incremental_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_time = datetime(2026, 12, 30, 8, 30, 0, tzinfo=timezone.utc)
            clock = FakeClock(base_time)
            settings = _make_settings(Path(td))
            stub = StubProvider()
            stub.candles_to_return = [
                Candle("2026-12-30T07:00:00+00:00", 1.08, 1.09, 1.07, 1.085),
                Candle("2026-12-30T08:00:00+00:00", 1.085, 1.095, 1.082, 1.090),
            ]
            service = MarketDataService(settings=settings, provider=stub, now_fn=clock.now)

            first = service.get_historical_candles("EUR/USD", "1h", outputsize=2)
            self.assertEqual(first.data_status, DataStatus.LIVE)
            self.assertTrue(first.is_live)
            self.assertFalse(first.is_stale)
            self.assertEqual(first.source, "api")
            self.assertEqual(len(stub.candle_calls), 1)
            self.assertIsNone(stub.candle_calls[0][3])  # initial full fetch

            # Within TTL -> served from cache with 0 extra API calls
            clock.advance(60)
            second = service.get_historical_candles("EUR/USD", "1h", outputsize=2)
            self.assertEqual(second.data_status, DataStatus.CACHED_FRESH)
            self.assertFalse(second.is_live)
            self.assertFalse(second.is_stale)
            self.assertEqual(second.source, "cache")
            self.assertEqual(len(stub.candle_calls), 1)

            # Past TTL -> incremental fetch using start_date from cached overlap
            clock.advance(301)
            stub.candles_to_return = [
                Candle("2026-12-30T08:00:00+00:00", 1.085, 1.096, 1.082, 1.092),
            ]
            third = service.get_historical_candles("EUR/USD", "1h", outputsize=2)
            self.assertEqual(len(stub.candle_calls), 2)
            self.assertIsNotNone(stub.candle_calls[1][3])  # start_date provided
            self.assertEqual(third.data_status, DataStatus.LIVE)
            self.assertAlmostEqual(third.candles[-1].close, 1.092)

    def test_quota_exhausted_never_marks_stale_cache_as_live(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_time = datetime(2026, 12, 30, 8, 30, 0, tzinfo=timezone.utc)
            clock = FakeClock(base_time)
            settings = _make_settings(Path(td))
            stub = StubProvider()
            stub.candles_to_return = [
                Candle("2026-12-30T08:00:00+00:00", 2650.0, 2655.0, 2648.0, 2652.0),
            ]
            service = MarketDataService(settings=settings, provider=stub, now_fn=clock.now)
            service.get_historical_candles("XAU/USD", "1h", outputsize=1)

            clock.advance(400)
            stub.error_to_raise = QuotaExceededError("Daily limit exceeded.")
            res = service.get_historical_candles("XAU/USD", "1h", outputsize=1)
            self.assertEqual(res.data_status, DataStatus.QUOTA_EXHAUSTED)
            self.assertFalse(res.is_live)
            self.assertTrue(res.is_stale)
            self.assertEqual(res.source, "cache")
            self.assertEqual(res.last_candle_timestamp, "2026-12-30T08:00:00+00:00")
            self.assertIn("2026-12-30T08:00:00+00:00", res.warning or "")
            self.assertIn("NOT live", res.warning or "")

    def test_old_candle_timestamp_is_flagged_stale_even_from_api(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock(datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc))
            settings = _make_settings(Path(td))
            stub = StubProvider()
            # 10 hours old for a 1h timeframe (stale_after_minutes=120)
            stub.candles_to_return = [
                Candle("2026-12-30T02:00:00+00:00", 1.25, 1.26, 1.24, 1.255),
            ]
            service = MarketDataService(settings=settings, provider=stub, now_fn=clock.now)
            res = service.get_historical_candles("GBP/USD", "1h", outputsize=1)
            self.assertEqual(res.data_status, DataStatus.STALE)
            self.assertFalse(res.is_live)
            self.assertTrue(res.is_stale)
            self.assertIsNotNone(res.warning)

    def test_no_cache_and_quota_exhausted_returns_empty_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock(datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc))
            settings = _make_settings(Path(td))
            stub = StubProvider()
            stub.error_to_raise = QuotaExceededError("Quota exceeded.")
            service = MarketDataService(settings=settings, provider=stub, now_fn=clock.now)
            res = service.get_historical_candles("USD/JPY", "1h", outputsize=10)
            self.assertEqual(res.data_status, DataStatus.QUOTA_EXHAUSTED)
            self.assertEqual(res.row_count, 0)
            self.assertFalse(res.is_live)
            self.assertTrue(res.is_stale)

    def test_quote_live_cached_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock(datetime(2026, 12, 30, 8, 10, 0, tzinfo=timezone.utc))
            settings = _make_settings(Path(td))
            stub = StubProvider()
            stub.quote_to_return = PriceQuote(
                symbol="AUD/USD",
                price=0.65432,
                timestamp="2026-12-30T08:09:00+00:00",
                open=0.65200,
                high=0.65500,
                low=0.65150,
                close=0.65432,
                provider="stub",
            )
            service = MarketDataService(settings=settings, provider=stub, now_fn=clock.now)
            q1 = service.get_latest_quote("AUD/USD")
            self.assertEqual(q1.data_status, DataStatus.LIVE)
            self.assertTrue(q1.is_live)

            clock.advance(60)
            q2 = service.get_latest_quote("AUD/USD")
            self.assertEqual(q2.data_status, DataStatus.CACHED_FRESH)
            self.assertEqual(len(stub.quote_calls), 1)

            clock.advance(400)
            stub.error_to_raise = QuotaExceededError("Daily quota reached")
            q3 = service.get_latest_quote("AUD/USD")
            self.assertEqual(q3.data_status, DataStatus.QUOTA_EXHAUSTED)
            self.assertFalse(q3.is_live)
            self.assertTrue(q3.is_stale)
            self.assertIsNotNone(q3.quote)

    def test_factory_and_mt5_scaffold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            settings = _make_settings(Path(td))
            self.assertIsInstance(create_provider("twelvedata", settings), TwelveDataProvider)
            mt5 = create_provider("mt5", settings)
            self.assertIsInstance(mt5, MetaTrader5Provider)
            with self.assertRaises(NotImplementedError):
                mt5.get_latest_price("EUR/USD")
            with self.assertRaises(ValueError):
                create_provider("invalid_provider", settings)


if __name__ == "__main__":
    unittest.main()
