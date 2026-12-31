"""Optional MetaTrader 5 provider scaffold for future integration.

This keeps TradeSense AI decoupled from Twelve Data without fabricating prices.
"""

from __future__ import annotations

from typing import List, Optional

from services.market_data.base import Candle, MarketDataProvider, PriceQuote


class MetaTrader5Provider(MarketDataProvider):
    """Placeholder adapter for MetaTrader 5 terminal integration (Windows only)."""

    provider_name: str = "mt5"

    def __init__(self, enabled: bool = False) -> None:
        self._enabled = enabled

    def _raise_unavailable(self) -> None:
        if not self._enabled:
            raise NotImplementedError(
                "MetaTrader 5 provider is disabled. Set MT5_ENABLED=true and implement "
                "terminal bindings after installing the optional `MetaTrader5` package."
            )
        raise NotImplementedError(
            "MetaTrader 5 provider integration is scheduled as a future optional adapter. "
            "Use MARKET_DATA_PROVIDER=twelvedata for active data fetching."
        )

    def get_latest_price(self, symbol: str) -> PriceQuote:
        self._raise_unavailable()
        raise AssertionError("unreachable")

    def get_quote(self, symbol: str) -> PriceQuote:
        self._raise_unavailable()
        raise AssertionError("unreachable")

    def get_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        outputsize: int = 500,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Candle]:
        self._raise_unavailable()
        raise AssertionError("unreachable")
