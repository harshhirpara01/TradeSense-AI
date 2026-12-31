"""Factory for creating configured market data providers."""

from __future__ import annotations

from typing import Optional

from config.settings import Settings, get_settings
from services.market_data.base import MarketDataProvider
from services.market_data.mt5_provider import MetaTrader5Provider
from services.market_data.twelvedata_provider import TwelveDataProvider


def create_provider(
    provider_name: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> MarketDataProvider:
    """Instantiate the configured market data provider."""
    cfg = settings or get_settings()
    selected = (provider_name or cfg.market_data_provider).strip().lower()

    if selected == "twelvedata":
        return TwelveDataProvider(settings=cfg)
    if selected in {"mt5", "metatrader5"}:
        return MetaTrader5Provider(enabled=cfg.mt5_enabled)

    raise ValueError(
        f"Unknown market data provider '{selected}'. Supported: twelvedata, mt5."
    )
