"""Extensible registry of supported Forex and precious metal instruments.

To add a new currency pair in the future, append a new ``InstrumentConfig`` entry
to ``SUPPORTED_INSTRUMENTS``. All downstream services, training pipelines,
database queries, and UI selectors read from this registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class InstrumentConfig:
    """Static metadata for a tradable instrument."""

    symbol: str
    display_name: str
    twelve_data_symbol: str
    asset_class: str  # "forex" or "metal"
    base_currency: str
    quote_currency: str
    pip_size: float
    price_decimals: int
    default_spread_pips: float
    default_commission_per_lot: float = 0.0
    mt5_symbol: str = ""

    @property
    def slug(self) -> str:
        """Filesystem- and URL-safe identifier (e.g. 'xau_usd')."""
        return self.symbol.lower().replace("/", "_")

    @property
    def default_spread_price(self) -> float:
        """Approximate spread expressed in quote price units."""
        return round(self.default_spread_pips * self.pip_size, self.price_decimals + 2)


@dataclass(frozen=True)
class TimeframeConfig:
    """Metadata for a supported OHLC candle timeframe."""

    code: str  # Twelve Data interval code
    label: str
    minutes: int
    stale_after_minutes: int


SUPPORTED_INSTRUMENTS: Dict[str, InstrumentConfig] = {
    "XAU/USD": InstrumentConfig(
        symbol="XAU/USD",
        display_name="Gold",
        twelve_data_symbol="XAU/USD",
        asset_class="metal",
        base_currency="XAU",
        quote_currency="USD",
        pip_size=0.10,
        price_decimals=2,
        default_spread_pips=2.5,
        mt5_symbol="XAUUSD",
    ),
    "EUR/USD": InstrumentConfig(
        symbol="EUR/USD",
        display_name="Euro vs US Dollar",
        twelve_data_symbol="EUR/USD",
        asset_class="forex",
        base_currency="EUR",
        quote_currency="USD",
        pip_size=0.0001,
        price_decimals=5,
        default_spread_pips=1.2,
        mt5_symbol="EURUSD",
    ),
    "GBP/USD": InstrumentConfig(
        symbol="GBP/USD",
        display_name="British Pound vs US Dollar",
        twelve_data_symbol="GBP/USD",
        asset_class="forex",
        base_currency="GBP",
        quote_currency="USD",
        pip_size=0.0001,
        price_decimals=5,
        default_spread_pips=1.5,
        mt5_symbol="GBPUSD",
    ),
    "USD/JPY": InstrumentConfig(
        symbol="USD/JPY",
        display_name="US Dollar vs Japanese Yen",
        twelve_data_symbol="USD/JPY",
        asset_class="forex",
        base_currency="USD",
        quote_currency="JPY",
        pip_size=0.01,
        price_decimals=3,
        default_spread_pips=1.3,
        mt5_symbol="USDJPY",
    ),
    "AUD/USD": InstrumentConfig(
        symbol="AUD/USD",
        display_name="Australian Dollar vs US Dollar",
        twelve_data_symbol="AUD/USD",
        asset_class="forex",
        base_currency="AUD",
        quote_currency="USD",
        pip_size=0.0001,
        price_decimals=5,
        default_spread_pips=1.4,
        mt5_symbol="AUDUSD",
    ),
    "USD/CHF": InstrumentConfig(
        symbol="USD/CHF",
        display_name="US Dollar vs Swiss Franc",
        twelve_data_symbol="USD/CHF",
        asset_class="forex",
        base_currency="USD",
        quote_currency="CHF",
        pip_size=0.0001,
        price_decimals=5,
        default_spread_pips=1.6,
        mt5_symbol="USDCHF",
    ),
}

SUPPORTED_TIMEFRAMES: Dict[str, TimeframeConfig] = {
    "5min": TimeframeConfig(code="5min", label="5 Min", minutes=5, stale_after_minutes=15),
    "15min": TimeframeConfig(code="15min", label="15 Min", minutes=15, stale_after_minutes=30),
    "1h": TimeframeConfig(code="1h", label="1 Hour", minutes=60, stale_after_minutes=120),
    "4h": TimeframeConfig(code="4h", label="4 Hours", minutes=240, stale_after_minutes=480),
}

DEFAULT_TIMEFRAME: str = "1h"


def normalize_symbol(symbol: str) -> str:
    """Normalize symbol inputs such as 'eurusd', 'eur_usd', or 'EUR/USD'."""
    cleaned = symbol.strip().upper().replace("_", "/").replace("-", "/")
    if "/" not in cleaned and len(cleaned) == 6:
        cleaned = f"{cleaned[:3]}/{cleaned[3:]}"
    return cleaned


def get_instrument(symbol: str) -> InstrumentConfig:
    """Return configuration for a supported instrument or raise ``KeyError``."""
    normalized = normalize_symbol(symbol)
    if normalized not in SUPPORTED_INSTRUMENTS:
        supported = ", ".join(SUPPORTED_INSTRUMENTS.keys())
        raise KeyError(f"Unsupported instrument '{symbol}'. Supported: {supported}")
    return SUPPORTED_INSTRUMENTS[normalized]


def get_timeframe(timeframe: str) -> TimeframeConfig:
    """Return configuration for a supported timeframe or raise ``KeyError``."""
    code = timeframe.strip().lower()
    if code not in SUPPORTED_TIMEFRAMES:
        supported = ", ".join(SUPPORTED_TIMEFRAMES.keys())
        raise KeyError(f"Unsupported timeframe '{timeframe}'. Supported: {supported}")
    return SUPPORTED_TIMEFRAMES[code]


def list_instruments() -> List[InstrumentConfig]:
    """Return all configured instruments in display order."""
    return list(SUPPORTED_INSTRUMENTS.values())
