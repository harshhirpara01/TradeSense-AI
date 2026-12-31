"""TradeSense AI - Application configuration and instrument registry."""

from config.instruments import (
    DEFAULT_TIMEFRAME,
    SUPPORTED_INSTRUMENTS,
    SUPPORTED_TIMEFRAMES,
    InstrumentConfig,
    get_instrument,
    list_instruments,
)
from config.settings import Settings, get_settings

__all__ = [
    "DEFAULT_TIMEFRAME",
    "SUPPORTED_INSTRUMENTS",
    "SUPPORTED_TIMEFRAMES",
    "InstrumentConfig",
    "Settings",
    "get_instrument",
    "get_settings",
    "list_instruments",
]
