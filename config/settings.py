"""Environment-driven application settings for TradeSense AI.

Reads values from environment variables (and ``.env`` when ``python-dotenv`` is
installed). No secrets or API keys are hardcoded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # Allows Phase 1 setup checks before pip install
    load_dotenv = None


BASE_DIR: Path = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class Settings:
    """Centralized runtime configuration loaded from environment variables."""

    # Project metadata
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "TradeSense AI"))
    environment: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())

    # Directory paths
    base_dir: Path = BASE_DIR
    dataset_dir: Path = BASE_DIR / "dataset"
    raw_dataset_dir: Path = BASE_DIR / "dataset" / "raw"
    processed_dataset_dir: Path = BASE_DIR / "dataset" / "processed"
    models_dir: Path = BASE_DIR / "models"
    reports_dir: Path = BASE_DIR / "reports"

    # Market data provider (Twelve Data)
    market_data_provider: str = field(
        default_factory=lambda: os.getenv("MARKET_DATA_PROVIDER", "twelvedata").lower()
    )
    twelve_data_api_key: str = field(
        default_factory=lambda: os.getenv("TWELVE_DATA_API_KEY", "").strip()
    )
    twelve_data_base_url: str = field(
        default_factory=lambda: os.getenv(
            "TWELVE_DATA_BASE_URL", "https://api.twelvedata.com"
        ).rstrip("/")
    )
    twelve_data_rate_limit_per_min: int = field(
        default_factory=lambda: _get_int("TWELVE_DATA_RATE_LIMIT_PER_MIN", 8)
    )
    twelve_data_daily_limit: int = field(
        default_factory=lambda: _get_int("TWELVE_DATA_DAILY_LIMIT", 800)
    )
    market_data_cache_ttl_seconds: int = field(
        default_factory=lambda: _get_int("MARKET_DATA_CACHE_TTL_SECONDS", 300)
    )
    default_timeframe: str = field(
        default_factory=lambda: os.getenv("DEFAULT_TIMEFRAME", "1h")
    )
    historical_output_size: int = field(
        default_factory=lambda: _get_int("HISTORICAL_OUTPUT_SIZE", 5000)
    )

    # Optional MetaTrader 5 integration
    mt5_enabled: bool = field(default_factory=lambda: _get_bool("MT5_ENABLED", False))
    mt5_login: str = field(default_factory=lambda: os.getenv("MT5_LOGIN", ""))
    mt5_password: str = field(default_factory=lambda: os.getenv("MT5_PASSWORD", ""))
    mt5_server: str = field(default_factory=lambda: os.getenv("MT5_SERVER", ""))

    # Database (PostgreSQL)
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg2://postgres:postgres@localhost:5432/tradesense_ai",
        )
    )
    db_echo: bool = field(default_factory=lambda: _get_bool("DB_ECHO", False))

    # FastAPI & Streamlit
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _get_int("API_PORT", 8000))
    backend_url: str = field(
        default_factory=lambda: os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
    )
    dashboard_refresh_seconds: int = field(
        default_factory=lambda: _get_int("DASHBOARD_REFRESH_SECONDS", 300)
    )

    # ML / DL defaults
    prediction_horizon_candles: int = field(
        default_factory=lambda: _get_int("PREDICTION_HORIZON_CANDLES", 3)
    )
    cost_threshold_multiplier: float = field(
        default_factory=lambda: _get_float("COST_THRESHOLD_MULTIPLIER", 1.5)
    )
    lstm_sequence_length: int = field(
        default_factory=lambda: _get_int("LSTM_SEQUENCE_LENGTH", 50)
    )
    lstm_epochs: int = field(default_factory=lambda: _get_int("LSTM_EPOCHS", 40))
    lstm_batch_size: int = field(default_factory=lambda: _get_int("LSTM_BATCH_SIZE", 32))
    train_split_ratio: float = field(
        default_factory=lambda: _get_float("TRAIN_SPLIT_RATIO", 0.8)
    )
    random_seed: int = field(default_factory=lambda: _get_int("RANDOM_SEED", 42))

    # Backtesting defaults
    backtest_initial_balance: float = field(
        default_factory=lambda: _get_float("BACKTEST_INITIAL_BALANCE", 10000.0)
    )
    backtest_risk_per_trade_pct: float = field(
        default_factory=lambda: _get_float("BACKTEST_RISK_PER_TRADE_PCT", 1.0)
    )

    @property
    def has_twelve_data_key(self) -> bool:
        """True when a non-placeholder Twelve Data API key is configured."""
        return bool(self.twelve_data_api_key) and "your_" not in self.twelve_data_api_key.lower()

    def ensure_directories(self) -> None:
        """Ensure runtime storage directories exist."""
        for directory in (
            self.dataset_dir,
            self.raw_dataset_dir,
            self.processed_dataset_dir,
            self.models_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton ``Settings`` instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
