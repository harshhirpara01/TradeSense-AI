"""Twelve Data REST API market data provider implementation."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.instruments import get_instrument, get_timeframe
from config.settings import Settings, get_settings
from services.market_data.base import (
    Candle,
    MarketDataProvider,
    MissingApiKeyError,
    PriceQuote,
    ProviderRequestError,
    QuotaExceededError,
    RateLimitError,
    format_utc_timestamp,
    utc_now_iso,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Transport callable signature: (url, timeout_seconds) -> (http_status, body_text)
HttpGetFn = Callable[[str, float], Tuple[int, str]]


def _default_http_get(url: str, timeout: float) -> Tuple[int, str]:
    """Perform a GET request using Python stdlib urllib without external dependencies."""
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "TradeSense-AI/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), body
    except urllib.error.URLError as exc:
        raise ProviderRequestError(f"Network error contacting Twelve Data: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ProviderRequestError("Request to Twelve Data timed out.") from exc


def _to_optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class TwelveDataProvider(MarketDataProvider):
    """Market data provider backed by the official Twelve Data REST API."""

    provider_name: str = "twelvedata"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        timeout_seconds: float = 15.0,
        http_get: Optional[HttpGetFn] = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._api_key = self._settings.twelve_data_api_key
        self._base_url = self._settings.twelve_data_base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._http_get = http_get or _default_http_get

    def _redact(self, text: str) -> str:
        """Ensure API key never leaks into logs or exception messages."""
        if self._api_key:
            return text.replace(self._api_key, "***REDACTED***")
        return text

    def _ensure_api_key(self) -> None:
        if not self._api_key or "your_" in self._api_key.lower():
            raise MissingApiKeyError(
                "TWELVE_DATA_API_KEY is not configured. Add your API key to `.env`."
            )

    def _request_json(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_api_key()
        query_params = {k: v for k, v in params.items() if v is not None and v != ""}
        query_params["apikey"] = self._api_key
        query_string = urllib.parse.urlencode(query_params)
        url = f"{self._base_url}/{endpoint.lstrip('/')}?{query_string}"

        logger.debug("Requesting Twelve Data endpoint=%s symbol=%s", endpoint, params.get("symbol"))
        status_code, body = self._http_get(url, self._timeout)

        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError as exc:
            raise ProviderRequestError(
                f"Invalid JSON response from Twelve Data (HTTP {status_code}).",
                status_code=status_code,
            ) from exc

        if not isinstance(payload, dict):
            raise ProviderRequestError(
                f"Unexpected response format from Twelve Data (HTTP {status_code}).",
                status_code=status_code,
            )

        self._raise_for_api_error(status_code, payload)
        return payload

    def _raise_for_api_error(self, status_code: int, payload: Dict[str, Any]) -> None:
        api_status = str(payload.get("status", "")).lower()
        api_code = payload.get("code")
        effective_code = int(api_code) if str(api_code).isdigit() else status_code
        message = self._redact(str(payload.get("message") or f"HTTP {status_code} error"))

        if status_code == 429 or effective_code == 429:
            lower_msg = message.lower()
            if "day" in lower_msg or "daily" in lower_msg or "plan" in lower_msg:
                raise QuotaExceededError(f"Twelve Data daily quota exhausted: {message}")
            raise RateLimitError(
                f"Twelve Data rate limit reached: {message}",
                retry_after_seconds=60,
            )

        if status_code == 401 or effective_code == 401:
            raise MissingApiKeyError(f"Twelve Data authentication failed: {message}")

        if status_code >= 400 or api_status == "error":
            raise ProviderRequestError(
                f"Twelve Data API error ({effective_code}): {message}",
                status_code=effective_code,
            )

    def get_latest_price(self, symbol: str) -> PriceQuote:
        instrument = get_instrument(symbol)
        payload = self._request_json(
            "/price",
            {"symbol": instrument.twelve_data_symbol},
        )
        price = _to_optional_float(payload.get("price"))
        if price is None:
            raise ProviderRequestError(
                f"Twelve Data /price response missing 'price' for {instrument.symbol}."
            )
        return PriceQuote(
            symbol=instrument.symbol,
            price=price,
            timestamp=utc_now_iso(),
            provider=self.provider_name,
        )

    def get_quote(self, symbol: str) -> PriceQuote:
        instrument = get_instrument(symbol)
        payload = self._request_json(
            "/quote",
            {"symbol": instrument.twelve_data_symbol, "timezone": "UTC"},
        )
        close_val = _to_optional_float(payload.get("close"))
        if close_val is None:
            raise ProviderRequestError(
                f"Twelve Data /quote response missing 'close' for {instrument.symbol}."
            )

        raw_ts = payload.get("timestamp")
        raw_dt = payload.get("datetime")
        if raw_ts is not None and str(raw_ts).isdigit():
            quote_ts = (
                datetime.fromtimestamp(int(raw_ts), tz=timezone.utc)
                .replace(microsecond=0)
                .isoformat()
            )
        elif raw_dt:
            quote_ts = format_utc_timestamp(str(raw_dt))
        else:
            quote_ts = utc_now_iso()

        return PriceQuote(
            symbol=instrument.symbol,
            price=close_val,
            timestamp=quote_ts,
            open=_to_optional_float(payload.get("open")),
            high=_to_optional_float(payload.get("high")),
            low=_to_optional_float(payload.get("low")),
            close=close_val,
            previous_close=_to_optional_float(payload.get("previous_close")),
            change=_to_optional_float(payload.get("change")),
            percent_change=_to_optional_float(payload.get("percent_change")),
            provider=self.provider_name,
        )

    def get_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        outputsize: int = 500,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Candle]:
        instrument = get_instrument(symbol)
        tf = get_timeframe(timeframe)
        clamped_size = max(1, min(int(outputsize), 5000))

        params: Dict[str, Any] = {
            "symbol": instrument.twelve_data_symbol,
            "interval": tf.code,
            "outputsize": clamped_size,
            "timezone": "UTC",
            "order": "ASC",
        }
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date

        payload = self._request_json("/time_series", params)
        raw_values = payload.get("values")
        if not isinstance(raw_values, list):
            raise ProviderRequestError(
                f"Twelve Data /time_series missing 'values' list for {instrument.symbol} ({tf.code})."
            )

        candles: List[Candle] = []
        for row in raw_values:
            if not isinstance(row, dict):
                continue
            raw_dt = row.get("datetime")
            open_p = _to_optional_float(row.get("open"))
            high_p = _to_optional_float(row.get("high"))
            low_p = _to_optional_float(row.get("low"))
            close_p = _to_optional_float(row.get("close"))
            if not raw_dt or None in (open_p, high_p, low_p, close_p):
                continue
            candles.append(
                Candle(
                    timestamp=format_utc_timestamp(str(raw_dt)),
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    close=close_p,
                    volume=_to_optional_float(row.get("volume")),
                )
            )

        # Ensure strict chronological ascending order and deduplicate by timestamp
        deduped = {candle.timestamp: candle for candle in candles}
        return [deduped[ts] for ts in sorted(deduped.keys())]
