"""HTTP client used by the Streamlit dashboard to communicate with FastAPI backend."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from config.settings import get_settings

HttpGetFn = Callable[[str, float], Tuple[int, str]]


def _default_get(url: str, timeout: float) -> Tuple[int, str]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "TradeSense-AI-Dashboard/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Backend unreachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ConnectionError("Backend request timed out.") from exc


def _default_post(url: str, payload: Dict[str, Any], timeout: float) -> Tuple[int, str]:
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "TradeSense-AI-Dashboard/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Backend unreachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ConnectionError("Backend request timed out.") from exc


@dataclass(frozen=True)
class ApiResult:
    """Structured wrapper around a backend API call."""

    ok: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    status_code: Optional[int] = None


class BackendAPIClient:
    """Thin REST client targeting TradeSense AI FastAPI endpoints."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout_seconds: float = 20.0,
        http_get: Optional[HttpGetFn] = None,
        http_post=None,
    ) -> None:
        self._base_url = (base_url or get_settings().backend_url).rstrip("/")
        self._timeout = timeout_seconds
        self._http_get = http_get or _default_get
        self._http_post = http_post or _default_post

    @staticmethod
    def _encode_symbol(symbol: str) -> str:
        return urllib.parse.quote(symbol, safe="/")

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> ApiResult:
        query = ""
        if params:
            filtered = {k: v for k, v in params.items() if v is not None}
            if filtered:
                query = "?" + urllib.parse.urlencode(filtered)
        url = f"{self._base_url}{path}{query}"
        try:
            status_code, body = self._http_get(url, self._timeout)
            payload = json.loads(body) if body else {}
        except (ConnectionError, json.JSONDecodeError) as exc:
            return ApiResult(ok=False, error=str(exc))

        if status_code >= 400:
            detail = payload.get("detail") if isinstance(payload, dict) else None
            return ApiResult(
                ok=False,
                status_code=status_code,
                error=str(detail or f"HTTP {status_code} error from backend"),
            )
        return ApiResult(ok=True, data=payload, status_code=status_code)

    def _post(
        self,
        path: str,
        body: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> ApiResult:
        url = f"{self._base_url}{path}"
        try:
            status_code, text = self._http_post(url, body, timeout or self._timeout)
            payload = json.loads(text) if text else {}
        except (ConnectionError, json.JSONDecodeError) as exc:
            return ApiResult(ok=False, error=str(exc))

        if status_code >= 400:
            detail = payload.get("detail") if isinstance(payload, dict) else None
            return ApiResult(
                ok=False,
                status_code=status_code,
                error=str(detail or f"HTTP {status_code} error from backend"),
            )
        return ApiResult(ok=True, data=payload, status_code=status_code)

    def get_health(self) -> ApiResult:
        return self._get("/api/v1/health")

    def get_instruments(self) -> ApiResult:
        return self._get("/api/v1/instruments")

    def get_quote(self, symbol: str, force_refresh: bool = False) -> ApiResult:
        return self._get(
            f"/api/v1/market/quote/{self._encode_symbol(symbol)}",
            {"force_refresh": str(force_refresh).lower()},
        )

    def get_candles(
        self,
        symbol: str,
        timeframe: str = "1h",
        outputsize: int = 300,
        include_indicators: bool = True,
        force_refresh: bool = False,
    ) -> ApiResult:
        return self._get(
            f"/api/v1/market/candles/{self._encode_symbol(symbol)}",
            {
                "timeframe": timeframe,
                "outputsize": outputsize,
                "include_indicators": str(include_indicators).lower(),
                "force_refresh": str(force_refresh).lower(),
            },
        )

    def get_prediction(
        self,
        symbol: str,
        timeframe: str = "1h",
        force_refresh: bool = False,
    ) -> ApiResult:
        return self._get(
            f"/api/v1/predictions/{self._encode_symbol(symbol)}",
            {
                "timeframe": timeframe,
                "force_refresh": str(force_refresh).lower(),
            },
        )

    def run_prediction(
        self,
        symbol: str,
        timeframe: str = "1h",
        outputsize: int = 1000,
        lstm_epochs: int = 25,
        force_retrain: bool = False,
        force_refresh_data: bool = False,
        run_backtest: bool = False,
    ) -> ApiResult:
        """Auto-train missing models for (symbol, timeframe) if needed, then predict."""
        return self._post(
            f"/api/v1/predictions/run/{self._encode_symbol(symbol)}",
            {
                "timeframe": timeframe,
                "outputsize": outputsize,
                "lstm_epochs": lstm_epochs,
                "force_retrain": force_retrain,
                "force_refresh_data": force_refresh_data,
                "run_backtest": run_backtest,
            },
            timeout=300.0,
        )

    def get_prediction_history(
        self,
        symbol: str,
        timeframe: Optional[str] = None,
        limit: int = 100,
    ) -> ApiResult:
        return self._get(
            f"/api/v1/predictions/history/{self._encode_symbol(symbol)}",
            {"timeframe": timeframe, "limit": limit},
        )

    def get_model_metrics(self, symbol: str, timeframe: str = "1h") -> ApiResult:
        return self._get(
            f"/api/v1/models/metrics/{self._encode_symbol(symbol)}",
            {"timeframe": timeframe},
        )

    def get_backtest_results(self, symbol: str, timeframe: str = "1h") -> ApiResult:
        return self._get(
            f"/api/v1/backtest/{self._encode_symbol(symbol)}",
            {"timeframe": timeframe},
        )
