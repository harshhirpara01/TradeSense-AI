"""Local CSV and JSON metadata cache for historical OHLCV candles and quotes."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from config.instruments import get_instrument, get_timeframe
from services.market_data.base import Candle, PriceQuote, utc_now_iso

CSV_FIELDS = ("timestamp", "open", "high", "low", "close", "volume")


@dataclass
class CachedCandles:
    """Loaded historical candles alongside persisted cache metadata."""

    candles: List[Candle]
    metadata: Dict[str, object]


@dataclass
class CachedQuote:
    """Loaded quote snapshot alongside when it was fetched."""

    quote: PriceQuote
    fetched_at: str


def merge_candles(existing: List[Candle], incoming: List[Candle]) -> List[Candle]:
    """Merge two candle lists chronologically, letting incoming overwrite duplicates."""
    merged: Dict[str, Candle] = {c.timestamp: c for c in existing}
    for candle in incoming:
        merged[candle.timestamp] = candle
    return [merged[ts] for ts in sorted(merged.keys())]


class MarketDataCache:
    """Atomic filesystem cache under ``dataset/raw/``."""

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._quotes_path = self._cache_dir / "quotes_cache.json"

    def _candle_paths(self, symbol: str, timeframe: str) -> tuple[Path, Path]:
        inst = get_instrument(symbol)
        tf = get_timeframe(timeframe)
        stem = f"{inst.slug}_{tf.code}"
        return self._cache_dir / f"{stem}.csv", self._cache_dir / f"{stem}.meta.json"

    @staticmethod
    def _atomic_write_text(path: Path, content: str) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)

    def load_candles(self, symbol: str, timeframe: str) -> Optional[CachedCandles]:
        csv_path, meta_path = self._candle_paths(symbol, timeframe)
        if not csv_path.is_file():
            return None

        candles: List[Candle] = []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ts = (row.get("timestamp") or "").strip()
                if not ts:
                    continue
                raw_vol = (row.get("volume") or "").strip()
                volume = float(raw_vol) if raw_vol != "" else None
                candles.append(
                    Candle(
                        timestamp=ts,
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=volume,
                    )
                )

        if not candles:
            return None

        metadata: Dict[str, object] = {}
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    metadata = loaded
            except (OSError, json.JSONDecodeError):
                metadata = {}

        candles.sort(key=lambda c: c.timestamp)
        return CachedCandles(candles=candles, metadata=metadata)

    def save_candles(
        self,
        symbol: str,
        timeframe: str,
        candles: List[Candle],
        provider: str,
        fetched_at: Optional[str] = None,
        merge_with_existing: bool = True,
        last_error: Optional[str] = None,
    ) -> CachedCandles:
        csv_path, meta_path = self._candle_paths(symbol, timeframe)
        if merge_with_existing:
            existing = self.load_candles(symbol, timeframe)
            if existing is not None:
                candles = merge_candles(existing.candles, candles)
            else:
                candles = merge_candles([], candles)
        else:
            candles = merge_candles([], candles)

        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for candle in candles:
                writer.writerow(
                    {
                        "timestamp": candle.timestamp,
                        "open": candle.open,
                        "high": candle.high,
                        "low": candle.low,
                        "close": candle.close,
                        "volume": "" if candle.volume is None else candle.volume,
                    }
                )
        os.replace(tmp_csv, csv_path)

        meta: Dict[str, object] = {
            "symbol": get_instrument(symbol).symbol,
            "timeframe": get_timeframe(timeframe).code,
            "provider": provider,
            "row_count": len(candles),
            "first_candle_timestamp": candles[0].timestamp if candles else None,
            "last_candle_timestamp": candles[-1].timestamp if candles else None,
            "fetched_at": fetched_at or utc_now_iso(),
            "last_error": last_error,
        }
        self._atomic_write_text(meta_path, json.dumps(meta, indent=2))
        return CachedCandles(candles=candles, metadata=meta)

    def _load_quotes_map(self) -> Dict[str, dict]:
        if not self._quotes_path.is_file():
            return {}
        try:
            data = json.loads(self._quotes_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def load_quote(self, symbol: str) -> Optional[CachedQuote]:
        inst = get_instrument(symbol)
        entry = self._load_quotes_map().get(inst.symbol)
        if not isinstance(entry, dict) or not isinstance(entry.get("quote"), dict):
            return None
        q = entry["quote"]
        return CachedQuote(
            quote=PriceQuote(
                symbol=str(q["symbol"]),
                price=float(q["price"]),
                timestamp=str(q["timestamp"]),
                open=q.get("open"),
                high=q.get("high"),
                low=q.get("low"),
                close=q.get("close"),
                previous_close=q.get("previous_close"),
                change=q.get("change"),
                percent_change=q.get("percent_change"),
                provider=str(q.get("provider", "")),
            ),
            fetched_at=str(entry.get("fetched_at", "")),
        )

    def save_quote(self, quote: PriceQuote, fetched_at: Optional[str] = None) -> None:
        inst = get_instrument(quote.symbol)
        quotes_map = self._load_quotes_map()
        quotes_map[inst.symbol] = {
            "quote": quote.to_dict(),
            "fetched_at": fetched_at or utc_now_iso(),
        }
        self._atomic_write_text(self._quotes_path, json.dumps(quotes_map, indent=2))
