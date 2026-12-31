"""Persistent sliding-window API rate limiter for market data providers."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, List, Optional

from services.market_data.base import QuotaExceededError, RateLimitError


@dataclass(frozen=True)
class RateLimitSnapshot:
    """Current remaining API credit budget."""

    remaining_minute: int
    remaining_day: int
    daily_used: int
    minute_used: int
    daily_exhausted: bool


class PersistentRateLimiter:
    """Tracks per-minute and daily API credits across restarts."""

    def __init__(
        self,
        state_path: Path,
        per_minute_limit: int = 8,
        daily_limit: int = 800,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._state_path = Path(state_path)
        self._per_minute_limit = max(1, int(per_minute_limit))
        self._daily_limit = max(1, int(daily_limit))
        self._clock = clock
        self._lock = threading.Lock()
        self._state_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _utc_day_key(now_ts: float) -> str:
        return datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%d")

    @staticmethod
    def _next_utc_midnight_ts(now_ts: float) -> float:
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        next_day = (now_dt + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return next_day.timestamp()

    def _load_state(self, now_ts: float) -> dict:
        today = self._utc_day_key(now_ts)
        default_state = {
            "day_key": today,
            "daily_count": 0,
            "minute_timestamps": [],
            "minute_cooldown_until": None,
            "daily_exhausted_until": None,
        }
        if not self._state_path.is_file():
            return default_state
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return default_state
        except (OSError, json.JSONDecodeError):
            return default_state

        if data.get("day_key") != today:
            data["day_key"] = today
            data["daily_count"] = 0
            data["daily_exhausted_until"] = None

        timestamps = [
            float(ts)
            for ts in data.get("minute_timestamps", [])
            if isinstance(ts, (int, float)) and (now_ts - float(ts)) < 60.0
        ]
        data["minute_timestamps"] = timestamps
        return data

    def _save_state(self, state: dict) -> None:
        tmp_path = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp_path, self._state_path)

    def _snapshot_from_state(self, state: dict, now_ts: float) -> RateLimitSnapshot:
        exhausted_until = state.get("daily_exhausted_until")
        is_exhausted = bool(exhausted_until and now_ts < float(exhausted_until))
        minute_used = len(state["minute_timestamps"])
        daily_used = int(state.get("daily_count", 0))
        remaining_day = 0 if is_exhausted else max(0, self._daily_limit - daily_used)
        remaining_minute = max(0, self._per_minute_limit - minute_used)
        return RateLimitSnapshot(
            remaining_minute=remaining_minute,
            remaining_day=remaining_day,
            daily_used=daily_used,
            minute_used=minute_used,
            daily_exhausted=is_exhausted or daily_used >= self._daily_limit,
        )

    def get_snapshot(self) -> RateLimitSnapshot:
        with self._lock:
            now_ts = self._clock()
            state = self._load_state(now_ts)
            return self._snapshot_from_state(state, now_ts)

    def check_and_reserve(self, cost: int = 1) -> RateLimitSnapshot:
        """Reserve ``cost`` API credits or raise ``QuotaExceededError`` / ``RateLimitError``."""
        with self._lock:
            now_ts = self._clock()
            state = self._load_state(now_ts)

            exhausted_until = state.get("daily_exhausted_until")
            if exhausted_until and now_ts < float(exhausted_until):
                raise QuotaExceededError(
                    "Daily API quota is exhausted until the next UTC day reset."
                )

            daily_used = int(state.get("daily_count", 0))
            if daily_used + cost > self._daily_limit:
                raise QuotaExceededError(
                    f"Daily API credit limit reached ({daily_used}/{self._daily_limit})."
                )

            cooldown_until = state.get("minute_cooldown_until")
            if cooldown_until and now_ts < float(cooldown_until):
                retry_after = max(1, int(float(cooldown_until) - now_ts))
                raise RateLimitError(
                    f"API rate-limit cooldown active. Retry after {retry_after}s.",
                    retry_after_seconds=retry_after,
                )

            minute_timestamps: List[float] = state["minute_timestamps"]
            if len(minute_timestamps) + cost > self._per_minute_limit:
                oldest = min(minute_timestamps)
                retry_after = max(1, int(60.0 - (now_ts - oldest)))
                raise RateLimitError(
                    f"Per-minute API rate limit reached ({len(minute_timestamps)}/{self._per_minute_limit}). "
                    f"Retry after {retry_after}s.",
                    retry_after_seconds=retry_after,
                )

            minute_timestamps.extend([now_ts] * cost)
            state["daily_count"] = daily_used + cost
            state["minute_timestamps"] = minute_timestamps
            self._save_state(state)
            return self._snapshot_from_state(state, now_ts)

    def refund(self, cost: int = 1) -> None:
        """Refund credits reserved for a request that failed locally before hitting the API."""
        with self._lock:
            now_ts = self._clock()
            state = self._load_state(now_ts)
            timestamps: List[float] = state["minute_timestamps"]
            for _ in range(min(cost, len(timestamps))):
                timestamps.pop()
            state["minute_timestamps"] = timestamps
            state["daily_count"] = max(0, int(state.get("daily_count", 0)) - cost)
            self._save_state(state)

    def mark_minute_limited(self, retry_after_seconds: int = 60) -> None:
        with self._lock:
            now_ts = self._clock()
            state = self._load_state(now_ts)
            state["minute_cooldown_until"] = now_ts + max(1, retry_after_seconds)
            self._save_state(state)

    def mark_daily_exhausted(self) -> None:
        with self._lock:
            now_ts = self._clock()
            state = self._load_state(now_ts)
            state["daily_exhausted_until"] = self._next_utc_midnight_ts(now_ts)
            self._save_state(state)
