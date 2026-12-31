"""Cost-aware supervised labeling and chronological splitting for classification models.

Classes:
    -1: SELL (expected future price drop exceeds spread + cost threshold)
     0: WAIT (expected move does not clear transaction costs)
     1: BUY  (expected future price rise exceeds spread + cost threshold)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from config.instruments import InstrumentConfig

SIGNAL_SELL: int = -1
SIGNAL_WAIT: int = 0
SIGNAL_BUY: int = 1

ORDERED_CLASSES: Tuple[int, ...] = (SIGNAL_SELL, SIGNAL_WAIT, SIGNAL_BUY)
CLASS_NAMES: Dict[int, str] = {
    SIGNAL_SELL: "SELL",
    SIGNAL_WAIT: "WAIT",
    SIGNAL_BUY: "BUY",
}
# Bijective mapping required by XGBoost (0-indexed contiguous class IDs)
CLASS_TO_XGB: Dict[int, int] = {SIGNAL_SELL: 0, SIGNAL_WAIT: 1, SIGNAL_BUY: 2}
XGB_TO_CLASS: Dict[int, int] = {0: SIGNAL_SELL, 1: SIGNAL_WAIT, 2: SIGNAL_BUY}


@dataclass(frozen=True)
class LabelingConfig:
    """Configuration defining how future-return directional labels are constructed."""

    horizon_candles: int = 3
    spread_price: float = 0.0
    cost_multiplier: float = 1.5
    extra_cost_price: float = 0.0

    @property
    def threshold_price(self) -> float:
        """Minimum absolute price movement required to label BUY or SELL."""
        return (self.spread_price * self.cost_multiplier) + self.extra_cost_price

    @classmethod
    def from_instrument(
        cls,
        instrument: InstrumentConfig,
        horizon_candles: int = 3,
        cost_multiplier: float = 1.5,
        extra_cost_price: float = 0.0,
    ) -> "LabelingConfig":
        return cls(
            horizon_candles=horizon_candles,
            spread_price=instrument.default_spread_price,
            cost_multiplier=cost_multiplier,
            extra_cost_price=extra_cost_price,
        )

    def to_dict(self) -> Dict[str, float | int]:
        data = asdict(self)
        data["threshold_price"] = self.threshold_price
        return data


def compute_signal_labels_from_closes(
    closes: Sequence[float],
    horizon_candles: int,
    threshold_price: float,
) -> List[Optional[int]]:
    """Compute cost-aware BUY (1) / WAIT (0) / SELL (-1) labels from closing prices.

    Trailing ``horizon_candles`` entries are ``None`` because their future outcome
    does not yet exist (no future padding or imputation).
    """
    if horizon_candles < 1:
        raise ValueError("horizon_candles must be >= 1.")
    if threshold_price < 0:
        raise ValueError("threshold_price must be >= 0.")

    n = len(closes)
    labels: List[Optional[int]] = [None] * n
    for idx in range(n - horizon_candles):
        diff = closes[idx + horizon_candles] - closes[idx]
        if diff > threshold_price:
            labels[idx] = SIGNAL_BUY
        elif diff < -threshold_price:
            labels[idx] = SIGNAL_SELL
        else:
            labels[idx] = SIGNAL_WAIT
    return labels


def create_labeled_dataframe(df, config: LabelingConfig):
    """Append ``future_close``, ``future_return_price``, and ``target`` columns.

    Drops the trailing ``horizon_candles`` rows where future prices are unavailable.
    """
    if "close" not in df.columns:
        raise ValueError("DataFrame must contain a 'close' column.")

    work = df.copy()
    closes = work["close"].astype(float)
    future_close = closes.shift(-config.horizon_candles)
    diff = future_close - closes
    threshold = config.threshold_price

    work["future_close"] = future_close
    work["future_return_price"] = diff
    work = work.dropna(subset=["future_close"]).copy()

    # Vectorized ternary classification with strict cost threshold
    target = work["future_return_price"].apply(
        lambda d: SIGNAL_BUY if d > threshold else (SIGNAL_SELL if d < -threshold else SIGNAL_WAIT)
    )
    work["target"] = target.astype(int)
    return work.reset_index(drop=True)


def purged_chronological_split_indices(
    total_rows: int,
    train_ratio: float = 0.8,
    purge_gap: int = 0,
) -> Tuple[int, int]:
    """Compute ``(train_end, test_start)`` for a leak-free chronological split.

    A ``purge_gap`` equal to ``horizon_candles`` ensures the last training label's
    future window does not overlap into the start of the test set.
    """
    if not 0.1 <= train_ratio <= 0.95:
        raise ValueError("train_ratio must be between 0.1 and 0.95.")
    if purge_gap < 0:
        raise ValueError("purge_gap must be >= 0.")

    train_end = int(total_rows * train_ratio)
    test_start = train_end + purge_gap
    if train_end < 10 or (total_rows - test_start) < 5:
        raise ValueError(
            f"Insufficient rows ({total_rows}) for chronological split "
            f"(train_end={train_end}, test_start={test_start})."
        )
    return train_end, test_start


def class_distribution(labels: Sequence[int]) -> Dict[str, int]:
    """Return human-readable class counts keyed by SELL / WAIT / BUY."""
    counts = {CLASS_NAMES[c]: 0 for c in ORDERED_CLASSES}
    for value in labels:
        name = CLASS_NAMES.get(int(value))
        if name is not None:
            counts[name] += 1
    return counts
