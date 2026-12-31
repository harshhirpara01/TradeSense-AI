"""Leak-free expanding walk-forward backtester comparing RF, XGBoost, and combined strategies.

Usage:
    python -m backtesting.walk_forward --symbols XAU/USD EUR/USD --timeframe 1h --folds 4
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backtesting.engine import (
    BacktestConfig,
    BacktestResult,
    combine_classifier_signals,
    simulate_signals,
)
from config.instruments import (
    DEFAULT_TIMEFRAME,
    SUPPORTED_TIMEFRAMES,
    get_instrument,
    get_timeframe,
    list_instruments,
)
from config.settings import Settings, get_settings
from services.indicators import get_model_feature_columns
from training.labeling import LabelingConfig, create_labeled_dataframe
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class WalkForwardFold:
    """Index boundaries for one leak-free expanding walk-forward fold."""

    fold_index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def generate_walk_forward_folds(
    total_rows: int,
    n_folds: int = 4,
    min_train_ratio: float = 0.5,
    purge_gap: int = 3,
) -> List[WalkForwardFold]:
    """Generate sequential expanding-window folds with a purge gap before each test slice."""
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1.")
    if not 0.2 <= min_train_ratio <= 0.85:
        raise ValueError("min_train_ratio must be between 0.2 and 0.85.")
    if purge_gap < 0:
        raise ValueError("purge_gap must be >= 0.")

    initial_train_end = int(total_rows * min_train_ratio)
    remaining = total_rows - initial_train_end
    fold_size = remaining // n_folds
    if initial_train_end < 30 or fold_size < (purge_gap + 5):
        raise ValueError(
            f"Insufficient rows ({total_rows}) for {n_folds} walk-forward folds "
            f"(initial_train={initial_train_end}, fold_size={fold_size}, purge_gap={purge_gap})."
        )

    folds: List[WalkForwardFold] = []
    for k in range(n_folds):
        train_end = initial_train_end + (k * fold_size)
        test_start = train_end + purge_gap
        test_end = total_rows if k == n_folds - 1 else (train_end + fold_size)
        if test_start >= test_end:
            continue
        folds.append(
            WalkForwardFold(
                fold_index=k + 1,
                train_start=0,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return folds


def run_walk_forward_backtest(
    symbol: str,
    df,
    timeframe: str = DEFAULT_TIMEFRAME,
    settings: Optional[Settings] = None,
    n_folds: int = 4,
    horizon_candles: Optional[int] = None,
    cost_multiplier: Optional[float] = None,
    spread_pips: Optional[float] = None,
    commission_per_trade: float = 0.0,
    initial_balance: Optional[float] = None,
    units_per_trade: Optional[float] = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """Run expanding walk-forward validation across RF, XGBoost, and combined strategies."""
    try:
        import numpy as np  # noqa: PLC0415
        from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415
        from xgboost import XGBClassifier  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Walk-forward backtesting requires `scikit-learn`, `xgboost`, `pandas`, and `numpy`. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    cfg = settings or get_settings()
    inst = get_instrument(symbol)
    tf = get_timeframe(timeframe)

    horizon = horizon_candles if horizon_candles is not None else cfg.prediction_horizon_candles
    multiplier = cost_multiplier if cost_multiplier is not None else cfg.cost_threshold_multiplier
    balance = initial_balance if initial_balance is not None else cfg.backtest_initial_balance

    include_volume = (
        "volume" in df.columns
        and df["volume"].dropna().shape[0] > 0
        and df["volume"].dropna().nunique() > 1
    )
    feature_cols = get_model_feature_columns(include_volume=include_volume)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required feature columns: {missing}")

    clean_df = df.dropna(subset=feature_cols + ["close"]).reset_index(drop=True)
    label_cfg = LabelingConfig.from_instrument(inst, horizon_candles=horizon, cost_multiplier=multiplier)
    labeled = create_labeled_dataframe(clean_df, label_cfg)

    folds = generate_walk_forward_folds(
        total_rows=len(labeled),
        n_folds=n_folds,
        min_train_ratio=0.5,
        purge_gap=horizon,
    )

    oos_timestamps: List[str] = []
    oos_closes: List[float] = []
    oos_rf_signals: List[int] = []
    oos_xgb_signals: List[int] = []

    for fold in folds:
        train_slice = labeled.iloc[fold.train_start : fold.train_end]
        test_slice = labeled.iloc[fold.test_start : fold.test_end]

        X_train = train_slice[feature_cols].astype(float)
        y_train = train_slice["target"].astype(int)
        X_test = test_slice[feature_cols].astype(float)

        unique_classes = sorted(int(c) for c in y_train.unique())
        if len(unique_classes) < 2:
            logger.warning("Skipping fold %d: only 1 class in training slice.", fold.fold_index)
            continue

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=cfg.random_seed,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        rf_preds = [int(p) for p in rf.predict(X_test)]

        local_to_canonical = {i: c for i, c in enumerate(unique_classes)}
        canonical_to_local = {c: i for i, c in local_to_canonical.items()}
        y_train_xgb = y_train.map(canonical_to_local).astype(int)
        counts = np.bincount(y_train_xgb.values, minlength=len(unique_classes))
        weights = {i: len(y_train_xgb) / (len(unique_classes) * max(1, c)) for i, c in enumerate(counts)}

        xgb_kwargs: Dict[str, Any] = {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": cfg.random_seed,
            "n_jobs": 1,
            "eval_metric": "mlogloss" if len(unique_classes) > 2 else "logloss",
        }
        if len(unique_classes) > 2:
            xgb_kwargs["objective"] = "multi:softprob"
            xgb_kwargs["num_class"] = len(unique_classes)
        else:
            xgb_kwargs["objective"] = "binary:logistic"

        xgb = XGBClassifier(**xgb_kwargs)
        xgb.fit(X_train, y_train_xgb, sample_weight=y_train_xgb.map(weights).values)
        raw_xgb_preds = xgb.predict(X_test)
        xgb_preds = [local_to_canonical[int(p)] for p in raw_xgb_preds]

        oos_timestamps.extend([str(t) for t in test_slice["timestamp"].tolist()])
        oos_closes.extend([float(c) for c in test_slice["close"].tolist()])
        oos_rf_signals.extend(rf_preds)
        oos_xgb_signals.extend(xgb_preds)

    if not oos_closes:
        raise ValueError(f"No valid out-of-sample walk-forward predictions generated for {inst.symbol}.")

    combined_signals = combine_classifier_signals(oos_rf_signals, oos_xgb_signals)
    bt_cfg = BacktestConfig(
        initial_balance=balance,
        horizon_candles=horizon,
        spread_pips=spread_pips if spread_pips is not None else inst.default_spread_pips,
        commission_per_trade=commission_per_trade,
        units_per_trade=units_per_trade,
    )

    strategies: List[BacktestResult] = [
        simulate_signals(inst, tf.code, "random_forest", oos_timestamps, oos_closes, oos_rf_signals, bt_cfg),
        simulate_signals(inst, tf.code, "xgboost", oos_timestamps, oos_closes, oos_xgb_signals, bt_cfg),
        simulate_signals(inst, tf.code, "combined", oos_timestamps, oos_closes, combined_signals, bt_cfg),
    ]

    report: Dict[str, Any] = {
        "symbol": inst.symbol,
        "timeframe": tf.code,
        "run_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "folds": len(folds),
        "out_of_sample_bars": len(oos_closes),
        "horizon_candles": horizon,
        "cost_multiplier": multiplier,
        "spread_pips": bt_cfg.spread_pips,
        "commission_per_trade": bt_cfg.commission_per_trade,
        "strategies": [s.to_dict(include_trades=False) for s in strategies],
    }

    if save_report:
        report_dir = cfg.reports_dir / inst.slug / tf.code
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "backtest_results.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run walk-forward backtests comparing RF, XGBoost, and combined strategies."
    )
    parser.add_argument("--symbols", nargs="+", default=None, help="Instrument symbols (defaults to all 6).")
    parser.add_argument(
        "--timeframe",
        choices=list(SUPPORTED_TIMEFRAMES.keys()),
        default=DEFAULT_TIMEFRAME,
    )
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--spread-pips", type=float, default=None)
    parser.add_argument("--commission", type=float, default=0.0)
    args = parser.parse_args()

    try:
        import pandas as pd  # noqa: PLC0415
    except ImportError:
        logger.error("pandas is required. Install dependencies with `pip install -r requirements.txt`.")
        return 1

    cfg = get_settings()
    targets = args.symbols or [inst.symbol for inst in list_instruments()]
    failures = 0
    for symbol in targets:
        inst = get_instrument(symbol)
        csv_path: Path = cfg.processed_dataset_dir / f"{inst.slug}_{args.timeframe}.csv"
        if not csv_path.is_file():
            logger.warning("%s [%s] skipped: missing %s", symbol, args.timeframe, csv_path)
            failures += 1
            continue
        try:
            df = pd.read_csv(csv_path)
            res = run_walk_forward_backtest(
                symbol=symbol,
                df=df,
                timeframe=args.timeframe,
                settings=cfg,
                n_folds=args.folds,
                spread_pips=args.spread_pips,
                commission_per_trade=args.commission,
            )
            for s in res["strategies"]:
                logger.info(
                    "%s [%s] %s -> trades=%d win_rate=%.1f%% pnl=%.2f dd=%.2f%% pf=%s",
                    symbol,
                    args.timeframe,
                    s["strategy_name"],
                    s["total_trades"],
                    s["win_rate"],
                    s["total_pnl"],
                    s["max_drawdown_pct"],
                    s["profit_factor"],
                )
        except (ImportError, ValueError) as exc:
            logger.warning("%s [%s] failed: %s", symbol, args.timeframe, exc)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
