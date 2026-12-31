"""Per-instrument Random Forest and XGBoost training & evaluation pipeline.

Usage:
    python -m training.train_classifiers --symbols XAU/USD EUR/USD --timeframe 1h
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config.instruments import (
    DEFAULT_TIMEFRAME,
    SUPPORTED_TIMEFRAMES,
    get_instrument,
    get_timeframe,
    list_instruments,
)
from config.settings import Settings, get_settings
from services.indicators import get_model_feature_columns
from training.artifacts import get_model_paths
from training.labeling import (
    CLASS_NAMES,
    CLASS_TO_XGB,
    ORDERED_CLASSES,
    XGB_TO_CLASS,
    LabelingConfig,
    class_distribution,
    create_labeled_dataframe,
    purged_chronological_split_indices,
)
from utils.logger import get_logger

logger = get_logger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _detect_volume_availability(df) -> bool:
    if "volume" not in df.columns:
        return False
    non_null = df["volume"].dropna()
    return bool(len(non_null) > 0 and non_null.nunique() > 1)


def _compute_classification_metrics(y_true, y_pred) -> Dict[str, Any]:
    from sklearn.metrics import (  # noqa: PLC0415
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    labels = list(ORDERED_CLASSES)
    names = [CLASS_NAMES[c] for c in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "precision_weighted": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "recall_weighted": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "confusion_matrix_labels": names,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {
                "precision": round(float(report[name]["precision"]), 6),
                "recall": round(float(report[name]["recall"]), 6),
                "f1": round(float(report[name]["f1-score"]), 6),
                "support": int(report[name]["support"]),
            }
            for name in names
            if name in report
        },
    }


def _ranked_feature_importance(
    feature_cols: Sequence[str],
    importances: Sequence[float],
) -> List[Dict[str, Any]]:
    pairs = sorted(
        zip(feature_cols, [float(v) for v in importances]),
        key=lambda item: item[1],
        reverse=True,
    )
    return [{"feature": name, "importance": round(val, 6)} for name, val in pairs]


def predict_proba_named(
    model,
    features,
    model_type: str,
    model_classes: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[Dict[str, float]]]:
    """Return predicted canonical classes (-1/0/1) and SELL/WAIT/BUY probability dicts."""
    raw_proba = model.predict_proba(features)
    classes = list(model_classes if model_classes is not None else model.classes_)

    mapped_classes: List[int] = []
    for cls in classes:
        cls_int = int(cls)
        if model_type == "xgboost":
            mapped_classes.append(XGB_TO_CLASS[cls_int])
        else:
            mapped_classes.append(cls_int)

    predictions: List[int] = []
    proba_dicts: List[Dict[str, float]] = []
    for row in raw_proba:
        named = {CLASS_NAMES[c]: 0.0 for c in ORDERED_CLASSES}
        for col_idx, cls_val in enumerate(mapped_classes):
            named[CLASS_NAMES[cls_val]] = round(float(row[col_idx]), 6)
        best_class = max(ORDERED_CLASSES, key=lambda c: named[CLASS_NAMES[c]])
        predictions.append(best_class)
        proba_dicts.append(named)
    return predictions, proba_dicts


def train_instrument_classifiers(
    symbol: str,
    df,
    timeframe: str = DEFAULT_TIMEFRAME,
    settings: Optional[Settings] = None,
    horizon_candles: Optional[int] = None,
    cost_multiplier: Optional[float] = None,
    train_ratio: Optional[float] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train, evaluate, and persist Random Forest & XGBoost models for one instrument."""
    try:
        import joblib  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415
        from xgboost import XGBClassifier  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Classifier training requires `scikit-learn`, `xgboost`, `joblib`, `pandas`, and `numpy`. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    cfg = settings or get_settings()
    inst = get_instrument(symbol)
    tf = get_timeframe(timeframe)

    horizon = horizon_candles if horizon_candles is not None else cfg.prediction_horizon_candles
    multiplier = (
        cost_multiplier if cost_multiplier is not None else cfg.cost_threshold_multiplier
    )
    split_ratio = train_ratio if train_ratio is not None else cfg.train_split_ratio

    include_volume = _detect_volume_availability(df)
    feature_cols = get_model_feature_columns(include_volume=include_volume)
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input dataset for {inst.symbol} ({tf.code}) is missing feature columns: {missing_cols}"
        )

    label_cfg = LabelingConfig.from_instrument(
        instrument=inst,
        horizon_candles=horizon,
        cost_multiplier=multiplier,
    )
    clean_input = df.dropna(subset=feature_cols + ["close"]).reset_index(drop=True)
    labeled = create_labeled_dataframe(clean_input, label_cfg)

    train_end, test_start = purged_chronological_split_indices(
        total_rows=len(labeled),
        train_ratio=split_ratio,
        purge_gap=horizon,
    )
    train_df = labeled.iloc[:train_end].copy()
    test_df = labeled.iloc[test_start:].copy()

    X_train = train_df[feature_cols].astype(float)
    y_train = train_df["target"].astype(int)
    X_test = test_df[feature_cols].astype(float)
    y_test = test_df["target"].astype(int)

    # ---- A. Random Forest Classifier ----
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=cfg.random_seed,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_pred, _ = predict_proba_named(rf_model, X_test, model_type="random_forest")
    rf_metrics = _compute_classification_metrics(y_test, rf_pred)
    rf_importance = _ranked_feature_importance(feature_cols, rf_model.feature_importances_)

    # ---- B. XGBoost Classifier ----
    # Handle subsets of classes cleanly via deterministic class remapping
    unique_train_classes = sorted(int(c) for c in y_train.unique())
    xgb_local_to_canonical = {idx: cls for idx, cls in enumerate(unique_train_classes)}
    canonical_to_xgb_local = {cls: idx for idx, cls in xgb_local_to_canonical.items()}
    y_train_xgb = y_train.map(canonical_to_xgb_local).astype(int)

    # Compute inverse-frequency sample weights to balance BUY/SELL/WAIT
    counts = np.bincount(y_train_xgb.values, minlength=len(unique_train_classes))
    class_weights = {
        idx: len(y_train_xgb) / (len(unique_train_classes) * max(1, count))
        for idx, count in enumerate(counts)
    }
    sample_weights = y_train_xgb.map(class_weights).values

    num_class = len(unique_train_classes)
    if num_class < 2:
        raise ValueError(
            f"Training split for {inst.symbol} ({tf.code}) contains only {num_class} class "
            f"({unique_train_classes}). Adjust dataset size or cost_multiplier."
        )

    xgb_params: Dict[str, Any] = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.5,
        "random_state": cfg.random_seed,
        "n_jobs": 1,
        "eval_metric": "mlogloss" if num_class > 2 else "logloss",
    }
    if num_class > 2:
        xgb_params["objective"] = "multi:softprob"
        xgb_params["num_class"] = num_class
    else:
        xgb_params["objective"] = "binary:logistic"

    xgb_model = XGBClassifier(**xgb_params)
    xgb_model.fit(X_train, y_train_xgb, sample_weight=sample_weights)

    xgb_raw_proba = xgb_model.predict_proba(X_test)
    xgb_pred: List[int] = []
    for row in xgb_raw_proba:
        named = {CLASS_NAMES[c]: 0.0 for c in ORDERED_CLASSES}
        for local_idx, prob in enumerate(row):
            canonical_cls = xgb_local_to_canonical[local_idx]
            named[CLASS_NAMES[canonical_cls]] = round(float(prob), 6)
        xgb_pred.append(max(ORDERED_CLASSES, key=lambda c: named[CLASS_NAMES[c]]))

    xgb_metrics = _compute_classification_metrics(y_test, xgb_pred)
    xgb_importance = _ranked_feature_importance(feature_cols, xgb_model.feature_importances_)

    trained_at = _utc_now_iso()
    common_meta: Dict[str, Any] = {
        "symbol": inst.symbol,
        "timeframe": tf.code,
        "trained_at": trained_at,
        "feature_columns": feature_cols,
        "include_volume": include_volume,
        "labeling": label_cfg.to_dict(),
        "train_rows": int(len(train_df)),
        "purge_gap_rows": int(horizon),
        "test_rows": int(len(test_df)),
        "train_start": str(train_df["timestamp"].iloc[0]) if "timestamp" in train_df.columns else None,
        "train_end": str(train_df["timestamp"].iloc[-1]) if "timestamp" in train_df.columns else None,
        "test_start": str(test_df["timestamp"].iloc[0]) if "timestamp" in test_df.columns else None,
        "test_end": str(test_df["timestamp"].iloc[-1]) if "timestamp" in test_df.columns else None,
        "train_class_distribution": class_distribution(y_train.tolist()),
        "test_class_distribution": class_distribution(y_test.tolist()),
        "default_xgb_mapping": CLASS_TO_XGB,
    }

    rf_meta = {
        **common_meta,
        "model_type": "random_forest",
        "classes": [int(c) for c in rf_model.classes_],
        "metrics": rf_metrics,
        "feature_importance": rf_importance,
    }
    xgb_meta = {
        **common_meta,
        "model_type": "xgboost",
        "classes": [int(c) for c in unique_train_classes],
        "xgb_local_to_canonical": {str(k): int(v) for k, v in xgb_local_to_canonical.items()},
        "metrics": xgb_metrics,
        "feature_importance": xgb_importance,
    }

    summary = {
        "symbol": inst.symbol,
        "timeframe": tf.code,
        "trained_at": trained_at,
        "random_forest": rf_meta,
        "xgboost": xgb_meta,
    }

    if save_artifacts:
        paths = get_model_paths(inst.symbol, tf.code, settings=cfg, create_dirs=True)
        joblib.dump(rf_model, paths.rf_model)
        joblib.dump(xgb_model, paths.xgb_model)
        paths.rf_metadata.write_text(json.dumps(rf_meta, indent=2), encoding="utf-8")
        paths.xgb_metadata.write_text(json.dumps(xgb_meta, indent=2), encoding="utf-8")
        paths.classifiers_report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["artifacts"] = {
            "rf_model": str(paths.rf_model),
            "xgb_model": str(paths.xgb_model),
            "report": str(paths.classifiers_report),
        }

    return summary


def train_from_processed_csv(
    symbol: str,
    timeframe: str = DEFAULT_TIMEFRAME,
    settings: Optional[Settings] = None,
    horizon_candles: Optional[int] = None,
    cost_multiplier: Optional[float] = None,
    train_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Load ``dataset/processed/<slug>_<tf>.csv`` and train both classifiers."""
    try:
        import pandas as pd  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("pandas is required to load processed datasets.") from exc

    cfg = settings or get_settings()
    inst = get_instrument(symbol)
    tf = get_timeframe(timeframe)
    csv_path: Path = cfg.processed_dataset_dir / f"{inst.slug}_{tf.code}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found for {inst.symbol} ({tf.code}) at {csv_path}. "
            "Run `python -m services.build_features` first."
        )
    df = pd.read_csv(csv_path)
    return train_instrument_classifiers(
        symbol=inst.symbol,
        df=df,
        timeframe=tf.code,
        settings=cfg,
        horizon_candles=horizon_candles,
        cost_multiplier=cost_multiplier,
        train_ratio=train_ratio,
        save_artifacts=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train per-instrument Random Forest and XGBoost classifiers."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Instrument symbols (defaults to all 6 supported pairs).",
    )
    parser.add_argument(
        "--timeframe",
        choices=list(SUPPORTED_TIMEFRAMES.keys()),
        default=DEFAULT_TIMEFRAME,
        help="Timeframe to train on.",
    )
    parser.add_argument("--horizon", type=int, default=None, help="Prediction horizon in candles.")
    parser.add_argument(
        "--cost-multiplier",
        type=float,
        default=None,
        help="Spread cost threshold multiplier (default from .env).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=None,
        help="Chronological train split ratio (default from .env).",
    )
    args = parser.parse_args()

    target_symbols = args.symbols or [inst.symbol for inst in list_instruments()]
    failures = 0
    for symbol in target_symbols:
        try:
            res = train_from_processed_csv(
                symbol=symbol,
                timeframe=args.timeframe,
                horizon_candles=args.horizon,
                cost_multiplier=args.cost_multiplier,
                train_ratio=args.train_ratio,
            )
            rf_acc = res["random_forest"]["metrics"]["accuracy"]
            xgb_acc = res["xgboost"]["metrics"]["accuracy"]
            rf_f1 = res["random_forest"]["metrics"]["f1_macro"]
            xgb_f1 = res["xgboost"]["metrics"]["f1_macro"]
            logger.info(
                "%s [%s] trained -> RF(acc=%.3f, f1=%.3f) XGB(acc=%.3f, f1=%.3f)",
                symbol,
                args.timeframe,
                rf_acc,
                rf_f1,
                xgb_acc,
                xgb_f1,
            )
        except (FileNotFoundError, ImportError, ValueError) as exc:
            logger.warning("%s [%s] skipped: %s", symbol, args.timeframe, exc)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
