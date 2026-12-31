"""Shared per-instrument model artifact path helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config.instruments import DEFAULT_TIMEFRAME, get_instrument, get_timeframe
from config.settings import Settings, get_settings


@dataclass(frozen=True)
class ModelArtifactPaths:
    """Filesystem locations for all trained models of one instrument/timeframe."""

    base_dir: Path
    rf_model: Path
    xgb_model: Path
    xgb_metadata: Path
    rf_metadata: Path
    lstm_model: Path
    lstm_scaler_x: Path
    lstm_scaler_y: Path
    lstm_metadata: Path
    classifiers_report: Path
    lstm_report: Path


def get_model_paths(
    symbol: str,
    timeframe: str = DEFAULT_TIMEFRAME,
    settings: Optional[Settings] = None,
    create_dirs: bool = False,
) -> ModelArtifactPaths:
    """Return canonical artifact paths for an instrument/timeframe pair."""
    cfg = settings or get_settings()
    inst = get_instrument(symbol)
    tf = get_timeframe(timeframe)

    model_dir = cfg.models_dir / inst.slug / tf.code
    report_dir = cfg.reports_dir / inst.slug / tf.code
    if create_dirs:
        model_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

    return ModelArtifactPaths(
        base_dir=model_dir,
        rf_model=model_dir / "random_forest.joblib",
        xgb_model=model_dir / "xgboost.joblib",
        rf_metadata=model_dir / "random_forest.meta.json",
        xgb_metadata=model_dir / "xgboost.meta.json",
        lstm_model=model_dir / "lstm_model.keras",
        lstm_scaler_x=model_dir / "lstm_scaler_x.joblib",
        lstm_scaler_y=model_dir / "lstm_scaler_y.joblib",
        lstm_metadata=model_dir / "lstm_model.meta.json",
        classifiers_report=report_dir / "classifiers_metrics.json",
        lstm_report=report_dir / "lstm_metrics.json",
    )
