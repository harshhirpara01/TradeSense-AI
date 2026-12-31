"""Structured logging helper shared across TradeSense AI modules."""

from __future__ import annotations

import logging
import sys
from typing import Optional

from config.settings import get_settings


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Configure and return a console logger with consistent formatting."""
    logger = logging.getLogger(name)
    resolved_level = (level or get_settings().log_level).upper()
    logger.setLevel(getattr(logging, resolved_level, logging.INFO))

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    return logger
