"""Structured logging utilities for CISS 2020 Milestone 1."""

from __future__ import annotations

import logging
import sys


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure and return a structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[{asctime}] {name} {levelname}: {message}",
            datefmt="%Y-%m-%d %H:%M:%S",
            style="{",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
