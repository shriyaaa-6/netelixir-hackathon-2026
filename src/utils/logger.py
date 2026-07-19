"""
Project-wide logging configuration.

All modules should use this logger instead of print().
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.config.config import LOG_DIR, LOG_LEVEL


def _create_formatter() -> logging.Formatter:
    """
    Create the standard log formatter.

    Returns
    -------
    logging.Formatter
        Formatter used by all handlers.
    """
    return logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured logger.

    Parameters
    ----------
    name : str
        Usually __name__.

    Returns
    -------
    logging.Logger
    """

    logger = logging.getLogger(name)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL.upper()))

    formatter = _create_formatter()

    # ==========================================================
    # Console Handler
    # ==========================================================

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # ==========================================================
    # File Handler
    # ==========================================================

    log_file: Path = LOG_DIR / "forecast.log"

    file_handler = logging.FileHandler(
        log_file,
        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)

    # ==========================================================
    # Attach handlers
    # ==========================================================

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.propagate = False

    return logger