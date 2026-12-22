"""Logging configuration utility for Article Curator AI."""

import logging
import os
import sys
from typing import Optional


def configure_logging(
    level: Optional[str] = None,
    log_format: Optional[str] = None,
) -> logging.Logger:
    """Configure structured logging for the application.

    Args:
        level: Optional log level name (e.g. 'DEBUG', 'INFO', 'WARNING').
            If not provided, reads LOG_LEVEL from environment, defaulting to 'INFO'.
        log_format: Optional logging format string.

    Returns:
        The root logger configured for the application.
    """
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    default_format = "%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
    fmt = log_format or os.getenv("LOG_FORMAT", default_format)

    root_logger = logging.getLogger("article_curator")
    root_logger.setLevel(resolved_level)

    # Avoid adding duplicate handlers if already configured
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(resolved_level)
        formatter = logging.Formatter(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S")
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Get a namespaced logger under article_curator.

    Args:
        name: Name for the sub-logger (e.g. 'retrieval.vector_store').

    Returns:
        A namespaced logging.Logger instance.
    """
    if name.startswith("article_curator"):
        return logging.getLogger(name)
    return logging.getLogger(f"article_curator.{name}")

