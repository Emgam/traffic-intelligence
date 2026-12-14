"""Logging helpers: one consistent format for scripts, notebooks and tests."""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str | int = "INFO") -> None:
    """Configure the root logger once and quieten very chatty third-party loggers."""
    root = logging.getLogger()
    if not getattr(root, "_traffic_configured", False):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT))
        root.handlers = [handler]
        root._traffic_configured = True  # type: ignore[attr-defined]
    root.setLevel(level)
    for noisy in ("py4j", "urllib3", "botocore", "s3fs", "fsspec", "git"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger (call :func:`setup_logging` once at program start)."""
    return logging.getLogger(name)
