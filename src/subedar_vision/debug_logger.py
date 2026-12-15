"""Timestamped console + file logging shared by every module.

* Importing this module attaches a formatted console handler, so terminal
  output always works:  ``from subedar_vision.debug_logger import logger``
* :func:`setup_logger` additionally writes a timestamped debug file
  ``<log_dir>/debug_YYYY-MM-DD_HH-MM-SS.log`` when ``debug`` is True
  (default comes from the ``SUBEDAR_DEBUG`` environment variable, default on).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Optional

LOGGER_NAME = "robot_vision"

_CONSOLE_FMT = "[%(asctime)s.%(msecs)03d] [%(levelname)s] %(message)s"
_FILE_FMT = "[%(asctime)s.%(msecs)03d] [%(levelname)s] %(message)s"
_CONSOLE_DATEFMT = "%H:%M:%S"
_FILE_DATEFMT = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger(LOGGER_NAME)


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def _make_console_handler() -> logging.Handler:
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(_CONSOLE_FMT, datefmt=_CONSOLE_DATEFMT))
    handler._subedar_kind = "console"  # type: ignore[attr-defined]
    return handler


def _make_file_handler(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"debug_{datetime.now():%Y-%m-%d_%H-%M-%S}.log")
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(_FILE_FMT, datefmt=_FILE_DATEFMT))
    handler._subedar_kind = "file"  # type: ignore[attr-defined]
    return handler, log_file


def _kind(handler: logging.Handler) -> Optional[str]:
    return getattr(handler, "_subedar_kind", None)


def _ensure_base_logger() -> logging.Logger:
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if not any(_kind(h) == "console" for h in logger.handlers):
        logger.addHandler(_make_console_handler())
    return logger


def setup_logger(
    log_dir: Optional[str] = None,
    debug: Optional[bool] = None,
    force: bool = False,
) -> logging.Logger:
    """Configure the ``robot_vision`` logger.

    Parameters
    ----------
    log_dir:
        Directory for ``debug_*.log`` files (default: ``SUBEDAR_LOG_DIR`` env var or ``"logs"``).
    debug:
        True -> also write a debug file. False -> console output only.
        Default: ``SUBEDAR_DEBUG`` env var (default True).
    force:
        Drop and rebuild all handlers (used when reconfiguring at run time).
    """
    log_dir = log_dir or os.environ.get("SUBEDAR_LOG_DIR") or "logs"
    if debug is None:
        debug = _env_flag("SUBEDAR_DEBUG", True)

    if force:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    _ensure_base_logger()

    has_file = any(_kind(h) == "file" for h in logger.handlers)
    if debug and not has_file:
        handler, log_file = _make_file_handler(log_dir)
        logger.addHandler(handler)
        logger.info(f"Debug file created: {log_file}")
    elif not debug and not getattr(logger, "_subedar_disabled_announced", False):
        logger._subedar_disabled_announced = True  # type: ignore[attr-defined]
        logger.info("Debug file logging disabled (terminal output only).")

    return logger


def get_logger() -> logging.Logger:
    """Return the shared ``robot_vision`` logger (console output always ready)."""
    return _ensure_base_logger()


_ensure_base_logger()
