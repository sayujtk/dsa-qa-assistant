from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

from configs.config import PROJECT_ROOT, settings


def setup_logger() -> None:
    """
    Configure application-wide logging using loguru.
    Safe to call multiple times.
    """
    logger.remove()  # remove default handler

    # Console logger
    logger.add(
        sys.stdout,
        level=settings.log_level.upper(),
        colorize=True,
        backtrace=False,
        diagnose=False,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
    )

    # File logger
    log_dir = Path(PROJECT_ROOT / settings.paths_cfg["artifacts"]["logs_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_dir / "app.log",
        level=settings.log_level.upper(),
        rotation="10 MB",
        retention="14 days",
        compression="zip",
        enqueue=True,
        backtrace=True,
        diagnose=False,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
            "{name}:{function}:{line} | {message}"
        ),
    )


def get_logger():
    """
    Returns configured logger.
    """
    return logger