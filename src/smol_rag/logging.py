from __future__ import annotations

import contextlib
import logging
from pathlib import Path

LOGGER_NAME = "smol_rag"
logger = logging.getLogger(LOGGER_NAME)


def configure_logging(level: str = "INFO", log_file: Path | str | None = None) -> logging.Logger:
    """Configure the package logger without leaking file handles on repeated calls."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(log_level)

    # Close and clear existing handlers cleanly so repeated calls never leak descriptors.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        with contextlib.suppress(Exception):
            handler.close()

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(log_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
