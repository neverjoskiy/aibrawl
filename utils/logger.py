"""Structured logger for NeuroBrawl.

Writes to both console and a session-rotated file under logs/.
"""

import logging
import os
from datetime import datetime


def setup_logger(name: str = "neurobrawl") -> logging.Logger:
    """Return a configured logger with file + console handlers."""
    os.makedirs("logs", exist_ok=True)
    log_file = f"logs/neurobrawl_{datetime.now():%Y%m%d_%H%M%S}.log"

    logger = logging.getLogger(name)
    if logger.hasHandlers():
        return logger
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger
