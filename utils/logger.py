from __future__ import annotations

import logging


def setup_logger(name: str = "industrial_ad", level: int = logging.INFO) -> logging.Logger:
    """创建简洁日志器。"""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger

