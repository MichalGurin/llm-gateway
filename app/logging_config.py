"""Structured JSON logging configuration for the gateway."""

import logging

from app.middleware.logging import JsonLogFormatter

GATEWAY_LOGGER_NAME = "ai-gateway"


def configure_logging(level: str = "INFO") -> None:
    """Configure the gateway logger to emit single-line JSON logs."""
    logger = logging.getLogger(GATEWAY_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
