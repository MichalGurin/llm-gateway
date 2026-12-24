"""Structured ASGI logging middleware with JSON output and full context."""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

from app.config import settings

logger = logging.getLogger("ai-gateway.http")


class JsonLogFormatter(logging.Formatter):
    """Emits single-line JSON log records with the mandatory observability context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "service_name": getattr(record, "service_name", settings.APP_NAME),
            "environment": getattr(record, "environment", settings.ENVIRONMENT),
            "message": record.getMessage(),
            "trace_id": getattr(record, "trace_id", None),
            "request_id": getattr(record, "request_id", None),
            "method": getattr(record, "method", None),
            "path": getattr(record, "path", None),
            "status": getattr(record, "status", None),
            "duration_ms": getattr(record, "duration_ms", None),
        }
        if record.exc_info:
            payload["error"] = {
                "message": record.getMessage(),
                "stacktrace": self.formatException(record.exc_info),
            }
        return json.dumps(payload)


class LoggingMiddleware:
    """Logs method, path, status code and duration for every HTTP exchange."""

    def __init__(self, app: Any) -> None:
        self.app = app
        # Capture service identity from configuration at construction time.
        self.service_name = settings.APP_NAME
        self.environment = settings.ENVIRONMENT

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        started = time.monotonic()
        status_code = 0

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status") or 0)
            await send(message)

        await self.app(scope, receive, send_wrapper)
        elapsed_ms = (time.monotonic() - started) * 1000

        state = scope.get("state") or {}
        logger.info(
            "http_request_completed",
            extra={
                "service_name": self.service_name,
                "environment": self.environment,
                "method": scope.get("method", ""),
                "path": scope.get("path", ""),
                "status": status_code,
                "duration_ms": round(elapsed_ms, 3),
                "trace_id": state.get("trace_id"),
                "request_id": state.get("request_id"),
            },
        )
