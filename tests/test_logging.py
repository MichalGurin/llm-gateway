"""Tests for the structured logging middleware and JSON log formatter.

Verifies that service_name / environment come from the configured Settings
(not hardcoded strings) and that the JSON payload shape is preserved.
"""

import json
import logging
from typing import Any

import pytest

import app.middleware.logging as logging_middleware_module
from app.middleware.logging import JsonLogFormatter, LoggingMiddleware


class FakeSettings:
    """Minimal stand-in for app.config.Settings exposing only what is read."""

    def __init__(self) -> None:
        self.APP_NAME = "test-service-under-test"
        self.ENVIRONMENT = "staging"


async def test_logging_middleware_captures_service_identity_from_settings(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeSettings()
    monkeypatch.setattr(logging_middleware_module, "settings", fake)

    async def fake_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"ok"})

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        pass

    scope: dict[str, Any] = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "state": {"trace_id": "trace-1", "request_id": "req-1"},
    }

    with caplog.at_level(logging.INFO, logger=logging_middleware_module.logger.name):
        middleware = LoggingMiddleware(fake_app)
        await middleware(scope, receive, send)

    assert caplog.records, "middleware did not emit a log record"
    record = caplog.records[-1]
    assert record.service_name == fake.APP_NAME
    assert record.environment == fake.ENVIRONMENT
    # Guards against the previous hardcoded values creeping back in.
    assert record.service_name != "ai-quality-gateway"
    assert record.environment != "dev"
    assert record.method == "POST"
    assert record.path == "/v1/chat/completions"
    assert record.status == 200


def test_json_log_formatter_uses_settings_for_records_without_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeSettings()
    monkeypatch.setattr(logging_middleware_module, "settings", fake)

    record = logging.LogRecord(
        name="some.other.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello",
        args=(),
        exc_info=None,
    )
    payload = json.loads(JsonLogFormatter().format(record))

    assert payload["service_name"] == fake.APP_NAME
    assert payload["environment"] == fake.ENVIRONMENT
    assert payload["message"] == "hello"
    # JSON payload shape unchanged: same keys as before the fix.
    assert set(payload) == {
        "timestamp",
        "level",
        "service_name",
        "environment",
        "message",
        "trace_id",
        "request_id",
        "method",
        "path",
        "status",
        "duration_ms",
    }


def test_json_log_formatter_prefers_record_context(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeSettings()
    monkeypatch.setattr(logging_middleware_module, "settings", fake)

    record = logging.LogRecord(
        name="ai-gateway.http",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="http_request_completed",
        args=(),
        exc_info=None,
    )
    record.service_name = "override-service"  # type: ignore[attr-defined]
    record.environment = "production"  # type: ignore[attr-defined]
    payload = json.loads(JsonLogFormatter().format(record))

    assert payload["service_name"] == "override-service"
    assert payload["environment"] == "production"