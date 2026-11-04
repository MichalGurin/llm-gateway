"""Pure-ASGI request-id and distributed-trace context middleware."""

import uuid
from typing import Any


def _header_value(headers: list[tuple[bytes, bytes]] | None, name: str) -> str | None:
    target = name.lower().encode()
    for key, value in headers or []:
        if key.lower() == target:
            try:
                return value.decode("ascii")
            except UnicodeDecodeError:
                return None
    return None


def _trace_id_from_headers(headers: list[tuple[bytes, bytes]] | None) -> str | None:
    traceparent = _header_value(headers, "traceparent")
    if not traceparent:
        return None
    parts = traceparent.split("-")
    if len(parts) != 4 or parts[0].lower() != "00":
        return None
    _, trace_id, parent_id, flags = parts
    if (
        len(trace_id) != 32
        or len(parent_id) != 16
        or len(flags) != 2
        or any(char not in "0123456789abcdefABCDEF" for char in trace_id + parent_id + flags)
        or trace_id == "0" * 32
        or parent_id == "0" * 16
    ):
        return None
    return trace_id


class RequestIDMiddleware:
    """Assigns a unique `x-request-id` and honors `traceparent` trace context."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        request_id: str | None = None
        if scope.get("type") == "http":
            state = dict(scope.get("state") or {})
            request_id = state.get("request_id") or str(uuid.uuid4())
            state["request_id"] = request_id
            state["trace_id"] = state.get("trace_id") or _trace_id_from_headers(scope.get("headers")) or request_id
            scope["state"] = state
            headers = list(scope.get("headers") or [])
            if not any(key.lower() == b"x-request-id" for key, _ in headers):
                headers.append((b"x-request-id", request_id.encode()))
            scope["headers"] = headers

        async def send_wrapper(message: dict[str, Any]) -> None:
            if scope.get("type") == "http" and request_id and message.get("type") == "http.response.start":
                headers = list(message.get("headers") or []) + [(b"x-request-id", request_id.encode())]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_wrapper)
