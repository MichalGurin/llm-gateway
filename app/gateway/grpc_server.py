"""gRPC server exposing the internal gateway orchestration contract.

proto3 has no presence tracking for plain scalar fields (`int32 max_tokens = 3;
float temperature = 4;` in protos/llm_gateway.proto): an omitted field arrives
as its default (0 / 0.0), indistinguishable from an explicit 0. Consequences,
aligned with the HTTP contract (app/gateway/models.py):

- `max_tokens` is rejected (INVALID_ARGUMENT) when it is 0 or negative — HTTP
  clients get a 422 for the same value. Because 0 is now rejected, omitted
  `max_tokens` (which also arrives as 0) is rejected as well: gRPC clients must
  always send `max_tokens >= 1`. The HTTP API remains the only way to omit it.
- `temperature` of exactly 0.0 is now forwarded upstream: it is indistinguishable
  from unset (proto3 default 0.0) and forwards as 0.0 rather than provider
  default. Explicit temperatures are `0 <= t <= 2` (finite), matching the HTTP
  contract (ge=0, le=2, allow_inf_nan=False).
"""

import ipaddress
import math
from typing import Any

import grpc
from grpc import aio

import llm_gateway_pb2
import llm_gateway_pb2_grpc

from app.gateway.errors import GatewayError
from app.gateway.models import ChatCompletionRequest, ChatMessage
from app.gateway.providers import ProviderError


class GatewayServiceServicer(llm_gateway_pb2_grpc.GatewayServiceServicer):
    """Implements the `llm_gateway.GatewayService` contract on top of GatewayService."""

    def __init__(self, gateway: Any) -> None:
        self.gateway = gateway

    async def ChatCompletion(self, request, context) -> llm_gateway_pb2.ChatResponse:
        metadata = {item.key.lower(): item.value for item in context.invocation_metadata()}
        authorization = metadata.get("authorization", "")
        scheme, separator, supplied_key = authorization.partition(" ")
        if scheme.lower() != "bearer" or not separator:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "missing bearer token")
        principal_id = self.gateway.authenticate_api_key(supplied_key)
        if principal_id is None:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid bearer token")
        if request.max_tokens < 1:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "max_tokens must be positive")
        if not request.messages or any(not message.role for message in request.messages):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "at least one message with a role is required")
        if not math.isfinite(request.temperature) or not 0 <= request.temperature <= 2:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "temperature must be between 0 and 2")
        try:
            response = await self.gateway.process_chat_completion(
                ChatCompletionRequest(
                    messages=[ChatMessage(role=m.role, content=m.content) for m in request.messages],
                    model=request.model or None,
                    max_tokens=request.max_tokens,
                    temperature=float(request.temperature),
                    user=request.user or None,
                    tenant=request.tenant or None,
                ),
                rate_limit_key=self.gateway.build_rate_limit_key(principal_id),
            )
        except GatewayError as exc:
            if exc.status_code == 429:
                status = grpc.StatusCode.RESOURCE_EXHAUSTED
            elif 400 <= exc.status_code < 500:
                status = grpc.StatusCode.INVALID_ARGUMENT
            else:
                status = grpc.StatusCode.INTERNAL
            await context.abort(status, f"{exc.error_code}: {exc.message}")
        except ProviderError as exc:
            status = grpc.StatusCode.UNAVAILABLE if exc.retryable else grpc.StatusCode.INTERNAL
            await context.abort(status, "upstream provider error")
        usage = response.usage
        return llm_gateway_pb2.ChatResponse(
            content=response.choices[0]["message"]["content"],
            model=response.model,
            provider=response.provider,
            usage=llm_gateway_pb2.Usage(
                prompt_tokens=usage.prompt_tokens if usage is not None else 0,
                completion_tokens=usage.completion_tokens if usage is not None else 0,
                total_tokens=usage.total_tokens if usage is not None else 0,
            ),
        )


def _format_bind_address(bind_host: str, port: int) -> str:
    host = f"[{bind_host}]" if ":" in bind_host else bind_host
    return f"{host}:{port}"


async def start_grpc_server(
    gateway: Any,
    port: int = 50051,
    bind_host: str = "127.0.0.1",
    tls_cert_file: str = "",
    tls_key_file: str = "",
) -> "aio.server":
    if not gateway.settings.GATEWAY_API_KEY:
        raise RuntimeError("GATEWAY_API_KEY must be configured before starting gRPC")
    try:
        is_loopback = ipaddress.ip_address(bind_host).is_loopback
    except ValueError as exc:
        raise ValueError("GRPC_BIND_HOST must be an IP address") from exc
    if not is_loopback and not (tls_cert_file and tls_key_file):
        raise RuntimeError("TLS certificate and key are required for non-loopback gRPC binds")
    server = aio.server()
    llm_gateway_pb2_grpc.add_GatewayServiceServicer_to_server(GatewayServiceServicer(gateway), server)
    if tls_cert_file or tls_key_file:
        if not (tls_cert_file and tls_key_file):
            raise RuntimeError("Both gRPC TLS certificate and key must be configured")
        with open(tls_key_file, "rb") as key_file, open(tls_cert_file, "rb") as cert_file:
            credentials = grpc.ssl_server_credentials(((key_file.read(), cert_file.read()),))
        bound = server.add_secure_port(_format_bind_address(bind_host, port), credentials)
    else:
        bound = server.add_insecure_port(_format_bind_address(bind_host, port))
    if bound == 0:
        raise RuntimeError(f"Failed to bind gRPC server to port {port}")
    try:
        await server.start()
    except BaseException:
        await server.stop(grace=0)
        raise
    return server


async def stop_grpc_server(server: "aio.server") -> None:
    await server.stop(grace=2)
