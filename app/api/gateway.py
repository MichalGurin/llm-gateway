import json
import time
import uuid
from typing import AsyncIterator

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from app.gateway.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    EmbeddingsResponse,
    EmbeddingRequest,
)
from app.gateway.providers import ProviderError
from app.gateway.service import GatewayService
from app.api.auth import require_api_key

router = APIRouter()


async def _sse_stream(
    service: GatewayService,
    payload: ChatCompletionRequest,
    safe_messages: list[ChatMessage],
) -> AsyncIterator[bytes]:
    """Translate normalized gateway stream chunks into OpenAI SSE frames."""
    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    model = payload.model
    try:
        async for chunk in service.stream_prepared_completion(payload, safe_messages):
            if chunk.type == "content":
                frame = {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": chunk.text}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(frame)}\n\n".encode()
            elif chunk.type == "usage":
                frame = {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                    "usage": chunk.usage.model_dump() if chunk.usage is not None else None,
                }
                yield f"data: {json.dumps(frame)}\n\n".encode()
            elif chunk.type == "done":
                frame = {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(frame)}\n\n".encode()
                yield b"data: [DONE]\n\n"
                return
    except ProviderError:
        error = {"error": {"message": "upstream provider error", "type": "upstream_error"}}
        yield f"data: {json.dumps(error)}\n\n".encode()


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: Request,
    payload: ChatCompletionRequest,
    principal_id: str = Depends(require_api_key),
) -> Response:
    """Reverse-proxy entry point for LLM chat completions."""
    service: GatewayService = request.app.state.gateway
    rate_limit_key = service.build_rate_limit_key(principal_id)
    if payload.stream:
        model = service.resolve_model(payload.model)
        payload.model = model
        safe_messages, _ = await service.prepare_chat_completion(payload, rate_limit_key=rate_limit_key)
        return StreamingResponse(
            _sse_stream(service, payload, safe_messages),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return await service.process_chat_completion(payload, rate_limit_key=rate_limit_key)


@router.post("/embeddings", response_model=EmbeddingsResponse)
async def embeddings(
    request: Request,
    payload: EmbeddingRequest,
    principal_id: str = Depends(require_api_key),
) -> EmbeddingsResponse:
    """Proxy an OpenAI-compatible embedding request through the gateway."""
    service: GatewayService = request.app.state.gateway
    rate_limit_key = service.build_embeddings_rate_limit_key(principal_id)
    return await service.create_embeddings(
        input=payload.input,
        model=payload.model,
        rate_limit_key=rate_limit_key,
    )
