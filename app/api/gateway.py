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
from app.gateway.streaming import content_frame, done_frame, final_frame
from app.api.auth import require_api_key
from app.middleware.logging import logger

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
                yield content_frame(chunk, response_id=response_id, created=created, model=model).encode()
            elif chunk.type == "usage":
                yield final_frame(
                    response_id=response_id, created=created, model=model,
                    usage=chunk.usage, finish_reason=None,
                ).encode()
            elif chunk.type == "done":
                yield final_frame(response_id=response_id, created=created, model=model).encode()
                yield done_frame().encode()
                return
    except ProviderError:
        # Expected upstream failure: no error-level logging, but still emit a
        # terminal OpenAI-style error frame followed by the DONE marker.
        error = {"error": {"message": "upstream provider error", "type": "upstream_error"}}
        yield f"data: {json.dumps(error)}\n\n".encode()
        yield b"data: [DONE]\n\n"
        return
    except Exception:
        # Unexpected failure: log internally, but never leak exception details
        # to the client; terminate the SSE stream with an error frame + DONE.
        logger.error("sse_stream_error", exc_info=True)
        error = {"error": {"message": "stream error", "type": "upstream_error"}}
        yield f"data: {json.dumps(error)}\n\n".encode()
        yield b"data: [DONE]\n\n"
        return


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
