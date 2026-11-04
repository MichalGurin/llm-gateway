"""Streaming response helpers (SSE multiplexing)."""

import json
from typing import Optional

from app.gateway.models import Usage
from app.gateway.providers import StreamChunk


def content_frame(chunk: StreamChunk, *, response_id: str, created: int, model: str) -> str:
    """Serialize a content delta chunk as an OpenAI chat.completion.chunk SSE frame."""
    frame = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"content": chunk.text}, "finish_reason": None}],
    }
    return f"data: {json.dumps(frame)}\n\n"


def final_frame(*, response_id: str, created: int, model: str, usage: Optional[Usage] = None, finish_reason: str = "stop") -> str:
    """Serialize the terminal chunk (usage + finish_reason) as an SSE frame."""
    frame = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        "usage": usage.model_dump() if usage is not None else None,
    }
    return f"data: {json.dumps(frame)}\n\n"


def done_frame() -> str:
    """Serialize the OpenAI stream termination marker."""
    return "data: [DONE]\n\n"
