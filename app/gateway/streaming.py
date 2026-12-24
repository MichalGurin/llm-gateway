"""Streaming response helpers (SSE multiplexing)."""

import json
from typing import Optional

from app.gateway.models import Usage
from app.gateway.providers import StreamChunk


_DONE_FRAME = "data: [DONE]\n\n"


def _frame_skeleton(*, response_id: str, created: int, model: str, delta: dict, finish_reason: Optional[str]) -> dict:
    frame = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return frame


def content_frame(chunk: StreamChunk, *, response_id: str, created: int, model: str) -> str:
    """Serialize a content delta chunk as an OpenAI chat.completion.chunk SSE frame."""
    frame = _frame_skeleton(response_id=response_id, created=created, model=model, delta={"content": chunk.text}, finish_reason=None)
    return f"data: {json.dumps(frame)}\n\n"


def final_frame(*, response_id: str, created: int, model: str, usage: Optional[Usage] = None, finish_reason: str = "stop") -> str:
    """Serialize the terminal chunk (usage + finish_reason) as an SSE frame."""
    frame = _frame_skeleton(response_id=response_id, created=created, model=model, delta={}, finish_reason=finish_reason)
    frame["usage"] = usage.model_dump() if usage is not None else None
    return f"data: {json.dumps(frame)}\n\n"


def done_frame() -> str:
    """Serialize the OpenAI stream termination marker."""
    return _DONE_FRAME
