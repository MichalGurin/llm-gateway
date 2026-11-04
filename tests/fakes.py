"""Test doubles for gateway provider tests."""

from typing import AsyncIterator, Iterator, Optional

from app.gateway.models import ChatMessage
from app.gateway.providers import LLMProvider, LLMResponse, ProviderError, StreamChunk


class FakeProvider(LLMProvider):
    """Scriptable provider double used to exercise the fallback chain."""

    def __init__(
        self,
        *,
        name: str = "fake",
        response: LLMResponse | None = None,
        error: ProviderError | None = None,
        chunks: Optional[list[StreamChunk]] = None,
    ) -> None:
        self.name = name
        self.response = response
        self.error = error
        self.chunks = chunks or []
        self.calls = 0
        self.last_messages: list[ChatMessage] = []
        self.last_model: str | None = None

    async def complete(
        self,
        *,
        messages: list[ChatMessage],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout=None,
    ) -> LLMResponse:
        self.calls += 1
        self.last_messages = messages
        self.last_model = model
        if self.error is not None:
            raise self.error
        return self.response

    async def stream(
        self,
        *,
        messages: list[ChatMessage],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout=None,
    ) -> AsyncIterator[StreamChunk]:
        self.calls += 1
        self.last_messages = messages
        self.last_model = model
        if self.error is not None:
            raise self.error
        for chunk in self.chunks:
            yield chunk
        yield StreamChunk(type="done")
