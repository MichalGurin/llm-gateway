"""Test doubles for gateway provider tests."""

from typing import AsyncIterator, Iterator, Optional

from app.gateway.models import ChatMessage
from app.gateway.providers import (
    EmbeddingsProvider,
    EmbeddingsResult,
    LLMProvider,
    LLMResponse,
    ProviderError,
    StreamChunk,
)


class FakeProvider(LLMProvider):
    """Scriptable provider double used to exercise the fallback chain."""

    def __init__(
        self,
        *,
        name: str = "fake",
        response: LLMResponse | None = None,
        error: Exception | None = None,
        chunks: Optional[list[StreamChunk]] = None,
    ) -> None:
        self.name = name
        self.response = response
        self.error = error
        self.chunks = chunks or []
        self.calls = 0
        self.last_messages: list[ChatMessage] = []
        self.last_model: str | None = None
        self.last_max_tokens: int | None = None
        self.last_temperature: float | None = None
        self.last_response_format: dict | None = None

    async def complete(
        self,
        *,
        messages: list[ChatMessage],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout=None,
        response_format: dict | None = None,
    ) -> LLMResponse:
        self.calls += 1
        self.last_messages = messages
        self.last_model = model
        self.last_max_tokens = max_tokens
        self.last_temperature = temperature
        self.last_response_format = response_format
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
        response_format: dict | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self.calls += 1
        self.last_messages = messages
        self.last_model = model
        self.last_max_tokens = max_tokens
        self.last_temperature = temperature
        self.last_response_format = response_format
        if self.error is not None:
            raise self.error
        for chunk in self.chunks:
            yield chunk
        yield StreamChunk(type="done")


class FakeEmbeddingsProvider(EmbeddingsProvider):
    """Scriptable provider double used to exercise the embeddings pipeline."""

    def __init__(
        self,
        *,
        name: str = "fake-embeddings",
        result: EmbeddingsResult | None = None,
        error: ProviderError | None = None,
    ) -> None:
        self.name = name
        self.result = result
        self.error = error
        self.calls = 0
        self.last_input: list[str] = []
        self.last_model: str | None = None

    async def create(
        self,
        *,
        input: list[str],
        model: str | None = None,
        timeout=None,
    ) -> EmbeddingsResult:
        self.calls += 1
        self.last_input = list(input)
        self.last_model = model
        if self.error is not None:
            raise self.error
        if self.result is not None:
            return self.result
        return EmbeddingsResult(
            embeddings=[[0.1, 0.2, 0.3]],
            model=model or "fake-embed",
            provider=self.name,
        )
