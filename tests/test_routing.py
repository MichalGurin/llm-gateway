import httpx
import pytest

from app.gateway import metrics
from app.gateway.models import ChatMessage
from app.gateway.providers import LLMResponse, ProviderError, StreamChunk
from app.gateway.routing import FallbackChain
from app.gateway.service import GatewayService
from tests.fakes import FakeProvider


class HealthCheckedProvider(FakeProvider):
    def __init__(self, *, name: str, available: bool) -> None:
        super().__init__(name=name)
        self.available = available

    async def health_check(self, *, timeout=None) -> bool:
        return self.available


async def test_llm_availability_accepts_any_healthy_provider() -> None:
    from app.config import Settings

    service = GatewayService(Settings(RATE_LIMIT_ENABLED=False))
    service.fallback_chain = FallbackChain(
        [
            HealthCheckedProvider(name="openai", available=False),
            HealthCheckedProvider(name="local", available=True),
        ]
    )
    try:
        assert await service.check_llm_availability()
    finally:
        await service.close()


async def test_llm_availability_is_false_when_all_providers_are_unavailable() -> None:
    from app.config import Settings

    service = GatewayService(Settings(RATE_LIMIT_ENABLED=False))
    service.fallback_chain = FallbackChain(
        [HealthCheckedProvider(name="local", available=False)]
    )
    try:
        assert not await service.check_llm_availability()
    finally:
        await service.close()


async def test_returns_response_from_healthy_provider() -> None:
    ok = FakeProvider(name="openai", response=LLMResponse(content="hello from provider", model="m", provider="openai"))
    chain = FallbackChain([ok])
    response = await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="m")
    assert response.content == "hello from provider"
    assert ok.calls == 1


async def test_configured_model_routes_to_its_provider() -> None:
    remote = FakeProvider(
        name="openai",
        response=LLMResponse(content="remote response", model="remote-model-v2", provider="openai"),
    )
    local = FakeProvider(
        name="local",
        response=LLMResponse(content="local response", model="self-hosted-model", provider="local"),
    )
    chain = FallbackChain(
        [remote, local],
        default_provider="local",
        provider_models={"openai": "remote-model-v2", "local": "self-hosted-model"},
    )

    response = await chain.execute(
        messages=[ChatMessage(role="user", content="hi")],
        model="remote-model-v2",
    )

    assert response.provider == "openai"
    assert remote.last_model == "remote-model-v2"
    assert local.calls == 0


async def test_remote_fallback_uses_configured_local_model() -> None:
    remote = FakeProvider(
        name="openai",
        error=ProviderError(provider="openai", status_code=503, message="unavailable", retryable=True),
    )
    local = FakeProvider(
        name="local",
        response=LLMResponse(content="local response", model="self-hosted-model", provider="local"),
    )
    chain = FallbackChain(
        [remote, local],
        default_provider="local",
        provider_models={"openai": "remote-model-v2", "local": "self-hosted-model"},
    )

    await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="remote-model-v2")

    assert remote.last_model == "remote-model-v2"
    assert local.last_model == "self-hosted-model"


async def test_falls_over_on_retryable_error() -> None:
    failing = FakeProvider(name="openai", error=ProviderError(provider="openai", status_code=429, message="rate limited", retryable=True))
    fallback = FakeProvider(name="local", response=LLMResponse(content="hello from fallback", model="m", provider="local"))
    chain = FallbackChain([failing, fallback], default_provider="openai")
    response = await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="test-model")
    assert response.content == "hello from fallback"
    assert failing.calls == 1
    assert fallback.calls == 1


async def test_no_fallback_on_non_retryable_error() -> None:
    failing = FakeProvider(name="openai", error=ProviderError(provider="openai", status_code=400, message="bad request", retryable=False))
    chain = FallbackChain([failing])
    with pytest.raises(ProviderError):
        await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="m")
    assert failing.calls == 1


async def test_falls_over_on_transport_error() -> None:
    class UnavailableProvider(FakeProvider):
        async def complete(self, **kwargs):
            self.calls += 1
            raise httpx.ConnectError("connection refused")

    failing = UnavailableProvider(name="openai")
    fallback = FakeProvider(name="local", response=LLMResponse(content="fallback", model="m", provider="local"))
    chain = FallbackChain([failing, fallback], default_provider="openai")
    response = await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="test-model")
    assert response.content == "fallback"
    assert failing.calls == 1
    assert fallback.calls == 1


async def test_stream_fails_over_before_content() -> None:
    failing = FakeProvider(name="openai", error=ProviderError(provider="openai", status_code=503, message="upstream down", retryable=True))
    fallback = FakeProvider(
        name="local",
        chunks=[StreamChunk(type="content", text="hello "), StreamChunk(type="content", text="world"), StreamChunk(type="done")],
    )
    chain = FallbackChain([failing, fallback], default_provider="openai")
    chunks = [chunk async for chunk in chain.stream(messages=[ChatMessage(role="user", content="hi")], model="test-model")]
    assert chunks[-1].type == "done"
    assert "".join(chunk.text for chunk in chunks if chunk.type == "content") == "hello world"
    assert metrics.FALLBACKS.labels(from_provider="openai", to_provider="local")._value.get() >= 1


async def test_stream_mid_content_error_is_terminal() -> None:
    class ExplodingStreamProvider(FakeProvider):
        async def stream(self, **kwargs):
            yield StreamChunk(type="content", text="partial ")
            raise ProviderError(provider=self.name, status_code=500, message="boom mid-stream", retryable=True)

    bad = ExplodingStreamProvider(name="openai")
    good = FakeProvider(name="local", chunks=[StreamChunk(type="content", text="fine"), StreamChunk(type="done")])
    chain = FallbackChain([bad, good], default_provider="openai")
    with pytest.raises(ProviderError):
        async for _chunk in chain.stream(messages=[ChatMessage(role="user", content="hi")], model="test-model"):
            pass
