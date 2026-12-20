import json

import httpx
import pytest

from app.gateway.models import ChatMessage
from app.gateway.providers import AnthropicProvider, OpenAIProvider, StreamChunk
from app.gateway.routing import FallbackChain
from app.gateway.streaming import content_frame, done_frame, final_frame
from tests.fakes import FakeProvider


def test_content_frame_format() -> None:
    frame = content_frame(
        StreamChunk(type="content", text="Hi"),
        response_id="chatcmpl-1",
        created=123,
        model="test-model",
    )
    assert frame.startswith("data: ")
    assert frame.endswith("\n\n")
    payload = json.loads(frame[len("data: ") :].strip())
    assert payload["id"] == "chatcmpl-1"
    assert payload["object"] == "chat.completion.chunk"
    assert payload["choices"][0]["delta"]["content"] == "Hi"


def test_final_frame_and_done_marker() -> None:
    frame = final_frame(response_id="chatcmpl-1", created=123, model="test-model", usage=None, finish_reason="stop")
    payload = json.loads(frame[len("data: ") :].strip())
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"] is None
    assert done_frame() == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_provider_stream_requests_enable_streaming() -> None:
    request_payloads = []

    async def handler(request: httpx.Request) -> httpx.Response:
        request_payloads.append(json.loads(request.content))
        if request.url.path.endswith("/messages"):
            body = 'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        else:
            body = "data: [DONE]\n\n"
        return httpx.Response(200, text=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    messages = [ChatMessage(role="user", content="hello")]
    providers = [
        OpenAIProvider(client=client, api_key="", base_url="https://test/v1", default_model="test"),
        AnthropicProvider(
            client=client,
            api_key="test",
            base_url="https://test",
            anthropic_version="2023-06-01",
            default_model="test",
        ),
    ]
    try:
        for provider in providers:
            async for _chunk in provider.stream(messages=messages):
                pass
    finally:
        await client.aclose()

    assert len(request_payloads) == 2
    assert all(payload["stream"] is True for payload in request_payloads)
    assert request_payloads[0]["stream_options"]["include_usage"] is True


@pytest.mark.asyncio
async def test_anthropic_stream_reports_combined_usage() -> None:
    body = (
        'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":3}}}\n\n'
        'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"ok"}}\n\n'
        'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":2}}\n\n'
        'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(
        client=client,
        api_key="test",
        base_url="https://test",
        anthropic_version="2023-06-01",
        default_model="test",
    )
    try:
        chunks = [chunk async for chunk in provider.stream(messages=[ChatMessage(role="user", content="hello")])]
    finally:
        await client.aclose()

    usage = next(chunk.usage for chunk in chunks if chunk.type == "usage")
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (3, 2, 5)


@pytest.mark.asyncio
async def test_anthropic_completion_uses_non_streaming_response() -> None:
    request_payloads = []

    async def handler(request: httpx.Request) -> httpx.Response:
        request_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(
        client=client,
        api_key="test",
        base_url="https://test",
        anthropic_version="2023-06-01",
        default_model="test",
    )
    try:
        response = await provider.complete(messages=[ChatMessage(role="user", content="hello")])
    finally:
        await client.aclose()

    assert request_payloads == [{"model": "test", "max_tokens": 1024, "messages": [{"role": "user", "content": "hello"}]}]
    assert response.content == "ok"
    assert response.usage is not None
    assert response.usage.total_tokens == 3


@pytest.mark.asyncio
async def test_streaming_rate_limit_response_fails_over() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    primary = OpenAIProvider(client=client, api_key="", base_url="https://test/v1", default_model="test")
    fallback = FakeProvider(
        name="local",
        chunks=[StreamChunk(type="content", text="fallback response")],
    )
    chain = FallbackChain([primary, fallback])
    try:
        chunks = [
            chunk
            async for chunk in chain.stream(
                messages=[ChatMessage(role="user", content="hello")],
                model="test-model",
            )
        ]
    finally:
        await client.aclose()

    assert "".join(chunk.text for chunk in chunks if chunk.type == "content") == "fallback response"


@pytest.mark.asyncio
async def test_openai_compatible_stream_rejects_truncated_upstream_response() -> None:
    from app.gateway.providers import ProviderError

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='data: {"choices":[]}\n\n')

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIProvider(client=client, api_key="", base_url="https://test/v1", default_model="test")
    try:
        with pytest.raises(ProviderError, match="termination marker"):
            async for _chunk in provider.stream(messages=[ChatMessage(role="user", content="hello")]):
                pass
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_provider_rejects_invalid_json_response() -> None:
    from app.gateway.providers import ProviderError

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIProvider(client=client, api_key="", base_url="https://test/v1", default_model="test")
    try:
        with pytest.raises(ProviderError, match="invalid JSON"):
            await provider.complete(messages=[ChatMessage(role="user", content="hello")])
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_provider_rejects_response_without_completion_choices() -> None:
    from app.gateway.providers import ProviderError

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIProvider(client=client, api_key="", base_url="https://test/v1", default_model="test")
    try:
        with pytest.raises(ProviderError, match="no completion choices"):
            await provider.complete(messages=[ChatMessage(role="user", content="hello")])
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_compatible_provider_sends_configured_bearer_key() -> None:
    observed_headers = []

    async def handler(request: httpx.Request) -> httpx.Response:
        observed_headers.append(request.headers.get("authorization"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIProvider(
        client=client,
        api_key="upstream-test-key",
        base_url="https://test/v1",
        default_model="configured-test-model",
    )
    try:
        await provider.complete(messages=[ChatMessage(role="user", content="hello")])
    finally:
        await client.aclose()

    assert observed_headers == ["Bearer upstream-test-key"]


@pytest.mark.asyncio
async def test_openai_compatible_provider_forwards_response_format_natively() -> None:
    """OpenAI-compatible upstreams receive response_format verbatim in the payload."""
    request_payloads = []

    async def handler(request: httpx.Request) -> httpx.Response:
        request_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIProvider(client=client, api_key="", base_url="https://test/v1", default_model="test")
    response_format = {"type": "json_schema", "schema": {"type": "object", "required": ["name"]}}
    try:
        await provider.complete(
            messages=[ChatMessage(role="user", content="hi")],
            response_format=response_format,
        )
    finally:
        await client.aclose()

    assert request_payloads[0]["response_format"] == response_format


@pytest.mark.asyncio
async def test_anthropic_provider_translates_response_format_to_system_instruction() -> None:
    """Anthropic's API has no response_format: the JSON/Schema constraint is
    conveyed through the system prompt, appended to any existing system text."""
    request_payloads = []

    async def handler(request: httpx.Request) -> httpx.Response:
        request_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 2, "output_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(
        client=client,
        api_key="test",
        base_url="https://test",
        anthropic_version="2023-06-01",
        default_model="test",
    )
    schema = {"type": "object", "required": ["name"]}
    try:
        await provider.complete(
            messages=[
                ChatMessage(role="system", content="You are terse."),
                ChatMessage(role="user", content="hi"),
            ],
            response_format={"type": "json_schema", "schema": schema},
        )
    finally:
        await client.aclose()

    payload = request_payloads[0]
    assert "response_format" not in payload
    assert payload["system"].startswith("You are terse.")
    assert "JSON Schema" in payload["system"]
    assert json.dumps(schema) in payload["system"]
