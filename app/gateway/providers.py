"""Upstream LLM provider adapters (OpenAI / Anthropic / local-vLLM)."""

import json
from dataclasses import dataclass
from typing import AsyncIterator, Optional

import httpx

from app.config import Settings
from app.gateway.models import ChatMessage, Usage
from app.gateway.validation import json_format_instruction


RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class ProviderError(Exception):
    """Raised when an upstream provider invocation fails."""

    def __init__(self, provider: str, status_code: Optional[int], message: str, retryable: bool = True) -> None:
        super().__init__(f"provider {provider}: {message}")
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


@dataclass
class LLMResponse:
    """Normalized LLM completion response."""

    content: str
    model: str
    provider: str
    usage: Optional[Usage] = None


@dataclass
class StreamChunk:
    """Normalized streaming chunk yielded by provider stream generators."""

    type: str  # "content" | "usage" | "error" | "done"
    text: str = ""
    usage: Optional[Usage] = None
    error: Optional[str] = None


@dataclass
class EmbeddingsResult:
    """Normalized embedding response."""

    embeddings: list[list[float]]
    model: str
    provider: str
    usage: Optional[Usage] = None


class LLMProvider:
    """Base provider interface implemented by OpenAI, Anthropic and local adapters."""

    name: str = "unknown"

    async def health_check(self, *, timeout: Optional[httpx.Timeout] = None) -> bool:
        """Return whether the provider's API is reachable and accepts its credentials."""
        return False

    async def complete(
        self,
        *,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        raise NotImplementedError(f"Provider {self.name} is not implemented yet")

    def stream(
        self,
        *,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ) -> AsyncIterator[StreamChunk]:
        raise NotImplementedError(f"Provider {self.name} streaming is not implemented yet")


def create_http_client(settings: Settings) -> httpx.AsyncClient:
    """Shared HTTP client with explicit, bounded timeouts for upstream calls."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=2.0,
            read=float(settings.REQUEST_TIMEOUT_SECONDS),
            write=2.0,
            pool=5.0,
        )
    )


def _json_object(response: httpx.Response, provider: str) -> dict:
    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError(provider, response.status_code, "upstream returned invalid JSON") from exc
    if not isinstance(data, dict):
        raise ProviderError(provider, response.status_code, "upstream returned an invalid response")
    return data


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI-compatible provider (OpenAI + local open-source models via vLLM)."""

    name: str = "openai_compatible"

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        api_key: str,
        base_url: str,
        default_model: str,
        provider_name: str,
    ) -> None:
        self.client = client
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.provider_name = provider_name
        self._auth_headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _payload(
        self,
        messages: list[ChatMessage],
        model: str,
        max_tokens: Optional[int],
        temperature: Optional[float],
        response_format: Optional[dict] = None,
    ) -> dict:
        payload: dict = {"model": model, "messages": [{"role": m.role, "content": m.content} for m in messages]}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            # OpenAI and OpenAI-compatible servers (e.g. vLLM guided decoding)
            # accept response_format natively; enforce JSON/Schema upstream too.
            payload["response_format"] = response_format
        return payload

    async def health_check(self, *, timeout: Optional[httpx.Timeout] = None) -> bool:
        response = await self.client.get(
            f"{self.base_url}/models",
            headers=self._auth_headers,
            timeout=timeout,
        )
        return response.is_success

    async def complete(
        self,
        *,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        model = model or self.default_model
        payload = self._payload(messages, model, max_tokens, temperature, response_format)
        response = await self.client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=self._auth_headers,
            timeout=timeout,
        )
        if response.status_code >= 400:
            raise ProviderError(
                self.provider_name,
                response.status_code,
                f"upstream returned {response.status_code}: {response.text[:200]}",
                retryable=response.status_code in RETRYABLE_STATUS_CODES or response.status_code >= 500,
            )
        data = _json_object(response, self.provider_name)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderError(self.provider_name, response.status_code, "upstream returned no completion choices")
        message = choices[0].get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ProviderError(self.provider_name, response.status_code, "upstream returned invalid completion content")
        content = message["content"]
        usage_data = data.get("usage") or {}
        if not isinstance(usage_data, dict):
            raise ProviderError(self.provider_name, response.status_code, "upstream returned invalid usage data")
        try:
            usage = Usage(
                prompt_tokens=int(usage_data.get("prompt_tokens") or 0),
                completion_tokens=int(usage_data.get("completion_tokens") or 0),
                total_tokens=int(usage_data.get("total_tokens") or 0),
            )
        except (TypeError, ValueError) as exc:
            raise ProviderError(self.provider_name, response.status_code, "upstream returned invalid usage data") from exc
        return LLMResponse(
            content=content,
            model=model,
            provider=self.provider_name,
            usage=usage,
        )

    def stream(
        self,
        *,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ) -> AsyncIterator[StreamChunk]:
        async def _generate() -> AsyncIterator[StreamChunk]:
            stream_model = model or self.default_model
            payload = self._payload(messages, stream_model, max_tokens, temperature, response_format)
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
            async with self.client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._auth_headers,
                timeout=timeout,
            ) as response:
                if response.status_code >= 400:
                    error_body = (await response.aread()).decode(errors="replace")[:200]
                    raise ProviderError(
                        self.provider_name,
                        response.status_code,
                        f"upstream returned {response.status_code}: {error_body}",
                        retryable=response.status_code in RETRYABLE_STATUS_CODES or response.status_code >= 500,
                    )
                received_done = False
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        received_done = True
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise ProviderError(
                            self.provider_name,
                            response.status_code,
                            "upstream returned invalid stream data",
                        ) from exc
                    if not isinstance(obj, dict):
                        raise ProviderError(
                            self.provider_name,
                            response.status_code,
                            "upstream returned invalid stream data",
                        )
                    choices = obj.get("choices") or []
                    if not isinstance(choices, list):
                        raise ProviderError(
                            self.provider_name,
                            response.status_code,
                            "upstream returned invalid stream data",
                        )
                    if choices:
                        delta = choices[0].get("delta") or {}
                        text = delta.get("content")
                        if text:
                            yield StreamChunk(type="content", text=text)
                    usage_data = obj.get("usage")
                    if usage_data:
                        if not isinstance(usage_data, dict):
                            raise ProviderError(
                                self.provider_name,
                                response.status_code,
                                "upstream returned invalid usage data",
                            )
                        try:
                            usage = Usage(
                                prompt_tokens=int(usage_data.get("prompt_tokens") or 0),
                                completion_tokens=int(usage_data.get("completion_tokens") or 0),
                                total_tokens=int(usage_data.get("total_tokens") or 0),
                            )
                        except (TypeError, ValueError) as exc:
                            raise ProviderError(
                                self.provider_name,
                                response.status_code,
                                "upstream returned invalid usage data",
                            ) from exc
                        yield StreamChunk(
                            type="usage",
                            usage=usage,
                        )
                if not received_done:
                    raise ProviderError(
                        self.provider_name,
                        response.status_code,
                        "upstream stream ended without a termination marker",
                    )
            yield StreamChunk(type="done")

        return _generate()


class OpenAIProvider(OpenAICompatibleProvider):
    """Provider adapter for OpenAI."""

    def __init__(self, *, client: httpx.AsyncClient, api_key: str, base_url: str, default_model: str, timeout: Optional[httpx.Timeout] = None) -> None:
        super().__init__(
            client=client,
            api_key=api_key,
            base_url=base_url,
            default_model=default_model,
            provider_name="openai",
        )
        self.timeout = timeout


class AnthropicProvider(LLMProvider):
    """Provider adapter for Anthropic (POST /v1/messages with SSE streaming)."""

    name = "anthropic"

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        api_key: str,
        base_url: str,
        anthropic_version: str,
        default_model: str,
        timeout: Optional[httpx.Timeout] = None,
    ) -> None:
        self.client = client
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.anthropic_version = anthropic_version
        self.default_model = default_model
        self.timeout = timeout
        self._health_headers = {"x-api-key": self.api_key, "anthropic-version": self.anthropic_version}
        self._post_headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }

    async def health_check(self, *, timeout: Optional[httpx.Timeout] = None) -> bool:
        response = await self.client.get(
            f"{self.base_url}/v1/models",
            headers=self._health_headers,
            timeout=timeout,
        )
        return response.is_success

    async def complete(
        self,
        *,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        model = model or self.default_model
        filtered: list[dict] = []
        system_parts: list[str] = []
        for m in messages:
            if m.role == "system":
                system_parts.append(m.content or "")
            else:
                filtered.append({"role": m.role, "content": m.content})
        system_text = "\n".join(system_parts)
        payload: dict = {
            "model": model,
            "max_tokens": max_tokens or 1024,
            "messages": filtered,
        }
        # The Anthropic Messages API has no response_format parameter; convey the
        # JSON/Schema constraint through the system prompt instead.
        instruction = json_format_instruction(response_format)
        if instruction:
            system_text = f"{system_text}\n\n{instruction}" if system_text else instruction
        if system_text:
            payload["system"] = system_text
        if temperature is not None:
            payload["temperature"] = temperature
        response = await self.client.post(
            f"{self.base_url}/v1/messages",
            json=payload,
            headers=self._post_headers,
            timeout=timeout,
        )
        if response.status_code >= 400:
            raise ProviderError(
                self.name,
                response.status_code,
                f"upstream returned {response.status_code}: {response.text[:200]}",
                retryable=response.status_code in RETRYABLE_STATUS_CODES or response.status_code >= 500,
            )
        data = _json_object(response, self.name)
        content = ""
        content_blocks = data.get("content")
        if not isinstance(content_blocks, list):
            raise ProviderError(self.name, response.status_code, "upstream returned invalid content data")
        for block in content_blocks:
            if not isinstance(block, dict):
                raise ProviderError(self.name, response.status_code, "upstream returned invalid content data")
            if block.get("type") == "text":
                text = block.get("text")
                if not isinstance(text, str):
                    raise ProviderError(self.name, response.status_code, "upstream returned invalid content data")
                content += text
        usage_data = data.get("usage") or {}
        if not isinstance(usage_data, dict):
            raise ProviderError(self.name, response.status_code, "upstream returned invalid usage data")
        try:
            input_tokens = int(usage_data.get("input_tokens") or 0)
            output_tokens = int(usage_data.get("output_tokens") or 0)
        except (TypeError, ValueError) as exc:
            raise ProviderError(self.name, response.status_code, "upstream returned invalid usage data") from exc
        return LLMResponse(
            content=content,
            model=model,
            provider=self.name,
            usage=Usage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )

    def stream(
        self,
        *,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ) -> AsyncIterator[StreamChunk]:
        async def _generate() -> AsyncIterator[StreamChunk]:
            stream_model = model or self.default_model
            filtered: list[dict] = []
            system_parts: list[str] = []
            for m in messages:
                if m.role == "system":
                    system_parts.append(m.content or "")
                else:
                    filtered.append({"role": m.role, "content": m.content})
            system_text = "\n".join(system_parts)
            payload = {
                "model": stream_model,
                "max_tokens": max_tokens or 1024,
                "messages": filtered,
            }
            instruction = json_format_instruction(response_format)
            if instruction:
                system_text = f"{system_text}\n\n{instruction}" if system_text else instruction
            if system_text:
                payload["system"] = system_text
            if temperature is not None:
                payload["temperature"] = temperature
            payload["stream"] = True
            async with self.client.stream(
                "POST",
                f"{self.base_url}/v1/messages",
                json=payload,
                headers=self._post_headers,
                timeout=timeout,
            ) as response:
                if response.status_code >= 400:
                    error_body = (await response.aread()).decode(errors="replace")[:200]
                    raise ProviderError(
                        self.name,
                        response.status_code,
                        f"upstream returned {response.status_code}: {error_body}",
                        retryable=response.status_code in RETRYABLE_STATUS_CODES or response.status_code >= 500,
                    )
                event_name: Optional[str] = None
                input_tokens = 0
                received_message_stop = False
                async for line in response.aiter_lines():
                    line = line.strip()
                    if line.startswith("event:"):
                        event_name = line[len("event:") :].strip()
                    elif line.startswith("data:") and event_name:
                        data_str = line[len("data:") :].strip()
                        if not data_str:
                            continue
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        event_type = event.get("type") or event_name
                        if event_type == "message_start" or event.get("type") == "message_start":
                            usage = event.get("message", {}).get("usage") or {}
                            input_tokens = int(usage.get("input_tokens") or 0)
                        elif event.get("type") == "content_block_delta":
                            delta = event.get("delta") or {}
                            if delta.get("type") == "text_delta" and delta.get("text"):
                                yield StreamChunk(type="content", text=delta["text"])
                        elif event.get("type") == "message_delta":
                            usage = event.get("usage") or {}
                            output_tokens = int(usage.get("output_tokens") or 0)
                            yield StreamChunk(
                                type="usage",
                                usage=Usage(
                                    prompt_tokens=input_tokens,
                                    completion_tokens=output_tokens,
                                    total_tokens=input_tokens + output_tokens,
                                ),
                            )
                        elif event.get("type") == "error":
                            raise ProviderError(
                                self.name,
                                None,
                                f"upstream stream error: {event.get('error')}",
                                retryable=True,
                            )
                        elif event_type == "message_stop":
                            received_message_stop = True
                        event_name = None
                if not received_message_stop:
                    raise ProviderError(
                        self.name,
                        response.status_code,
                        "upstream stream ended without a message_stop event",
                    )
            yield StreamChunk(type="done")

        return _generate()


class LocalProvider(OpenAICompatibleProvider):
    """Provider adapter for local open-source models served via vLLM (OpenAI-compatible)."""

    def __init__(self, *, client: httpx.AsyncClient, base_url: str, default_model: str, timeout: Optional[httpx.Timeout] = None) -> None:
        super().__init__(
            client=client,
            api_key="",
            base_url=base_url,
            default_model=default_model,
            provider_name="local",
        )
        self.timeout = timeout


class EmbeddingsProvider:
    """OpenAI-compatible embeddings provider contract (/embeddings passthrough)."""

    name: str = "embeddings"

    async def health_check(self, *, timeout: Optional[httpx.Timeout] = None) -> bool:
        """Return whether the embeddings endpoint is reachable and accepts credentials."""
        return False

    async def create(
        self,
        *,
        input: list[str],
        model: Optional[str] = None,
        timeout: Optional[httpx.Timeout] = None,
    ) -> EmbeddingsResult:
        """Embed a batch of texts and return normalized vectors."""
        raise NotImplementedError(f"Provider {self.name} embeddings are not implemented yet")


class OpenAIEmbeddingsProvider(EmbeddingsProvider):
    """Provider adapter for OpenAI-compatible embedding endpoints (POST /embeddings)."""

    name: str = "openai_compatible"

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        api_key: str,
        base_url: str,
        default_model: str,
        timeout: Optional[httpx.Timeout] = None,
        provider_name: str = "openai",
    ) -> None:
        self.client = client
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.provider_name = provider_name
        self.timeout = timeout
        self._auth_headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def health_check(self, *, timeout: Optional[httpx.Timeout] = None) -> bool:
        response = await self.client.get(
            f"{self.base_url}/models",
            headers=self._auth_headers,
            timeout=timeout,
        )
        return response.is_success

    async def create(
        self,
        *,
        input: list[str],
        model: Optional[str] = None,
        timeout: Optional[httpx.Timeout] = None,
    ) -> EmbeddingsResult:
        embeddings_model = model or self.default_model
        response = await self.client.post(
            f"{self.base_url}/embeddings",
            json={"model": embeddings_model, "input": input},
            headers=self._auth_headers,
            timeout=timeout or self.timeout,
        )
        if response.status_code >= 400:
            raise ProviderError(
                self.provider_name,
                response.status_code,
                f"embeddings upstream returned {response.status_code}: {response.text[:200]}",
                retryable=response.status_code in RETRYABLE_STATUS_CODES or response.status_code >= 500,
            )
        data = _json_object(response, self.provider_name)
        embeddings_data = data.get("data")
        if not isinstance(embeddings_data, list) or not embeddings_data:
            raise ProviderError(self.provider_name, response.status_code, "embeddings upstream returned no data")
        embeddings: list[list[float]] = []
        for item in embeddings_data:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise ProviderError(self.provider_name, response.status_code, "embeddings upstream returned invalid embeddings")
            embeddings.append([float(value) for value in item["embedding"]])
        usage_data = data.get("usage") or {}
        if not isinstance(usage_data, dict):
            raise ProviderError(self.provider_name, response.status_code, "embeddings upstream returned invalid usage data")
        try:
            prompt_tokens = int(usage_data.get("prompt_tokens") or 0)
            total_tokens = int(usage_data.get("total_tokens") or 0)
        except (TypeError, ValueError) as exc:
            raise ProviderError(self.provider_name, response.status_code, "embeddings upstream returned invalid usage data") from exc
        return EmbeddingsResult(
            embeddings=embeddings,
            model=embeddings_model,
            provider=self.provider_name,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                total_tokens=total_tokens,
            ),
        )
