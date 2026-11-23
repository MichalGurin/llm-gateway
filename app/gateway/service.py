"""Core gateway orchestration: safety evaluation, token budgeting and routing."""

import asyncio
import hashlib
import hmac
import time
import uuid
from typing import AsyncIterator, Optional, Union

import httpx
from redis.asyncio import Redis

from app.config import Settings
from app.gateway import metrics
from app.gateway.budget import DailyBudget, InMemoryTokenBucket, TokenBucket, estimate_tokens
from app.gateway.errors import InvalidRequestError, RateLimitError, SafetyBlockedError
from app.gateway.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    EmbeddingsResponse,
    Usage,
)
from app.gateway.providers import (
    AnthropicProvider,
    EmbeddingsProvider,
    EmbeddingsResult,
    LLMProvider,
    LLMResponse,
    LocalProvider,
    OpenAIEmbeddingsProvider,
    OpenAIProvider,
    ProviderError,
    StreamChunk,
    create_http_client,
)
from app.gateway.routing import FallbackChain
from app.gateway.safety import SafetyService


class GatewayService:
    """Coordinates the safety gate, token budgeting and upstream routing."""

    def __init__(
        self,
        settings: Settings,
        bucket: TokenBucket | None = None,
        fallback_chain: FallbackChain | None = None,
    ) -> None:
        self.settings = settings
        self.http_client = create_http_client(settings)
        self.redis_client = (
            Redis.from_url(settings.REDIS_URL, socket_connect_timeout=0.2, socket_timeout=1.0)
            if settings.RATE_LIMIT_ENABLED
            else None
        )
        self.safety = SafetyService(
            safety_enabled=settings.SAFETY_ENABLED,
            redact_pii=settings.SAFETY_REDACT_PII,
            block_injections=settings.SAFETY_BLOCK_INJECTIONS,
            placeholder=settings.SAFETY_PLACEHOLDER,
        )
        self.bucket = bucket or TokenBucket(
            redis_client=self.redis_client,
            fallback=InMemoryTokenBucket(),
        )
        self.daily_budget = DailyBudget(
            settings.DAILY_TOKEN_BUDGET,
            redis_client=self.redis_client,
        )
        self.fallback_chain = fallback_chain or self._build_default_chain()
        self.embeddings_provider = self._build_embeddings_provider()

    def _build_embeddings_provider(self) -> EmbeddingsProvider:
        """Build the OpenAI-compatible embeddings provider (OpenAI or local)."""
        timeout = httpx.Timeout(connect=2.0, read=float(self.settings.REQUEST_TIMEOUT_SECONDS), write=2.0, pool=5.0)
        if self.settings.OPENAI_API_KEY:
            return OpenAIEmbeddingsProvider(
                client=self.http_client,
                api_key=self.settings.OPENAI_API_KEY,
                base_url=self.settings.OPENAI_BASE_URL,
                default_model=self.settings.OPENAI_DEFAULT_MODEL or "text-embedding-3-small",
                timeout=timeout,
                provider_name="openai",
            )
        return OpenAIEmbeddingsProvider(
            client=self.http_client,
            api_key="",
            base_url=self.settings.LOCAL_BASE_URL,
            default_model=self.settings.LOCAL_MODEL,
            timeout=timeout,
            provider_name="local",
        )

    def _build_default_chain(self) -> FallbackChain:
        client = self.http_client
        timeout = httpx.Timeout(connect=2.0, read=float(self.settings.REQUEST_TIMEOUT_SECONDS), write=2.0, pool=5.0)
        providers: list[LLMProvider] = []
        if self.settings.OPENAI_API_KEY:
            providers.append(
                OpenAIProvider(
                    client=client,
                    api_key=self.settings.OPENAI_API_KEY,
                    base_url=self.settings.OPENAI_BASE_URL,
                    default_model=self.settings.OPENAI_DEFAULT_MODEL,
                    timeout=timeout,
                )
            )
        if self.settings.ANTHROPIC_API_KEY:
            providers.append(
                AnthropicProvider(
                    client=client,
                    api_key=self.settings.ANTHROPIC_API_KEY,
                    base_url=self.settings.ANTHROPIC_BASE_URL,
                    anthropic_version=self.settings.ANTHROPIC_VERSION,
                    default_model=self.settings.ANTHROPIC_DEFAULT_MODEL,
                    timeout=timeout,
                )
            )
        providers.append(
            LocalProvider(
                client=client,
                base_url=self.settings.LOCAL_BASE_URL,
                default_model=self.settings.LOCAL_MODEL,
                timeout=timeout,
            )
        )
        provider_models = {
            provider.name: provider.default_model
            for provider in providers
            if getattr(provider, "default_model", "")
        }
        return FallbackChain(
            providers,
            default_provider=self.settings.DEFAULT_PROVIDER,
            provider_models=provider_models,
        )

    def resolve_model(self, requested_model: str | None = None) -> str:
        if requested_model:
            return requested_model
        configured_models = {
            "openai": self.settings.OPENAI_DEFAULT_MODEL,
            "anthropic": self.settings.ANTHROPIC_DEFAULT_MODEL,
            "local": self.settings.LOCAL_MODEL,
        }
        return configured_models.get(self.settings.DEFAULT_PROVIDER) or self.settings.LOCAL_MODEL

    def authenticate_api_key(self, supplied_key: str | None) -> str | None:
        configured_key = self.settings.GATEWAY_API_KEY
        if not configured_key or not supplied_key:
            return None
        if not supplied_key.isascii() or not hmac.compare_digest(
            configured_key.encode("ascii"),
            supplied_key.encode("ascii"),
        ):
            return None
        return hashlib.sha256(configured_key.encode("ascii")).hexdigest()

    async def check_llm_availability(self) -> bool:
        """Check whether at least one configured provider can accept requests."""
        timeout = httpx.Timeout(connect=2.0, read=2.0, write=2.0, pool=2.0)

        async def provider_is_available(provider: LLMProvider) -> bool:
            try:
                return await provider.health_check(timeout=timeout)
            except httpx.RequestError:
                return False

        providers = list(self.fallback_chain.providers_by_name.values())
        if not providers:
            return False
        availability = await asyncio.gather(*(provider_is_available(provider) for provider in providers))
        return any(availability)

    async def close(self) -> None:
        try:
            await self.http_client.aclose()
        finally:
            if self.redis_client is not None:
                await self.redis_client.aclose()

    async def _authorize(
        self,
        payload: ChatCompletionRequest,
        *,
        rate_limit_key: str | None,
    ) -> tuple[list[ChatMessage], int]:
        """Run safety evaluation + token budgeting gate; return safe messages and estimated tokens."""
        completion_tokens = payload.max_tokens or self.settings.DEFAULT_MAX_COMPLETION_TOKENS
        if completion_tokens > self.settings.MAX_COMPLETION_TOKENS:
            raise InvalidRequestError(
                f"max_tokens exceeds the configured limit of {self.settings.MAX_COMPLETION_TOKENS}"
            )
        payload.max_tokens = completion_tokens
        decision = self.safety.evaluate(payload.messages)
        for pii_type in decision.redactions:
            metrics.SAFETY_REDACTIONS.labels(pii_type=pii_type).inc()
        if not decision.allowed:
            metrics.SAFETY_BLOCKS.labels(reason=decision.reason or "unsafe_content").inc()
            raise SafetyBlockedError(
                f"safety_blocked: {decision.reason or 'unsafe_content'}",
                reason=decision.reason or "unsafe_content",
                risk_score=decision.risk_score,
                redactions=decision.redactions,
            )
        key = rate_limit_key or self._default_rate_limit_key(payload)
        estimated = estimate_tokens([m.content or "" for m in decision.messages])
        reserved_tokens = estimated + completion_tokens
        if self.settings.RATE_LIMIT_ENABLED:
            granted = await self.bucket.try_acquire(
                key=key,
                needed=reserved_tokens,
                capacity=self.settings.TOKEN_BUCKET_CAPACITY,
                refill_per_sec=self.settings.TOKEN_REFILL_PER_SEC,
            )
            if not granted or not await self.daily_budget.try_consume(key, reserved_tokens):
                metrics.RATE_LIMITS.inc()
                raise RateLimitError(f"token budget exhausted for rate limit key {key}")
        return decision.messages, estimated

    async def prepare_chat_completion(
        self,
        payload: ChatCompletionRequest,
        *,
        rate_limit_key: str | None = None,
    ) -> tuple[list[ChatMessage], int]:
        return await self._authorize(payload, rate_limit_key=rate_limit_key)

    async def execute_completion(
        self,
        *,
        messages: list,
        model: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        return await self.fallback_chain.execute(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=httpx.Timeout(connect=2.0, read=float(self.settings.REQUEST_TIMEOUT_SECONDS), write=2.0, pool=5.0),
        )

    async def stream_chat_completion(
        self,
        payload: ChatCompletionRequest,
        *,
        rate_limit_key: str | None = None,
    ) -> AsyncIterator[StreamChunk]:
        safe_messages, _ = await self.prepare_chat_completion(payload, rate_limit_key=rate_limit_key)
        async for chunk in self.stream_prepared_completion(payload, safe_messages):
            yield chunk

    async def stream_prepared_completion(
        self,
        payload: ChatCompletionRequest,
        safe_messages: list[ChatMessage],
    ) -> AsyncIterator[StreamChunk]:
        async for chunk in self.fallback_chain.stream(
            messages=safe_messages,
            model=self.resolve_model(payload.model),
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
            timeout=httpx.Timeout(connect=2.0, read=float(self.settings.REQUEST_TIMEOUT_SECONDS), write=2.0, pool=5.0),
        ):
            yield chunk

    async def process_chat_completion(
        self,
        payload: ChatCompletionRequest,
        *,
        rate_limit_key: str | None = None,
    ) -> ChatCompletionResponse:
        safe_messages, estimated = await self.prepare_chat_completion(payload, rate_limit_key=rate_limit_key)
        llm_response = await self.execute_completion(
            messages=safe_messages,
            model=self.resolve_model(payload.model),
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=llm_response.model,
            provider=llm_response.provider,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": llm_response.content},
                    "finish_reason": "stop",
                }
            ],
            usage=llm_response.usage or Usage(prompt_tokens=estimated, completion_tokens=0, total_tokens=estimated),
        )

    async def create_embeddings(
        self,
        *,
        input: Union[str, list[str]],
        model: Optional[str] = None,
        rate_limit_key: Optional[str] = None,
    ) -> EmbeddingsResponse:
        """Embed texts through the configured OpenAI-compatible embeddings provider.

        Applies the same token bucket and daily budget gates as chat completions
        before forwarding the embedding request upstream.
        """
        texts = [input] if isinstance(input, str) else list(input)
        estimated = estimate_tokens(texts)
        key = rate_limit_key if rate_limit_key is not None else self.build_embeddings_rate_limit_key("default")
        if self.settings.RATE_LIMIT_ENABLED:
            granted = await self.bucket.try_acquire(
                key=key,
                needed=estimated,
                capacity=self.settings.TOKEN_BUCKET_CAPACITY,
                refill_per_sec=self.settings.TOKEN_REFILL_PER_SEC,
            )
            if not granted or not await self.daily_budget.try_consume(key, estimated):
                metrics.RATE_LIMITS.inc()
                raise RateLimitError(f"token budget exhausted for rate limit key {key}")
        try:
            result = await self.embeddings_provider.create(
                input=texts,
                model=model,
                timeout=httpx.Timeout(connect=2.0, read=float(self.settings.REQUEST_TIMEOUT_SECONDS), write=2.0, pool=5.0),
            )
        except ProviderError:
            metrics.EMBEDDINGS_REQUESTS_TOTAL.labels(provider=getattr(self.embeddings_provider, "provider_name", self.embeddings_provider.name), outcome="error").inc()
            raise
        metrics.EMBEDDINGS_REQUESTS_TOTAL.labels(provider=result.provider, outcome="success").inc()
        metrics.EMBEDDINGS_TOKENS_CONSUMED.labels(provider=result.provider).inc(result.usage.total_tokens if result.usage is not None else 0)
        return EmbeddingsResponse(
            object="list",
            model=result.model,
            data=[
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(result.embeddings)
            ],
            usage=result.usage,
        )

    def build_rate_limit_key(self, principal_id: str) -> str:
        return f"llm:gw:chat_completions:{principal_id}"

    def build_embeddings_rate_limit_key(self, principal_id: str) -> str:
        return f"llm:gw:embeddings:{principal_id}"

    def _default_rate_limit_key(self, payload: ChatCompletionRequest) -> str:
        return self.build_rate_limit_key("default")
