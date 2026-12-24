"""Core gateway orchestration: safety evaluation, token budgeting and routing."""

import asyncio
import hashlib
import hmac
import logging
import time
import uuid
from typing import AsyncIterator, Optional, Union

import httpx
from redis.asyncio import Redis

from app.config import Settings
from app.gateway import metrics
from app.gateway.budget import (
    DailyBudget,
    InMemoryTokenBucket,
    RedisAvailability,
    TokenBucket,
    estimate_tokens,
)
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
from app.gateway.resilience import CircuitBreaker, LatencyRouter, ResilientProvider
from app.gateway.routing import FallbackChain
from app.gateway.safety import SafetyService
from app.gateway.validation import (
    build_repair_messages,
    json_output_error,
    requires_valid_json,
    response_format_schema,
)

logger = logging.getLogger(__name__)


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
        # Keepalive + periodic health-check pings let redis-py notice dead
        # connections quickly; RedisAvailability then probes recovery with
        # exponential backoff so rate limiting returns to Redis automatically.
        self.redis_client = (
            Redis.from_url(
                settings.REDIS_URL,
                socket_connect_timeout=0.2,
                socket_timeout=1.0,
                socket_keepalive=True,
                health_check_interval=30,
                retry_on_timeout=True,
            )
            if settings.RATE_LIMIT_ENABLED
            else None
        )
        self.safety = SafetyService(
            safety_enabled=settings.SAFETY_ENABLED,
            redact_pii=settings.SAFETY_REDACT_PII,
            block_injections=settings.SAFETY_BLOCK_INJECTIONS,
            placeholder=settings.SAFETY_PLACEHOLDER,
        )
        self.redis_availability = RedisAvailability(
            base_interval=settings.REDIS_RECOVERY_BASE_SECONDS,
            max_interval=settings.REDIS_RECOVERY_MAX_SECONDS,
        )
        # Boot-time gauge: 1 when Redis is configured and backing rate limiting
        # and budgets, 0 when the in-memory fallback is the only backend.
        # record_success/record_failure (budget.py) flip it as Redis fails/recovers.
        metrics.REDIS_BACKEND_UP.set(1 if self.redis_client is not None else 0)
        # Shared per-request timeout for upstream calls, built once at construction
        # instead of per request. Health-check timeouts keep their own semantics.
        self._request_timeout = httpx.Timeout(
            connect=2.0,
            read=float(settings.REQUEST_TIMEOUT_SECONDS),
            write=2.0,
            pool=5.0,
        )
        self.bucket = bucket or TokenBucket(
            redis_client=self.redis_client,
            fallback=InMemoryTokenBucket(),
            availability=self.redis_availability,
        )
        self.daily_budget = DailyBudget(
            settings.DAILY_TOKEN_BUDGET,
            redis_client=self.redis_client,
            availability=self.redis_availability,
        )
        self.latency_router = (
            LatencyRouter(
                threshold_seconds=settings.LATENCY_THRESHOLD_SECONDS,
                recovery_factor=settings.LATENCY_RECOVERY_FACTOR,
                alpha=settings.LATENCY_EWMA_ALPHA,
                reprobe_seconds=settings.LATENCY_REPROBE_SECONDS,
            )
            if settings.LATENCY_AWARE_ROUTING_ENABLED
            else None
        )
        self.fallback_chain = fallback_chain or self._build_default_chain()
        self.embeddings_provider = self._build_embeddings_provider()
        # Precomputed attribute-name map (not values) so the resolved model is
        # still read from `self.settings` at request time: callers may adjust
        # settings after construction. Avoids rebuilding a 3-entry dict per call.
        self._default_model_attr = {
            "openai": "OPENAI_DEFAULT_MODEL",
            "anthropic": "ANTHROPIC_DEFAULT_MODEL",
            "local": "LOCAL_MODEL",
        }
        # Precompute the constant default rate-limit keys once instead of
        # rebuilding them on every request.
        self._default_rate_limit_key = self.build_rate_limit_key("default")
        self._default_embeddings_rate_limit_key = self.build_embeddings_rate_limit_key("default")

    def _wrap_resilient(self, inner) -> object:
        """Wrap a provider adapter in circuit-breaker + jittered-retry resilience."""
        breaker = None
        if self.settings.CIRCUIT_BREAKER_ENABLED:
            breaker = CircuitBreaker(
                provider=getattr(inner, "provider_name", None) or inner.name,
                failure_threshold=self.settings.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
                cooldown_seconds=self.settings.CIRCUIT_BREAKER_COOLDOWN_SECONDS,
            )
        return ResilientProvider(
            inner,
            breaker=breaker,
            retry_enabled=self.settings.RETRY_ENABLED,
            retry_attempts=self.settings.RETRY_MAX_ATTEMPTS,
            base_delay=self.settings.RETRY_BASE_DELAY_SECONDS,
            max_delay=self.settings.RETRY_MAX_DELAY_SECONDS,
        )

    def _resilience_enabled(self) -> bool:
        return (
            self.settings.CIRCUIT_BREAKER_ENABLED
            or self.settings.RETRY_ENABLED
            or self.settings.LATENCY_AWARE_ROUTING_ENABLED
        )

    def _build_embeddings_provider(self) -> EmbeddingsProvider:
        """Build the OpenAI-compatible embeddings provider (OpenAI or local)."""
        timeout = httpx.Timeout(connect=2.0, read=float(self.settings.REQUEST_TIMEOUT_SECONDS), write=2.0, pool=5.0)
        if self.settings.OPENAI_API_KEY:
            inner: EmbeddingsProvider = OpenAIEmbeddingsProvider(
                client=self.http_client,
                api_key=self.settings.OPENAI_API_KEY,
                base_url=self.settings.OPENAI_BASE_URL,
                default_model=self.settings.OPENAI_DEFAULT_MODEL or "text-embedding-3-small",
                timeout=timeout,
                provider_name="openai",
            )
        else:
            inner = OpenAIEmbeddingsProvider(
                client=self.http_client,
                api_key="",
                base_url=self.settings.LOCAL_BASE_URL,
                default_model=self.settings.LOCAL_MODEL,
                timeout=timeout,
                provider_name="local",
            )
        if not self._resilience_enabled():
            return inner
        return self._wrap_resilient(inner)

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
        if self._resilience_enabled():
            # Wrapping also fixes provider identity: ResilientProvider.name is
            # the real upstream ("openai"/"anthropic"/"local"), not the shared
            # OpenAICompatibleProvider class name, so each adapter gets its own
            # circuit breaker, breaker state metric, and chain slot.
            providers = [self._wrap_resilient(provider) for provider in providers]
        provider_models = {
            provider.name: provider.default_model
            for provider in providers
            if getattr(provider, "default_model", "")
        }
        return FallbackChain(
            providers,
            default_provider=self.settings.DEFAULT_PROVIDER,
            provider_models=provider_models,
            latency_router=self.latency_router,
        )

    def resolve_model(self, requested_model: str | None = None) -> str:
        if requested_model:
            return requested_model
        settings = self.settings
        attr = self._default_model_attr.get(settings.DEFAULT_PROVIDER)
        return (getattr(settings, attr) if attr else None) or settings.LOCAL_MODEL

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
        key = rate_limit_key or self._default_rate_limit_key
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
        response_format: dict | None = None,
    ) -> LLMResponse:
        return await self.fallback_chain.execute(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self._request_timeout,
            response_format=response_format,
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
            timeout=self._request_timeout,
            response_format=getattr(payload, "response_format", None),
        ):
            yield chunk

    async def process_chat_completion(
        self,
        payload: ChatCompletionRequest,
        *,
        rate_limit_key: str | None = None,
    ) -> ChatCompletionResponse:
        safe_messages, estimated = await self.prepare_chat_completion(payload, rate_limit_key=rate_limit_key)
        model = self.resolve_model(payload.model)
        llm_response = await self.execute_completion(
            messages=safe_messages,
            model=model,
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
            response_format=getattr(payload, "response_format", None),
        )
        if self.settings.OUTPUT_VALIDATION_ENABLED and requires_valid_json(
            getattr(payload, "response_format", None)
        ):
            llm_response = await self._repair_invalid_json_output(
                payload,
                safe_messages=safe_messages,
                model=model,
                llm_response=llm_response,
                estimated=estimated,
                rate_limit_key=rate_limit_key,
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

    async def _repair_invalid_json_output(
        self,
        payload: ChatCompletionRequest,
        *,
        safe_messages: list[ChatMessage],
        model: str,
        llm_response: LLMResponse,
        estimated: int,
        rate_limit_key: str | None,
    ) -> LLMResponse:
        """Self-heal malformed structured output with a single repair round-trip.

        When the client asked for JSON and the model returned unparseable text,
        append the parsing error to the prompt (showing the flawed reply as the
        assistant turn) and re-run the request once. The repaired response is
        returned only if it parses; otherwise the original is returned unchanged.
        Budget gates mirror the original request so a repair can never spend
        tokens the tenant does not have.
        """
        response_format = getattr(payload, "response_format", None)
        schema = response_format_schema(response_format)
        parse_error = json_output_error(llm_response.content, schema)
        if parse_error is None:
            return llm_response
        completion_tokens = payload.max_tokens or self.settings.DEFAULT_MAX_COMPLETION_TOKENS
        if self.settings.RATE_LIMIT_ENABLED:
            key = rate_limit_key or self._default_rate_limit_key
            reserved = estimate_tokens([m.content or "" for m in safe_messages]) + completion_tokens
            granted = await self.bucket.try_acquire(
                key=key,
                needed=reserved,
                capacity=self.settings.TOKEN_BUCKET_CAPACITY,
                refill_per_sec=self.settings.TOKEN_REFILL_PER_SEC,
            )
            if not granted or not await self.daily_budget.try_consume(key, reserved):
                metrics.OUTPUT_VALIDATION_RETRIES.labels(outcome="skipped_budget").inc()
                logger.warning("output validation repair skipped: token budget exhausted")
                return llm_response
        repair_messages = build_repair_messages(
            safe_messages, llm_response.content or "", parse_error, response_format
        )
        try:
            repaired = await self.execute_completion(
                messages=repair_messages,
                model=model,
                max_tokens=payload.max_tokens,
                temperature=payload.temperature,
                # Re-apply the client's output constraint on the repair round-trip
                # so the upstream enforces JSON natively (guided decoding for
                # OpenAI-compatible providers, system instruction for Anthropic).
                response_format=response_format,
            )
        except ProviderError:
            metrics.OUTPUT_VALIDATION_RETRIES.labels(outcome="failed").inc()
            return llm_response
        if json_output_error(repaired.content, schema) is None:
            metrics.OUTPUT_VALIDATION_RETRIES.labels(outcome="recovered").inc()
            return repaired
        metrics.OUTPUT_VALIDATION_RETRIES.labels(outcome="failed").inc()
        return llm_response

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
        key = rate_limit_key if rate_limit_key is not None else self._default_embeddings_rate_limit_key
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
                timeout=self._request_timeout,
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
