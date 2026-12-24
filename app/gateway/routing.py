"""Smart routing and fallback chain with self-healing behavior.

The chain adds three adaptive behaviors on top of retryable-error failover:

- providers whose circuit breaker is open are bypassed instantly,
- providers demoted by the latency router sink to the end of the order, and
- per-attempt latency (time-to-first-token for streams) feeds the latency router.
"""

import time
from typing import Optional

import httpx

from app.gateway import metrics
from app.gateway.models import ChatMessage
from app.gateway.providers import LLMProvider, LLMResponse, ProviderError


def _provider_is_available(provider: LLMProvider) -> bool:
    """Whether the provider should be attempted (circuit-breaker aware)."""
    is_available = getattr(provider, "is_available", None)
    if callable(is_available):
        return bool(is_available())
    return True


class FallbackChain:
    """Tries providers in order, failing over on retryable upstream errors."""

    def __init__(
        self,
        providers: list[LLMProvider],
        default_provider: str = "local",
        provider_models: dict[str, str] | None = None,
        latency_router=None,
    ) -> None:
        self.providers_by_name = {p.name: p for p in providers if p is not None}
        self.default_provider = default_provider
        self.provider_models = provider_models or {
            provider.name: getattr(provider, "default_model", "")
            for provider in providers
            if getattr(provider, "default_model", "")
        }
        provider_order = [p.name for p in providers if p is not None]
        self.order = [*dict.fromkeys([default_provider, *provider_order])]
        self.latency_router = latency_router
        # First-match-wins reverse indexes from configured model to provider
        # name. The selected-provider index intentionally includes names that
        # are not in providers_by_name so the `in providers_by_name` fall-through
        # below preserves the original behavior exactly.
        self._model_selected: dict[str, str] = {}
        for name, configured_model in self.provider_models.items():
            self._model_selected.setdefault(configured_model, name)
        self._model_owner: dict[str, str] = {}
        for name, configured_model in self.provider_models.items():
            if name in self.providers_by_name:
                self._model_owner.setdefault(configured_model, name)
        # Cache of the (ordered, de-duplicated) candidate providers per selected
        # provider. Only valid when no latency router is attached, since the
        # demotion reorder depends on mutable demotion state.
        self._candidates_cache: dict[str, list[LLMProvider]] = {}

    def _selected_provider(self, model: str) -> str:
        requested_provider = self._model_selected.get(model)
        if requested_provider in self.providers_by_name:
            return requested_provider
        if self.default_provider in self.providers_by_name:
            return self.default_provider
        return next(iter(self.providers_by_name), self.default_provider)

    def _owner_provider(self, model: str) -> Optional[str]:
        """Name of the provider natively configured to serve ``model``, else ``None``."""
        return self._model_owner.get(model)

    def _candidates(self, model: str) -> list[LLMProvider]:
        selected_provider = self._selected_provider(model)
        if self.latency_router is None:
            cached = self._candidates_cache.get(selected_provider)
            if cached is not None:
                return cached
        order = [selected_provider, *(n for n in self.order if n != selected_provider)]
        if self.latency_router is not None:
            # Latency-aware routing: demoted providers sink to the end of the
            # order so traffic shifts to healthier upstreams. Only reorder when
            # at least one provider remains ahead of the demoted tail.
            demoted = [name for name in order if self.latency_router.is_demoted(name)]
            if demoted and len(demoted) < len(order):
                demoted_names = set(demoted)
                order = [name for name in order if name not in demoted_names] + demoted
        candidates = []
        for name in order:
            provider = self.providers_by_name.get(name)
            if provider is not None:
                candidates.append(provider)
        if not candidates:
            default = self.providers_by_name.get(self.default_provider)
            if default is not None:
                candidates = [default]
        if self.latency_router is None:
            self._candidates_cache[selected_provider] = candidates
        return candidates

    def _model_for(self, provider: LLMProvider, requested_model: str, *, first: bool) -> str:
        """Pick the model id sent upstream.

        The provider natively configured for ``requested_model`` always receives
        it verbatim. Every other provider receives its own configured default
        model (falling back to the requested id) because it cannot serve a model
        id it does not host. When no provider owns the requested id (free-form
        model passthrough), the first attempted provider receives it verbatim.
        """
        owner = self._owner_provider(requested_model)
        if owner is not None:
            if provider.name == owner:
                return requested_model
            return self.provider_models.get(provider.name) or requested_model
        if first:
            return requested_model
        return self.provider_models.get(provider.name) or requested_model

    async def execute(
        self,
        *,
        messages: list[ChatMessage],
        model: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        candidates = self._candidates(model)
        last_error: Optional[ProviderError] = None
        previous_provider: Optional[str] = None
        for provider in candidates:
            if not _provider_is_available(provider):
                metrics.CIRCUIT_BREAKER_SKIPS.labels(provider=provider.name).inc()
                if last_error is None:
                    last_error = ProviderError(
                        provider.name,
                        None,
                        f"circuit breaker open for provider {provider.name}; request bypassed",
                        retryable=True,
                    )
                continue
            if previous_provider is not None:
                metrics.FALLBACKS.labels(from_provider=previous_provider, to_provider=provider.name).inc()
            is_first_attempt = previous_provider is None
            previous_provider = provider.name
            started = time.monotonic()
            try:
                response = await provider.complete(
                    messages=messages,
                    model=self._model_for(provider, model, first=is_first_attempt),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=timeout,
                    response_format=response_format,
                )
            except (ProviderError, httpx.TransportError) as exc:
                metrics.REQUEST_DURATION.labels(provider=provider.name).observe(time.monotonic() - started)
                metrics.REQUESTS_TOTAL.labels(provider=provider.name, outcome="error").inc()
                last_error = exc if isinstance(exc, ProviderError) else ProviderError(
                    provider.name,
                    None,
                    f"upstream transport error: {exc}",
                    retryable=True,
                )
                if isinstance(last_error, ProviderError) and not last_error.retryable:
                    break
            else:
                elapsed = time.monotonic() - started
                metrics.REQUEST_DURATION.labels(provider=provider.name).observe(elapsed)
                metrics.REQUESTS_TOTAL.labels(provider=provider.name, outcome="success").inc()
                if response.usage is not None:
                    metrics.TOKENS_CONSUMED.labels(provider=provider.name).inc(response.usage.total_tokens)
                if self.latency_router is not None:
                    self.latency_router.record(provider.name, elapsed)
                return response
        raise (
            last_error
            if last_error is not None
            else ProviderError(self.default_provider, None, "no providers available", retryable=True)
        )

    async def stream(
        self,
        *,
        messages: list[ChatMessage],
        model: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ):
        """Streams normalized chunks from the first healthy provider.

        Fails over to the next provider only when the stream errors before the
        first content chunk has been emitted; mid-stream failures are terminal.
        """
        candidates = self._candidates(model)
        last_error: Optional[ProviderError] = None
        previous_provider: Optional[str] = None
        committed = False
        for provider in candidates:
            if not _provider_is_available(provider):
                metrics.CIRCUIT_BREAKER_SKIPS.labels(provider=provider.name).inc()
                if last_error is None:
                    last_error = ProviderError(
                        provider.name,
                        None,
                        f"circuit breaker open for provider {provider.name}; request bypassed",
                        retryable=True,
                    )
                continue
            if previous_provider is not None:
                metrics.FALLBACKS.labels(from_provider=previous_provider, to_provider=provider.name).inc()
            is_first_attempt = previous_provider is None
            previous_provider = provider.name
            started = time.monotonic()
            first_content_at: Optional[float] = None
            usage_total = 0
            provider_stream = provider.stream(
                messages=messages,
                model=self._model_for(provider, model, first=is_first_attempt),
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                response_format=response_format,
            )
            try:
                async for chunk in provider_stream:
                    if chunk.type == "content":
                        if first_content_at is None:
                            first_content_at = time.monotonic()
                        committed = True
                    elif chunk.type == "usage" and chunk.usage is not None:
                        usage_total = chunk.usage.total_tokens
                    yield chunk
                elapsed = time.monotonic() - started
                metrics.REQUEST_DURATION.labels(provider=provider.name).observe(elapsed)
                metrics.REQUESTS_TOTAL.labels(provider=provider.name, outcome="success").inc()
                if usage_total:
                    metrics.TOKENS_CONSUMED.labels(provider=provider.name).inc(usage_total)
                if self.latency_router is not None:
                    # Time-to-first-token is the queueing signal latency-aware
                    # routing reacts to; fall back to total latency when a
                    # stream produced no content.
                    self.latency_router.record(
                        provider.name,
                        (first_content_at - started) if first_content_at is not None else elapsed,
                    )
                return
            except (ProviderError, httpx.TransportError) as exc:
                metrics.REQUEST_DURATION.labels(provider=provider.name).observe(time.monotonic() - started)
                metrics.REQUESTS_TOTAL.labels(provider=provider.name, outcome="error").inc()
                last_error = exc if isinstance(exc, ProviderError) else ProviderError(
                    provider.name,
                    None,
                    f"upstream transport error: {exc}",
                    retryable=True,
                )
                if not last_error.retryable or committed:
                    break
            finally:
                aclose = getattr(provider_stream, "aclose", None)
                if aclose is not None:
                    await aclose()
        raise (
            last_error
            if last_error is not None
            else ProviderError(self.default_provider, None, "no providers available", retryable=True)
        )