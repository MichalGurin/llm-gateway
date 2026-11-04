"""Smart routing and fallback chain with retryable-error failover."""

import time
from typing import Optional

import httpx

from app.gateway import metrics
from app.gateway.models import ChatMessage
from app.gateway.providers import LLMProvider, LLMResponse, ProviderError


class FallbackChain:
    """Tries providers in order, failing over on retryable upstream errors."""

    def __init__(
        self,
        providers: list[LLMProvider],
        default_provider: str = "local",
        provider_models: dict[str, str] | None = None,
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

    def _selected_provider(self, model: str) -> str:
        requested_provider = next(
            (name for name, configured_model in self.provider_models.items() if configured_model == model),
            None,
        )
        if requested_provider in self.providers_by_name:
            return requested_provider
        if self.default_provider in self.providers_by_name:
            return self.default_provider
        return next(iter(self.providers_by_name), self.default_provider)

    def _candidates(self, model: str) -> list[LLMProvider]:
        selected_provider = self._selected_provider(model)
        order = [*dict.fromkeys([selected_provider, *self.order])]
        candidates = []
        for name in order:
            provider = self.providers_by_name.get(name)
            if provider is not None:
                candidates.append(provider)
        if not candidates:
            default = self.providers_by_name.get(self.default_provider)
            if default is not None:
                candidates = [default]
        return candidates

    def _model_for(self, provider: LLMProvider, requested_model: str, *, first: bool) -> str:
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
    ) -> LLMResponse:
        candidates = self._candidates(model)
        last_error: Optional[ProviderError] = None
        for index, provider in enumerate(candidates):
            started = time.monotonic()
            try:
                response = await provider.complete(
                    messages=messages,
                    model=self._model_for(provider, model, first=index == 0),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=timeout,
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
                metrics.REQUEST_DURATION.labels(provider=provider.name).observe(time.monotonic() - started)
                metrics.REQUESTS_TOTAL.labels(provider=provider.name, outcome="success").inc()
                if response.usage is not None:
                    metrics.TOKENS_CONSUMED.labels(provider=provider.name).inc(response.usage.total_tokens)
                return response
            if index + 1 < len(candidates):
                metrics.FALLBACKS.labels(from_provider=provider.name, to_provider=candidates[index + 1].name).inc()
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
    ):
        """Streams normalized chunks from the first healthy provider.

        Fails over to the next provider only when the stream errors before the
        first content chunk has been emitted; mid-stream failures are terminal.
        """
        candidates = self._candidates(model)
        last_error: Optional[ProviderError] = None
        committed = False
        for index, provider in enumerate(candidates):
            started = time.monotonic()
            usage_total = 0
            provider_stream = provider.stream(
                messages=messages,
                model=self._model_for(provider, model, first=index == 0),
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
            )
            try:
                async for chunk in provider_stream:
                    if chunk.type == "content":
                        committed = True
                    elif chunk.type == "usage" and chunk.usage is not None:
                        usage_total = chunk.usage.total_tokens
                    yield chunk
                metrics.REQUEST_DURATION.labels(provider=provider.name).observe(time.monotonic() - started)
                metrics.REQUESTS_TOTAL.labels(provider=provider.name, outcome="success").inc()
                if usage_total:
                    metrics.TOKENS_CONSUMED.labels(provider=provider.name).inc(usage_total)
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
            if index + 1 < len(candidates):
                metrics.FALLBACKS.labels(from_provider=provider.name, to_provider=candidates[index + 1].name).inc()
        raise (
            last_error
            if last_error is not None
            else ProviderError(self.default_provider, None, "no providers available", retryable=True)
        )
