"""Self-healing primitives: circuit breakers, jittered retries, and latency-aware routing.

These wrappers let the gateway adapt to upstream failures without human
intervention:

- :class:`CircuitBreaker` opens after consecutive provider failures so
  requests fail over immediately instead of waiting on upstream timeouts,
  then admits a single half-open probe to detect recovery.
- :class:`ResilientProvider` combines a circuit breaker with tenacity-backed
  exponential backoff and full jitter retries for transient errors (429/5xx,
  timeouts, connection resets) before the fallback chain moves on. The
  randomized jitter spreads retry storms so recovering providers are not
  immediately re-overloaded (thundering herd).
- :class:`LatencyRouter` tracks exponentially weighted moving average latency
  (time-to-first-token for streams) per provider and demotes providers whose
  latency spikes above a threshold, shifting traffic to healthier providers
  until local latency drops back below a recovery threshold.
"""

import asyncio
import logging
import random
import time
from typing import Any, AsyncIterator, Callable, Optional

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from app.gateway import metrics
from app.gateway.models import ChatMessage
from app.gateway.providers import (
    EmbeddingsResult,
    LLMProvider,
    LLMResponse,
    ProviderError,
    StreamChunk,
)

logger = logging.getLogger(__name__)


class CircuitOpenError(Exception):
    """Internal sentinel raised when a circuit breaker short-circuits a request.

    Never escapes :class:`ResilientProvider`: it is converted to a retryable
    :class:`ProviderError` at the wrapper boundary so the fallback chain skips
    the provider instantly instead of waiting for an upstream timeout.
    """


def is_transient_error(exc: BaseException) -> bool:
    """Return whether an upstream error is worth retrying against the same provider."""
    if isinstance(exc, CircuitOpenError):
        return False
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    return isinstance(exc, ProviderError) and exc.retryable


_CIRCUIT_STATE_VALUES = {"closed": 0, "open": 1, "half_open": 2}


class CircuitBreaker:
    """Per-provider circuit breaker (closed -> open -> half-open -> closed).

    Opens after ``failure_threshold`` consecutive failures and rejects requests
    immediately for ``cooldown_seconds`` so the gateway fails over without
    burning timeouts on a dead upstream. Once the cooldown elapses, a single
    half-open probe request is admitted: success closes the circuit, failure
    reopens it for another cooldown window.
    """

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(
        self,
        *,
        provider: str,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.provider = provider
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self.state = self.CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False
        self._publish_state()

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def _publish_state(self) -> None:
        metrics.PROVIDER_CIRCUIT_STATE.labels(provider=self.provider).set(
            _CIRCUIT_STATE_VALUES[self.state]
        )

    def _set_state(self, state: str) -> None:
        if state == self.state:
            return
        logger.warning(
            "circuit breaker state changed",
            extra={"provider": self.provider, "circuit_state": state},
        )
        self.state = state
        self._publish_state()

    def is_available(self) -> bool:
        """Side-effect-free peek used by the fallback chain to skip open circuits."""
        if self.state == self.CLOSED:
            return True
        if self.state == self.OPEN:
            return self._now() - self._opened_at >= self.cooldown_seconds
        return not self._probe_in_flight

    def allow_request(self) -> bool:
        """Admit one request. Must be paired with record_success/record_failure.

        A CLOSED circuit admits any number of concurrent requests. Only the
        single HALF_OPEN probe is serialized: while the probe is in flight,
        further admissions are rejected so recovery is tested with exactly one
        request instead of a burst.
        """
        if self.state == self.OPEN:
            if self._now() - self._opened_at < self.cooldown_seconds:
                return False
            self._set_state(self.HALF_OPEN)
        if self.state == self.HALF_OPEN:
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
        return True

    def record_success(self) -> None:
        self._probe_in_flight = False
        self._consecutive_failures = 0
        self._set_state(self.CLOSED)

    def record_failure(self) -> None:
        self._probe_in_flight = False
        self._consecutive_failures += 1
        if self.state == self.HALF_OPEN or self._consecutive_failures >= self.failure_threshold:
            self._opened_at = self._now()
            self._set_state(self.OPEN)


class LatencyRouter:
    """Latency-aware routing decisions for the fallback chain.

    Tracks an exponentially weighted moving average of per-provider latency
    (total request latency for unary calls, time-to-first-token for streams).
    When a provider's smoothed latency rises above ``threshold_seconds`` it is
    demoted and sinks to the end of the candidate order so traffic shifts to
    healthier providers. A demoted provider is restored when its smoothed
    latency drops back below ``threshold_seconds * recovery_factor``
    (hysteresis, so flapping providers do not oscillate) or after
    ``reprobe_seconds`` elapse, which re-admits recovered providers such as a
    vLLM instance whose queue has drained.
    """

    def __init__(
        self,
        *,
        threshold_seconds: float = 10.0,
        recovery_factor: float = 0.5,
        alpha: float = 0.2,
        reprobe_seconds: float = 120.0,
        enabled: bool = True,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.threshold_seconds = threshold_seconds
        self.recovery_factor = recovery_factor
        self.alpha = alpha
        self.reprobe_seconds = reprobe_seconds
        self.enabled = enabled
        self._clock = clock
        self._ewma: dict[str, float] = {}
        self._demoted_at: dict[str, float] = {}
        self._demoted: set[str] = set()

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    @property
    def baseline_seconds(self) -> float:
        return self.threshold_seconds * self.recovery_factor

    def record(self, provider: str, latency: float) -> None:
        """Fold one observed latency sample into the provider's EWMA."""
        if not self.enabled:
            return
        previous = self._ewma.get(provider)
        if previous is None:
            # Seed from a neutral baseline so a single outlier cannot demote a
            # provider that has never been measured healthy.
            ewma = self.alpha * latency + (1.0 - self.alpha) * self.baseline_seconds
        else:
            ewma = self.alpha * latency + (1.0 - self.alpha) * previous
        self._ewma[provider] = ewma
        metrics.PROVIDER_LATENCY_EWMA.labels(provider=provider).set(ewma)
        if provider not in self._demoted and ewma > self.threshold_seconds:
            self._demote(provider, ewma)
        elif provider in self._demoted and ewma < self.baseline_seconds:
            self._promote(provider, "latency_recovered")

    def is_demoted(self, provider: str) -> bool:
        """Whether traffic should avoid this provider right now."""
        if not self.enabled or provider not in self._demoted:
            return False
        if self._now() - self._demoted_at.get(provider, 0.0) >= self.reprobe_seconds:
            self._promote(provider, "reprobe")
        return provider in self._demoted

    def _demote(self, provider: str, ewma: float) -> None:
        self._demoted.add(provider)
        self._demoted_at[provider] = self._now()
        metrics.PROVIDER_DEMOTIONS.labels(provider=provider).inc()
        logger.warning(
            "provider demoted for latency",
            extra={
                "provider": provider,
                "latency_ewma_seconds": round(ewma, 4),
                "threshold_seconds": self.threshold_seconds,
            },
        )

    def _promote(self, provider: str, reason: str) -> None:
        self._demoted.discard(provider)
        self._demoted_at.pop(provider, None)
        logger.info(
            "provider re-admitted by latency router",
            extra={"provider": provider, "reason": reason},
        )


class ResilientProvider(LLMProvider):
    """Circuit-breaker + jittered-retry wrapper around a provider adapter.

    The wrapper preserves the wrapped provider's identity (``name`` and
    ``default_model``), so the fallback chain, Prometheus metrics, and circuit
    breakers key on the real upstream (``openai`` / ``anthropic`` / ``local``)
    rather than a shared adapter class name. Health probes bypass the breaker:
    readiness must reflect the provider's real reachability.
    """

    def __init__(
        self,
        inner: Any,
        *,
        breaker: Optional[CircuitBreaker] = None,
        retry_enabled: bool = True,
        retry_attempts: int = 2,
        base_delay: float = 0.5,
        max_delay: float = 4.0,
    ) -> None:
        self._inner = inner
        self.name = getattr(inner, "provider_name", None) or inner.name
        self.default_model = getattr(inner, "default_model", "")
        self.breaker = breaker
        self._retry_enabled = retry_enabled
        self._retry_attempts = max(1, retry_attempts)
        self._base_delay = base_delay
        self._max_delay = max_delay

    @property
    def inner(self) -> Any:
        """The wrapped provider adapter (for tests and diagnostics)."""
        return self._inner

    def is_available(self) -> bool:
        """Whether the circuit breaker currently admits requests."""
        if self.breaker is None:
            return True
        return self.breaker.is_available()

    async def health_check(self, *, timeout: Optional[httpx.Timeout] = None) -> bool:
        return await self._inner.health_check(timeout=timeout)

    def _retry_kwargs(self, attempts: int) -> dict:
        return {
            "stop": stop_after_attempt(attempts),
            "wait": wait_random_exponential(
                multiplier=self._base_delay, max=self._max_delay
            ),
            "retry": retry_if_exception(is_transient_error),
            "reraise": True,
        }

    def _jittered_delay(self, attempt: int) -> float:
        """Full-jitter exponential backoff: uniform in [0, min(max, base * 2^(attempt-1))]."""
        ceiling = min(self._max_delay, self._base_delay * (2 ** (attempt - 1)))
        return random.uniform(0, ceiling) if ceiling > 0 else 0.0

    async def _attempt_guarded(self, attempt: Any, invoke: Callable[[], Any]) -> Any:
        """Run one upstream attempt under the circuit breaker with retry bookkeeping."""
        if self.breaker is not None and not self.breaker.allow_request():
            metrics.CIRCUIT_BREAKER_SKIPS.labels(provider=self.name).inc()
            raise CircuitOpenError(f"circuit breaker open for provider {self.name}")
        try:
            result = await invoke()
        except BaseException as exc:
            self._record_failure(attempt, exc)
            raise
        self._record_success(attempt)
        return result

    @staticmethod
    def _attempt_number(attempt: Any) -> int:
        """1-based attempt index from a tenacity AttemptManager or RetryCallState."""
        retry_state = getattr(attempt, "retry_state", attempt)
        return retry_state.attempt_number

    def _record_success(self, attempt: Any) -> None:
        if self.breaker is not None:
            self.breaker.record_success()
        if self._retry_enabled and self._attempt_number(attempt) > 1:
            metrics.PROVIDER_RETRIES.labels(provider=self.name, outcome="recovered").inc()

    def _record_failure(self, attempt: Any, exc: BaseException) -> None:
        if self.breaker is not None:
            self.breaker.record_failure()
        attempts = self._retry_attempts if self._retry_enabled else 1
        if (
            self._retry_enabled
            and is_transient_error(exc)
            and self._attempt_number(attempt) >= attempts
        ):
            metrics.PROVIDER_RETRIES.labels(provider=self.name, outcome="exhausted").inc()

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
        attempts = self._retry_attempts if self._retry_enabled else 1
        try:
            async for attempt in AsyncRetrying(**self._retry_kwargs(attempts)):
                with attempt:
                    return await self._attempt_guarded(
                        attempt,
                        lambda: self._inner.complete(
                            messages=messages,
                            model=model,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            timeout=timeout,
                            response_format=response_format,
                        ),
                    )
        except CircuitOpenError as exc:
            raise ProviderError(self.name, None, str(exc), retryable=True) from exc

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
        return self._stream_with_recovery(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            response_format=response_format,
        )

    async def _stream_with_recovery(
        self,
        *,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[httpx.Timeout] = None,
        response_format: Optional[dict] = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream with breaker + pre-commit retries.

        Retries (with full-jitter backoff) only apply before the first content
        chunk: once tokens have reached the caller, the response is committed
        and any failure must surface instead of silently restarting the stream.
        """
        attempts = self._retry_attempts if self._retry_enabled else 1
        attempt = 0
        while True:
            attempt += 1
            if self.breaker is not None and not self.breaker.allow_request():
                metrics.CIRCUIT_BREAKER_SKIPS.labels(provider=self.name).inc()
                raise ProviderError(
                    self.name,
                    None,
                    f"circuit breaker open for provider {self.name}",
                    retryable=True,
                )
            committed = False
            try:
                async for chunk in self._inner.stream(
                    messages=messages,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=timeout,
                    response_format=response_format,
                ):
                    if chunk.type == "content":
                        committed = True
                    yield chunk
            except (ProviderError, httpx.TransportError) as exc:
                if self.breaker is not None:
                    self.breaker.record_failure()
                transient = is_transient_error(exc)
                exhausted = self._retry_enabled and transient and attempt >= attempts
                if exhausted:
                    metrics.PROVIDER_RETRIES.labels(provider=self.name, outcome="exhausted").inc()
                if committed or not transient or exhausted:
                    raise
                logger.info(
                    "retrying provider stream before first content chunk",
                    extra={"provider": self.name, "attempt": attempt},
                )
                await asyncio.sleep(self._jittered_delay(attempt))
                continue
            if self.breaker is not None:
                self.breaker.record_success()
            if attempt > 1 and self._retry_enabled:
                metrics.PROVIDER_RETRIES.labels(provider=self.name, outcome="recovered").inc()
            return

    async def create(
        self,
        *,
        input: list[str],
        model: Optional[str] = None,
        timeout: Optional[httpx.Timeout] = None,
    ) -> EmbeddingsResult:
        """Breaker + jittered-retry wrapper for OpenAI-compatible embeddings calls."""
        attempts = self._retry_attempts if self._retry_enabled else 1
        try:
            async for attempt in AsyncRetrying(**self._retry_kwargs(attempts)):
                with attempt:
                    return await self._attempt_guarded(
                        attempt,
                        lambda: self._inner.create(input=input, model=model, timeout=timeout),
                    )
        except CircuitOpenError as exc:
            raise ProviderError(self.name, None, str(exc), retryable=True) from exc