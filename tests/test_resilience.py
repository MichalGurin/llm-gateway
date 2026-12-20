"""Tests for self-healing primitives: circuit breakers, jittered retries,
latency-aware routing, and automatic Redis reconnection backoff."""

import asyncio

import httpx
import pytest

from app.gateway import metrics
from app.gateway.budget import RedisAvailability, TokenBucket
from app.gateway.models import ChatMessage
from app.gateway.providers import LLMProvider, LLMResponse, ProviderError, StreamChunk
from app.gateway.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    LatencyRouter,
    ResilientProvider,
    is_transient_error,
)
from app.gateway.routing import FallbackChain
from tests.fakes import FakeProvider

FAST_RETRY = {"retry_enabled": True, "retry_attempts": 2, "base_delay": 0.0, "max_delay": 0.0}


def ok_response(content: str = "hello", provider: str = "fake") -> LLMResponse:
    return LLMResponse(content=content, model="m", provider=provider)


class ScriptedStreamProvider(LLMProvider):
    """Stream provider that replays scripted outcomes (chunk lists or exceptions)."""

    name = "scripted"

    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def stream(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]

        async def generate():
            if isinstance(outcome, BaseException):
                raise outcome
            for chunk in outcome:
                yield chunk

        return generate()


# ---------------------------------------------------------------------------
# is_transient_error
# ---------------------------------------------------------------------------


def test_transient_error_classification() -> None:
    assert is_transient_error(ProviderError("p", 429, "rate limited", retryable=True))
    assert is_transient_error(ProviderError("p", 503, "down", retryable=True))
    assert not is_transient_error(ProviderError("p", 400, "bad request", retryable=False))
    assert is_transient_error(httpx.ConnectError("refused"))
    assert is_transient_error(httpx.ReadTimeout("timed out"))
    assert not is_transient_error(CircuitOpenError("open"))


# ---------------------------------------------------------------------------
# CircuitBreaker
# ---------------------------------------------------------------------------


def make_breaker(failure_threshold: int = 3, cooldown: float = 30.0):
    now = [0.0]
    breaker = CircuitBreaker(
        provider="local",
        failure_threshold=failure_threshold,
        cooldown_seconds=cooldown,
        clock=lambda: now[0],
    )
    return breaker, now


def test_breaker_opens_after_consecutive_failures() -> None:
    breaker, _ = make_breaker(failure_threshold=3)
    for _ in range(2):
        assert breaker.allow_request()
        breaker.record_failure()
    assert breaker.state == CircuitBreaker.CLOSED
    assert breaker.allow_request()
    breaker.record_failure()
    assert breaker.state == CircuitBreaker.OPEN
    assert not breaker.allow_request()
    assert not breaker.is_available()


def test_breaker_admits_single_half_open_probe_after_cooldown() -> None:
    breaker, now = make_breaker(failure_threshold=1, cooldown=30.0)
    assert breaker.allow_request()
    breaker.record_failure()
    assert breaker.state == CircuitBreaker.OPEN
    now[0] = 29.0
    assert not breaker.is_available()
    now[0] = 30.0
    assert breaker.is_available()
    # Only one probe at a time: the second admission is refused while it flies.
    assert breaker.allow_request()
    assert breaker.state == CircuitBreaker.HALF_OPEN
    assert not breaker.allow_request()


def test_breaker_half_open_success_closes_and_failure_reopens() -> None:
    breaker, now = make_breaker(failure_threshold=1, cooldown=30.0)
    assert breaker.allow_request()
    breaker.record_failure()
    now[0] = 30.0
    assert breaker.allow_request()
    breaker.record_success()
    assert breaker.state == CircuitBreaker.CLOSED
    assert breaker.is_available()

    # Fail again, wait out the cooldown, then fail the probe: circuit reopens.
    assert breaker.allow_request()
    breaker.record_failure()
    assert breaker.state == CircuitBreaker.OPEN
    now[0] = 61.0
    assert breaker.allow_request()
    breaker.record_failure()
    assert breaker.state == CircuitBreaker.OPEN
    assert not breaker.is_available()


def test_breaker_success_resets_failure_streak() -> None:
    breaker, _ = make_breaker(failure_threshold=3)
    breaker.allow_request()
    breaker.record_failure()
    breaker.allow_request()
    breaker.record_failure()
    breaker.allow_request()
    breaker.record_success()
    breaker.allow_request()
    breaker.record_failure()
    breaker.allow_request()
    breaker.record_failure()
    assert breaker.state == CircuitBreaker.CLOSED


# ---------------------------------------------------------------------------
# CircuitBreaker: concurrency semantics
# ---------------------------------------------------------------------------


def test_closed_breaker_admits_unlimited_concurrent_requests() -> None:
    """A CLOSED circuit has no in-flight cap: overlapping admissions all pass."""
    breaker, _ = make_breaker(failure_threshold=3)
    admissions = [breaker.allow_request() for _ in range(10)]
    assert admissions == [True] * 10
    assert breaker.state == CircuitBreaker.CLOSED


def test_half_open_breaker_admits_exactly_one_probe_under_overlap() -> None:
    """Only the single half-open probe is serialized; excess callers are rejected."""
    breaker, now = make_breaker(failure_threshold=1, cooldown=30.0)
    breaker.allow_request()
    breaker.record_failure()
    assert breaker.state == CircuitBreaker.OPEN
    now[0] = 30.0  # cooldown elapsed: the next admission becomes the probe.
    admissions = [breaker.allow_request() for _ in range(5)]
    assert admissions == [True, False, False, False, False]
    assert breaker.state == CircuitBreaker.HALF_OPEN
    # A failed probe reopens the circuit; further admissions are refused.
    breaker.record_failure()
    assert breaker.state == CircuitBreaker.OPEN
    assert not breaker.allow_request()


class SlowCompleteProvider(FakeProvider):
    """FakeProvider that yields control mid-request so overlapping calls are real.

    Tracks the maximum number of completions in flight simultaneously.
    """

    def __init__(self, *, delay: float = 0.02, name: str = "fake") -> None:
        super().__init__(name=name)
        self.delay = delay
        self.in_flight = 0
        self.max_in_flight = 0

    async def complete(self, **kwargs) -> LLMResponse:
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            if self.error is not None:
                raise self.error
            return self.response if self.response is not None else ok_response()
        finally:
            self.in_flight -= 1


async def test_concurrent_completes_to_healthy_provider_all_succeed() -> None:
    """Regression: overlapping requests through a CLOSED breaker must not be
    serialized or rejected (the probe flag must only gate HALF_OPEN)."""
    breaker = CircuitBreaker(provider="fake")
    inner = SlowCompleteProvider()
    provider = ResilientProvider(inner, breaker=breaker, retry_enabled=False)
    messages = [ChatMessage(role="user", content="hi")]
    responses = await asyncio.gather(*(provider.complete(messages=messages) for _ in range(3)))
    assert [r.content for r in responses] == ["hello"] * 3
    assert inner.calls == 3
    assert inner.max_in_flight == 3  # true overlap, not serialization
    assert breaker.state == CircuitBreaker.CLOSED


async def test_concurrent_half_open_probes_admit_exactly_one_caller() -> None:
    """After cooldown, concurrent callers produce exactly one probe; the probe's
    success closes the circuit for everyone."""
    now = [0.0]
    breaker = CircuitBreaker(
        provider="fake",
        failure_threshold=1,
        cooldown_seconds=30.0,
        clock=lambda: now[0],
    )
    inner = SlowCompleteProvider()
    provider = ResilientProvider(inner, breaker=breaker, retry_enabled=False)
    messages = [ChatMessage(role="user", content="hi")]

    # One failure opens the circuit.
    inner.error = ProviderError("fake", 500, "boom", retryable=True)
    with pytest.raises(ProviderError):
        await provider.complete(messages=messages)
    assert breaker.state == CircuitBreaker.OPEN

    inner.error = None
    now[0] = 30.0  # cooldown elapsed
    results = await asyncio.gather(
        *(provider.complete(messages=messages) for _ in range(3)),
        return_exceptions=True,
    )
    succeeded = [r for r in results if isinstance(r, LLMResponse)]
    rejected = [r for r in results if isinstance(r, ProviderError)]
    assert len(succeeded) == 1
    assert len(rejected) == 2
    assert all(r.retryable for r in rejected)  # failover-eligible, not fatal
    assert inner.calls == 2  # original failure + exactly one probe
    assert breaker.state == CircuitBreaker.CLOSED  # the probe succeeded


async def test_chain_serves_concurrent_requests_through_healthy_provider() -> None:
    """End-to-end: the fallback chain carries overlapping requests on one
    healthy provider without spurious circuit-breaker skips."""
    breaker = CircuitBreaker(provider="fake")
    inner = SlowCompleteProvider()
    provider = ResilientProvider(inner, breaker=breaker, retry_enabled=False)
    chain = FallbackChain([provider])
    messages = [ChatMessage(role="user", content="hi")]
    responses = await asyncio.gather(
        *(
            chain.execute(messages=messages, model="fake-model")
            for _ in range(2)
        )
    )
    assert [r.content for r in responses] == ["hello"] * 2
    assert inner.calls == 2
    assert inner.max_in_flight == 2
    assert breaker.state == CircuitBreaker.CLOSED


# ---------------------------------------------------------------------------
# ResilientProvider: retries with jitter
# ---------------------------------------------------------------------------


class ScriptedCompleteProvider(FakeProvider):
    """FakeProvider variant whose complete() outcome depends on the call index."""

    def __init__(self, outcomes: list, *, name: str = "fake") -> None:
        super().__init__(name=name)
        self.outcomes = list(outcomes)

    async def complete(self, **kwargs) -> LLMResponse:
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


async def test_complete_retries_transient_error_then_succeeds() -> None:
    inner = ScriptedCompleteProvider(
        [ProviderError("fake", 503, "unavailable", retryable=True), ok_response("recovered")]
    )
    provider = ResilientProvider(inner, breaker=None, **FAST_RETRY)
    response = await provider.complete(messages=[ChatMessage(role="user", content="hi")])
    assert response.content == "recovered"
    assert inner.calls == 2


async def test_complete_gives_up_after_configured_attempts() -> None:
    error = ProviderError("fake", 429, "rate limited", retryable=True)
    inner = ScriptedCompleteProvider([error])
    provider = ResilientProvider(inner, breaker=None, **FAST_RETRY)
    with pytest.raises(ProviderError):
        await provider.complete(messages=[ChatMessage(role="user", content="hi")])
    assert inner.calls == 2  # RETRY_MAX_ATTEMPTS total attempts


async def test_complete_does_not_retry_non_retryable_error() -> None:
    inner = ScriptedCompleteProvider([ProviderError("fake", 400, "bad request", retryable=False)])
    provider = ResilientProvider(inner, breaker=None, **FAST_RETRY)
    with pytest.raises(ProviderError):
        await provider.complete(messages=[ChatMessage(role="user", content="hi")])
    assert inner.calls == 1


async def test_complete_single_attempt_when_retry_disabled() -> None:
    inner = ScriptedCompleteProvider([ProviderError("fake", 503, "unavailable", retryable=True)])
    provider = ResilientProvider(inner, breaker=None, retry_enabled=False)
    with pytest.raises(ProviderError):
        await provider.complete(messages=[ChatMessage(role="user", content="hi")])
    assert inner.calls == 1


async def test_provider_name_preserves_upstream_identity() -> None:
    inner = FakeProvider(name="fake")
    inner.provider_name = "local"
    provider = ResilientProvider(inner, breaker=None, **FAST_RETRY)
    assert provider.name == "local"


# ---------------------------------------------------------------------------
# ResilientProvider: circuit breaker integration
# ---------------------------------------------------------------------------


async def test_open_circuit_short_circuits_without_touching_provider() -> None:
    inner = ScriptedCompleteProvider([ProviderError("fake", 503, "down", retryable=True)])
    breaker = CircuitBreaker(provider="fake", failure_threshold=1, cooldown_seconds=60.0)
    provider = ResilientProvider(inner, breaker=breaker, **FAST_RETRY)

    with pytest.raises(ProviderError) as first:
        await provider.complete(messages=[ChatMessage(role="user", content="hi")])
    # The failure opened the breaker; the next call must be short-circuited.
    assert first.value.retryable
    skips_before = metrics.CIRCUIT_BREAKER_SKIPS.labels(provider="fake")._value.get()
    with pytest.raises(ProviderError, match="circuit breaker open"):
        await provider.complete(messages=[ChatMessage(role="user", content="hi")])
    assert inner.calls == 1  # never reached the provider while open
    assert metrics.CIRCUIT_BREAKER_SKIPS.labels(provider="fake")._value.get() == skips_before + 1
    assert not provider.is_available()


async def test_circuit_open_error_is_not_retried() -> None:
    inner = ScriptedCompleteProvider([ok_response()])
    breaker = CircuitBreaker(provider="fake", failure_threshold=1, cooldown_seconds=60.0)
    breaker._set_state(CircuitBreaker.OPEN)
    breaker._opened_at = breaker._now()
    provider = ResilientProvider(inner, breaker=breaker, **FAST_RETRY)
    with pytest.raises(ProviderError, match="circuit breaker open"):
        await provider.complete(messages=[ChatMessage(role="user", content="hi")])
    assert inner.calls == 0


# ---------------------------------------------------------------------------
# ResilientProvider: stream retries
# ---------------------------------------------------------------------------


async def collect(provider, **kwargs) -> list:
    return [chunk async for chunk in provider.stream(messages=[ChatMessage(role="user", content="hi")], **kwargs)]


async def test_stream_retries_before_first_content_chunk() -> None:
    inner = ScriptedStreamProvider(
        [
            ProviderError("scripted", 503, "upstream down", retryable=True),
            [StreamChunk(type="content", text="hello"), StreamChunk(type="done")],
        ]
    )
    provider = ResilientProvider(inner, breaker=None, **FAST_RETRY)
    chunks = await collect(provider)
    assert "".join(chunk.text for chunk in chunks if chunk.type == "content") == "hello"
    assert inner.calls == 2


async def test_stream_does_not_retry_after_content_committed() -> None:
    class MidStreamFailure(LLMProvider):
        """Yields content, then fails mid-stream with a retryable error."""

        name = "scripted"

        def __init__(self) -> None:
            self.calls = 0

        def stream(self, **kwargs):
            self.calls += 1

            async def generate():
                yield StreamChunk(type="content", text="partial ")
                raise ProviderError("scripted", 500, "boom mid-stream", retryable=True)

            return generate()

    failing = MidStreamFailure()
    provider = ResilientProvider(failing, breaker=None, **FAST_RETRY)
    chunks = []
    with pytest.raises(ProviderError, match="boom mid-stream"):
        async for chunk in provider.stream(
            messages=[ChatMessage(role="user", content="hi")]
        ):
            chunks.append(chunk)
    assert "".join(chunk.text for chunk in chunks if chunk.type == "content") == "partial "
    assert failing.calls == 1  # committed streams are terminal, no retry


async def test_stream_open_circuit_raises_retryable_error() -> None:
    inner = ScriptedStreamProvider([[StreamChunk(type="content", text="x")]])
    breaker = CircuitBreaker(provider="scripted", failure_threshold=1, cooldown_seconds=60.0)
    breaker._set_state(CircuitBreaker.OPEN)
    breaker._opened_at = breaker._now()
    provider = ResilientProvider(inner, breaker=breaker, **FAST_RETRY)
    with pytest.raises(ProviderError, match="circuit breaker open"):
        await collect(provider)
    assert inner.calls == 0


# ---------------------------------------------------------------------------
# LatencyRouter
# ---------------------------------------------------------------------------


def make_router(**overrides):
    options = {
        "threshold_seconds": 10.0,
        "recovery_factor": 0.5,
        "alpha": 0.2,
        "reprobe_seconds": 120.0,
        "clock": None,
    }
    options.update(overrides)
    return LatencyRouter(**options)


def test_single_latency_outlier_does_not_demote() -> None:
    router = make_router()
    router.record("local", 30.0)
    assert not router.is_demoted("local")


def test_sustained_latency_spike_demotes_provider() -> None:
    router = make_router()
    for _ in range(3):
        router.record("local", 20.0)
    assert router.is_demoted("local")


def test_demoted_provider_promotes_after_latency_recovers() -> None:
    router = make_router()
    for _ in range(3):
        router.record("local", 20.0)
    assert router.is_demoted("local")
    for _ in range(10):
        router.record("local", 0.5)
    assert not router.is_demoted("local")


def test_demoted_provider_is_reprobed_after_reprobe_window() -> None:
    now = [0.0]
    router = make_router(clock=lambda: now[0], reprobe_seconds=120.0)
    for _ in range(3):
        router.record("local", 20.0)
    assert router.is_demoted("local")
    now[0] = 119.0
    assert router.is_demoted("local")
    now[0] = 120.0
    assert not router.is_demoted("local")


def test_disabled_router_never_demotes() -> None:
    router = make_router(enabled=False)
    for _ in range(5):
        router.record("local", 60.0)
    assert not router.is_demoted("local")


# ---------------------------------------------------------------------------
# FallbackChain: circuit skipping and latency-aware reordering
# ---------------------------------------------------------------------------


async def test_chain_skips_provider_with_open_circuit() -> None:
    healthy = FakeProvider(name="openai", response=ok_response("from openai", "openai"))
    unhealthy_inner = FakeProvider(
        name="local", error=ProviderError("local", 503, "down", retryable=True)
    )
    breaker = CircuitBreaker(provider="local", failure_threshold=1, cooldown_seconds=60.0)
    unhealthy = ResilientProvider(unhealthy_inner, breaker=breaker, retry_enabled=False)
    with pytest.raises(ProviderError):
        await unhealthy.complete(messages=[ChatMessage(role="user", content="hi")])
    assert unhealthy_inner.calls == 1

    chain = FallbackChain(
        [ResilientProvider(healthy, breaker=None, **FAST_RETRY), unhealthy],
        default_provider="local",
    )
    response = await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="m")
    assert response.provider == "openai"
    assert unhealthy_inner.calls == 1  # bypassed entirely while the circuit is open


async def test_chain_raises_when_all_circuits_are_open() -> None:
    def open_provider(name: str) -> ResilientProvider:
        breaker = CircuitBreaker(provider=name, failure_threshold=1, cooldown_seconds=60.0)
        breaker._set_state(CircuitBreaker.OPEN)
        breaker._opened_at = breaker._now()
        return ResilientProvider(FakeProvider(name=name), breaker=breaker, **FAST_RETRY)

    chain = FallbackChain([open_provider("openai"), open_provider("local")], default_provider="local")
    with pytest.raises(ProviderError, match="circuit breaker open"):
        await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="m")


async def test_chain_routes_around_latency_demoted_provider() -> None:
    router = make_router()
    fast = FakeProvider(name="local", response=ok_response("from local", "local"))
    slow = FakeProvider(name="openai", response=ok_response("from openai", "openai"))
    for _ in range(3):
        router.record("openai", 20.0)
    assert router.is_demoted("openai")
    chain = FallbackChain(
        [ResilientProvider(slow, breaker=None, **FAST_RETRY), ResilientProvider(fast, breaker=None, **FAST_RETRY)],
        default_provider="openai",
        latency_router=router,
    )
    response = await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="m")
    assert response.provider == "local"
    assert fast.calls == 1
    assert slow.calls == 0


async def test_chain_feeds_latency_router_on_success() -> None:
    router = make_router()
    provider = ResilientProvider(
        FakeProvider(name="local", response=ok_response("from local", "local")),
        breaker=None,
        **FAST_RETRY,
    )
    chain = FallbackChain([provider], default_provider="local", latency_router=router)
    await chain.execute(messages=[ChatMessage(role="user", content="hi")], model="m")
    assert "local" in router._ewma
    assert metrics.PROVIDER_LATENCY_EWMA.labels(provider="local")._value.get() > 0


# ---------------------------------------------------------------------------
# RedisAvailability: exponential-backoff reconnection
# ---------------------------------------------------------------------------


def test_redis_availability_backs_off_exponentially_and_recovers() -> None:
    now = [0.0]
    availability = RedisAvailability(base_interval=5.0, max_interval=60.0, clock=lambda: now[0])
    assert availability.allow_attempt()

    availability.record_failure()
    assert availability.unavailable
    assert not availability.allow_attempt()
    now[0] = 4.9
    assert not availability.allow_attempt()
    now[0] = 5.0
    assert availability.allow_attempt()

    # Second consecutive failure doubles the probe interval.
    availability.record_failure()
    now[0] = 14.9
    assert not availability.allow_attempt()
    now[0] = 15.0
    assert availability.allow_attempt()

    # Success resets the backoff immediately.
    availability.record_success()
    assert not availability.unavailable
    assert availability.allow_attempt()


def test_redis_availability_backoff_is_capped() -> None:
    now = [0.0]
    availability = RedisAvailability(base_interval=5.0, max_interval=10.0, clock=lambda: now[0])
    for _ in range(10):
        availability.record_failure()
        now[0] += 20.0  # every probe window fully elapses
        assert availability.allow_attempt()


async def test_token_bucket_uses_shared_availability_for_reconnection() -> None:
    from redis.exceptions import ConnectionError as RedisConnectionError

    class FlakyRedis:
        def __init__(self) -> None:
            self.calls = 0

        async def eval(self, *args):
            self.calls += 1
            if self.calls <= 1:
                raise RedisConnectionError("Redis unavailable")
            return 1

    now = [0.0]
    availability = RedisAvailability(base_interval=5.0, clock=lambda: now[0])
    bucket = TokenBucket(redis_client=FlakyRedis(), availability=availability)
    assert await bucket.try_acquire("user:1", 1, 5, 1) is True
    assert availability.unavailable
    # Still backing off: the in-memory fallback serves without touching Redis.
    assert await bucket.try_acquire("user:2", 1, 5, 1) is True
    assert bucket._redis_bucket._redis.calls == 1
    now[0] = 5.0
    assert await bucket.try_acquire("user:1", 1, 5, 1) is True
    assert bucket._redis_bucket._redis.calls == 2
    assert not availability.unavailable