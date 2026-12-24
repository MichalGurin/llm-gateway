import pytest

from app.gateway.budget import InMemoryTokenBucket, TokenBucket, estimate_tokens


@pytest.fixture
def bucket() -> TokenBucket:
    return TokenBucket(fallback=InMemoryTokenBucket())


@pytest.mark.asyncio
async def test_token_bucket_allows_up_to_capacity(bucket: TokenBucket) -> None:
    now = 1_000.0
    for _ in range(2):
        assert await bucket.try_acquire(key="user:1", needed=2, capacity=5, refill_per_sec=0, now=now) is True
    assert await bucket.try_acquire(key="user:1", needed=2, capacity=5, refill_per_sec=0, now=now) is False


@pytest.mark.asyncio
async def test_token_bucket_refills_over_TIME(bucket: TokenBucket) -> None:
    now = 1_000.0
    assert await bucket.try_acquire(key="user:1", needed=5, capacity=5, refill_per_sec=1, now=now) is True
    assert await bucket.try_acquire(key="user:1", needed=5, capacity=5, refill_per_sec=1, now=now) is False
    # 1 token/sec refill -> ~5 tokens after 5 seconds.
    assert await bucket.try_acquire(key="user:1", needed=5, capacity=5, refill_per_sec=1, now=now + 10) is True


@pytest.mark.asyncio
async def test_token_bucket_does_not_reuse_elapsed_refill_time() -> None:
    bucket = InMemoryTokenBucket()
    assert await bucket.try_acquire("user:1", needed=5, capacity=10, refill_per_sec=1, now=1_000) is True
    assert await bucket.try_acquire("user:1", needed=5, capacity=10, refill_per_sec=1, now=1_002) is True
    assert await bucket.try_acquire("user:1", needed=5, capacity=10, refill_per_sec=1, now=1_002) is False


@pytest.mark.asyncio
async def test_daily_budget_enforces_limit() -> None:
    from app.gateway.budget import DailyBudget

    budget = DailyBudget(limit=5)
    assert await budget.try_consume("user:1", 3) is True
    assert await budget.try_consume("user:1", 2) is True
    assert await budget.try_consume("user:1", 1) is False


@pytest.mark.asyncio
async def test_gateway_reserves_prompt_and_completion_tokens() -> None:
    from app.config import Settings
    from app.gateway.models import ChatCompletionRequest
    from app.gateway.service import GatewayService

    service = GatewayService(Settings(RATE_LIMIT_ENABLED=True))
    reservations = []

    class RecordingBucket:
        async def try_acquire(self, *, key, needed, capacity, refill_per_sec):
            reservations.append(("bucket", key, needed))
            return True

    class RecordingBudget:
        async def try_consume(self, key, tokens):
            reservations.append(("daily", key, tokens))
            return True

    service.bucket = RecordingBucket()
    service.daily_budget = RecordingBudget()
    payload = ChatCompletionRequest(messages=[{"role": "user", "content": "abcd"}], max_tokens=50)
    try:
        await service.prepare_chat_completion(payload, rate_limit_key="principal-1")
    finally:
        await service.close()

    assert payload.max_tokens == 50
    assert reservations == [("bucket", "principal-1", 51), ("daily", "principal-1", 51)]


@pytest.mark.asyncio
async def test_gateway_rejects_completion_limit_above_configured_maximum() -> None:
    from app.config import Settings
    from app.gateway.errors import InvalidRequestError
    from app.gateway.models import ChatCompletionRequest
    from app.gateway.service import GatewayService

    service = GatewayService(
        Settings(
            RATE_LIMIT_ENABLED=False,
            DEFAULT_MAX_COMPLETION_TOKENS=32,
            MAX_COMPLETION_TOKENS=64,
        )
    )
    try:
        with pytest.raises(InvalidRequestError):
            await service.prepare_chat_completion(
                ChatCompletionRequest(
                    messages=[{"role": "user", "content": "hello"}],
                    max_tokens=65,
                )
            )
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_gateway_close_closes_redis_even_if_http_cleanup_fails() -> None:
    from app.config import Settings
    from app.gateway.service import GatewayService

    service = GatewayService(Settings(RATE_LIMIT_ENABLED=False))
    original_client = service.http_client

    class FailingClient:
        async def aclose(self):
            await original_client.aclose()
            raise RuntimeError("HTTP cleanup failed")

    class RecordingRedis:
        closed = False

        async def aclose(self):
            self.closed = True

    redis = RecordingRedis()
    service.http_client = FailingClient()
    service.redis_client = redis
    with pytest.raises(RuntimeError, match="HTTP cleanup failed"):
        await service.close()
    assert redis.closed


@pytest.mark.asyncio
async def test_token_bucket_retries_redis_after_fallback(monkeypatch) -> None:
    from redis.exceptions import ConnectionError

    class FlakyRedis:
        calls = 0

        async def eval(self, *args):
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("Redis unavailable")
            return 1

    now = [0.0]
    monkeypatch.setattr("app.gateway.budget.time.time", lambda: now[0])
    redis = FlakyRedis()
    bucket = TokenBucket(redis_client=redis)
    assert await bucket.try_acquire("user:1", 1, 5, 1) is True
    now[0] = 6.0
    assert await bucket.try_acquire("user:1", 1, 5, 1) is True
    assert redis.calls == 2


@pytest.mark.asyncio
async def test_in_memory_bucket_uses_wall_clock_when_now_omitted(monkeypatch) -> None:
    from app.gateway.budget import InMemoryTokenBucket

    now = [1_000.0]
    monkeypatch.setattr("app.gateway.budget.time.time", lambda: now[0])
    bucket = InMemoryTokenBucket()
    assert await bucket.try_acquire("user:1", needed=5, capacity=5, refill_per_sec=1) is True
    assert await bucket.try_acquire("user:1", needed=5, capacity=5, refill_per_sec=1) is False
    # 1 token/sec refill -> bucket is full again after 5 wall-clock seconds.
    now[0] += 5
    assert await bucket.try_acquire("user:1", needed=5, capacity=5, refill_per_sec=1) is True


def test_redis_availability_default_clock_is_wall_clock(monkeypatch) -> None:
    from app.gateway.budget import RedisAvailability

    now = [1_000.0]
    monkeypatch.setattr("app.gateway.budget.time.time", lambda: now[0])
    availability = RedisAvailability(base_interval=5.0, max_interval=60.0)
    availability.record_failure()
    assert availability.allow_attempt() is False  # backing off
    now[0] += 5
    assert availability.allow_attempt() is True  # backoff elapsed on the wall clock


@pytest.mark.asyncio
async def test_fresh_keys_start_with_full_bucket(monkeypatch) -> None:
    from app.gateway.budget import InMemoryTokenBucket

    bucket = InMemoryTokenBucket()
    # Fresh key: full bucket, granted immediately (no tokens consumed yet).
    assert await bucket.try_acquire("user:1", needed=5, capacity=5, refill_per_sec=0, now=1_000.0) is True
    # The exhausted key stays empty with no refill.
    assert await bucket.try_acquire("user:1", needed=1, capacity=5, refill_per_sec=0, now=1_000.0) is False
    # A different fresh key still starts full.
    assert await bucket.try_acquire("user:2", needed=5, capacity=5, refill_per_sec=0, now=1_000.0) is True


@pytest.mark.asyncio
async def test_in_memory_fallback_refills_on_wall_clock(monkeypatch) -> None:
    from redis.exceptions import ConnectionError

    from app.gateway.budget import InMemoryTokenBucket, TokenBucket

    class DeadRedis:
        async def eval(self, *args):
            raise ConnectionError("Redis unavailable")

    now = [1_000.0]
    monkeypatch.setattr("app.gateway.budget.time.time", lambda: now[0])
    bucket = TokenBucket(redis_client=DeadRedis(), fallback=InMemoryTokenBucket())
    # First call fails over to the in-memory bucket and empties it.
    assert await bucket.try_acquire("user:1", 5, 5, 1) is True
    assert await bucket.try_acquire("user:1", 5, 5, 1) is False
    # Advancing wall-clock time must refill the fallback bucket (not monotonic).
    now[0] += 5
    assert await bucket.try_acquire("user:1", 5, 5, 1) is True


def test_estimate_tokens() -> None:
    assert estimate_tokens([""]) == 1
    assert estimate_tokens(["abcd"]) == 1
    assert estimate_tokens(["x" * 40]) == 10
