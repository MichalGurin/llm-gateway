"""Token estimation and token-bucket rate limiting.

Redis-backed with an in-memory fallback that reconnects automatically: Redis
outages drop the gateway onto local accounting, and recovery is detected with
exponential-backoff probing so traffic transitions back to Redis without a
restart or human intervention.
"""

import datetime as dt
import logging
import math
import time
from typing import Callable, Optional

from redis.exceptions import RedisError

from app.gateway import metrics

REDIS_LUA = """
local tokens = tonumber(redis.call('GET', KEYS[1]) or ARGV[4])
local last = tonumber(redis.call('GET', KEYS[2]) or ARGV[1])
local now = tonumber(ARGV[1])
local capacity = tonumber(ARGV[2])
local rate = tonumber(ARGV[3])
local needed = tonumber(ARGV[5])
local ttl = tonumber(ARGV[6])
local available = math.min(capacity, tokens + (now - last) * rate)
if available >= needed then
    redis.call('SET', KEYS[1], available - needed)
    redis.call('SET', KEYS[2], now)
    if ttl > 0 then
        redis.call('EXPIRE', KEYS[1], ttl)
        redis.call('EXPIRE', KEYS[2], ttl)
    end
    return 1
end
return 0
"""

logger = logging.getLogger(__name__)


def estimate_tokens(texts: list[str]) -> int:
    """Rough token estimate (~4 chars per token) used before upstream consumption."""
    total_chars = sum(len(t or "") for t in texts)
    return max(1, int(total_chars // 4))


class InMemoryTokenBucket:
    """Thread/event-loop-safe in-memory token bucket fallback."""

    def __init__(self) -> None:
        self._buckets: dict[str, tuple[float, float]] = {}

    async def try_acquire(
        self,
        key: str,
        needed: float,
        capacity: float,
        refill_per_sec: float,
        now: Optional[float] = None,
    ) -> bool:
        """Acquire ``needed`` tokens from this key's in-memory bucket.

        Uses the wall clock (``time.time()``) as the default timestamp, matching
        RedisTokenBucket and the Redis Lua script, so a caller-supplied ``now``
        means the same thing on either backend — including across Redis failover.

        Fresh-key contract: a key absent from this backend starts with a full
        bucket (capacity tokens, no consumption yet); the Redis script agrees
        (absent tokens default to capacity). During a Redis outage the in-memory
        fallback cannot know Redis's depleted state, so buckets start full on
        failover — this fail-open behavior is deliberate.
        """
        timestamp = now if now is not None else time.time()
        tokens, last = self._buckets.get(key, (capacity, timestamp))
        available = min(capacity, tokens + (timestamp - last) * refill_per_sec)
        if available + 1e-9 >= needed:
            self._buckets[key] = (available - needed, timestamp)
            return True
        return False


class RedisTokenBucket:
    """Atomic token bucket implemented via a Redis Lua script."""

    def __init__(self, redis_client, prefix: str = "llm:gw:bucket") -> None:
        self._redis = redis_client
        self._prefix = prefix
        self._script = REDIS_LUA

    async def try_acquire(
        self,
        key: str,
        needed: float,
        capacity: float,
        refill_per_sec: float,
        now: Optional[float] = None,
    ) -> bool:
        timestamp = now if now is not None else time.time()
        result = await self._redis.eval(
            self._script,
            2,
            f"{self._prefix}:{key}:tokens",
            f"{self._prefix}:{key}:last",
            timestamp,
            capacity,
            refill_per_sec,
            capacity,
            needed,
            max(1, math.ceil(capacity / refill_per_sec)) if refill_per_sec > 0 else 0,
        )
        return bool(result)


class RedisAvailability:
    """Shared Redis health tracker with exponential-backoff re-probing.

    While Redis is down, rate limiting and daily budgets run on the in-memory
    fallback. Instead of hammering a dead instance (or retrying on a fixed flat
    window forever), probe attempts back off exponentially — the wait doubles
    from ``base_interval`` up to ``max_interval`` per consecutive failure — and
    reset on the first success, so the gateway transitions back to Redis-backed
    accounting smoothly and automatically as soon as Redis recovers.
    """

    def __init__(
        self,
        *,
        base_interval: float = 5.0,
        max_interval: float = 60.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._base_interval = base_interval
        self._max_interval = max_interval
        self._clock = clock
        self._unavailable = False
        self._consecutive_failures = 0
        self._next_attempt_at = 0.0

    def _now(self) -> float:
        """Wall clock by default, so availability timestamps stay comparable
        with the ``time.time()``-based clocks used by both token-bucket
        backends. An injected ``clock`` overrides this (tests)."""
        return self._clock() if self._clock is not None else time.time()

    @property
    def unavailable(self) -> bool:
        """Whether Redis is currently considered down (in-memory fallback active)."""
        return self._unavailable

    def allow_attempt(self) -> bool:
        """Whether a Redis attempt is permitted right now (False during backoff)."""
        return self._now() >= self._next_attempt_at

    def record_success(self) -> None:
        if self._unavailable:
            logger.info("Redis recovered; resuming Redis-backed rate limiting and budget tracking")
        self._unavailable = False
        self._consecutive_failures = 0
        self._next_attempt_at = 0.0
        metrics.REDIS_BACKEND_UP.set(1)

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if not self._unavailable:
            logger.warning("Redis unavailable; falling back to in-memory rate limiting and budget tracking")
        self._unavailable = True
        backoff = min(self._max_interval, self._base_interval * (2 ** (self._consecutive_failures - 1)))
        self._next_attempt_at = self._now() + backoff
        metrics.REDIS_BACKEND_UP.set(0)


class TokenBucket:
    """Token-bucket rate limiter with pluggable backing store and automatic Redis reconnection."""

    def __init__(
        self,
        *,
        redis_client=None,
        prefix: str = "llm:gw:bucket",
        fallback: Optional[InMemoryTokenBucket] = None,
        availability: Optional[RedisAvailability] = None,
    ) -> None:
        self._redis_client = redis_client
        self._prefix = prefix
        self._fallback = fallback or InMemoryTokenBucket()
        self._availability = availability or RedisAvailability()
        self._redis_bucket = RedisTokenBucket(redis_client, prefix) if redis_client is not None else None

    async def try_acquire(
        self,
        key: str,
        needed: float,
        capacity: float,
        refill_per_sec: float,
        now: Optional[float] = None,
    ) -> bool:
        if self._redis_bucket is None or not self._availability.allow_attempt():
            return await self._fallback.try_acquire(key, needed, capacity, refill_per_sec, now)
        try:
            result = await self._redis_bucket.try_acquire(key, needed, capacity, refill_per_sec, now)
        except RedisError:
            self._availability.record_failure()
            return await self._fallback.try_acquire(key, needed, capacity, refill_per_sec, now)
        self._availability.record_success()
        return result


class DailyBudget:
    """Per-key daily token budget tracker with Redis and in-memory backends."""

    _REDIS_LUA = """
local used = tonumber(redis.call('GET', KEYS[1]) or '0')
local amount = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
if used + amount > limit then
    return 0
end
redis.call('INCRBY', KEYS[1], amount)
if redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIREAT', KEYS[1], tonumber(ARGV[3]))
end
return 1
"""

    def __init__(
        self,
        limit: int = 100_000,
        *,
        redis_client=None,
        availability: Optional[RedisAvailability] = None,
    ) -> None:
        self._limit = limit
        self._redis_client = redis_client
        self._daily: dict[str, tuple[str, int]] = {}
        self._availability = availability or RedisAvailability()

    def _bucket_key(self, key: str, day: str | None = None) -> str:
        day = day or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        return f"{key}:{day}"

    async def try_consume(self, key: str, tokens: int) -> bool:
        now = dt.datetime.now(dt.timezone.utc)
        day = now.strftime("%Y-%m-%d")
        usage_key = f"{key}:{day}"
        if self._redis_client is not None and self._availability.allow_attempt():
            expires_at = int((now + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
            try:
                result = await self._redis_client.eval(
                    self._REDIS_LUA,
                    1,
                    f"llm:gw:daily:{usage_key}",
                    tokens,
                    self._limit,
                    expires_at,
                )
            except RedisError:
                self._availability.record_failure()
            else:
                self._availability.record_success()
                return bool(result)
        current_day, used = self._daily.get(key, (day, 0))
        if current_day != day:
            used = 0
        if used + tokens > self._limit:
            return False
        self._daily[key] = (day, used + tokens)
        return True
