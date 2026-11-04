"""Token estimation and token-bucket rate limiting (Redis-backed, in-memory fallback)."""

import datetime as dt
import logging
import math
import time
from typing import Optional

from redis.exceptions import RedisError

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
        timestamp = now if now is not None else time.monotonic()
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


class TokenBucket:
    """Token-bucket rate limiter with pluggable backing store."""

    def __init__(
        self,
        *,
        redis_client=None,
        prefix: str = "llm:gw:bucket",
        fallback: Optional[InMemoryTokenBucket] = None,
    ) -> None:
        self._redis_client = redis_client
        self._prefix = prefix
        self._fallback = fallback or InMemoryTokenBucket()
        self._redis_unavailable = False
        self._redis_retry_after = 0.0

    async def try_acquire(
        self,
        key: str,
        needed: float,
        capacity: float,
        refill_per_sec: float,
        now: Optional[float] = None,
    ) -> bool:
        if self._redis_client is None or time.monotonic() < self._redis_retry_after:
            return await self._fallback.try_acquire(key, needed, capacity, refill_per_sec, now)
        try:
            result = await RedisTokenBucket(self._redis_client, self._prefix).try_acquire(
                key, needed, capacity, refill_per_sec, now
            )
        except RedisError:
            if not self._redis_unavailable:
                logger.warning("Redis token bucket unavailable; falling back to in-memory rate limiting")
            self._redis_unavailable = True
            self._redis_retry_after = time.monotonic() + 5.0
            return await self._fallback.try_acquire(key, needed, capacity, refill_per_sec, now)
        self._redis_unavailable = False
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

    def __init__(self, limit: int = 100_000, *, redis_client=None) -> None:
        self._limit = limit
        self._redis_client = redis_client
        self._daily: dict[str, tuple[str, int]] = {}
        self._redis_unavailable = False
        self._redis_retry_after = 0.0

    def _bucket_key(self, key: str) -> str:
        day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        return f"{key}:{day}"

    async def try_consume(self, key: str, tokens: int) -> bool:
        usage_key = self._bucket_key(key)
        if self._redis_client is not None and time.monotonic() >= self._redis_retry_after:
            now = dt.datetime.now(dt.timezone.utc)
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
                self._redis_unavailable = False
                return bool(result)
            except RedisError:
                if not self._redis_unavailable:
                    logger.warning("Redis daily budget unavailable; falling back to in-memory budget tracking")
                self._redis_unavailable = True
                self._redis_retry_after = time.monotonic() + 5.0
        day = usage_key.rsplit(":", 1)[-1]
        current_day, used = self._daily.get(key, (day, 0))
        if current_day != day:
            used = 0
        if used + tokens > self._limit:
            return False
        self._daily[key] = (day, used + tokens)
        return True
