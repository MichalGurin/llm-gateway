"""Pure-ASGI structured request logging and health probe helpers."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/healthz/liveness")
async def liveness() -> dict[str, str]:
    """Liveness probe for orchestrators (Docker/K8s)."""
    return {"status": "ok"}


@router.get("/healthz/readiness")
async def readiness(request: Request) -> JSONResponse:
    """Report ready only when at least one LLM provider is available.

    A Redis outage does NOT make the gateway unready: rate limiting and daily
    budgets fall back to in-memory accounting, so the status code stays 200 and
    the Redis backend state is surfaced in the body instead. When Redis is
    disabled by configuration (RATE_LIMIT_ENABLED=false), the body reports
    in-memory fallback rather than claiming a healthy Redis backend.
    The shared RedisAvailability instance is read-only here (no backoff bookkeeping
    is touched from the probe); failover logging lives in RedisAvailability.
    """
    gateway = request.app.state.gateway
    if not await gateway.check_llm_availability():
        return JSONResponse(status_code=503, content={"status": "unavailable", "dependency": "llm"})
    redis_configured = gateway.redis_client is not None
    redis_up = redis_configured and not gateway.redis_availability.unavailable
    return JSONResponse(
        content={
            "status": "ok",
            "redis_backend_up": redis_up,
            "redis_backend": "redis" if redis_up else "in_memory_fallback",
        }
    )
