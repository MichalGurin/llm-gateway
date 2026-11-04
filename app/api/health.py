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
    """Report ready only when at least one LLM provider is available."""
    if not await request.app.state.gateway.check_llm_availability():
        return JSONResponse(status_code=503, content={"status": "unavailable", "dependency": "llm"})
    return JSONResponse(content={"status": "ok"})
