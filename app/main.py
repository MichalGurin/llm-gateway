import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api import gateway as gateway_api
from app.api import health as health_api
from app.api.auth import require_api_key
from app.config import settings
from app.gateway import metrics  # noqa: F401  # register prometheus collectors
from app.gateway.errors import GatewayError
from app.gateway.providers import ProviderError
from app.gateway.service import GatewayService
from app.logging_config import configure_logging
from app.middleware.logging import LoggingMiddleware, logger
from app.middleware.request_id import RequestIDMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.LOG_LEVEL)
    app.state.gateway = GatewayService(settings)
    app.state.grpc_server = None
    try:
        if settings.GRPC_ENABLED:
            from app.gateway import grpc_server

            app.state.grpc_server = await grpc_server.start_grpc_server(
                app.state.gateway,
                settings.GRPC_PORT,
                settings.GRPC_BIND_HOST,
                settings.GRPC_TLS_CERT_FILE,
                settings.GRPC_TLS_KEY_FILE,
            )
        yield
    finally:
        try:
            if app.state.grpc_server is not None:
                from app.gateway import grpc_server

                await grpc_server.stop_grpc_server(app.state.grpc_server)
                app.state.grpc_server = None
        finally:
            await app.state.gateway.close()


app = FastAPI(title=settings.APP_NAME, version="0.1.0", lifespan=lifespan)

app.add_middleware(RequestIDMiddleware)
app.add_middleware(LoggingMiddleware)
app.include_router(gateway_api.router, prefix=settings.API_PREFIX)
app.include_router(health_api.router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.APP_NAME}


# Gated behind the same bearer auth as the /v1 routes; /health and the
# readiness/liveness probes in app.api.health stay unauthenticated for
# orchestrator probes.
@app.get("/metrics")
async def metrics(principal_id: str = Depends(require_api_key)) -> Response:
    """Prometheus metrics scrape endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.exception_handler(GatewayError)
async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.error_code, "message": str(exc)}},
    )


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError) -> JSONResponse:
    """Map upstream provider failures to typed gateway errors (503/502)."""
    logger.warning(
        "provider_error",
        extra={
            "service_name": settings.APP_NAME,
            "environment": settings.ENVIRONMENT,
            "method": request.method if request else None,
            "path": request.url.path if request else None,
            "provider": exc.provider,
            "status_code": exc.status_code,
            "retryable": exc.retryable,
            "error": str(exc),
        },
    )
    if exc.retryable:
        return JSONResponse(
            status_code=503,
            content={"error": {"code": "upstream_unavailable", "message": str(exc)}},
        )
    return JSONResponse(
        status_code=502,
        content={"error": {"code": "bad_gateway", "message": str(exc)}},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unhandled_exception",
        exc_info=exc,
        extra={
            "service_name": settings.APP_NAME,
            "environment": settings.ENVIRONMENT,
            "method": request.method if request else None,
            "path": request.url.path if request else None,
            "error": str(exc),
        },
    )
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal_error", "message": "internal server error"}},
    )
